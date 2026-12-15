"""Freeze a new key-disjoint sample for paired ranking. No parameter selection on this sample."""
from pathlib import Path
import time,os,json,sys,math,hashlib
import numpy as np,pandas as pd,pyarrow.parquet as pq
from collections import defaultdict
def find(n):return next(Path('/kaggle/input').rglob(n))
def _sparse_vec_002(mz: np.ndarray, it: np.ndarray, prec: float) -> tuple[np.ndarray, np.ndarray, float]:
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0) & (mz <= prec + 1.5)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), 0.0
    mx = float(it.max())
    if mx > 0.0:
        it = it / mx
    if len(mz) > 96:
        top = np.argpartition(-it, 96)[:96]
        mz, it = mz[top], it[top]
    bins = np.rint(mz * 50.0).astype(np.int32)
    w = np.sqrt(np.clip(it, 0.0, 1.0)).astype(np.float32)
    order = np.argsort(bins)
    bins, w = bins[order], w[order]
    ub, idx = np.unique(bins, return_index=True)
    uw = np.add.reduceat(w, idx)
    nrm = float(np.linalg.norm(uw))
    return ub, uw, nrm


def _sparse_cos(a, b) -> float:
    b1, w1, n1 = a
    b2, w2, n2 = b
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    i = j = 0
    dot = 0.0
    la, lb = len(b1), len(b2)
    while i < la and j < lb:
        if b1[i] == b2[j]:
            dot += float(w1[i]) * float(w2[j])
            i += 1
            j += 1
        elif b1[i] < b2[j]:
            i += 1
        else:
            j += 1
    return float(dot / (n1 * n2))


def stream_query_spectra_and_libmax(
    train_pq: str,
    q_sel: pd.DataFrame,
    ik_to_sk: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    """Single-pass streaming extraction of real query spectra + realistic non-self/cross-lib `sim_lib_max`."""
    t0 = time.time()
    ik_to_qids: dict[str, list[int]] = defaultdict(list)
    qid_meta: dict[int, tuple[str, bool, str, str]] = {}
    for r in q_sel.itertuples(index=False):
        qid_i = int(r.qid)
        qid_meta[qid_i] = (str(r.truth_key), bool(r.timstof), str(r.query_lib), str(r.cls))
        for ik in r.iks:
            ik_to_qids[str(ik)].append(qid_i)
    target_iks = set(ik_to_qids.keys())

    pf = pq.ParquetFile(train_pq)
    cols = [
        "inchikey14", "ingest_lib", "instrument_type", "adduct", "ionization_mode",
        "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    raw_by_qid: dict[int, list[dict]] = defaultdict(list)
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        sub = df[df["inchikey14"].astype(str).isin(target_iks)]
        if len(sub) == 0:
            continue
        for r in sub.itertuples(index=False):
            ik = str(r.inchikey14)
            prec = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
            if not math.isfinite(prec) or prec <= 0.0:
                continue
            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            if len(mz) != len(it) or len(mz) < 2:
                continue
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
            if int(ok.sum()) < 2:
                continue
            mz, it = mz[ok], it[ok]
            mx = float(it.max())
            if mx > 0.0:
                it = it / mx
            rec = dict(
                ingest_lib=str(r.ingest_lib or ""),
                instrument_type=str(r.instrument_type or ""),
                adduct=str(r.adduct or ""),
                ionization_mode=str(r.ionization_mode or ""),
                collision_energy_ev=r.collision_energy_ev,
                collision_energy_orig=r.collision_energy_orig,
                collision_energy_orig_units=r.collision_energy_orig_units,
                precursor_mz=prec,
                ms2_mzs=mz.astype(np.float32),
                ms2_normalized_intensities=it.astype(np.float32),
            )
            for qid_i in ik_to_qids[ik]:
                raw_by_qid[qid_i].append(rec)

    # Select realistic spectra per query (timsTOF-only when timstof=True; query_lib preferred otherwise; cap 16)
    spec_rows: list[dict] = []
    q_vecs_by_pol: dict[int, list[tuple[float, str, str, str, tuple]]] = {1: [], -1: []}
    for r in q_sel.itertuples(index=False):
        qid_i = int(r.qid)
        mid = str(r.mid)
        tk, is_tims, qlib, cls = qid_meta[qid_i]
        cands = raw_by_qid.get(qid_i, [])
        if is_tims:
            filt = [s for s in cands if s["instrument_type"] == "timsTOF"]
            if not filt:
                filt = [s for s in cands if s["ingest_lib"] == qlib]
        else:
            filt = [s for s in cands if s["ingest_lib"] == qlib]
        if not filt:
            filt = cands
        # Deduplicate / diversify across (adduct, ionization_mode, CE bin), cap 16
        filt.sort(key=lambda s: (-len(s["ms2_mzs"]), s["adduct"], str(s["collision_energy_ev"])))
        seen_grp: dict[tuple, int] = defaultdict(int)
        kept = []
        for s in filt:
            try:
                ce_bin = round(float(s["collision_energy_ev"]) / 10.0) * 10
            except Exception:
                ce_bin = -1
            gkey = (s["ionization_mode"], s["adduct"], ce_bin)
            if seen_grp[gkey] >= 2:
                continue
            seen_grp[gkey] += 1
            kept.append(s)
            if len(kept) >= 16:
                break
        if not kept and filt:
            kept = filt[:4]
        for s in kept:
            spec_rows.append(dict(molecule_id=mid, **s))
            pol_s = -1 if ("neg" in s["ionization_mode"].lower() or s["adduct"].endswith("-")) else 1
            vec = _sparse_vec_002(s["ms2_mzs"].astype(np.float64), s["ms2_normalized_intensities"].astype(np.float64), s["precursor_mz"])
            if vec[2] > 0.0:
                q_vecs_by_pol[pol_s].append((s["precursor_mz"], mid, tk, s["ingest_lib"], vec))

    test_df = pd.DataFrame(spec_rows)
    print(f"[STEP-1A] Extracted {len(test_df):,} query spectra for {test_df['molecule_id'].nunique()}/{len(q_sel)} mols in {time.time()-t0:.1f}s", flush=True)

    # Pass 2: Fast +-0.02 Da precursor-window non-self & cross-lib sim_lib_max against train.parquet
    t1 = time.time()
    q_precs = {p: np.array([x[0] for x in lst], dtype=np.float64) for p, lst in q_vecs_by_pol.items()}
    q_ord = {p: np.argsort(arr) for p, arr in q_precs.items()}
    q_sorted_p = {p: q_precs[p][q_ord[p]] for p in (1, -1)}
    q_sorted_v = {p: [q_vecs_by_pol[p][i] for i in q_ord[p]] for p in (1, -1)}

    lib_noself: dict[str, float] = {str(m): 0.0 for m in q_sel["mid"]}
    lib_xlib: dict[str, float] = {str(m): 0.0 for m in q_sel["mid"]}
    ref_cols = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=ref_cols).to_pandas()
        precs = pd.to_numeric(df["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64)
        modes = df["ionization_mode"].astype(str).str.lower().str.contains("neg").to_numpy()
        ads = df["adduct"].astype(str).str.endswith("-").to_numpy()
        is_neg = modes | ads
        for pol_s, mask_p in ((1, ~is_neg), (-1, is_neg)):
            sp_arr = q_sorted_p[pol_s]
            if len(sp_arr) == 0:
                continue
            idxs = np.flatnonzero(mask_p & np.isfinite(precs) & (precs > 0.0))
            if len(idxs) == 0:
                continue
            p_sub = precs[idxs]
            lo = np.searchsorted(sp_arr, p_sub - 0.02, side="left")
            hi = np.searchsorted(sp_arr, p_sub + 0.02, side="right")
            hit_pos = np.flatnonzero(hi > lo)
            if len(hit_pos) == 0:
                continue
            iks_a = df["inchikey14"].astype(str).to_numpy()
            libs_a = df["ingest_lib"].astype(str).to_numpy()
            mzs_a = df["ms2_mzs"].to_numpy()
            its_a = df["ms2_normalized_intensities"].to_numpy()
            sv_list = q_sorted_v[pol_s]
            for hp in hit_pos:
                row_i = int(idxs[hp])
                r_prec = float(precs[row_i])
                r_ik = iks_a[row_i]
                r_sk = ik_to_sk.get(r_ik, r_ik)
                r_lib = libs_a[row_i]
                r_vec = _sparse_vec_002(
                    np.asarray(mzs_a[row_i], dtype=np.float64),
                    np.asarray(its_a[row_i], dtype=np.float64),
                    r_prec,
                )
                if r_vec[2] <= 0.0:
                    continue
                for qi in range(int(lo[hp]), int(hi[hp])):
                    q_prec, q_mid, q_tk, q_lib, q_vec = sv_list[qi]
                    if abs(r_prec - q_prec) > max(0.015, r_prec * 15e-6):
                        continue
                    c = _sparse_cos(q_vec, r_vec)
                    if r_sk != q_tk and c > lib_noself[q_mid]:
                        lib_noself[q_mid] = c
                    if r_lib != q_lib and c > lib_xlib[q_mid]:
                        lib_xlib[q_mid] = c
    print(f"[STEP-1B] Computed exact non-self & cross-lib sim_lib_max in {time.time()-t1:.1f}s", flush=True)
    return test_df, lib_noself, lib_xlib



oof=pd.read_parquet(find('oof_lists_aprio3way.parquet'))
st=pd.read_parquet(find('structures.parquet'))
ref=pd.read_parquet(find('cv_ruler_v1_queries.parquet'))
leak=pd.read_parquet(find('x3_leak_affected.parquet'))
bank=pd.read_parquet(find('x3_leak_bank_questions.parquet'))
print('schema',list(oof),list(leak),list(bank),flush=True)
q=oof.drop_duplicates('qid')[['qid','fold','cls','timstof','query_lib','library_max','n_query']].copy()
keys=sorted(st.scorer_key.astype(str).unique())
q['truth_key']=[keys[int(i)] for i in q.qid]
assert (oof.key==oof.qid.map(q.set_index('qid').truth_key)).groupby(oof.qid).max().mean()>.65
assert set(ref.truth_key).issubset(set(q.truth_key))
q=q[~q.truth_key.isin(ref.truth_key)&q.query_lib.ne('enveda-180')]
for ta in [leak,bank]:
    if 'qid' in ta:q=q[~q.qid.isin(ta.qid)]
print('eligible',len(q),'by class',q.cls.value_counts().to_dict(),'by instrument',q.timstof.value_counts().to_dict(),'by library',q.query_lib.value_counts().to_dict(),flush=True)
# A new measurement, outside the 1,000 used for development and the 400 for V38.
older=pd.read_parquet(find('fresh_labels.parquet'))
q=q[~q.truth_key.isin(older.truth_key)&~q.timstof].copy()
ids=st.groupby('scorer_key').inchikey14.agg(set)
def cvfold(k):return int.from_bytes(hashlib.blake2b(str(k).encode('utf-8'),digest_size=4).digest(),'little')%5
q['cvfold']=q.truth_key.map(cvfold)
# Reject cases with raw/standardized key disagreement, and fold 4 (no checkpoint).
q=q[(q.cvfold<4)&q.truth_key.map(lambda k:ids[k]=={k})].copy()
print('fold eligible',len(q),'by class',q.cls.value_counts().to_dict(),flush=True)
prev40=pd.read_parquet(find('test40_labels.parquet'))
q=q[~q.truth_key.isin(prev40.truth_key)].copy()
prev43=pd.read_parquet(find('test43_labels.parquet'))
q=q[~q.truth_key.isin(prev43.truth_key)].sort_values('qid')
# Remaining non-GNPS examples with a separate GNPS stratum, fixed before ranking.
g=q[q.query_lib=='gnps'].sample(n=111,random_state=154637)
q=pd.concat([q[q.query_lib!='gnps'],g],ignore_index=True).sample(frac=1,random_state=45013).reset_index(drop=True)
assert len(q)==600 and q.truth_key.is_unique and not q.timstof.any()
for prior in (prev40,prev43,ref,older):assert set(q.truth_key).isdisjoint(set(prior.truth_key))
assert set(q.truth_key).isdisjoint(set(older.truth_key))
assert q.truth_key.nunique()==len(q)
q['mid']=['last%05d'%i for i in range(len(q))]
q['iks']=q.truth_key.map(st.groupby('scorer_key').inchikey14.agg(list))
assert not set(q.truth_key)&set(ref.truth_key)
print('selected',len(q),'by class',q.cls.value_counts().to_dict(),'by library',q.query_lib.value_counts().to_dict(),flush=True)
pool=oof[oof.qid.isin(q.qid)].copy().sort_values(['qid','base_pos'])
pool['molecule_id']=pool.qid.map(q.set_index('qid').mid)
pool=pool.dropna(subset=['smiles']).drop_duplicates(['molecule_id','smiles']).groupby('molecule_id').head(25)
mp=dict(zip(st.inchikey14,st.scorer_key))
s,no,cross=stream_query_spectra_and_libmax(find('train.parquet'),q,mp)
s['spectrum_id']=['spec%06d'%i for i in range(len(s))]
s['base_peak_intensity']=1.
s=s.drop(columns=['ingest_lib','inchikey14'],errors='ignore')
q['covered']=q.mid.isin(s.molecule_id)
q['library']=q.mid.map(no).fillna(0.)
p=pool[['molecule_id','smiles','base_pos']].copy()
p['library_max']=p.molecule_id.map(q.set_index('mid').library)
p=p[p.molecule_id.isin(s.molecule_id)]
assert p.molecule_id.nunique()==s.molecule_id.nunique()
q[['mid','cvfold']].to_parquet('test46_folds.parquet',index=False)
s.to_parquet('test46_spectra.parquet',index=False)
p.to_parquet('test46_lists.parquet',index=False)
q[['mid','truth_key','cls','query_lib','covered','timstof','cvfold']].to_parquet('test46_labels.parquet',index=False)
print('ready',s.molecule_id.nunique(),len(s),len(p),list(s),flush=True)
