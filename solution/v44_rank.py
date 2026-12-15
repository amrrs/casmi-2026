#!/usr/bin/env python3
"""GOLD V19 Cell 40-V19: Multi-Family Scorer + Zero-Prior Rank-1-Unlocked Meta-Ranker.

Runs cleanly AFTER `Cell 39` (`STRAT`, which guarantees a valid `>=0.533` fail-closed `submission.csv`):
  1. Reads pre-`e160` base candidate order (`base_pos = 1..25`), `ISDB-LOTUS` injected extras
     (`base_pos = 99`), `sim_lib_max`, and already-computed `V10/V9/CP/V11 + ICEBERG-PosNeg +
     GLACIER-PosNeg + DreaMS-GINE-Neg` scores from `_C2_E160_STATE`.
  2. Sequentially scores the remaining orthogonal families on the unified pool (`<=28` cands/mol,
     peak VRAM < 2.5 GB, ~4 min total on T4):
       - All-Polarity `DreaMS-GINE` (fold0 + fold1 average)
       - All-Adduct 42-Epoch `ForwardMS2DualGridGINE` (fold0 + fold1 average)
       - `cosmorin` 8-Arch Neural Scorers (if `bundle['cos_fixed_w'] != 0`)
       - `MAGMA6` + `frag_rescore` RDKit physical bond-cleavage coverage (if `'physics'` in spec)
  3. Applies the frozen zero-prior `GOLD V19` Meta-Ranker (`gold_v19_meta_core.score_group_with_bundle`)
     — 100% identical code to offline CV training — ranks the unified pool, deduplicates by
     tautomer key, slices top 25, writes `submission.csv` & `gold_v19_audit.json`.
"""
from __future__ import annotations

import collections
import gc
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

t0_v19 = time.time()
ROOT_P = Path(globals().get("ROOT", "/kaggle/working"))
for _p_ins in (str(ROOT_P), "/kaggle/working", "/tmp"):
    if _p_ins not in sys.path:
        sys.path.insert(0, _p_ins)

import gold_v19_meta_core as _v19core

ELECTRON_MASS = 0.000548579909
ADDUCTS_V2 = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+", "[M+K]+",
    "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+", "[M]-", "[2M+H]+",
    "[2M-H]-", "[M+CH3OH+H]+", "[M+FA-H]-", "[M+Ac-H]-", "unknown",
]
ADID_V2 = {a: i for i, a in enumerate(ADDUCTS_V2[:-1])}


def _find_inputs(pattern: str, must_contain: str = "") -> list[Path]:
    hits = sorted(Path("/kaggle/input").rglob(pattern), key=lambda p: len(str(p)))
    if must_contain:
        hits = [p for p in hits if must_contain in str(p)]
    return hits


def _parse_ce(ce, default=0.0) -> float:
    try:
        if hasattr(ce, "__len__") and not isinstance(ce, (str, bytes)):
            arr = [float(v) for v in ce if v is not None and not pd.isna(v) and math.isfinite(float(v))]
            return float(np.mean(arr)) if arr else default
        if ce is not None and not pd.isna(ce):
            v = float(ce)
            return v if (math.isfinite(v) and v > 0) else default
    except Exception:
        pass
    return default


def _encode_dreams_peaks(mzs, its, precursor_mz, n_peaks=60, prec_intens=1.1, mz_shift=0.0):
    mz = np.asarray(mzs, dtype=np.float32).reshape(-1)
    it = np.asarray(its, dtype=np.float32).reshape(-1)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return None
    if len(mz) > n_peaks:
        ix = np.argpartition(-it, n_peaks)[:n_peaks]
        ix = ix[np.argsort(mz[ix])]
        mz, it = mz[ix], it[ix]
    else:
        ix = np.argsort(mz)
        mz, it = mz[ix], it[ix]
    pmz = max(float(precursor_mz) + float(mz_shift), 1.0)
    mz = np.clip(mz + float(mz_shift), 1e-3, 2000.0)
    it_n = np.clip(it / max(float(it.max()), 1e-12), 0.0, 1.0)
    out = np.zeros((n_peaks + 1, 2), dtype=np.float32)
    out[0, 0] = min(pmz, 2000.0)
    out[0, 1] = float(prec_intens)
    k = len(mz)
    out[1:1 + k, 0] = mz
    out[1:1 + k, 1] = it_n
    return out


def _extract_query_specs_from_qrows(qrows: dict, active_mids: list[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for mid in active_mids:
        rows = qrows.get(mid) or []
        sps = []
        for r in rows[:16]:
            try:
                prec = float(getattr(r, "precursor_mz", float("nan")))
                if not math.isfinite(prec) or prec <= 0.0:
                    continue
                mz = np.asarray(getattr(r, "ms2_mzs"), dtype=np.float64)
                it = np.asarray(getattr(r, "ms2_normalized_intensities"), dtype=np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                if int(ok.sum()) < 2:
                    continue
                mz, it = mz[ok], it[ok]
                mx = float(it.max())
                if mx > 0.0:
                    it = it / mx
                ad = str(getattr(r, "adduct", "") or "").strip()
                md = str(getattr(r, "ionization_mode", "") or "").strip().lower()
                is_pos = (md in ("positive", "pos", "1", "+")) or (not md and not ad.endswith("-"))
                inst = str(getattr(r, "instrument_type", "") or "").lower()
                src = str(getattr(r, "ingest_lib", "") or "").lower()
                ce_input=getattr(r, "collision_energy_ev", None)
                try:
                    arr_ce=np.asarray(ce_input,dtype=np.float64).ravel()
                    arr_ce=arr_ce[np.isfinite(arr_ce)&(arr_ce>0)]
                except Exception:
                    arr_ce=np.empty(0)
                sps.append(dict(
                    energy_span=float(np.ptp(arr_ce)) if len(arr_ce)>1 else 0.,
                    mz=mz.astype(np.float32),
                    it=it.astype(np.float32),
                    prec=prec,
                    adduct=ad,
                    is_pos=is_pos,
                    is_e180=("enveda" in src) or ("e180" in src),
                    is_timstof=1.0 if (("tims" in inst) or ("enveda" in src) or (not inst)) else 0.0,
                    ce_scalar=_parse_ce(getattr(r, "collision_energy_ev", 0.0), 0.0),
                ))
            except Exception:
                continue
        if sps:
            out[mid] = sps
    return out


def _build_shared_mol_feat(uniq_smis: list[str], ge):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    g_rk = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=1024)
    n_u = len(uniq_smis)
    fp_arr = np.zeros((n_u, 4263), dtype=np.uint8)
    graphs = [None] * n_u
    valid = np.zeros(n_u, dtype=bool)
    for i, s in enumerate(uniq_smis):
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            fp_arr[i, :2048] = np.clip(g_m2.GetCountFingerprintAsNumPy(m), 0, 255).astype(np.uint8)
            fp_arr[i, 2048:3072] = np.clip(g_m3.GetCountFingerprintAsNumPy(m), 0, 255).astype(np.uint8)
            fp_arr[i, 3072:4096] = g_rk.GetFingerprintAsNumPy(m).astype(np.uint8)
            mc = np.frombuffer(MACCSkeys.GenMACCSKeys(m).ToBitString().encode("ascii"), dtype=np.uint8) - 48
            fp_arr[i, 4096:4263] = mc[:167]
            graphs[i] = ge.smiles_to_graph_arrays(s)
            valid[i] = True
        except Exception:
            continue
    smi_to_i = {s: i for i, s in enumerate(uniq_smis) if valid[i]}
    return fp_arr, graphs, valid, smi_to_i


@torch.no_grad()
def _score_dreams_gine_folds(gdirs: list[Path], qspecs: dict, pool_by_mid: dict, fp_arr, graphs, valid, smi_to_i, ge, ms2p, device):
    acc: dict[str, dict[str, np.ndarray]] = {}
    cnt: dict[str, dict[str, int]] = {}
    n_u = len(valid)
    valid_idxs = [i for i in range(n_u) if valid[i]]
    use_amp = (device.type == "cuda")

    for gdir in gdirs:
        if str(gdir) not in sys.path:
            sys.path.insert(0, str(gdir))
        if "dreams_gine_model" in sys.modules:
            del sys.modules["dreams_gine_model"]
        import dreams_gine_model as dgm

        cfg = json.loads((gdir / "config.json").read_text())
        net = dgm.DreaMSGINEDualEncoder(cfg).to(device)
        ck = torch.load(gdir / "final_model.pt", map_location=device, weights_only=True)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
        net.eval()

        dim = int(cfg["embedding"])
        Z_mol = np.zeros((n_u, dim), dtype=np.float32)
        Z_g = np.zeros((n_u, dim), dtype=np.float32)
        for st in range(0, len(valid_idxs), 256):
            ch = valid_idxs[st:st + 256]
            ft = torch.as_tensor(fp_arr[ch], device=device, dtype=torch.float32)
            gb = ge.pack_graph_batch([graphs[i] for i in ch], device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                zm, _zfp, zg = net.encode_molecules_parts(ft, graph_batch=gb)
            Z_mol[ch] = zm.float().cpu().numpy()
            Z_g[ch] = zg.float().cpu().numpy()

        n_pk = int(cfg.get("n_peaks", 60))
        p_int = float(cfg.get("prec_intens", 1.1))
        nbits = float(cfg["fp_bits"])
        temp = float(cfg.get("temperature", 0.07))
        fpw = float(cfg.get("fp_score_weight", 0.036))

        for mid, smis in pool_by_mid.items():
            xs, ms, ads = [], [], []
            for sp in qspecs.get(mid, []):
                mz_shift = -ELECTRON_MASS if (sp["is_pos"] and sp["is_e180"]) else 0.0
                arr = _encode_dreams_peaks(sp["mz"], sp["it"], sp["prec"], n_peaks=n_pk, prec_intens=p_int, mz_shift=mz_shift)
                if arr is None:
                    continue
                pmz = float(arr[0, 0])
                cev = float(np.clip(sp["ce_scalar"], 0.0, 500.0))
                xs.append(arr)
                ms.append(np.array([pmz / 1000.0, cev / 100.0, 1.0 if sp["is_pos"] else -1.0, sp["is_timstof"]], dtype=np.float32))
                ads.append(ADID_V2.get(sp["adduct"], len(ADDUCTS_V2) - 1))
            if not xs:
                continue
            xt = torch.as_tensor(np.stack(xs), device=device, dtype=torch.float32)
            mt = torch.as_tensor(np.stack(ms), device=device, dtype=torch.float32)
            at = torch.as_tensor(ads, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                zs, pl = net.encode_spectra(xt, mt, at)
            zs_np = zs.float().cpu().numpy()
            pl_np = pl.float().cpu().numpy()
            fp_probs = torch.sigmoid(pl.float()).mean(dim=0).cpu().numpy()

            vs = [s for s in smis if s in smi_to_i]
            if not vs:
                continue
            idxs = [smi_to_i[s] for s in vs]
            c_mol = (zs_np @ Z_mol[idxs].T).mean(axis=0)
            c_g = (zs_np @ Z_g[idxs].T).mean(axis=0)
            fp_b = (fp_arr[idxs] > 0).astype(np.float32)
            c_aux = (pl_np @ fp_b.T).mean(axis=0) / nbits
            tan4 = ms2p.compute_continuous_multifp_tanimoto(fp_probs, fp_b)
            sc = (c_mol / temp) + fpw * c_aux
            m_acc = acc.setdefault(mid, {})
            m_cnt = cnt.setdefault(mid, {})
            for j, s in enumerate(vs):
                vec = np.array([sc[j], c_g[j], tan4[j, 0]], dtype=np.float64)
                if s in m_acc:
                    m_acc[s] += vec
                    m_cnt[s] += 1
                else:
                    m_acc[s] = vec
                    m_cnt[s] = 1

        del net, ck, sd, Z_mol, Z_g
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_sc, out_cg, out_t2 = {}, {}, {}
    for mid, m_acc in acc.items():
        m_cnt = cnt[mid]
        out_sc[mid] = {s: float(v[0] / m_cnt[s]) for s, v in m_acc.items()}
        out_cg[mid] = {s: float(v[1] / m_cnt[s]) for s, v in m_acc.items()}
        out_t2[mid] = {s: float(v[2] / m_cnt[s]) for s, v in m_acc.items()}
    return out_sc, out_cg, out_t2


@torch.no_grad()
def _score_fwd_alladd_folds(ckpts: list[Path], qspecs: dict, pool_by_mid: dict, fp_arr, graphs, valid, smi_to_i, ge, fms2, device):
    acc: dict[str, dict[str, np.ndarray]] = {}
    cnt: dict[str, dict[str, int]] = {}
    n_u = len(valid)
    valid_idxs = [i for i in range(n_u) if valid[i]]
    use_amp = (device.type == "cuda")

    for ckpt_p in ckpts:
        ck = torch.load(ckpt_p, map_location=device, weights_only=True)
        cfg = ck.get("cfg", json.loads((ckpt_p.parent / "config.json").read_text()))
        model = fms2.ForwardMS2DualGridGINE(cfg).to(device)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
        model.eval()

        d_mol = int(cfg.get("mol_dim", 512))
        Z_mol = np.zeros((n_u, d_mol), dtype=np.float32)
        for st in range(0, len(valid_idxs), 256):
            ch = valid_idxs[st:st + 256]
            ft = torch.as_tensor(fp_arr[ch], device=device, dtype=torch.float32)
            gb = ge.pack_graph_batch([graphs[i] for i in ch], device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                Z_mol[ch] = model.encode_molecules(ft, gb).float().cpu().numpy()

        for mid, smis in pool_by_mid.items():
            vs = [s for s in smis if s in smi_to_i]
            if not vs:
                continue
            idxs = [smi_to_i[s] for s in vs]
            zm = torch.as_tensor(Z_mol[idxs], device=device, dtype=torch.float32)
            C = len(vs)
            sim_acc = np.zeros((C, 3), dtype=np.float64)
            n_used = 0
            for sp in qspecs.get(mid, []):
                pmz = float(sp["prec"])
                enc = fms2.encode_sparse_dual_grid(sp["mz"], sp["it"], pmz)
                if enc is None:
                    continue
                fi, fp_p, nli, nlp = enc
                pf = fms2.scatter_sparse_to_dense(
                    torch.as_tensor(fi, device=device).unsqueeze(0),
                    torch.as_tensor(fp_p, device=device).unsqueeze(0),
                ).expand(C, -1)
                pnl = fms2.scatter_sparse_to_dense(
                    torch.as_tensor(nli, device=device).unsqueeze(0),
                    torch.as_tensor(nlp, device=device).unsqueeze(0),
                ).expand(C, -1)
                ad_id = fms2.ADID_FWD.get(sp["adduct"], len(fms2.ADDUCTS_FWD) - 1)
                cev = float(np.clip(sp["ce_scalar"] if sp["ce_scalar"] > 0 else 30.0, 0.0, 200.0))
                cond_v = [1.0 if sp["is_pos"] else -1.0, cev / 100.0, float(sp["is_timstof"]), pmz / 1000.0]
                ad_t = torch.full((C,), ad_id, device=device, dtype=torch.long)
                cm_t = torch.tensor(cond_v, device=device, dtype=torch.float32).unsqueeze(0).expand(C, -1)
                pm_t = torch.full((C,), pmz, device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lq_f, lq_nl = model.predict_from_mol_emb(zm, ad_t, cm_t, pm_t)
                ef, cf = fms2.spectral_entropy_and_cos_sim(pf, lq_f)
                enl, cnl = fms2.spectral_entropy_and_cos_sim(pnl, lq_nl)
                s_tot = 0.5 * (0.7 * ef + 0.3 * cf) + 0.5 * (0.7 * enl + 0.3 * cnl)
                sim_acc[:, 0] += s_tot.cpu().numpy()
                sim_acc[:, 1] += ef.cpu().numpy()
                sim_acc[:, 2] += enl.cpu().numpy()
                n_used += 1
            if n_used > 0:
                sim_acc /= n_used
                m_acc = acc.setdefault(mid, {})
                m_cnt = cnt.setdefault(mid, {})
                for j, s in enumerate(vs):
                    vec = sim_acc[j].copy()
                    if s in m_acc:
                        m_acc[s] += vec
                        m_cnt[s] += 1
                    else:
                        m_acc[s] = vec
                        m_cnt[s] = 1

        del model, ck, sd, Z_mol
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_s, out_f, out_nl = {}, {}, {}
    for mid, m_acc in acc.items():
        m_cnt = cnt[mid]
        out_s[mid] = {s: float(v[0] / m_cnt[s]) for s, v in m_acc.items()}
        out_f[mid] = {s: float(v[1] / m_cnt[s]) for s, v in m_acc.items()}
        out_nl[mid] = {s: float(v[2] / m_cnt[s]) for s, v in m_acc.items()}
    return out_s, out_f, out_nl


def _score_cosmorin_8arch(pool_by_mid: dict[str, list[str]], test_df: pd.DataFrame, dev: str) -> dict[str, dict[str, dict[str, float]]]:
    empty = {k: {} for k in _v19core.COS_COLS}
    n17_hits = _find_inputs("neon17_e160_12arch_fdb_fusion.py")
    if not n17_hits:
        return empty
    models_dir = n17_hits[0].parent

    def _load_py(fname: str, mod_name: str):
        p = models_dir / fname
        spec = importlib.util.spec_from_file_location(mod_name, str(p))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    n5 = _load_py("neon_5neural_fusion.py", "v19_cos_n5")
    n4 = _load_py("neon4_isoset_fusion.py", "v19_cos_n4")
    n7 = _load_py("neon5_molgraph_fusion.py", "v19_cos_n7")
    n8 = _load_py("neon6_fragdiff_fusion.py", "v19_cos_n8")
    n17 = _load_py("neon17_e160_12arch_fdb_fusion.py", "v19_cos_n17")

    fpnet6_hits = _find_inputs("fpnet6.py")
    fp_bits_hits = _find_inputs("fp_bits.npy", must_contain="v2") or _find_inputs("fp_bits.npy")
    if not fpnet6_hits or not fp_bits_hits:
        return empty
    casmi_code_dir = str(fpnet6_hits[0].parent.parent)
    for mk in [k for k in list(sys.modules.keys()) if k == "casmi" or k.startswith("casmi.")]:
        sys.modules.pop(mk, None)
    sys.path.insert(0, casmi_code_dir)
    from casmi import chem as chem_mod, fpnet6 as fpnet6_mod

    fp_bits_p = fp_bits_hits[0]
    v2_dir = fp_bits_p.parent
    fp_bits = np.load(fp_bits_p)
    nbits = len(fp_bits)

    active_mids = sorted(pool_by_mid.keys())
    uniq_smis = sorted({s for m in active_mids for s in pool_by_mid[m]})
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
    fp_map, _ = n5._extract_shortlist_fps(uniq_smis, fp_bits, v2_dir / "pool_meta.parquet", v2_dir / "pool_fp.npy", chem_mod)
    _, el_map = n4._extract_formulas_and_elems(uniq_smis, chem_mod)
    u_atoms, u_pair, u_gdesc, u_gvalid = n7._featurize_2d_graphs(uniq_smis)

    u_fp = np.zeros((len(uniq_smis), nbits), dtype=np.float32)
    for ui, s in enumerate(uniq_smis):
        v = fp_map.get(s)
        if v is not None:
            u_fp[ui] = v

    fp_by_mol, el_by_mol, uidx_by_mol = {}, {}, {}
    for mid in active_mids:
        cs = pool_by_mid[mid]
        K = len(cs)
        mat = np.zeros((K, nbits), dtype=np.float32)
        valid = np.zeros(K, dtype=bool)
        el_cnt = np.zeros((K, len(n4.ELEMS)), dtype=np.float32)
        uidx = np.zeros(K, dtype=np.int32)
        for j, s in enumerate(cs):
            v = fp_map.get(s)
            if v is not None:
                mat[j] = v
                valid[j] = True
            el_cnt[j] = el_map[s]
            uidx[j] = smi_to_u[s]
        fp_by_mol[mid] = (mat, valid)
        el_by_mol[mid] = n4._elem_counts_to_feats(el_cnt, mat.sum(axis=1))
        uidx_by_mol[mid] = uidx

    active_spec_df = test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))]
    s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(active_mids, active_spec_df, chem_mod, fpnet6_mod)
    n_adduct = len(chem_mod.ADDUCT_LIST)
    out = dict(empty)

    def _to_map(arr_by_mid: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        return {mid: {s: float(v) for s, v in zip(pool_by_mid[mid], arr)} for mid, arr in arr_by_mid.items()}

    # 1. EM-FPFormer
    p_em = models_dir / "em_fpformer_v1.pt"
    if p_em.is_file():
        with torch.inference_mode():
            ck = torch.load(p_em, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
            model = n5.EMFPFormer(**cfg).to(dev)
            model.load_state_dict(ck["state_dict"]); model.eval()
            def _run_em(items):
                if not items:
                    return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
                zs, embs = [], []
                for b in range(0, len(items), 128):
                    z, emb, _ = model.encode_spectra(*n5._collate_items(items[b:b + 128], dev))
                    zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                return np.concatenate(zs, 0), np.concatenate(embs, 0)
            sz, se = _run_em(s_items); mz, me = _run_em(m_items)
            res = {}
            for i, mid in enumerate(active_mids):
                cfp, valid = fp_by_mol[mid]
                a, b = s_spans[i]; ma, mb = m_spans[i]
                pz, pe = [], []
                if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
                if not pz or len(cfp) == 0:
                    res[mid] = np.zeros(len(cfp), np.float64); continue
                mol_z = np.mean(pz, axis=0)
                em_v = np.mean(pe, axis=0)
                mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                fz = cfp @ mol_z
                memb = model.encode_molecules(torch.as_tensor(cfp, device=dev, dtype=torch.float32)).float().cpu().numpy()
                esim = memb @ mol_emb
                res[mid] = n5._zscore(0.45 * n5._zscore(fz, valid) + 0.55 * n5._zscore(esim, valid), valid)
            out["cos_em"] = _to_map(res)
            del model, ck; n5._clear_cache(dev)

    # 2. SpecConvResNet-FP
    p_cv = models_dir / "specconv_fp_v1.pt"
    if p_cv.is_file():
        with torch.inference_mode():
            ck = torch.load(p_cv, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
            model = n5.SpecConvResNetFP(**cfg).to(dev)
            model.load_state_dict(ck["state_dict"]); model.eval()
            def _run_cv(items):
                if not items:
                    return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
                zs, embs = [], []
                for b in range(0, len(items), 128):
                    chunk = items[b:b + 128]
                    N = max(1, min(128, max((len(x["mz"]) for x in chunk), default=1)))
                    mz_a = np.zeros((len(chunk), N), np.float32); it_a = np.zeros((len(chunk), N), np.float32)
                    pad_a = np.ones((len(chunk), N), bool)
                    for j, x in enumerate(chunk):
                        n = min(len(x["mz"]), N); mz_a[j, :n] = x["mz"][:n]; it_a[j, :n] = x["it"][:n]; pad_a[j, :n] = False
                    prec_a = np.array([x["prec"] for x in chunk], np.float32)
                    grid = n5.spectra_to_binned_grid(mz_a, it_a, pad_a, prec_a)
                    z, emb, _ = model.encode_spectra(
                        torch.as_tensor(grid, device=dev), torch.as_tensor(prec_a, device=dev),
                        torch.as_tensor([x["adduct_ix"] for x in chunk], device=dev, dtype=torch.long),
                        torch.as_tensor([x["ce"] for x in chunk], device=dev, dtype=torch.float32),
                        torch.as_tensor([x["ce_known"] for x in chunk], device=dev, dtype=torch.float32),
                        torch.as_tensor([min(x["n_merged"] / 4.0, 1.0) for x in chunk], device=dev, dtype=torch.float32),
                        torch.as_tensor([x["mode"] for x in chunk], device=dev, dtype=torch.float32),
                    )
                    zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                return np.concatenate(zs, 0), np.concatenate(embs, 0)
            sz, se = _run_cv(s_items); mz, me = _run_cv(m_items)
            res = {}
            for i, mid in enumerate(active_mids):
                cfp, valid = fp_by_mol[mid]
                a, b = s_spans[i]; ma, mb = m_spans[i]
                pz, pe = [], []
                if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
                if not pz or len(cfp) == 0:
                    res[mid] = np.zeros(len(cfp), np.float64); continue
                mol_z = np.mean(pz, axis=0); em_v = np.mean(pe, axis=0)
                mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                fz = cfp @ mol_z
                memb = model.encode_molecules(torch.as_tensor(cfp, device=dev, dtype=torch.float32)).float().cpu().numpy()
                esim = memb @ mol_emb
                res[mid] = n5._zscore(0.40 * n5._zscore(fz, valid) + 0.60 * n5._zscore(esim, valid), valid)
            out["cos_cv"] = _to_map(res)
            del model, ck; n5._clear_cache(dev)

    # 3. CrossAttn-SpecMol v3
    p_xa = models_dir / "cross_attn_v3.pt"
    if p_xa.is_file():
        with torch.inference_mode():
            ck = torch.load(p_xa, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
            model = n5.CrossAttnSpecMol(**cfg).to(dev)
            model.load_state_dict(ck["state_dict"], strict=True); model.eval()
            def _enc_xa(items):
                r = []
                for start in range(0, len(items), 64):
                    st_t, sp_t = model.encode_spectrum_tokens(*n5._collate_items(items[start:start + 64], dev, max_p=128))
                    st_c, sp_c = st_t.cpu(), sp_t.cpu()
                    for j in range(st_c.shape[0]):
                        r.append((st_c[j], sp_c[j]))
                return r
            per_s = _enc_xa(s_items); per_m = _enc_xa(m_items) if m_items else []
            def _eval_xa(sp_list, cq):
                S = len(sp_list); max_L = max(t[0].shape[0] for t in sp_list)
                st_b = torch.zeros((S, max_L, model.d), device=dev)
                sp_b = torch.ones((S, max_L), dtype=torch.bool, device=dev)
                for j, (st_i, sp_i) in enumerate(sp_list):
                    L = st_i.shape[0]; st_b[j, :L] = st_i.to(dev); sp_b[j, :L] = sp_i.to(dev)
                return model.cross_score(st_b, sp_b, cq.unsqueeze(0).expand(S, -1, -1, -1)).mean(dim=0).float().cpu().numpy()
            res = {}
            for i, mid in enumerate(active_mids):
                cfp, valid = fp_by_mol[mid]; K = len(cfp)
                a, b = s_spans[i]; ma, mb = m_spans[i]
                if (b <= a and mb <= ma) or K == 0:
                    res[mid] = np.zeros(K, np.float64); continue
                cq = model.encode_candidates_tokens(torch.as_tensor(cfp, device=dev, dtype=torch.float32))
                s_sc = _eval_xa([per_s[k] for k in range(a, min(b, a + 6))], cq) if b > a else np.zeros(K, np.float32)
                if mb > ma:
                    m_sc = _eval_xa([per_m[k] for k in range(ma, mb)], cq)
                    sm_sc = 0.5 * (s_sc + m_sc) if b > a else m_sc
                else:
                    sm_sc = s_sc
                res[mid] = n5._zscore(sm_sc, valid)
            out["cos_xa3"] = _to_map(res)
            del model, ck; n5._clear_cache(dev)

    # 4. IsoSet-CrossAttn v2
    p_iso = models_dir / "isoset_crossattn_v2.pt"
    if p_iso.is_file():
        with torch.inference_mode():
            ck = torch.load(p_iso, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
            model = n4.IsoSetCrossAttn(**cfg).to(dev)
            model.load_state_dict(ck["state_dict"]); model.eval()
            per_spec = []
            for start in range(0, len(s_items), 64):
                st_t, sp_t, _ = model.encode_spectrum_tokens(*n5._collate_items(s_items[start:start + 64], dev))
                st_c, sp_c = st_t.cpu(), sp_t.cpu()
                for j in range(st_c.shape[0]):
                    per_spec.append((st_c[j], sp_c[j]))
            res = {}
            for i, mid in enumerate(active_mids):
                cfp, valid = fp_by_mol[mid]; el_f = el_by_mol[mid]; K = len(cfp)
                a, b = s_spans[i]
                if b <= a or K == 0:
                    res[mid] = np.zeros(K, np.float64); continue
                sp_idx = list(range(a, min(b, a + 6)))
                S = len(sp_idx); max_L = max(per_spec[k][0].shape[0] for k in sp_idx)
                st_b = torch.zeros((S, max_L, model.d), device=dev)
                sp_b = torch.ones((S, max_L), dtype=torch.bool, device=dev)
                for j, k in enumerate(sp_idx):
                    L = per_spec[k][0].shape[0]; st_b[j, :L] = per_spec[k][0].to(dev); sp_b[j, :L] = per_spec[k][1].to(dev)
                fp_t = torch.as_tensor(cfp, device=dev, dtype=torch.float32)
                el_t = torch.as_tensor(el_f, device=dev, dtype=torch.float32).unsqueeze(0)
                cand_pad = torch.as_tensor(~valid, device=dev, dtype=torch.bool).unsqueeze(0)
                h_abs, h_rel = model.project_unique_fps(fp_t)
                cq, eh = model.build_candidate_queries(h_abs.unsqueeze(0), h_rel.unsqueeze(0), el_t, cand_pad)
                sc_set, sc_ind = model.score_list(st_b, sp_b, cq.expand(S, -1, -1, -1), eh.expand(S, -1, -1), cand_pad.expand(S, -1))
                res[mid] = n5._zscore((0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).cpu().numpy(), valid)
            out["cos_iso2"] = _to_map(res)
            del model, ck; n5._clear_cache(dev)

    # 5 & 6. MolGraph-2D v2 & AtomPeak-Bridge v1 (shared 2D Graphormer backbone!)
    p_mg = models_dir / "molgraph_2d_v2.pt"
    p_apb = models_dir / "atompeak_bridge_v1.pt"
    if p_mg.is_file():
        with torch.inference_mode():
            ck = torch.load(p_mg, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
            model = n7.MolGraph2DInfer(**cfg).to(dev)
            sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("fp_head.", "gdesc_head.", "log_fp_scale"))}
            model.load_state_dict(sd, strict=True); model.eval()
            def _run_mg(items):
                if not items:
                    return np.zeros((0, model.emb_dim), np.float32)
                embs = []
                for b in range(0, len(items), 128):
                    embs.append(model.encode_spectra(*n5._collate_items(items[b:b + 128], dev)).float().cpu().numpy())
                return np.concatenate(embs, 0)
            se = _run_mg(s_items); me = _run_mg(m_items)
            U = len(uniq_smis); all_gemb = np.zeros((U, model.emb_dim), np.float32)
            for b in range(0, U, 384):
                all_gemb[b:b + 384] = model.encode_graphs(
                    torch.as_tensor(u_atoms[b:b + 384], device=dev),
                    torch.as_tensor(u_pair[b:b + 384], device=dev),
                    torch.as_tensor(u_gdesc[b:b + 384], device=dev),
                    chunk_size=384,
                ).float().cpu().numpy()
            res_mg = {}
            for i, mid in enumerate(active_mids):
                uidx = uidx_by_mol[mid]; _, valid = fp_by_mol[mid]; gvalid = valid & u_gvalid[uidx]
                a, b = s_spans[i]; ma, mb = m_spans[i]
                pe = []
                if b > a: pe.append(se[a:b].mean(0))
                if mb > ma: pe.append(me[ma:mb].mean(0))
                if not pe or len(uidx) == 0:
                    res_mg[mid] = np.zeros(len(uidx), np.float64); continue
                em_v = np.mean(pe, axis=0)
                mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                res_mg[mid] = n5._zscore(all_gemb[uidx] @ mol_emb, gvalid)
            out["cos_mg2"] = _to_map(res_mg)

            if p_apb.is_file():
                ck_br = torch.load(p_apb, map_location="cpu", weights_only=False)
                bridge = n17.AtomPeakBridgeInfer(**ck_br["cfg"]).to(dev)
                bridge.load_state_dict(ck_br["state_dict"], strict=True); bridge.eval()
                def _enc_br(items):
                    r = []
                    for start in range(0, len(items), 64):
                        args = n17._apb_collate_items(items[start:start + 64], dev, max_p=96)
                        mz_t, it_t, pad_t = args[0], args[1], args[2]
                        xs, sp = n17._extract_mg2_spec_tokens_infer(model, *args)
                        st_r = bridge.refine_spectra(xs, sp, mz_t)
                        sit = torch.cat([torch.ones(mz_t.shape[0], 1, device=dev, dtype=mz_t.dtype) * 0.25, it_t.masked_fill(pad_t, 0.0)], dim=1)
                        for j in range(st_r.shape[0]):
                            r.append((st_r[j].cpu(), sp[j].cpu(), sit[j].cpu()))
                    return r
                per_s = _enc_br(s_items); per_m = _enc_br(m_items) if m_items else []
                def _eval_br(sp_list, at, ap, g_t, cpad_1):
                    S = len(sp_list); max_l = max(t[0].shape[0] for t in sp_list)
                    st_b = torch.zeros((S, max_l, bridge.d), device=dev)
                    sp_b = torch.ones((S, max_l), dtype=torch.bool, device=dev)
                    sit_b = torch.zeros((S, max_l), device=dev)
                    for j, (st_i, sp_i, sit_i) in enumerate(sp_list):
                        L = st_i.shape[0]; st_b[j, :L] = st_i.to(dev); sp_b[j, :L] = sp_i.to(dev); sit_b[j, :L] = sit_i.to(dev)
                    K = at.shape[0]
                    c_idx = torch.arange(K, device=dev, dtype=torch.long).unsqueeze(0).expand(S, -1)
                    sc_set, sc_ind = bridge.score_candidates(st_b, sp_b, sit_b, at, ap, g_t, c_idx, cand_pad=cpad_1.expand(S, -1))
                    return (0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).float().cpu().numpy()
                res_apb = {}
                for i, mid in enumerate(active_mids):
                    uidx = uidx_by_mol[mid]; _, valid = fp_by_mol[mid]; gvalid = valid & u_gvalid[uidx]; K = len(uidx)
                    a, b = s_spans[i]; ma, mb = m_spans[i]
                    if (b <= a and mb <= ma) or K == 0:
                        res_apb[mid] = np.zeros(K, np.float64); continue
                    a_t = torch.as_tensor(u_atoms[uidx], device=dev)
                    p_t = torch.as_tensor(u_pair[uidx], device=dev)
                    g_t = torch.as_tensor(u_gdesc[uidx], device=dev)
                    xa, ap, n_max = n17._extract_mg2_atom_tokens_infer(model, a_t, p_t, g_t, chunk_size=64)
                    at = bridge.refine_atoms_chunked(xa, ap, a_t[:, :n_max, :], p_t[:, :n_max, :n_max], chunk_size=64)
                    cpad_1 = torch.as_tensor(~gvalid, device=dev, dtype=torch.bool).unsqueeze(0)
                    s_comb = _eval_br([per_s[k] for k in range(a, min(b, a + 6))], at, ap, g_t, cpad_1) if b > a else np.zeros(K, np.float32)
                    if mb > ma:
                        m_comb = _eval_br([per_m[k] for k in range(ma, mb)], at, ap, g_t, cpad_1)
                        sm_comb = 0.5 * (s_comb + m_comb) if b > a else m_comb
                    else:
                        sm_comb = s_comb
                    res_apb[mid] = n5._zscore(sm_comb, gvalid)
                out["cos_apb1"] = _to_map(res_apb)
                del bridge, ck_br
            del model, ck; n5._clear_cache(dev)

    # 7 & 8. FragDiff-EMFormer v2 & FragDiff-Bridge v1 (shared backbone!)
    p_fd = models_dir / "fragdiff_v2.pt"
    p_fdb = models_dir / "fragdiff_bridge_v1.pt"
    if p_fd.is_file():
        with torch.inference_mode():
            ck = torch.load(p_fd, map_location="cpu", weights_only=False)
            cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
            model = n8.FragDiffEMFormerInfer(**cfg).to(dev)
            sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("gdesc_head.", "log_fp_scale", "log_tan_scale", "log_emb_scale"))}
            model.load_state_dict(sd, strict=True); model.eval()
            want_fdb = p_fdb.is_file()
            def _run_fd(items, keep_tokens=False):
                if not items:
                    return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32), []
                zs, embs, toks = [], [], []
                for b in range(0, len(items), 128):
                    args = n8._collate_items_fd(items[b:b + 128], dev)
                    if keep_tokens:
                        z, emb, xf, sp = n17._extract_fd2_spec_tokens_infer(model, *args)
                        mz_b, it_b, pad_b = args[0], args[1], args[2]
                        sit_b = torch.cat([torch.ones(mz_b.shape[0], 1, device=dev, dtype=mz_b.dtype) * 0.25, it_b.masked_fill(pad_b, 0.0)], dim=1)
                        xf_c, sp_c, mz_c, sit_c = xf.cpu(), sp.cpu(), mz_b.cpu(), sit_b.cpu()
                        for j in range(xf_c.shape[0]):
                            toks.append((xf_c[j], sp_c[j], mz_c[j], sit_c[j]))
                    else:
                        z, emb = model.encode_spectra(*args)
                    zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                return np.concatenate(zs, 0), np.concatenate(embs, 0), toks
            sz, se, s_toks = _run_fd(s_items, keep_tokens=want_fdb)
            mz_f, me_f, _ = _run_fd(m_items, keep_tokens=False)
            U = len(uniq_smis); all_memb = np.zeros((U, model.emb_dim), np.float32)
            for b in range(0, U, 512):
                all_memb[b:b + 512] = model.encode_molecules(
                    torch.as_tensor(u_fp[b:b + 512], device=dev, dtype=torch.float32),
                    torch.as_tensor(u_gdesc[b:b + 512], device=dev, dtype=torch.float32),
                ).float().cpu().numpy()
            res_fd = {}
            for i, mid in enumerate(active_mids):
                uidx = uidx_by_mol[mid]; cfp, valid = fp_by_mol[mid]
                a, b = s_spans[i]; ma, mb = m_spans[i]
                pz, pe = [], []
                if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                if mb > ma: pz.append(mz_f[ma:mb].mean(0)); pe.append(me_f[ma:mb].mean(0))
                if not pz or len(cfp) == 0:
                    res_fd[mid] = np.zeros(len(cfp), np.float64); continue
                mol_z = np.mean(pz, axis=0); em_v = np.mean(pe, axis=0)
                mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                fz = cfp @ mol_z
                p_prob = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
                inter = cfp @ p_prob
                tan = inter / (cfp.sum(axis=1) + float(p_prob.sum()) - inter + 1e-4)
                esim = all_memb[uidx] @ mol_emb
                res_fd[mid] = n5._zscore(
                    0.30 * n5._zscore(fz, valid) + 0.20 * n5._zscore(tan, valid) + 0.50 * n5._zscore(esim, valid), valid
                )
            out["cos_fd2"] = _to_map(res_fd)

            if want_fdb:
                ck_br = torch.load(p_fdb, map_location="cpu", weights_only=False)
                bridge = n17.FragDiffBridgeInfer(**ck_br["cfg"]).to(dev)
                bridge.load_state_dict(ck_br["state_dict"], strict=True); bridge.eval()
                ref_spec = []
                for start in range(0, len(s_toks), 64):
                    chunk = s_toks[start:start + 64]
                    max_l = max(t[0].shape[0] for t in chunk); B_c = len(chunk)
                    xf_b = torch.zeros((B_c, max_l, ck["cfg"]["d"]), device=dev)
                    sp_b = torch.ones((B_c, max_l), dtype=torch.bool, device=dev)
                    mz_b = torch.zeros((B_c, max_l - 1), device=dev)
                    for j, (xf_i, sp_i, mz_i, _) in enumerate(chunk):
                        L = xf_i.shape[0]; xf_b[j, :L] = xf_i.to(dev); sp_b[j, :L] = sp_i.to(dev); mz_b[j, :L - 1] = mz_i.to(dev)
                    st_b = bridge.refine_spectra(xf_b, sp_b, mz_b).cpu()
                    for j, (_, sp_i, _, sit_i) in enumerate(chunk):
                        ref_spec.append((st_b[j, :sp_i.shape[0]], sp_i, sit_i))
                all_abs = np.zeros((U, 256), dtype=np.float32)
                all_diff = np.zeros((U, 192), dtype=np.float32)
                for b in range(0, U, 512):
                    ua, ud = bridge.preproject_unique_fp(torch.as_tensor(u_fp[b:b + 512], device=dev, dtype=torch.float32))
                    all_abs[b:b + 512] = ua.float().cpu().numpy(); all_diff[b:b + 512] = ud.float().cpu().numpy()
                res_fdb = {}
                for i, mid in enumerate(active_mids):
                    uidx = uidx_by_mol[mid]; cfp, valid = fp_by_mol[mid]; K = len(cfp)
                    a, b = s_spans[i]
                    if b <= a or K == 0:
                        res_fdb[mid] = np.zeros(K, np.float64); continue
                    sp_list = [ref_spec[k] for k in range(a, min(b, a + 6))]
                    S = len(sp_list); max_l = max(t[0].shape[0] for t in sp_list)
                    st_b = torch.zeros((S, max_l, bridge.d), device=dev)
                    sp_b = torch.ones((S, max_l), dtype=torch.bool, device=dev)
                    sit_b = torch.zeros((S, max_l), device=dev)
                    for j, (st_i, sp_i, sit_i) in enumerate(sp_list):
                        L = st_i.shape[0]; st_b[j, :L] = st_i.to(dev); sp_b[j, :L] = sp_i.to(dev); sit_b[j, :L] = sit_i.to(dev)
                    ua_t = torch.as_tensor(all_abs[uidx], device=dev, dtype=torch.float32)
                    ud_t = torch.as_tensor(all_diff[uidx], device=dev, dtype=torch.float32)
                    gd_t = torch.as_tensor(u_gdesc[uidx], device=dev, dtype=torch.float32)
                    c_idx = torch.arange(K, device=dev, dtype=torch.long).unsqueeze(0).expand(S, -1)
                    sc_set, sc_ind = bridge.score_candidates(st_b, sp_b, sit_b, ua_t, ud_t, gd_t, c_idx)
                    res_fdb[mid] = n5._zscore((0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).float().cpu().numpy(), valid)
                out["cos_fdb1"] = _to_map(res_fdb)
                del bridge, ck_br
            del model, ck; n5._clear_cache(dev)

    return out


def _taut_key_fn():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog("rdApp.*")
        te = rdMolStandardize.TautomerEnumerator()
        cache = {}
        def _k(s: str) -> str:
            if s in cache:
                return cache[s]
            try:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    cache[s] = s
                else:
                    m2 = te.Canonicalize(m)
                    cache[s] = Chem.MolToInchiKey(m2)[:14]
            except Exception:
                cache[s] = s
            return cache[s]
        return _k
    except Exception:
        return lambda s: s


def _v22_build_dags_parallel(src_dir: str, v10_dir: str, uniq_smis: list[str]) -> dict[str, dict | None]:
    """4-core CUDA-safe subprocess DAG builder (avoids Jupyter __main__ spawn pickling & CUDA fork!)."""
    import pickle, subprocess
    if len(uniq_smis) <= 300:
        import comb_frag_gnn_kit as cfgnn
        return {s: cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=256) for s in uniq_smis}
    in_p = Path("/tmp/v22_dag_in.pkl")
    out_p = Path("/tmp/v22_dag_out.pkl")
    runner_p = Path("/tmp/v22_dag_runner.py")
    with open(in_p, "wb") as f:
        pickle.dump({"src_dir": src_dir, "v10_dir": v10_dir, "smis": uniq_smis}, f)
    runner_p.write_text(
        "import pickle, sys\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "def _work(args):\n"
        "    sd, vd, s = args\n"
        "    for d in (sd, vd):\n"
        "        if d not in sys.path: sys.path.insert(0, d)\n"
        "    from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')\n"
        "    import comb_frag_gnn_kit as cfgnn\n"
        "    return s, cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=256)\n"
        "if __name__ == '__main__':\n"
        "    d = pickle.load(open('/tmp/v22_dag_in.pkl', 'rb'))\n"
        "    sd, vd, smis = d['src_dir'], d['v10_dir'], d['smis']\n"
        "    out = {}\n"
        "    with ProcessPoolExecutor(max_workers=4) as ex:\n"
        "        for s, r in ex.map(_work, [(sd, vd, u) for u in smis], chunksize=64):\n"
        "            out[s] = r\n"
        "    pickle.dump(out, open('/tmp/v22_dag_out.pkl', 'wb'))\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(runner_p)], env=dict(os.environ,PYTHONPATH=os.pathsep.join(str(x) for x in sys.path if x)), capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"v22_dag_runner failed rc={proc.returncode}: {proc.stderr[-500:]}")
    with open(out_p, "rb") as f:
        return pickle.load(f)


def _score_gen_v12_rrkm(
    pool_by_mid: dict[str, list[str]],
    qspecs: dict[str, list[dict]],
    device: torch.device,
    max_specs: int = 6,
    wall_budget_s: float = 2100.0, pair43: bool = False,
) -> tuple[dict[str, dict[str, float]], dict]:
    """GOLD V22 Block 6: 100% Generative GenFwdDAG-V12 (v12a + v12c) + NeuralRRKM-V1."""
    t_start = time.time()
    v12_py = _find_inputs("ms_gen_fwd_dag_v12.py")
    v10_py = _find_inputs("v6_phys_kit.py")
    if not v12_py or not v10_py:
        return {}, {}, {"err": "missing ms_gen_fwd_dag_v12.py or v6_phys_kit.py"}
    src_dir = str(v12_py[0].parent)
    v10_dir = str(v10_py[0].parent)
    for _d in (src_dir, v10_dir):
        if _d not in sys.path:
            sys.path.insert(0, _d)
    import v6_phys_kit as kit6
    import comb_frag_gnn_kit as cfgnn
    import ms_gen_fwd_dag_v12 as v12
    import ms_neural_rrkm_v1 as rrkm

    ck_specs = [
        ("v12a", Path(src_dir) / "v12_ep18_best.pt", False),
        ("v12c", Path(src_dir) / "v12c_ep24_final.pt", False),
        ("rrkm", Path(src_dir) / "rrkm_v1_ep20_best.pt", True),
    ]
    if pair43:ck_specs.insert(1,("v12b",Path(src_dir)/"v12b_ep14_best.pt",False))
    ck_specs = [(nm, p, is_r) for nm, p, is_r in ck_specs if p.is_file()]
    if not ck_specs:
        return {}, {}, {"err": "no v12/rrkm checkpoints found"}

    uniq_smis = sorted({s for smis in pool_by_mid.values() for s in smis})
    t_dag = time.time()
    try:
        dag_cache = _v22_build_dags_parallel(src_dir, v10_dir, uniq_smis)
    except Exception as _e_mp:
        print(f"[GOLD-V22] DAG subprocess fallback: {_e_mp!r}", flush=True)
        dag_cache = {s: cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=256) for s in uniq_smis}
    dag_s = round(time.time() - t_dag, 1)
    n_dag_ok = sum(v is not None for v in dag_cache.values())

    def _adduct_id(ad: str) -> int:
        a = kit6.ADDUCT_ALIAS.get(str(ad), str(ad))
        return kit6.adduct_to_index(a)

    def _pick_specs(sps: list[dict], k: int) -> list[dict]:
        if len(sps) <= k:
            return sps
        # Prefer diverse polarity + richest peak spectra
        pos = sorted([s for s in sps if s.get("is_pos", True)], key=lambda s: -len(s["mz"]))
        neg = sorted([s for s in sps if not s.get("is_pos", True)], key=lambda s: -len(s["mz"]))
        picked = []
        i = 0
        while len(picked) < k and (i < len(pos) or i < len(neg)):
            if i < len(pos): picked.append(pos[i])
            if len(picked) < k and i < len(neg): picked.append(neg[i])
            i += 1
        return picked[:k]

    active_mids = sorted(pool_by_mid.keys())
    per_model = {}
    by_acq = {}
    info: dict = {"dag_ok": n_dag_ok, "dag_total": len(uniq_smis), "dag_s": dag_s, "models": {}}

    for nm, ck_p, is_r in ck_specs:
        if (time.time() - t_start) > wall_budget_s:
            info["models"][nm] = {"skipped": "wall_budget"}
            break
        tm0 = time.time()
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=False)
        model = (rrkm.NeuralRRKMV1(ck["cfg"]) if is_r else v12.GenFwdDAGV12(ck["cfg"])).to(device).eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        out_m: dict[str, dict[str, float]] = {}
        with torch.inference_mode():
            for mid in active_mids:
                if (time.time() - t_start) > wall_budget_s:
                    break
                smis = pool_by_mid[mid]
                sps = _pick_specs(qspecs.get(mid) or [], max_specs)
                valid_ix = [i for i, s in enumerate(smis) if dag_cache.get(s) is not None]
                if not valid_ix or not sps:
                    continue
                recs = [dag_cache[smis[i]] for i in valid_ix]
                B = len(recs)
                gb = kit6.collate_graphs([r["g"] for r in recs], device)
                max_k = max(r["F"] for r in recs)
                A_g = int(gb["max_a"])
                m_ret_np = [cfgnn.unpack_mret(r, A_g) for r in recs]
                m_ret = torch.zeros((B, max_k, A_g), dtype=torch.float32, device=device)
                ff13 = torch.zeros((B, max_k, 13), dtype=torch.float32, device=device)
                f_val = torch.zeros((B, max_k), dtype=torch.bool, device=device)
                db_l, ds_l, dd_l = [], [], []
                for i, r in enumerate(recs):
                    fn = r["F"]
                    m_ret[i, :fn, :A_g] = torch.from_numpy(m_ret_np[i]).to(device)
                    ff13[i, :fn] = torch.from_numpy(r["ff13"]).to(device)
                    f_val[i, :fn] = True
                    if len(r["dag_src"]) > 0:
                        db_l.append(torch.full((len(r["dag_src"]),), i, dtype=torch.long))
                        ds_l.append(torch.from_numpy(r["dag_src"].astype(np.int64)))
                        dd_l.append(torch.from_numpy(r["dag_dst"].astype(np.int64)))
                dag_b = torch.cat(db_l).to(device) if db_l else torch.zeros(0, dtype=torch.long, device=device)
                dag_s = torch.cat(ds_l).to(device) if ds_l else torch.zeros(0, dtype=torch.long, device=device)
                dag_d = torch.cat(dd_l).to(device) if dd_l else torch.zeros(0, dtype=torch.long, device=device)

                use_amp = (device.type == "cuda")
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    H, a_val, g_mol, adj, atom_elem = model.encode_graphs(gb, edge_drop=0.0)
                sc_acc = np.zeros(B, dtype=np.float64)
                n_sp = 0
                for sp in sps:
                    mz = np.asarray(sp["mz"], dtype=np.float64)
                    it = np.asarray(sp["it"], dtype=np.float64)
                    prec = float(sp["prec"])
                    ad = str(sp.get("adduct") or "[M+H]+")
                    pol = 1 if sp.get("is_pos", True) else -1
                    ce = sp.get("ce_scalar") or None
                    ce_known = 1.0 if (ce is not None and math.isfinite(float(ce))) else 0.0
                    ce_ev = float(ce) if ce_known else 30.0
                    aid = _adduct_id(ad)
                    _, ca = v12.get_ion_channel_offsets_v12(ad, pol)
                    ch_act = torch.from_numpy(ca).to(device).unsqueeze(0).expand(B, -1)
                    t_aid = torch.full((B,), aid, dtype=torch.long, device=device)
                    t_ce = torch.full((B,), ce_ev, dtype=torch.float32, device=device)
                    t_cek = torch.full((B,), ce_known, dtype=torch.float32, device=device)
                    t_st = torch.full((B,), float(sp.get("energy_span",0)>0), dtype=torch.float32, device=device)
                    t_sp = torch.full((B,), float(sp.get("energy_span",0)), dtype=torch.float32, device=device)
                    t_pol = torch.full((B,), float(pol), dtype=torch.float32, device=device)
                    t_it = torch.full((B,), 1.0 if sp.get("is_timstof", False) else 0.0, dtype=torch.float32, device=device)
                    t_pm = torch.full((B,), prec, dtype=torch.float32, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        if is_r:
                            c_ch = model.encode_chem_condition(t_aid, t_pol, t_it, t_pm)
                            c_fu = model.encode_full_condition(t_aid, t_ce, t_cek, t_st, t_sp, t_pol, t_it, t_pm)
                            pred = model.predict_from_graph_tokens(H, a_val, g_mol, adj, atom_elem, m_ret, ff13, f_val, dag_b, dag_s, dag_d, c_ch, c_fu, t_ce, t_st, t_sp, ch_act)
                        else:
                            cond = model.encode_condition(t_aid, t_ce, t_cek, t_st, t_sp, t_pol, t_it, t_pm)
                            pred = model.predict_from_graph_tokens(H, a_val, g_mol, adj, atom_elem, m_ret, ff13, f_val, dag_b, dag_s, dag_d, cond, ch_act)
                    pred_np = pred.float().cpu().numpy()
                    for i, r in enumerate(recs):
                        fn = r["F"]
                        fg, _ = v12.compute_frag_channel_gate_v12(m_ret_np[i], r["el"], ca)
                        _, c75, _, ent = v12.score_forward_v12_multi_metric(mz, it, prec, pol, ad, r["mass"], fg, pred_np[i, :fn])
                        sc_acc[i] += 0.5 * ent + 0.5 * c75
                        by_acq.setdefault(nm,{}).setdefault(mid,{}).setdefault(smis[valid_ix[i]],[]).append(0.5*ent + 0.5*c75)
                    n_sp += 1
                if n_sp > 0:
                    sc_acc /= n_sp
                    out_m[mid] = {smis[vi]: float(sc_acc[i]) for i, vi in enumerate(valid_ix)}
        per_model[nm] = out_m
        info["models"][nm] = {"n_mols": len(out_m), "s": round(time.time() - tm0, 1)}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Combine per-model z-scores into a single clean composite map
    comp_out: dict[str, dict[str, float]] = {}
    for mid in active_mids:
        smis = pool_by_mid[mid]
        z_parts = []
        for nm, om in per_model.items():
            dm = om.get(mid)
            if not dm:
                continue
            arr = np.array([float(dm.get(s, np.nan)) for s in smis], dtype=np.float64)
            if np.isfinite(arr).sum() >= 2:
                z_parts.append(_v19core.zscore_vec(arr))
        if z_parts:
            z_ens = _v19core.zscore_vec(np.mean(z_parts, axis=0))
            comp_out[mid] = {s: float(v) for s, v in zip(smis, z_ens)}
    info["n_comp_mols"] = len(comp_out)
    info["total_s"] = round(time.time() - t_start, 1)
    return comp_out, by_acq, info


import numpy as np
def combine(base, bp, lib, is_positive_only, raw, strength=.35, guard=True, consensus=False):
    # raw is [model,candidate,spectrum]. Refuse incomplete model ensembles.
    if raw.ndim!=3 or raw.shape[0]!=3 or raw.shape[1]!=len(base) or raw.shape[2]==0 or len(base)<2:
        return base
    ok=np.isfinite(raw).all(axis=(0,2))
    if np.count_nonzero(ok) < max(2,0.85*len(base)):
        return base
    a=raw[:,ok,:]
    def z(x,axis=-1):
        return (x-x.mean(axis=axis,keepdims=True))/np.maximum(x.std(axis=axis,keepdims=True),1.e-8)
    # Emphasize high-contrast spectra while limiting dominance by a single spectrum.
    m=z(a.mean(axis=2))
    v=z(m.mean(axis=0))
    diag=z(a,1).mean(axis=0)
    if consensus:
        v=z(0.5*v+0.5*z(np.mean(diag,axis=1)))
    delta=np.zeros(len(base))
    delta[ok]=v
    out=z(base)+strength*delta
    i,j=int(np.argmax(base)),int(np.argmax(out))
    if i!=j:
        out[i]=np.max(out)+1e-6
    return out




import numpy as np
def rescue(order, main, extra, high_lib):
    # Start with the inferred top 25. Consider novel, non-equivalent structures separately.
    n=len(order)
    if not n or len(extra)==0:return list(order)
    cand=np.concatenate([main,extra],axis=1)
    mu=np.nanmean(main,axis=1,keepdims=True)
    sd=np.nanstd(main,axis=1,keepdims=True)
    z=(cand-mu)/np.maximum(.015,sd)
    # Contrast across models and acquisition conditions.
    ag=np.nanmean(np.clip(z,-5.,5.),axis=(0,2))
    ag=np.nan_to_num(ag,nan=-1000.)
    trials=np.argsort(-ag[main.shape[1]:],kind='stable')[:3]+main.shape[1]
    result=list(order)
    for i in trials:
        if ag[i]<0 or not np.isfinite(z[:,i]).all():continue
        s=int(np.sum(ag[order]>=ag[i]))
        win=float(np.mean(z[:,i,:]>z[:,order[0],:]))
        edge=float(ag[i]-np.max(ag[order]))
        # Limit rank displacement when a retrieved item only matches common fragments.
        floor=2 if not high_lib and win>=2./3. and edge>.25 else 5
        pos=max(floor,2*s+3 if s else 0)
        pos=max(pos,1+max([j+1 for j,c in enumerate(result) if c>=main.shape[1]] or [0]))
        if pos<=24:result.insert(pos-1,int(i))
    return result[:25]

def agreement(order, main, extra, n, protected):
    """Promote a single verified challenger only after cross-model and acquisition agreement."""
    if not order or len(order)<3 or not np.isfinite(main).all():return order
    a=np.concatenate([main,extra],axis=1) if extra.shape[1] else main
    z=(a-main.mean(axis=1,keepdims=True))/np.maximum(.015,main.std(axis=1,keepdims=True))
    z=np.clip(z,-5.,5.)
    avg=z.mean(axis=(0,2))
    v=z.mean(axis=2)
    # Protect V20's first choice throughout. A database-supported pair protects rank 2 and 3 against outsiders.
    pool=[j for j in order if j!=order[0]]
    i=max(pool,key=avg.__getitem__)
    novel=i>=n
    dest=3 if protected and novel else 1
    if order.index(i)<=dest or avg[i]<=0:return order
    rivals=order[:dest+1]
    if avg[i]<=max(avg[k] for k in rivals):return order
    # All three forward models must beat the incumbent being displaced.
    if not np.all(v[:,i]>v[:,order[dest]]):return order
    if np.mean(z[:,i,:]>z[:,order[0],:])<2./3.:return order
    if novel and any(j>=n and avg[j]>avg[i] for j in range(n,len(avg))):return order
    out=list(order);out.remove(i);out.insert(dest,i)
    return out

def promote_new(locked,base,more,hold):
    n=base.shape[1]
    alt=agreement(locked,base,more,n,hold)
    if alt==locked:return locked
    first=next(i for i,j in zip(alt,locked) if i!=j)
    if first<n:return locked
    assert set(alt)==set(locked) and len(alt)==len(locked)
    assert [j for j in alt if j<n]==[j for j in locked if j<n]
    assert alt[0]==locked[0] and (not hold or alt[:3]==locked[:3])
    return alt

def protect_supported(prefix, candidate, supported):
    if not supported:return candidate
    top=prefix[:3]
    return (top+[j for j in candidate if j not in top])[:25]

def extend_lists(ranked, pool, specs, evidence, lm, device, keyfn, budget):
    # Resolve neutral masses from measured precursor/adduct pairs, without using formulas or labels.
    start=time.time()
    dif={'[M+H]+':1.007276,'[M-H]-':-1.007276,'[M+Na]+':22.989218,'[M+NH4]+':18.033823,'[M+K]+':38.963158,'[M+CH2O2-H]-':44.998201,'[M+Cl]-':34.969402,'[M-H2O+H]+':-17.003289,'[M-2H2O+H]+':-35.013854,'[M-H2O-H]-':-19.017841}
    names=('v12a','v12c','rrkm')
    ck=_find_inputs("coconut_2026_10_candidates.parquet")[0]
    db=pd.read_parquet(ck,columns=['formal_charge','smiles','raw_ik14','exact_mass'])
    db=db[db.formal_charge==0].sort_values('exact_mass')
    mass=db.exact_mass.to_numpy()
    from rdkit import Chem
    known=set(db.raw_ik14)
    def supported(s):
        if keyfn(s) in known:return True
        mol=Chem.MolFromSmiles(s)
        return mol is not None and Chem.MolToInchiKey(mol)[:14] in known
    backed=modified=promoted=0
    blocks={};ms={};block_ids={}; count=0
    for m,rank in ranked.items():
        if not rank or not all(m in evidence.get(x,{}) for x in names): continue
        obs=[s['prec']-dif[s['adduct']] for s in specs.get(m,[]) if s['adduct'] in dif]
        if not obs:continue
        est=float(np.median(obs))
        lo,hi=mass.searchsorted(est*np.array([1.-1.e-5,1.+1.e-5]))
        sub=db.iloc[lo:hi]
        excluded={keyfn(s) for s in pool[m]}
        sub=sub[~sub.raw_ik14.isin(excluded)].drop_duplicates('raw_ik14')
        if not len(sub) or len(sub)>650 or count+len(sub)>28000:continue
        ss=sub.smiles.tolist()
        count+=len(ss)
        block_ids[m]=[]
        for j in range(0,len(ss),32):
            label=str(len(blocks))
            blocks[label]=ss[j:j+32];ms[label]=specs[m];block_ids[m].append(label)
    del db
    if not blocks:return ranked,dict(scored=0,inserted=0)
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    _,extra,stats=_score_gen_v12_rrkm(blocks,ms,device,max_specs=4,wall_budget_s=max(60.,budget-180.))
    revised=ranked.copy()
    done=insert=0
    for m,ids in block_ids.items():
        if time.time()-start>budget:break
        if any(i not in extra.get(nm,{}) for i in ids for nm in names):continue
        sm=pool[m]
        loc={v:j for j,v in enumerate(sm)}
        order=[loc[s] for s in ranked[m]]
        used={keyfn(s) for s in sm}
        nmol=len(next(iter(evidence[names[0]][m].values())))
        base=np.array([[evidence[f][m].get(s,[np.nan]*nmol) for s in sm] for f in names],float)
        if not np.isfinite(base).all():continue
        more=[]; vals=[]
        for i in ids:
            for s in blocks[i]:
                if not all(s in extra[e][i] for e in names):continue
                y=keyfn(s)
                if not y or y in used or len(y)!=14:continue
                used.add(y)
                v=np.asarray([extra[e][i][s] for e in names],float)
                if v.shape!=(3,nmol) or not np.isfinite(v).all():continue
                more.append(s);vals.append(v)
        if not vals:continue
        new=rescue(order,base,np.stack(vals,axis=1),lm.get(m,0.)>=.85)
        hold=any(supported(s) for s in ranked[m][:2])
        locked=protect_supported(order,new,hold)
        backed+=int(hold)
        modified+=int(new!=locked)
        if hold:assert locked[:3]==order[:3]
        assert len(locked)==len(set(locked)) and locked[0]==order[0]
        new=promote_new(locked,base,np.stack(vals,axis=1),hold)
        promoted+=int(new!=locked)
        joined=sm+more
        rr=[joined[j] for j in new]
        assert rr[0]==ranked[m][0] and len(rr)<=25
        done+=1
        insert+=int(rr!=ranked[m]);revised[m]=rr
    return revised,dict(scored=done,inserted=insert,backed=backed,protected_changes=modified,promotions=promoted,windows=len(blocks),pool=count,seconds=round(time.time()-start,1),forward=stats)


def _score_cv4_4f(
    pool_by_mid: dict[str, list[str]],
    qrows: dict,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], dict]:
    """GOLD V40 Block 7: 4-Fold H100 DreamsFP-Contrastive-V4 (10,226-bit Bayes-PI CSI)."""
    t0 = time.time()
    info: dict = {"n_folds": 0, "n_mols": 0}
    dm_hits = _find_inputs("dreams_model.py")
    v4_hits = _find_inputs("dreams_v4_inference.py")
    # Deduplicate 4 fold checkpoints by filename across weights-v4 and weights-v5
    ck_by_name: dict[str, Path] = {}
    for p in _find_inputs("dreams_cv4_f*_best_fp16.pt"):
        if p.name not in ck_by_name:
            ck_by_name[p.name] = p
    ckpts = [ck_by_name[k] for k in sorted(ck_by_name.keys())]
    fp_bits_p = None
    for p in _find_inputs("fp_bits.npy"):
        try:
            arr = np.load(p)
            if len(arr) == 10226:
                fp_bits_p = p
                break
        except Exception:
            pass
    if not (dm_hits and v4_hits and ckpts and fp_bits_p is not None):
        info["err"] = f"missing assets dm={bool(dm_hits)} v4={bool(v4_hits)} ckpts={len(ckpts)} fpb={fp_bits_p is not None}"
        return {}, info

    for _d in (str(v4_hits[0].parent), str(dm_hits[0].parent)):
        if _d not in sys.path:
            sys.path.insert(0, _d)
    import dreams_v4_inference as _dv4

    active_mids = [m for m in pool_by_mid if pool_by_mid[m] and (qrows.get(m) or [])]
    if not active_mids:
        return {}, info

    # Convert qrows objects into clean dict records (zero manual electron-mass shift; host fixed test m/z)
    recs_list = []
    for m in active_mids:
        rlist = []
        for r in (qrows.get(m) or [])[:16]:
            if isinstance(r, dict):
                rlist.append(r)
            else:
                rlist.append(dict(
                    ms2_mzs=getattr(r, "ms2_mzs", []),
                    ms2_normalized_intensities=getattr(r, "ms2_normalized_intensities", []),
                    precursor_mz=getattr(r, "precursor_mz", float("nan")),
                    ionization_mode=getattr(r, "ionization_mode", ""),
                    adduct=getattr(r, "adduct", ""),
                    collision_energy_ev=getattr(r, "collision_energy_ev", None),
                ))
        recs_list.append(rlist)

    # Sequential 4-fold inference (<1.5 GB VRAM on P100)
    z_acc = np.zeros((len(active_mids), 10226), dtype=np.float32)
    lo_pis = []
    n_loaded = 0
    for cp in ckpts:
        eng = _dv4.DreamsFPContrastiveV4Engine([cp], dm_hits[0].parent, device=device)
        z_acc += eng.predict_molecules(recs_list, batch_size=64, max_specs=16).astype(np.float32)
        if getattr(eng, "lo_pi10k", None) is not None:
            lo_pis.append(eng.lo_pi10k.astype(np.float32))
        n_loaded += 1
        del eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    z_mean = z_acc / float(max(1, n_loaded))
    lo_pi = np.mean(lo_pis, axis=0).astype(np.float32) if lo_pis else None
    t_gpu = round(time.time() - t0, 1)

    # Exact 10,226-bit RDKit candidate fingerprints (cached per unique SMILES)
    t_fp0 = time.time()
    fp_bits = np.load(fp_bits_p)
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator as rfg
    RDLogger.DisableLog("rdApp.*")
    gens = (
        rfg.GetMorganGenerator(radius=2, fpSize=4096),
        rfg.GetMorganGenerator(radius=3, fpSize=4096),
        rfg.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=rfg.GetMorganFeatureAtomInvGen()),
        rfg.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
        rfg.GetAtomPairGenerator(fpSize=2048),
        rfg.GetTopologicalTorsionGenerator(fpSize=2048),
    )
    uniq_smis = sorted({s for m in active_mids for s in pool_by_mid[m]})
    fp_cache: dict[str, np.ndarray | None] = {}
    maccs = np.zeros(167, dtype=np.uint8)
    for s in uniq_smis:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            fp_cache[s] = None
            continue
        parts = [g.GetFingerprintAsNumPy(mol) for g in gens]
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs)
        parts.append(maccs.copy())
        fp_cache[s] = np.concatenate(parts, axis=0)[fp_bits].astype(np.float32)

    out: dict[str, dict[str, float]] = {}
    for i, m in enumerate(active_mids):
        zm = z_mean[i]
        if float(np.abs(zm).sum()) <= 1.0:
            continue
        w = np.clip((zm - lo_pi) if lo_pi is not None else zm, -8.0, 8.0).astype(np.float64)
        sc_m: dict[str, float] = {}
        for s in pool_by_mid[m]:
            fp = fp_cache.get(s)
            if fp is not None:
                sc_m[s] = float(np.dot(fp.astype(np.float64), w))
        if len(sc_m) >= 2:
            out[m] = sc_m

    info.update(
        n_folds=n_loaded,
        n_mols=len(out),
        n_uniq_smis=len(uniq_smis),
        gpu_s=t_gpu,
        fp_s=round(time.time() - t_fp0, 1),
        total_s=round(time.time() - t0, 1),
    )
    return out, info

def _score_v10_new_subset(
    subset_by_mid: dict[str, list[str]],
    qspecs: dict[str, list[dict]],
    device: torch.device,
    max_specs: int = 4,
    wall_budget_s: float = 480.0,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict]:
    """GOLD V42 Block 7B: Score [R1..R3 + top rescued] on identical qspecs with 3 New-V10 models.

    Uses exact `v6_phys_kit.ELEM_MAP` codes (1, 2, 3), exact `c75` metric, acquisition-aware `is_timstof`,
    and self-tests rearrangement channels 6..13 before scoring.
    """
    t0 = time.time()
    info: dict = {"models": {}}
    v10_py = _find_inputs("v10_fwdfrag_kit.py")
    v6_py = _find_inputs("v6_phys_kit.py")
    mk_py = _find_inputs("magma_v2_kit.py")
    if not (v10_py and v6_py and mk_py):
        return {}, {"err": "missing v10/v6/magma kits"}
    for p in (v10_py[0], v6_py[0], mk_py[0]):
        d = str(p.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
    import v6_phys_kit as kit6
    import magma_v2_kit as mk
    import v10_fwdfrag_kit as v10k
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    assert kit6.ELEM_MAP[6] == 1 and kit6.ELEM_MAP[7] == 2 and kit6.ELEM_MAP[8] == 3

    ck_list = []
    for tag, fname in (
        ("v10l", "v10l_full_l1_final.pt"),
        ("v10s10", "v10ours_s10.pt"),
        ("v10s9", "v10ours_s9.pt"),
    ):
        hits = _find_inputs(fname)
        if hits:
            ck_list.append((tag, hits[0]))
    if len(ck_list) < 3:
        return {}, {"err": f"expected 3 new V10 ckpts, found {[t for t, _ in ck_list]}"}

    def _pick_specs(sps: list[dict], k: int) -> list[dict]:
        if len(sps) <= k:
            return sps
        pos = sorted([s for s in sps if s.get("is_pos", True)], key=lambda s: -len(s["mz"]))
        neg = sorted([s for s in sps if not s.get("is_pos", True)], key=lambda s: -len(s["mz"]))
        picked, i = [], 0
        while len(picked) < k and (i < len(pos) or i < len(neg)):
            if i < len(pos): picked.append(pos[i])
            if len(picked) < k and i < len(neg): picked.append(neg[i])
            i += 1
        return picked[:k]

    uniq_smis = sorted({s for smis in subset_by_mid.values() for s in smis})
    if not uniq_smis:
        return {}, {"n_uniq": 0}
    t_pre = time.time()
    dummy_g = kit6.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, elcache = {}, {}, {}
    for s in uniq_smis:
        mol = Chem.MolFromSmiles(str(s))
        gcache[s] = kit6.smiles_to_graph(str(s), max_atoms=96)
        fi = mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True) if mol is not None else None
        fcache[s] = fi
        if fi is not None and mol is not None:
            elcache[s] = np.array([kit6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)

    # Self-test rearrangement channels 6..13
    _, ca_pos = v10k.get_ion_channel_offsets_v10("[M+H]+", 1)
    sample_ok = [s for s in uniq_smis[:50] if fcache[s] is not None]
    n_rearr = 0
    for s in sample_ok:
        mr, _, _, fn = v10k.build_frag_tensors_v10(fcache[s], max_atoms=96, max_frags=256)
        if fn > 0 and v10k.compute_frag_channel_gate(mr, elcache[s], ca_pos)[0][:, 6:14].any():
            n_rearr += 1
    info["n_uniq"] = len(uniq_smis)
    info["prep_s"] = round(time.time() - t_pre, 1)
    info["rearr_selftest"] = f"{n_rearr}/{len(sample_ok)}"
    if len(sample_ok) >= 10:
        assert n_rearr >= int(0.8 * len(sample_ok)), f"V10 rearr gate failed: {n_rearr}/{len(sample_ok)}"

    use_amp = (device.type == "cuda")
    active_mids = sorted(subset_by_mid.keys())
    out: dict[str, dict[str, dict[str, float]]] = {}

    for tag, ck_p in ck_list:
        if (time.time() - t0) > wall_budget_s:
            info["models"][tag] = {"skipped": "wall_budget"}
            break
        tm0 = time.time()
        ck = torch.load(str(ck_p), map_location="cpu", weights_only=False)
        net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(device).eval()
        net.load_state_dict(ck["state_dict"], strict=True)
        out_t: dict[str, dict[str, float]] = {}
        with torch.inference_mode():
            for mid in active_mids:
                if (time.time() - t0) > wall_budget_s:
                    break
                smis = subset_by_mid[mid]
                sps = _pick_specs(qspecs.get(mid) or [], max_specs)
                if not smis or not sps:
                    continue
                sc_mid: dict[str, float] = {}
                for st_i in range(0, len(smis), 32):
                    chunk = smis[st_i:st_i + 32]
                    K = len(chunk)
                    gs, vg = [], []
                    for s in chunk:
                        g = gcache.get(s)
                        if g is None:
                            gs.append(dummy_g); vg.append(False)
                        else:
                            gs.append(g); vg.append(True)
                    if not any(vg):
                        continue
                    gb = kit6.collate_graphs(gs, device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
                    Ag10 = int(H10.shape[1])
                    mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
                    for s in chunk:
                        mr, ff, fm, fn = v10k.build_frag_tensors_v10(fcache.get(s), max_atoms=Ag10, max_frags=256)
                        mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
                    max_k = max(max(fn_l), 1)
                    mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=device)
                    fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
                    fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
                    for ci in range(K):
                        fn = fn_l[ci]
                        if fn > 0:
                            mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(device)
                            fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                            fvt_t[ci, :fn] = True
                    sc_tot = np.zeros(K, dtype=np.float64)
                    n_sp = 0
                    for sp in sps:
                        mz = np.asarray(sp["mz"], dtype=np.float64)
                        it = np.asarray(sp["it"], dtype=np.float64)
                        prec = float(sp["prec"])
                        ad = str(sp.get("adduct") or "[M+H]+")
                        pol = 1 if sp.get("is_pos", True) else -1
                        aid = kit6.adduct_to_index(kit6.ADDUCT_ALIAS.get(ad, ad))
                        ce = sp.get("ce_scalar") or None
                        cek = 1.0 if (ce is not None and math.isfinite(float(ce)) and float(ce) > 0.0) else 0.0
                        cev = float(ce) if cek > 0.5 else 30.0
                        is_tims = 1.0 if float(sp.get("is_timstof", 1.0)) > 0.5 else 0.0
                        _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            c10 = net.encode_condition(
                                torch.full((K,), aid, dtype=torch.long, device=device),
                                torch.full((K,), cev, dtype=torch.float32, device=device),
                                torch.full((K,), cek, dtype=torch.float32, device=device),
                                torch.full((K,), float(pol), dtype=torch.float32, device=device),
                                torch.full((K,), is_tims, dtype=torch.float32, device=device),
                                torch.full((K,), prec, dtype=torch.float32, device=device),
                            )
                            p10 = net.predict_from_graph_tokens(
                                H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                                torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                            )
                        p10_np = p10.float().cpu().numpy()
                        for ci in range(K):
                            if not vg[ci] or fn_l[ci] == 0:
                                continue
                            fg = v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0]
                            _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                                mz, it, prec, pol, ad, fm_l[ci], fg, p10_np[ci, :fn_l[ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                            )
                            sc_tot[ci] += float(c75)
                        n_sp += 1
                    if n_sp > 0:
                        for ci, s in enumerate(chunk):
                            if vg[ci] and fn_l[ci] > 0:
                                sc_mid[s] = float(sc_tot[ci] / n_sp)
                if sc_mid:
                    out_t[mid] = sc_mid
        out[tag] = out_t
        info["models"][tag] = {"n_mols": len(out_t), "s": round(time.time() - tm0, 1)}
        del net, ck
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    info["total_s"] = round(time.time() - t0, 1)
    return out, info



def _gate43(ranked, pool, qspecs, qrows, lib, device):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    t0=time.time()
    pairs={m:r[:2] for m,r in ranked.items() if len(r)>1 and float(lib.get(m,0.))<.85 and qspecs.get(m)}
    info={'pairs':len(pairs),'eligible':0,'changed':0,'retrieved':0}
    if not pairs:return ranked,info
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    _,evidence,mi=_score_gen_v12_rrkm(pairs,qspecs,device,max_specs=4,wall_budget_s=1100.,pair43=True)
    models=('v12a','v12b','v12c','rrkm')
    assert all(k in evidence for k in models),mi
    filtered={}
    for m,(a,b) in pairs.items():
        if not all(a in evidence[k].get(m,{}) and b in evidence[k].get(m,{}) for k in models):continue
        diff=np.asarray([np.subtract(evidence[k][m][b],evidence[k][m][a]) for k in models])
        if diff.ndim!=2 or not diff.size or not np.isfinite(diff).all():continue
        if sum(diff.mean(axis=1)>0)>=3 and (diff>0).mean()>=2./3.-1e-9:filtered[m]=[a,b]
    info['eligible']=len(filtered)
    # Smoke test on visible examples even if no pair passes all thresholds.
    subset=filtered or dict(list(pairs.items())[:2])
    scores,stats=_score_v10_new_subset(subset,qspecs,device,max_specs=4,wall_budget_s=720.)
    fp,fpi=_score_cv4_4f(pairs,qrows,device)
    assert fpi['n_folds']==4 and fpi['n_mols']>0,fpi
    tags=['v10l','v10s10','v10s9']
    assert all(scores.get(k) for k in tags),stats
    info.update(folds=fpi['n_folds'],v10=stats['models'],fp_pairs=fpi['n_mols'])
    result=ranked.copy()
    for m,(a,b) in filtered.items():
        if not all(a in scores[k].get(m,{}) and b in scores[k].get(m,{}) for k in tags):continue
        ds=np.array([scores[k][m][b]-scores[k][m][a] for k in tags])
        if not np.isfinite(ds).all() or min(ds)<=0:continue
        margin=ds @ np.array([.5,.25,.25])
        new=b not in pool[m]
        if new:
            if margin<=.02:continue
        else:
            if margin<=.05 or m not in fp or not fp[m].get(b,-np.inf)>fp[m].get(a,np.inf):continue
            mols=[Chem.MolFromSmiles(s) for s in (a,b)]
            if None in mols or CalcMolFormula(mols[0])!=CalcMolFormula(mols[1]):continue
        result[m]=[b,a]+ranked[m][2:]
        info['changed']+=1
        info['retrieved']+=int(new)
    assert all(result[m]==r or result[m]==r[:2][::-1]+r[2:] for m,r in ranked.items())
    info['seconds']=round(time.time()-t0,1)
    return result,info

def _extend44(ranked,original,specs,lib,device,budget):
    from rdkit import Chem
    start=time.time()
    pool={m:r for m,r in ranked.items() if m in specs and len(r)>=5}
    old={m:set(original[m]) for m in pool}
    result=ranked.copy()
    def find(n):return next(p for p in Path('/kaggle/input').rglob(n) if p.is_file())
    from functools import lru_cache
    from rdkit.Chem import rdMolDescriptors
    key=_taut_key_fn()
    @lru_cache(None)
    def raw(s):
        try:return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
        except Exception:return ''
    diff={'[M+H]+':1.007276,'[M-H]-':-1.007276,'[M+Na]+':22.989218,'[M+NH4]+':18.033823,'[M+K]+':38.963158,'[M+CH2O2-H]-':44.998201,'[M+Cl]-':34.969402,'[M-H2O+H]+':-17.003289,'[M-2H2O+H]+':-35.013854,'[M-H2O-H]-':-19.017841}
    cc=pd.read_parquet(find('coconut_2026_10_candidates.parquet'),columns=['raw_ik14','formal_charge'])
    known=set(cc.loc[cc.formal_charge==0,'raw_ik14'])
    db=pd.read_csv(find('PubChemLite_exposomics_20261127.csv'),usecols=['InChIKey','MonoisotopicMass','SMILES'],low_memory=False)
    db['k']=db.InChIKey.str[:14]
    db['m']=pd.to_numeric(db.MonoisotopicMass,errors='coerce')
    db=db.dropna().drop_duplicates('k').sort_values('m')
    db=db[~db.k.isin(known)]
    mass=db.m.to_numpy()
    blocks={};obs={};groups={};extras={};N=5
    for mid,rank in pool.items():
        if time.time()-start>budget*.50:break
        neutral=[p['prec']-diff[p['adduct']] for p in specs[mid] if p['adduct'] in diff]
        if not neutral:continue
        est=np.median(neutral)
        lo,hi=mass.searchsorted(est*np.array([1-1.e-5,1+1.e-5]))
        if lo==hi or hi-lo>200:continue
        used={k for st in old[mid].union(rank) for k in (raw(st),key(st))}
        extra=[]
        for row in db.iloc[lo:hi].itertuples():
            st=row.SMILES
            if row.k in used or '.' in st:continue
            mol=Chem.MolFromSmiles(st)
            if mol is None or Chem.GetFormalCharge(mol)!=0 or mol.GetNumHeavyAtoms()>96 or any(x.GetIsotope() for x in mol.GetAtoms()):continue
            if abs(rdMolDescriptors.CalcExactMolWt(mol)-est)>est*1e-5:continue
            k=key(st)
            if k in used or k in known or len(k)!=14:continue
            extra.append(st);used.add(k)
        if not extra:continue
        extras[mid]=extra
        groups[mid]=[]
        for i in range(0,len(extra),27):
            bid=str(len(blocks))
            groups[mid].append(bid)
            blocks[bid]=rank[:N]+extra[i:i+27]
            obs[bid]=specs[mid]
    if not blocks:return result,dict(size=0)
    _,by,info=_score_gen_v12_rrkm(blocks,obs,device,max_specs=4,wall_budget_s=max(60.,budget-(time.time()-start)-90.),pair43=True)
    names=['v12a','v12b','v12c','rrkm']
    cnt=0
    for mid,bids in groups.items():
        if time.time()-start>budget:break
        rank=pool[mid]
        if not all(b in by.get(n,{}) for n in names for b in bids):continue
        evidence={n:{st:v for b in bids for st,v in by[n].get(b,{}).items()} for n in names}
        good=[st for st in rank[:N]+extras[mid] if all(st in evidence[n] for n in names)]
        if good[:N]!=rank[:N] or len(good)<=N:continue
        z=np.array([[evidence[n][st] for st in good] for n in names])
        if not np.isfinite(z).all():continue
        a=(z-z[:,:N].mean(axis=1,keepdims=True))/np.maximum(.015,z[:,:N].std(axis=1,keepdims=True))
        score=np.clip(a,-5,5).mean(axis=(0,2))
        j=N+np.argmax(score[N:])
        nwin=sum(score[:N]>=score[j])
        strength=(z[:,j,:]>z[:,0,:]).mean()
        allwin=np.all(z[:,j,:].mean(axis=1)>z[:,0,:].mean(axis=1))
        safe=lib[mid]>=.85 or any(key(st) in known or raw(st) in known for st in rank[:2])
        if nwin>=N:continue
        if score[j]<0:continue
        pos=max(1,2*nwin+2 if nwin else 1)
        if not (allwin and strength>=.67):pos=max(pos,4)
        if safe:pos=max(pos,3)
        trial=rank.copy()
        trial.insert(pos,good[j])
        result[mid]=trial[:25]
        assert result[mid][0]==rank[0] and (not safe or result[mid][:3]==rank[:3])
        cnt+=1
    return result,dict(size=len(groups),num_extra=sum(map(len,extras.values())),insertions=cnt,secs=round(time.time()-start,1),models=info.get('models',{}))

def run_gold_v19_cell() -> dict:
    st = globals().get("_C2_E160_STATE") or {}
    is_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(st.get("_is_rerun", False))
    sub_p = ROOT_P / "submission.csv"
    pre_p = ROOT_P / "submission_pre_overlay.csv"
    bundle_name = str(globals().get("_V19_BUNDLE_FILENAME", "gold_v19_meta_bundle.json"))
    bundle_p = next(
        (p for p in (_find_inputs(bundle_name) + [ROOT_P / bundle_name, Path("/kaggle/working") / bundle_name, Path("/tmp") / bundle_name]) if p.is_file()),
        None,
    )
    assert bundle_p is not None, "Missing gold_v19_meta_bundle.json!"
    bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
    boosters = _v19core.load_boosters_from_bundle(bundle)

    sub_df = pd.read_csv(sub_p)
    col = [c for c in sub_df.columns if c != "molecule_id"][0]
    sep = ";" if any(";" in str(v) for v in sub_df[col]) else " "
    pre_map = {}
    if pre_p.is_file():
        pre_df = pd.read_csv(pre_p)
        pcol = [c for c in pre_df.columns if c != "molecule_id"][0]
        pre_map = {str(m): [x for x in re.split("[; ]", str(v)) if x] for m, v in zip(pre_df["molecule_id"], pre_df[pcol])}

    all_cands_map = st.get("_all_cands_by_mid") or {}
    extras_map = st.get("_v18_extra_by_mid") or {}
    lm_map = st.get("_lm") or {}
    qrows = st.get("_qrows") or {}
    top25_scored = st.get("_top25_by_mid") or {}

    # Active molecules = those scored by e160 (ALL test mols in rerun; ~12 smoke mols in commit!)
    active_mids = [str(m) for m in sub_df["molecule_id"].astype(str).tolist() if str(m) in top25_scored]
    if not active_mids:
        raise RuntimeError("No active molecules found in _C2_E160_STATE['_top25_by_mid']!")

    # Build unified candidate pool & base_pos (1..25 for B*, 99 for ISDB extras) matching CV Ruler V1+V1B
    pool_by_mid: dict[str, list[str]] = {}
    bpos_by_mid: dict[str, np.ndarray] = {}
    for mid in active_mids:
        base_l = list(all_cands_map.get(mid) or pre_map.get(mid) or top25_scored.get(mid) or [])[:25]
        seen = set(base_l)
        pool = list(base_l)
        bpos = list(range(1, len(base_l) + 1))
        for e in extras_map.get(mid) or []:
            smi = str(e.get("smiles") or "").strip() if isinstance(e, dict) else str(e).strip()
            if smi and smi not in seen:
                seen.add(smi)
                pool.append(smi)
                bpos.append(99)
        if pool:
            pool_by_mid[mid] = pool
            bpos_by_mid[mid] = np.asarray(bpos, dtype=np.float64)

    active_mids = sorted(pool_by_mid.keys())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qspecs = _extract_query_specs_from_qrows(qrows, active_mids)
    audit = {
        "is_rerun": is_rerun,
        "n_sub_rows": int(len(sub_df)),
        "n_active_mols": len(active_mids),
        "n_qspecs": len(qspecs),
        "blocks": {},
    }
    print(f"[GOLD-V19] Starting Cell 40-V19 on {len(active_mids)} active mols (rerun={is_rerun}, dev={device})", flush=True)

    fam_spec = bundle["family_spec"]
    need_p4 = bool({"dreams_gine", "fwd_alladd", "physics"} & set(fam_spec.keys()))
    dg_sc, dg_cg, dg_t2 = {}, {}, {}
    fw_s, fw_f, fw_nl = {}, {}, {}
    m6_int, m6_top8, m6_cov, frag_sc = {}, {}, {}, {}
    cos_out = {k: {} for k in _v19core.COS_COLS}

    ge = fms2 = m6 = ms2p = None
    fp_arr = graphs = valid = smi_to_i = None
    uniq_smis = list(dict.fromkeys(s for smis in pool_by_mid.values() for s in smis))
    if need_p4:
        p4_hits = _find_inputs("gine_encoder.py", must_contain="phase4") or _find_inputs("gine_encoder.py")
        assert p4_hits, "Missing gine_encoder.py from hukumjailer/casmi26-phase4-oof-meta-ranker!"
        p4_dir = str(p4_hits[0].parent)
        if p4_dir not in sys.path:
            sys.path.insert(0, p4_dir)
        import gine_encoder as ge
        import forward_ms2_model as fms2
        import magma6_features as m6
        import ms2_physics_and_msagg as ms2p
        if bool({"dreams_gine", "fwd_alladd"} & set(fam_spec.keys())):
            t_f = time.time()
            fp_arr, graphs, valid, smi_to_i = _build_shared_mol_feat(uniq_smis, ge)
            audit["blocks"]["shared_feat_s"] = round(time.time() - t_f, 1)

    # Block 1: All-Polarity DreaMS-GINE (fold0 + fold1)
    if "dreams_gine" in fam_spec:
        t1 = time.time()
        try:
            gdirs = [p.parent for p in (_find_inputs("final_model.pt", "dreams-gine-fold0")[:1] + _find_inputs("final_model.pt", "dreams-gine-fold1")[:1])]
            assert gdirs, "No dreams-gine-fold0/1 checkpoints found!"
            dg_sc, dg_cg, dg_t2 = _score_dreams_gine_folds(gdirs, qspecs, pool_by_mid, fp_arr, graphs, valid, smi_to_i, ge, ms2p, device)
            audit["blocks"]["dreams_gine"] = {"folds": len(gdirs), "n_mols": len(dg_sc), "s": round(time.time() - t1, 1)}
            print(f"[GOLD-V19] Block 1 DreaMS-GINE ({len(gdirs)}F): {len(dg_sc)} mols in {time.time()-t1:.1f}s", flush=True)
        except Exception as e:
            audit["blocks"]["dreams_gine"] = {"err": repr(e)}
            if not is_rerun:
                raise

    # Block 2: All-Adduct 42-Epoch ForwardMS2DualGridGINE (fold0 + fold1)
    if "fwd_alladd" in fam_spec:
        t2 = time.time()
        try:
            fckpts = _find_inputs("final_model.pt", "forward-ms2-alladduct-fold0")[:1] + _find_inputs("final_model.pt", "forward-ms2-alladduct-fold1")[:1]
            assert fckpts, "No forward-ms2-alladduct-fold0/1 checkpoints found!"
            fw_s, fw_f, fw_nl = _score_fwd_alladd_folds(fckpts, qspecs, pool_by_mid, fp_arr, graphs, valid, smi_to_i, ge, fms2, device)
            audit["blocks"]["fwd_alladd"] = {"folds": len(fckpts), "n_mols": len(fw_s), "s": round(time.time() - t2, 1)}
            print(f"[GOLD-V19] Block 2 ForwardMS2-AllAdduct ({len(fckpts)}F): {len(fw_s)} mols in {time.time()-t2:.1f}s", flush=True)
        except Exception as e:
            audit["blocks"]["fwd_alladd"] = {"err": repr(e)}
            if not is_rerun:
                raise

    del fp_arr, graphs, valid
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Block 3: cosmorin 8-Arch Neural Scorers (ONLY if cos_fixed_w != 0)
    if float(bundle.get("cos_fixed_w", 0.0)) != 0.0:
        t3 = time.time()
        try:
            comp_p = Path(str(globals().get("COMP", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra")))
            test_pq = comp_p / "test.parquet"
            if not test_pq.is_file():
                test_pq = _find_inputs("test.parquet", must_contain="mass-spectra")[0]
            test_df = pd.read_parquet(test_pq)
            cos_out = _score_cosmorin_8arch(pool_by_mid, test_df, str(device))
            audit["blocks"]["cosmorin_8arch"] = {
                "n_mols": {k: len(v) for k, v in cos_out.items()},
                "s": round(time.time() - t3, 1),
            }
            print(f"[GOLD-V19] Block 3 cosmorin 8-arch: fd2={len(cos_out['cos_fd2'])} mols in {time.time()-t3:.1f}s", flush=True)
            del test_df
            gc.collect()
        except Exception as e:
            audit["blocks"]["cosmorin_8arch"] = {"err": repr(e)}
            if not is_rerun:
                raise

    # Block 4: MAGMA6 + frag_rescore Physics (ONLY if 'physics' in fam_spec)
    m6_sqrt, m6_rz, frag_sc = {}, {}, {}
    if "physics" in fam_spec:
        t4 = time.time()
        try:
            r2f, frag_cache = m6.build_fragment_cache(uniq_smis, timeout_s=0.20, max_workers=4)
            m6_names = list(m6.MAGMA6_FEATURE_NAMES)
            i_sq = m6_names.index("magma_sqrt_int_cov")
            i_rz = m6_names.index("magma_rank_zscore")
            for mid, smis in pool_by_mid.items():
                sps = qspecs.get(mid)
                if not sps:
                    continue
                m6_specs = [(s["mz"], s["it"], s["prec"], not s["is_pos"]) for s in sps]
                Xm6 = m6.extract_group_features(m6_specs, smis, r2f, frag_cache)
                m6_sqrt[mid] = {s: float(Xm6[j, i_sq]) for j, s in enumerate(smis)}
                m6_rz[mid] = {s: float(Xm6[j, i_rz]) for j, s in enumerate(smis)}
            # Built-in frag_rescore.py (written into analog_src by Cell 36 or attached)
            fr_cands = [
                ROOT_P / "analog_src" / "frag_rescore.py",
                Path("/kaggle/working/analog_src/frag_rescore.py"),
            ] + _find_inputs("frag_rescore.py")
            fr_hit = next((p for p in fr_cands if p.is_file()), None)
            if fr_hit is not None:
                spec_fr = importlib.util.spec_from_file_location("v19_frag_rescore", str(fr_hit))
                fr_mod = importlib.util.module_from_spec(spec_fr)
                spec_fr.loader.exec_module(fr_mod)
                fr_cfg = fr_mod.resolve_cfg(None)
                fr_cache: dict = {}
                _ad_norm = {
                    "[M+FA-H]-": "[M+HCOO]-", "[M+CH2O2-H]-": "[M+HCOO]-",
                    "[M+Ac-H]-": "[M+CH3COO]-", "[M+C2H4O2-H]-": "[M+CH3COO]-",
                    "[M+H-H2O]+": "[M-H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+",
                }
                for mid, smis in pool_by_mid.items():
                    sps = qspecs.get(mid)
                    if not sps:
                        continue
                    sp_in = [
                        dict(
                            mz=s["mz"].astype(np.float64),
                            it=s["it"].astype(np.float64),
                            prec=float(s["prec"]),
                            adduct=_ad_norm.get(str(s["adduct"]), str(s["adduct"])),
                            mode=1 if s["is_pos"] else -1,
                        )
                        for s in sps
                    ]
                    sc = fr_mod.score_molecule(sp_in, smis, fr_cfg, fr_cache)
                    if sc is not None and len(sc) == len(smis):
                        frag_sc[mid] = {s: float(v) for s, v in zip(smis, sc)}
            audit["blocks"]["physics"] = {"m6_mols": len(m6_sqrt), "frag_mols": len(frag_sc), "s": round(time.time() - t4, 1)}
            print(f"[GOLD-V19] Block 4 Physics (MAGMA6={len(m6_sqrt)}, frag={len(frag_sc)}) in {time.time()-t4:.1f}s", flush=True)
        except Exception as e:
            audit["blocks"]["physics"] = {"err": repr(e)}
            if not is_rerun:
                raise

    # Meta-Ranking step across all active molecules!
    v10_out = st.get("_v10_out") or {}
    v9_out = st.get("_v9_out") or {}
    cp_out = st.get("_cp_out") or {}
    v11_out = st.get("_v11_out") or {}
    ice_out = st.get("_ice_out") or {}
    gl_out = st.get("_gl_out") or {}
    dg_neg_out = st.get("_dg_out") or {}

    def _arr(d_by_mid: dict, mid: str, smis: list[str]) -> np.ndarray:
        d = d_by_mid.get(mid)
        if not isinstance(d, dict):
            return np.full(len(smis), np.nan, dtype=np.float64)
        return np.array([float(d[s]) if (s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in smis], dtype=np.float64)

    spectra_scores={}
    audit["new_leaders"]=audit["ensembled"]=0
    try:
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        # Keep a buffer for ranking and writing the final submission.
        _start=globals().get('NB_T0')
        remaining=(8.75*3600-(time.time()-_start)) if isinstance(_start,(int,float)) and 0<=time.time()-_start<10*3600 else 5400.
        if remaining>1200:
            _,spectra_scores,forward_info=_score_gen_v12_rrkm(pool_by_mid,qspecs,device,max_specs=4,wall_budget_s=min(3600.,remaining-480.))
            audit['blocks']['conditioned_forward']=forward_info
            print('Conditioned forward models',forward_info,flush=True)
        if not is_rerun:
            assert len(spectra_scores)==3
            assert all(len(x)==len(active_mids) for x in spectra_scores.values())
    except Exception as exc:
        spectra_scores={}
        print('Conditioned scorer unavailable, retaining baseline',repr(exc),flush=True)
        if not is_rerun: raise
    taut_k = _taut_key_fn()
    ranked_by_mid: dict[str, list[str]] = {}
    n_r1_swaps = 0
    n_isdb_top25 = 0
    n_isdb_r1 = 0
    for mid in active_mids:
        smis = pool_by_mid[mid]
        bp = bpos_by_mid[mid]
        lib = float(lm_map.get(mid, 0.0))
        sdict = {
            "gl_posneg_oof": _arr(gl_out, mid, smis),
            "ice_posneg_f0": _arr(ice_out, mid, smis),
            "dg_all_score": _arr(dg_sc, mid, smis),
            "dg_all_cg": _arr(dg_cg, mid, smis),
            "dg_tan_m2": _arr(dg_t2, mid, smis),
            "dreams_gine_neg_f0": _arr(dg_neg_out, mid, smis),
            "fwd_all_sim": _arr(fw_s, mid, smis),
            "fwd_all_frag": _arr(fw_f, mid, smis),
            "fwd_all_nl": _arr(fw_nl, mid, smis),
            "v10_cv": _arr(v10_out, mid, smis),
            "v9_cv": _arr(v9_out, mid, smis),
            "cp_cv": _arr(cp_out, mid, smis),
            "v11_cv": _arr(v11_out, mid, smis),
            "m6_magma_sqrt_int_cov": _arr(m6_sqrt, mid, smis),
            "m6_magma_rank_zscore": _arr(m6_rz, mid, smis),
            "frag_rescore": _arr(frag_sc, mid, smis),
        }
        for ck in _v19core.COS_COLS:
            sdict[ck] = _arr(cos_out[ck], mid, smis)

        preds = _v19core.score_group_with_bundle(bp, lib, sdict, bundle, boosters)
        try:
            if len(spectra_scores)==3 and all(mid in x for x in spectra_scores.values()):
                triplet=[spectra_scores[k][mid] for k in ('v12a','v12c','rrkm')]
                width=len(next(iter(triplet[0].values())))
                cube=np.asarray([[dm.get(s,[np.nan]*width) for s in smis] for dm in triplet],dtype=np.float64)
                pos_only=all(sp['is_pos'] for sp in qspecs[mid])
                candidate=combine(preds,bp,lib,pos_only,cube,strength=0.5,guard=True,consensus=True)
                if np.isfinite(candidate).all():
                    audit['new_leaders']+=int(np.argmax(preds)!=np.argmax(candidate))
                    assert np.argmax(preds)==np.argmax(candidate)
                    audit['ensembled']+=1
                    preds=candidate
        except Exception:
            if not is_rerun: raise
        order = np.argsort(-preds, kind="mergesort")
        seen_k = set()
        out_l = []
        isdb_set = {s for s, b in zip(smis, bp) if b > 25}
        for oi in order:
            s = smis[int(oi)]
            k = taut_k(s)
            if k in seen_k:
                continue
            seen_k.add(k)
            out_l.append(s)
            if len(out_l) >= 25:
                break
        if out_l:
            ranked_by_mid[mid] = out_l
            if out_l[0] != smis[0]:
                n_r1_swaps += 1
            n_isdb_top25 += sum(1 for s in out_l if s in isdb_set)
            if out_l[0] in isdb_set:
                n_isdb_r1 += 1

    # Save the full protected ranking first. Unseen structures can only enter behind the leader.
    try:
        _base_copy=sub_df.copy()
        _base_copy[col]=[sep.join(ranked_by_mid[m]) if m in ranked_by_mid else v for m,v in zip(sub_df["molecule_id"].astype(str),sub_df[col])]
        _base_copy.to_csv(sub_p,index=False)
        elapsed=time.time()-_start if isinstance(_start,(int,float)) else -1.
        available=8.75*3600.-elapsed if 0<=elapsed<=9*3600 else 4500.
        if spectra_scores and available>1300.:
            ranked_by_mid,retrieval=extend_lists(ranked_by_mid,pool_by_mid,qspecs,spectra_scores,lm_map,device,taut_k,min(3600.,available-420.))
            audit['supplement']=retrieval
            print('Additional candidate check',retrieval,flush=True)
            if not is_rerun:assert retrieval['scored']>0
    except Exception as exc:
        print('Retaining original lists after optional retrieval error',repr(exc),flush=True)
        if not is_rerun:raise
    # Save V38 before the optional last step so any failed check retains its rankings.
    _saved43=sub_df.copy()
    _saved43[col]=[sep.join(ranked_by_mid[m]) if m in ranked_by_mid else v for m,v in zip(sub_df["molecule_id"].astype(str),sub_df[col])]
    _saved43.to_csv(sub_p,index=False)
    try:
        _ts43=globals().get("NB_T0")
        _age43=time.time()-_ts43 if isinstance(_ts43,(float,int)) else 0.
        if _age43<7.9*3600 and audit.get("ensembled",0)>0 and "supplement" in audit:
            ranked_by_mid,gateinfo=_gate43(ranked_by_mid,pool_by_mid,qspecs,qrows,lm_map,device)
            audit["gate43"]=gateinfo
            print("V43 pair check",gateinfo,flush=True)
        elif not is_rerun:raise ValueError("V38 incomplete or timed out")
    except Exception as error43:
        print("Retained V38 after pair check",repr(error43),flush=True)
        if not is_rerun:raise
    # The second search can insert one entrant below first place. Keep all V43 rankings on failure.
    _backup44=sub_df.copy()
    _backup44[col]=[sep.join(ranked_by_mid[m]) if m in ranked_by_mid else v for m,v in zip(sub_df["molecule_id"].astype(str),sub_df[col])]
    _backup44.to_csv(sub_p,index=False)
    try:
        _ts44=globals().get("NB_T0")
        _age44=time.time()-_ts44 if isinstance(_ts44,(float,int)) else 0.
        _left44=8.6*3600-_age44 if 0<=_age44<10*3600 else 3400.
        if _left44>1150 and "gate43" in audit:
            _trial44,_diag44=_extend44(ranked_by_mid,pool_by_mid,qspecs,lm_map,device,min(3400.,_left44-300.))
            assert set(_trial44)==set(ranked_by_mid)
            assert all(r[0]==ranked_by_mid[m][0] and len(r)<=25 and len(set(r))==len(r) for m,r in _trial44.items())
            audit["retrieval44"]=_diag44
            print('V44 protected retrieval',_diag44,flush=True)
            if not is_rerun:assert _diag44['size']>0 and len(_diag44['models'])==4
            ranked_by_mid=_trial44
        elif not is_rerun:raise ValueError("Previous step incomplete")
    except Exception as error44:
        print("Retain V43 after search issue",repr(error44),flush=True)
        if not is_rerun:raise
    # Write updated submission.csv cleanly!
    new_vals = []
    for m_raw, cur_v in zip(sub_df["molecule_id"].astype(str).tolist(), sub_df[col].astype(str).tolist()):
        if m_raw in ranked_by_mid:
            new_vals.append(sep.join(ranked_by_mid[m_raw]))
        else:
            new_vals.append(cur_v)

    out_df = sub_df.copy()
    out_df[col] = new_vals
    assert len(out_df) == len(sub_df)
    assert (out_df["molecule_id"].astype(str).values == sub_df["molecule_id"].astype(str).values).all()
    assert out_df[col].notna().all() and (out_df[col].astype(str).str.len() > 0).all()
    out_df.to_csv(sub_p, index=False)

    audit.update(
        status="ok",
        n_ranked=len(ranked_by_mid),
        n_r1_swaps=n_r1_swaps,
        r1_swap_rate=round(n_r1_swaps / max(1, len(ranked_by_mid)), 4),
        n_isdb_in_top25=n_isdb_top25,
        n_isdb_at_r1=n_isdb_r1,
        elapsed_s=round(time.time() - t0_v19, 1),
    )
    ap = ROOT_P / "gold_v19_audit.json"
    prev = json.loads(ap.read_text()) if ap.is_file() else {}
    prev["cell_40_v19"] = audit
    ap.write_text(json.dumps(prev, indent=2, default=str))
    print("[GOLD-V19] DONE:", json.dumps(audit, indent=2), flush=True)

    # Strict commit smoke assertions
    if not is_rerun:
        assert audit["ensembled"] == len(active_mids)
        assert len(ranked_by_mid) == len(active_mids) and len(ranked_by_mid) >= 1
        if "dreams_gine" in fam_spec:
            assert audit["blocks"].get("dreams_gine", {}).get("n_mols", 0) >= 1, f"DreaMS-GINE failed: {audit}"
        if "fwd_alladd" in fam_spec:
            assert audit["blocks"].get("fwd_alladd", {}).get("n_mols", 0) >= 1, f"FwdMS2 failed: {audit}"
        if float(bundle.get("cos_fixed_w", 0.0)) != 0.0:
            cm = audit["blocks"].get("cosmorin_8arch", {}).get("n_mols", {})
            for _ck in _v19core.COS_COLS:
                assert cm.get(_ck, 0) >= 1, f"cosmorin {_ck} failed: {audit}"
        if "physics" in fam_spec:
            pm = audit["blocks"].get("physics", {})
            assert pm.get("m6_mols", 0) >= 1, f"MAGMA6 failed: {audit}"
            assert pm.get("frag_mols", 0) >= 1, f"frag_rescore failed: {audit}"
    return audit


if __name__ == "__main__" or True:
    try:
        _v19_res = run_gold_v19_cell()
    except Exception as _v19_e:
        print("[GOLD-V19] ERROR:", repr(_v19_e), flush=True)
        traceback.print_exc()
        _is_rr = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool((globals().get("_C2_E160_STATE") or {}).get("_is_rerun", False))
        if not _is_rr:
            raise
        print("[GOLD-V19] Fail-closed: keeping Cell 39 STRAT submission.csv intact.", flush=True)
