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
                sps.append(dict(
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


def _score_cosmorin_8arch(
    pool_by_mid: dict[str, list[str]],
    test_df: pd.DataFrame,
    dev: str,
    score_dreamsfp_d3: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    empty = {k: {} for k in list(_v19core.COS_COLS) + (["dreamsfp_d3"] if score_dreamsfp_d3 else [])}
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

    # 9. Optional GOLD V21/V22 Extension: adororay/casmi26-dreamsfp-d3-full (Zero-NIST 201M-GeMS DreaMS SSL -> 10,226-bit FP!)
    # CRITICAL: Isolated try/except + pathlib.WindowsPath = PosixPath (Dec 11 v2 ckpt was pickled on Windows!)
    # so DreamsFP-D3 can NEVER abort or corrupt the 8 cosmorin scores already computed above!
    if score_dreamsfp_d3:
        try:
            import pathlib as _pl
            _orig_wp = getattr(_pl, "WindowsPath", None)
            _pl.WindowsPath = _pl.PosixPath
            try:
                d3_ckpts = _find_inputs("dreamsfp_d3_full_s1.pt")
                d3_pys = _find_inputs("dreams_model.py", must_contain="dreamsfp") or _find_inputs("dreams_model.py")
                if d3_ckpts and d3_pys:
                    dm_mod = _load_py_abs(d3_pys[0], "v21_dreams_model")
                    with torch.inference_mode():
                        d3_model = dm_mod.load_dreams_fp(str(d3_ckpts[0]), device=dev)
                        def _run_d3(items):
                            if not items:
                                return np.zeros((0, d3_model.nbits), np.float32)
                            zs = []
                            for b in range(0, len(items), 32):
                                z, _ = d3_model(*n5._collate_items(items[b:b + 32], dev, max_p=128))
                                zs.append(z.float().cpu().numpy())
                            return np.concatenate(zs, 0)
                        sz = _run_d3(s_items); mz_f = _run_d3(m_items)
                        res_d3 = {}
                        for i, mid in enumerate(active_mids):
                            cfp, valid = fp_by_mol[mid]
                            a, b = s_spans[i]; ma, mb = m_spans[i]
                            pz = []
                            if b > a: pz.append(sz[a:b].mean(0))
                            if mb > ma: pz.append(mz_f[ma:mb].mean(0))
                            if not pz or len(cfp) == 0:
                                res_d3[mid] = np.zeros(len(cfp), np.float64); continue
                            mol_z = np.mean(pz, axis=0)
                            fz = cfp @ mol_z
                            p_prob = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
                            inter = cfp @ p_prob
                            tan = inter / (cfp.sum(axis=1) + float(p_prob.sum()) - inter + 1e-4)
                            res_d3[mid] = n5._zscore(0.50 * n5._zscore(fz, valid) + 0.50 * n5._zscore(tan, valid), valid)
                        out["dreamsfp_d3"] = _to_map(res_d3)
                        del d3_model; n5._clear_cache(dev)
            finally:
                if _orig_wp is not None:
                    _pl.WindowsPath = _orig_wp
        except Exception as _e_d3:
            out["dreamsfp_d3_err"] = repr(_e_d3)
            print(f"[GOLD-V22] DreamsFP-D3 warning: {_e_d3!r}", flush=True)

    return out


def _v24_compute_fps_parallel(casmi_code_dir: str, fp_bits_path: str, smis: list[str]) -> dict[str, np.ndarray]:
    """CUDA-safe 4-core subprocess Morgan/RDKit FP builder returning `fp_bits`-sliced float32 arrays."""
    import pickle, subprocess
    if not smis:
        return {}
    fp_bits = np.load(fp_bits_path)
    nbits = int(len(fp_bits))
    if len(smis) <= 300:
        if casmi_code_dir not in sys.path:
            sys.path.insert(0, casmi_code_dir)
        from casmi import chem as chem_mod
        out: dict[str, np.ndarray] = {}
        for s in smis:
            try:
                v = chem_mod.raw_fingerprint(s)
                if v is not None:
                    out[s] = np.asarray(v, dtype=np.float32)[fp_bits]
            except Exception:
                pass
        return out
    in_p = Path("/tmp/v24_fp_in.pkl")
    out_idx_p = Path("/tmp/v24_fp_smis.pkl")
    out_arr_p = Path("/tmp/v24_fp_packed.npy")
    runner_p = Path("/tmp/v24_fp_runner.py")
    with open(in_p, "wb") as f:
        pickle.dump({"code_dir": casmi_code_dir, "fp_bits_path": fp_bits_path, "smis": smis}, f)
    runner_p.write_text(
        "import pickle, sys, numpy as np\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from rdkit import RDLogger\n"
        "RDLogger.DisableLog('rdApp.*')\n"
        "_G = {}\n"
        "def _init(code_dir, fbp):\n"
        "    if code_dir not in sys.path: sys.path.insert(0, code_dir)\n"
        "    from casmi import chem as cm\n"
        "    _G['cm'] = cm; _G['fb'] = np.load(fbp)\n"
        "def _one(s):\n"
        "    try:\n"
        "        v = _G['cm'].raw_fingerprint(s)\n"
        "        if v is None: return None\n"
        "        return np.packbits((np.asarray(v, dtype=np.uint8)[_G['fb']] > 0).astype(np.uint8))\n"
        "    except Exception:\n"
        "        return None\n"
        "if __name__ == '__main__':\n"
        "    d = pickle.load(open('/tmp/v24_fp_in.pkl', 'rb'))\n"
        "    smis = d['smis']\n"
        "    ok_s, ok_p = [], []\n"
        "    with ProcessPoolExecutor(max_workers=4, initializer=_init, initargs=(d['code_dir'], d['fp_bits_path'])) as ex:\n"
        "        for s, pk in zip(smis, ex.map(_one, smis, chunksize=64)):\n"
        "            if pk is not None:\n"
        "                ok_s.append(s); ok_p.append(pk)\n"
        "    pickle.dump(ok_s, open('/tmp/v24_fp_smis.pkl', 'wb'))\n"
        "    np.save('/tmp/v24_fp_packed.npy', np.stack(ok_p, axis=0) if ok_p else np.zeros((0, 1), dtype=np.uint8))\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(runner_p)], capture_output=True, text=True, timeout=1200)
    if proc.returncode != 0:
        raise RuntimeError(f"v24_fp_runner failed rc={proc.returncode}: {proc.stderr[-500:]}")
    with open(out_idx_p, "rb") as f:
        ok_s = pickle.load(f)
    packed = np.load(out_arr_p)
    out = {}
    for i, s in enumerate(ok_s):
        out[s] = np.unpackbits(packed[i])[:nbits].astype(np.float32)
    return out


def _v24_inject_coconut_2026(
    pool_by_mid: dict[str, list[str]],
    bpos_by_mid: dict[str, np.ndarray],
    qspecs: dict[str, list[dict]],
    neutral_masses: dict,
    test_df: pd.DataFrame,
    dev: str,
    max_k: int = 3,
    pct_gate: float = 75.0,
    max_win: int = 400,
) -> tuple[dict[str, dict[str, float]], dict]:
    """GOLD V24: Sniper Recall Injection from COCONUT Oct 2026 (479,690 NPs, CC0-1.0) via DreamsFP-D3 Full v2.

    1. Binary-searches `coconut_2026_10_candidates.parquet` (+-10 ppm Orbitrap / +-15 ppm timsTOF) for novel NPs.
    2. Scores existing + novel COCONUT candidates jointly with `DreamsFP-D3 Full v2` (WindowsPath-safe).
    3. Injects up to `max_k` novel COCONUT NPs strictly beating the `pct_gate`-th percentile of existing pool
       at neutral tail `base_pos = 25.0` (is_injected = 0, zero decoy over-boost!), so ALL 7 orthogonal
       families score rescued Class-2/Class-3 natural products.
    4. Returns precomputed `d3_scores[mid][smi]` over the updated pool so Block 3 skips redundant D3 scoring!
    """
    t0 = time.time()
    coc_hits = _find_inputs("coconut_2026_10_candidates.parquet")
    d3_ckpts = _find_inputs("dreamsfp_d3_full_s1.pt")
    d3_pys = _find_inputs("dreams_model.py", must_contain="dreamsfp") or _find_inputs("dreams_model.py")
    n5_hits = _find_inputs("neon_5neural_fusion.py")
    fpnet6_hits = _find_inputs("fpnet6.py")
    fp_bits_hits = _find_inputs("fp_bits.npy", must_contain="v2") or _find_inputs("fp_bits.npy")
    if not (coc_hits and d3_ckpts and d3_pys and n5_hits and fpnet6_hits and fp_bits_hits):
        return {}, {"skipped": "missing_asset", "coc": bool(coc_hits), "d3": bool(d3_ckpts)}

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    coc = pd.read_parquet(coc_hits[0], columns=["smiles", "raw_ik14", "exact_mass"]).sort_values("exact_mass").reset_index(drop=True)
    coc_m = coc["exact_mass"].to_numpy(np.float64)
    coc_ik = coc["raw_ik14"].astype(str).to_numpy()
    coc_smi = coc["smiles"].astype(str).to_numpy()

    active_mids = sorted(pool_by_mid.keys())
    # Compute raw_ik14 for existing pool SMILES once
    ex_uniq = sorted({s for m in active_mids for s in pool_by_mid[m]})
    smi_to_ik14: dict[str, str] = {}
    for s in ex_uniq:
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                smi_to_ik14[s] = Chem.MolToInchiKey(m)[:14]
        except Exception:
            pass

    AD_OFF = {
        "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
        "[M+K]+": 38.963158, "[M+H-H2O]+": -17.003288, "[M-H2O+H]+": -17.003288,
        "[M+Cl]-": 34.969402, "[M+FA-H]-": 44.998201, "[M+CH2O2-H]-": 44.998201,
        "[M+Ac-H]-": 59.013851, "[M+CH3COO]-": 59.013851,
    }
    coc_idx_by_mid: dict[str, list[int]] = {}
    uniq_coc: set[str] = set()
    for mid in active_mids:
        nm_q = neutral_masses.get(mid)
        if not (nm_q and math.isfinite(float(nm_q)) and float(nm_q) > 20.0):
            ests = []
            for sp in qspecs.get(mid, []):
                off = AD_OFF.get(str(sp.get("adduct", "")))
                if off is not None:
                    ests.append(float(sp["prec"]) - off)
            nm_q = float(np.median(ests)) if ests else float("nan")
        if not (math.isfinite(float(nm_q)) and float(nm_q) > 20.0):
            coc_idx_by_mid[mid] = []
            continue
        is_tim = any(bool(sp.get("timstof", False)) for sp in qspecs.get(mid, []))
        ppm = 15.0 if is_tim else 10.0
        tol = float(nm_q) * ppm * 1e-6
        lo = int(np.searchsorted(coc_m, float(nm_q) - tol, side="left"))
        hi = int(np.searchsorted(coc_m, float(nm_q) + tol, side="right"))
        ex_iks = {smi_to_ik14.get(s, "") for s in pool_by_mid[mid]}
        ex_iks.discard("")
        idx = [i for i in range(lo, hi) if coc_ik[i] not in ex_iks]
        if len(idx) > int(max_win):
            idx.sort(key=lambda i: abs(float(coc_m[i]) - float(nm_q)))
            idx = idx[: int(max_win)]
        coc_idx_by_mid[mid] = idx
        for i in idx:
            uniq_coc.add(coc_smi[i])

    # Load cosmorin/casmi helpers + fast pool_fp.npy lookup + 4-core subprocess for misses
    n5 = _load_py_abs(n5_hits[0], "v24_cos_n5")
    casmi_code_dir = str(fpnet6_hits[0].parent.parent)
    for mk in [k for k in list(sys.modules.keys()) if k == "casmi" or k.startswith("casmi.")]:
        sys.modules.pop(mk, None)
    sys.path.insert(0, casmi_code_dir)
    from casmi import chem as chem_mod, fpnet6 as fpnet6_mod

    fp_bits_p = fp_bits_hits[0]
    v2_dir = fp_bits_p.parent
    fp_bits = np.load(fp_bits_p)
    nbits = int(len(fp_bits))

    all_need = sorted(set(ex_uniq) | uniq_coc)
    # 1. Fast lookup from precomputed pool_fp.npy via InChIKey-14 (avoids recomputing millions of known molecules!)
    fp_map: dict[str, np.ndarray] = {}
    try:
        pm_p, pfp_p = v2_dir / "pool_meta.parquet", v2_dir / "pool_fp.npy"
        if pm_p.is_file() and pfp_p.is_file():
            # Map only SMILES whose raw_ik14 is known
            need_ik = {}
            for s in ex_uniq:
                ik = smi_to_ik14.get(s)
                if ik:
                    need_ik.setdefault(ik, []).append(s)
            for idx_list in coc_idx_by_mid.values():
                for i in idx_list:
                    need_ik.setdefault(coc_ik[i], []).append(coc_smi[i])
            pm = pd.read_parquet(pm_p, columns=["ik14"])
            pm_iks = pm["ik14"].astype(str).to_numpy()
            hit_rows = [ri for ri, k in enumerate(pm_iks) if k in need_ik]
            if hit_rows:
                pfp = np.load(pfp_p, mmap_mode="r")
                for ri in hit_rows:
                    vec = np.asarray(pfp[ri], dtype=np.float32)
                    if len(vec) != nbits and len(vec) > int(fp_bits.max()):
                        vec = vec[fp_bits]
                    if len(vec) == nbits:
                        for s in need_ik.get(pm_iks[ri], ()):
                            if s not in fp_map:
                                fp_map[s] = vec
    except Exception:
        pass

    missing_smis = [s for s in all_need if s not in fp_map]
    t_fp = time.time()
    if missing_smis:
        fp_map.update(_v24_compute_fps_parallel(casmi_code_dir, str(fp_bits_p), missing_smis))
    fp_s = round(time.time() - t_fp, 1)

    # 2. Run DreamsFP-D3 Full v2 ONCE on GPU (exact match to Block 3!)
    import pathlib as _pl
    _orig_wp = getattr(_pl, "WindowsPath", None)
    _pl.WindowsPath = _pl.PosixPath
    d3_out: dict[str, dict[str, float]] = {}
    n_mols_inj = 0
    n_cands_inj = 0
    try:
        dm_mod = _load_py_abs(d3_pys[0], "v24_dreams_model")
        active_spec_df = test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))]
        s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(active_mids, active_spec_df, chem_mod, fpnet6_mod)
        with torch.inference_mode():
            d3_model = dm_mod.load_dreams_fp(str(d3_ckpts[0]), device=dev)
            def _run_d3(items):
                if not items:
                    return np.zeros((0, d3_model.nbits), np.float32)
                zs = []
                for b in range(0, len(items), 32):
                    z, _ = d3_model(*n5._collate_items(items[b:b + 32], dev, max_p=128))
                    zs.append(z.float().cpu().numpy())
                return np.concatenate(zs, 0)
            sz = _run_d3(s_items)
            mz_f = _run_d3(m_items)
            del d3_model
            n5._clear_cache(dev)

        for i, mid in enumerate(active_mids):
            ex_s = pool_by_mid[mid]
            a, b = s_spans[i]; ma, mb = m_spans[i]
            pz = []
            if b > a: pz.append(sz[a:b].mean(0))
            if mb > ma: pz.append(mz_f[ma:mb].mean(0))
            if not pz or not ex_s:
                continue
            mol_z = np.mean(pz, axis=0)
            p_prob = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
            p_sum = float(p_prob.sum())

            c_idx = coc_idx_by_mid.get(mid) or []
            c_smis = [coc_smi[j] for j in c_idx if coc_smi[j] in fp_map]
            # Deduplicate c_smis preserving order
            seen_c = set(ex_s)
            c_smis = [s for s in c_smis if not (s in seen_c or seen_c.add(s))]

            both = ex_s + c_smis
            cfp = np.zeros((len(both), nbits), dtype=np.float32)
            val_b = np.zeros(len(both), dtype=bool)
            for j, s in enumerate(both):
                v = fp_map.get(s)
                if v is not None:
                    cfp[j] = v
                    val_b[j] = True
            fz = cfp @ mol_z
            inter = cfp @ p_prob
            tan = inter / (cfp.sum(axis=1) + p_sum - inter + 1e-4)

            n_ex = len(ex_s)
            picked_pos: list[int] = []
            if c_smis and int(val_b[:n_ex].sum()) >= 2:
                ex_fz, ex_tn = fz[:n_ex][val_b[:n_ex]], tan[:n_ex][val_b[:n_ex]]
                mu_f, sd_f = float(np.mean(ex_fz)), max(1e-6, float(np.std(ex_fz)))
                mu_t, sd_t = float(np.mean(ex_tn)), max(1e-6, float(np.std(ex_tn)))
                ex_sc = 0.5 * (ex_fz - mu_f) / sd_f + 0.5 * (ex_tn - mu_t) / sd_t
                thr = float(np.percentile(ex_sc, float(pct_gate)))
                coc_sc = 0.5 * (fz[n_ex:] - mu_f) / sd_f + 0.5 * (tan[n_ex:] - mu_t) / sd_t
                ord_c = np.argsort(-coc_sc)
                for oi in ord_c[: int(max_k)]:
                    if val_b[n_ex + int(oi)] and float(coc_sc[int(oi)]) > thr:
                        picked_pos.append(n_ex + int(oi))

            if picked_pos:
                new_smis = [both[p] for p in picked_pos]
                pool_by_mid[mid] = ex_s + new_smis
                bpos_by_mid[mid] = np.concatenate([bpos_by_mid[mid], np.full(len(new_smis), 25.0, dtype=np.float64)])
                n_mols_inj += 1
                n_cands_inj += len(new_smis)

            keep_ix = list(range(n_ex)) + picked_pos
            fz_k = fz[keep_ix]; tan_k = tan[keep_ix]; val_k = val_b[keep_ix]
            sc_final = n5._zscore(0.50 * n5._zscore(fz_k, val_k) + 0.50 * n5._zscore(tan_k, val_k), val_k)
            d3_out[mid] = {both[p]: float(v) for p, v in zip(keep_ix, sc_final)}
    finally:
        if _orig_wp is not None:
            _pl.WindowsPath = _orig_wp

    info = {
        "n_mols_scanned": len(active_mids),
        "n_d3_mols": len(d3_out),
        "n_mols_injected": n_mols_inj,
        "n_cands_injected": n_cands_inj,
        "n_unique_coc_smis": len(uniq_coc),
        "n_fp_computed": len(missing_smis),
        "fp_s": fp_s,
        "total_s": round(time.time() - t0, 1),
    }
    return d3_out, info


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
    proc = subprocess.run([sys.executable, str(runner_p)], capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"v22_dag_runner failed rc={proc.returncode}: {proc.stderr[-500:]}")
    with open(out_p, "rb") as f:
        return pickle.load(f)


def _score_gen_v12_rrkm(
    pool_by_mid: dict[str, list[str]],
    qspecs: dict[str, list[dict]],
    device: torch.device,
    max_specs: int = 6,
    wall_budget_s: float = 2100.0,
) -> tuple[dict[str, dict[str, float]], dict]:
    """GOLD V22 Block 6: 100% Generative GenFwdDAG-V12 (v12a + v12c) + NeuralRRKM-V1."""
    t_start = time.time()
    v12_py = _find_inputs("ms_gen_fwd_dag_v12.py")
    v10_py = _find_inputs("v6_phys_kit.py")
    if not v12_py or not v10_py:
        return {}, {"err": "missing ms_gen_fwd_dag_v12.py or v6_phys_kit.py"}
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
    ck_specs = [(nm, p, is_r) for nm, p, is_r in ck_specs if p.is_file()]
    if not ck_specs:
        return {}, {"err": "no v12/rrkm checkpoints found"}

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
        return kit6.ADDUCTS_V4.index(a) if a in kit6.ADDUCTS_V4 else len(kit6.ADDUCTS_V4)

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
    per_model: dict[str, dict[str, dict[str, float]]] = {}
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

                H, a_val, g_mol, adj, atom_elem = model.encode_graphs(gb, edge_drop=0.0)
                sc_acc = np.zeros(B, dtype=np.float64)
                n_sp = 0
                for sp in sps:
                    mz = np.asarray(sp["mz"], dtype=np.float64)
                    it = np.asarray(sp["it"], dtype=np.float64)
                    prec = float(sp["prec"])
                    ad = str(sp.get("adduct") or "[M+H]+")
                    pol = 1 if sp.get("is_pos", True) else -1
                    ce = sp.get("ce")
                    ce_known = 1.0 if (ce is not None and math.isfinite(float(ce))) else 0.0
                    ce_ev = float(ce) if ce_known else 30.0
                    aid = _adduct_id(ad)
                    _, ca = v12.get_ion_channel_offsets_v12(ad, pol)
                    ch_act = torch.from_numpy(ca).to(device).unsqueeze(0).expand(B, -1)
                    t_aid = torch.full((B,), aid, dtype=torch.long, device=device)
                    t_ce = torch.full((B,), ce_ev, dtype=torch.float32, device=device)
                    t_cek = torch.full((B,), ce_known, dtype=torch.float32, device=device)
                    t_st = torch.zeros(B, dtype=torch.float32, device=device)
                    t_sp = torch.zeros(B, dtype=torch.float32, device=device)
                    t_pol = torch.full((B,), float(pol), dtype=torch.float32, device=device)
                    t_it = torch.full((B,), 1.0 if sp.get("is_tims", False) else 0.0, dtype=torch.float32, device=device)
                    t_pm = torch.full((B,), prec, dtype=torch.float32, device=device)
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
    return comp_out, per_model, info


def _v22_lookup_extra_priors(pool_p, annot_p, wanted: set[str]) -> dict[str, tuple]:
    if not wanted or not pool_p or not annot_p:
        return {}
    try:
        pp, ap = Path(str(pool_p)), Path(str(annot_p))
        if not (pp.is_file() and ap.is_file()):
            return {}
        cols = ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]
        pool = pd.read_parquet(pp, columns=["key"])
        mask = pool.key.isin(wanted).to_numpy()
        ix = np.flatnonzero(mask)
        nums = [np.load(ap.parent / ("pool_" + c + ".npy"), mmap_mode="r")[ix] for c in cols]
        res = dict(zip(pool.key[mask], zip(*nums)))
        lite = pd.read_parquet(ap, columns=["ik14", *cols])
        for key, *vals in lite[lite.ik14.isin(wanted)].itertuples(index=False, name=None):
            old = res.get(key, (0, 0, 0, 0, 0))
            res[key] = tuple(max(a, b) for a, b in zip(old[:3], vals[:3])) + (int(old[3]) | int(vals[3]), int(old[4]) | int(vals[4]))
        return res
    except Exception:
        return {}


def _v22_mol_props_cache(smis: list[str]) -> dict[str, tuple[str, str, float]]:
    """Return {smiles: (ik14, formula, exact_mass)} via RDKit."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    out: dict[str, tuple[str, str, float]] = {}
    for s in smis:
        if s in out:
            continue
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                out[s] = ("", "", float("nan"))
            else:
                ik = Chem.MolToInchiKey(m)[:14]
                fm = rdMolDescriptors.CalcMolFormula(m)
                mw = float(Descriptors.ExactMolWt(m))
                out[s] = (ik, fm, mw)
        except Exception:
            out[s] = ("", "", float("nan"))
    return out


def _load_py_abs(p: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _score_c0nn1e_np4ens(pool_by_mid: dict[str, list[str]], test_df: pd.DataFrame, dev: str) -> dict[str, dict[str, float]]:
    import pickle, subprocess
    ck_hits = _find_inputs("final_model.pt", must_contain="np4ens")
    if not ck_hits:
        return {}
    bundle_dir = str(ck_hits[0].parent)
    active_set = set(pool_by_mid.keys())
    sub_df = test_df[test_df["molecule_id"].astype(str).isin(active_set)]
    specs_by_mid: dict[str, list[dict]] = {}
    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        mz = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        if not keep.any():
            continue
        specs_by_mid.setdefault(mid, []).append(
            dict(
                mzs=mz[keep].tolist(),
                intensities=it[keep].tolist(),
                precursor_mz=float(r.precursor_mz),
                adduct=str(getattr(r, "adduct", "") or ""),
                ionization_mode=str(getattr(r, "ionization_mode", "") or ""),
                collision_energy=getattr(r, "collision_energy_ev", None),
            )
        )
    in_p = Path("/tmp/v21_np4_in.pkl")
    out_p = Path("/tmp/v21_np4_out.pkl")
    with open(in_p, "wb") as f:
        pickle.dump({"pool": pool_by_mid, "specs": specs_by_mid, "bundle": bundle_dir, "dev": dev}, f)
    runner_p = Path("/tmp/v21_np4_runner.py")
    runner_p.write_text(
        "import json, pickle, sys, numpy as np\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from pathlib import Path\n"
        "def _fp_one(args):\n"
        "    bundle, s, nb = args\n"
        "    if bundle not in sys.path: sys.path.insert(0, bundle)\n"
        "    from features import structure\n"
        "    try:\n"
        "        from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')\n"
        "        return s, structure(s, nb)[-1]\n"
        "    except Exception:\n"
        "        return s, None\n"
        "if __name__ == '__main__':\n"
        "    d = pickle.load(open('/tmp/v21_np4_in.pkl', 'rb'))\n"
        "    sys.path.insert(0, d['bundle'])\n"
        "    cfg = json.loads((Path(d['bundle']) / 'config.json').read_text())\n"
        "    nb = int(cfg['fp_bits'])\n"
        "    uniq = sorted({s for smis in d['pool'].values() for s in smis})\n"
        "    fp_cache = {}\n"
        "    if len(uniq) > 256:\n"
        "        with ProcessPoolExecutor(max_workers=4) as ex:\n"
        "            for s, fp in ex.map(_fp_one, [(d['bundle'], u, nb) for u in uniq], chunksize=64):\n"
        "                fp_cache[s] = fp\n"
        "    from inference import Scorer\n"
        "    sc = Scorer(d['bundle'], device=d['dev'])\n"
        "    sc.cache.update(fp_cache)\n"
        "    out = {}\n"
        "    for mid, smis in d['pool'].items():\n"
        "        sps = d['specs'].get(mid)\n"
        "        if not sps or not smis: continue\n"
        "        try:\n"
        "            vals = sc.score_candidates(sps, smis)\n"
        "            out[mid] = {s: (float(v) if np.isfinite(v) else float('nan')) for s, v in zip(smis, vals)}\n"
        "        except Exception:\n"
        "            continue\n"
        "    pickle.dump(out, open('/tmp/v21_np4_out.pkl', 'wb'))\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(runner_p)], capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"c0nn1e np4ens subprocess failed rc={proc.returncode}: {proc.stderr[-600:]}")
    with open(out_p, "rb") as f:
        return pickle.load(f)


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


def run_gold_v19_cell() -> dict:
    st = globals().get("_C2_E160_STATE") or {}
    is_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(st.get("_is_rerun", False))
    sub_p = ROOT_P / "submission.csv"
    pre_p = ROOT_P / "submission_pre_overlay.csv"
    bundle_name = str(globals().get("_V19_BUNDLE_FILENAME", "gold_v19_meta_bundle.json"))
    bundle_p = next(
        (p for p in (_find_inputs(bundle_name) + _find_inputs("gold_v19_meta_bundle.json") + [ROOT_P / bundle_name, Path("/kaggle/working") / bundle_name, Path("/tmp") / bundle_name]) if p.is_file()),
        None,
    )
    assert bundle_p is not None, "Missing gold_v19_meta_bundle.json!"
    bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
    boosters = _v19core.load_boosters_from_bundle(bundle)

    sub_df = pd.read_csv(sub_p)
    col = [c for c in sub_df.columns if c != "molecule_id"][0]
    sep = ";" if any(";" in str(v) for v in sub_df[col].head(20)) else " "
    pre_map = {}
    if pre_p.is_file():
        pre_df = pd.read_csv(pre_p)
        pcol = [c for c in pre_df.columns if c != "molecule_id"][0]
        pre_map = {str(m): [x for x in re.split("[; ]", str(v)) if x] for m, v in zip(pre_df["molecule_id"], pre_df[pcol])}

    all_cands_map = st.get("_all_cands_by_mid") or {}
    extras_map = st.get("_v18_extra_by_mid") or {}
    an2_map = st.get("_an2_chosen") or {}
    priors_map = dict(st.get("_priors") or {})
    neutral_masses = st.get("_neutral_masses") or {}
    pool_p_st = st.get("_pool_p")
    annot_p_st = st.get("_annot_p")
    lm_map = st.get("_lm") or {}
    qrows = st.get("_qrows") or {}
    top25_scored = st.get("_top25_by_mid") or {}
    v21_cfg = dict(globals().get("_V21_EXT_CFG") or {})
    v22_cfg = dict(globals().get("_V22_EXT_CFG") or {})

    # Active molecules = those scored by e160 (ALL test mols in rerun; ~12 smoke mols in commit!)
    active_mids = [str(m) for m in sub_df["molecule_id"].astype(str).tolist() if str(m) in top25_scored]
    if not active_mids:
        raise RuntimeError("No active molecules found in _C2_E160_STATE['_top25_by_mid']!")

    # Build unified candidate pool & base_pos (1..25 for B*, 25 for AN2 analog, 99 for ISDB extras)
    pool_by_mid: dict[str, list[str]] = {}
    bpos_by_mid: dict[str, np.ndarray] = {}
    n_an2_added = 0
    for mid in active_mids:
        base_l = list(all_cands_map.get(mid) or pre_map.get(mid) or top25_scored.get(mid) or [])[:25]
        seen = set(base_l)
        pool = list(base_l)
        bpos = list(range(1, len(base_l) + 1))
        if v22_cfg.get("include_an2", False) and mid in an2_map:
            try:
                _sa = str(an2_map[mid][1] or "").strip()
                if _sa and ";" not in _sa and _sa not in seen:
                    seen.add(_sa)
                    pool.append(_sa)
                    bpos.append(25)
                    n_an2_added += 1
            except Exception:
                pass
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

    # Optional GOLD V24 Stage 0: COCONUT Oct 2026 Sniper Recall Injection + precomputed DreamsFP-D3 Full v2!
    d3_precomputed: dict[str, dict[str, float]] = {}
    test_df_cached = None
    if v22_cfg.get("coconut_inject", False):
        t_coc = time.time()
        try:
            comp_p = Path(str(globals().get("COMP", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra")))
            test_pq = comp_p / "test.parquet"
            if not test_pq.is_file():
                test_pq = _find_inputs("test.parquet", must_contain="mass-spectra")[0]
            test_df_cached = pd.read_parquet(test_pq)
            d3_precomputed, coc_info = _v24_inject_coconut_2026(
                pool_by_mid,
                bpos_by_mid,
                qspecs,
                neutral_masses,
                test_df_cached,
                str(device),
                max_k=int(v22_cfg.get("coconut_max_k", 3)),
                pct_gate=float(v22_cfg.get("coconut_pct_gate", 75.0)),
                max_win=int(v22_cfg.get("coconut_max_win", 400)),
            )
            audit["blocks"]["v24_coconut"] = coc_info
            print(f"[GOLD-V24] Stage 0 COCONUT-2026-10 Sniper Recall: {coc_info}", flush=True)
        except Exception as e_coc:
            audit["blocks"]["v24_coconut"] = {"err": repr(e_coc)}
            if not is_rerun:
                raise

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

    # Block 3: cosmorin 8-Arch Neural Scorers (+ optional V21/V22/V23 DreamsFP-D3 & c0nn1e np4ens!)
    want_d3 = bool(v21_cfg.get("d3_hi", 0.0) or v21_cfg.get("d3_lo", 0.0) or v22_cfg.get("w_d3", 0.0) or ("dreamsfp_d3" in fam_spec))
    want_np4 = bool(v21_cfg.get("np4_hi", 0.0) or v21_cfg.get("np4_lo", 0.0))
    want_v12 = bool(v22_cfg.get("w_v12", 0.0) or ("gen_fwd_v12" in fam_spec))
    np4_out: dict[str, dict[str, float]] = {}
    v12_out: dict[str, dict[str, float]] = {}
    v12_by_model: dict[str, dict[str, dict[str, float]]] = {}
    if float(bundle.get("cos_fixed_w", 0.0)) != 0.0 or want_d3 or want_np4:
        t3 = time.time()
        test_df = test_df_cached
        try:
            if test_df is None:
                comp_p = Path(str(globals().get("COMP", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra")))
                test_pq = comp_p / "test.parquet"
                if not test_pq.is_file():
                    test_pq = _find_inputs("test.parquet", must_contain="mass-spectra")[0]
                test_df = pd.read_parquet(test_pq)
            if float(bundle.get("cos_fixed_w", 0.0)) != 0.0 or (want_d3 and not d3_precomputed):
                cos_out = _score_cosmorin_8arch(pool_by_mid, test_df, str(device), score_dreamsfp_d3=(want_d3 and not d3_precomputed))
                if d3_precomputed:
                    cos_out["dreamsfp_d3"] = d3_precomputed
                audit["blocks"]["cosmorin_8arch"] = {
                    "n_mols": {k: (len(v) if isinstance(v, dict) else v) for k, v in cos_out.items()},
                    "s": round(time.time() - t3, 1),
                }
                print(f"[GOLD-V19] Block 3 cosmorin 8-arch: fd2={len(cos_out['cos_fd2'])}, d3={len(cos_out.get('dreamsfp_d3', {}))} mols in {time.time()-t3:.1f}s", flush=True)
            elif d3_precomputed:
                cos_out["dreamsfp_d3"] = d3_precomputed
            if want_np4:
                t5 = time.time()
                try:
                    np4_out = _score_c0nn1e_np4ens(pool_by_mid, test_df, str(device))
                    audit["blocks"]["c0nn1e_np4ens"] = {"n_mols": len(np4_out), "s": round(time.time() - t5, 1)}
                    print(f"[GOLD-V19] Block 5 c0nn1e np4ens: {len(np4_out)} mols in {time.time()-t5:.1f}s", flush=True)
                except Exception as e5:
                    audit["blocks"]["c0nn1e_np4ens"] = {"err": repr(e5)}
                    if not is_rerun:
                        raise
            del test_df
            test_df_cached = None
            gc.collect()
        except Exception as e:
            audit["blocks"]["cosmorin_8arch"] = {"err": repr(e)}
            if not is_rerun:
                raise

    # Block 6: Optional GOLD V22/V23 GenFwdDAG-V12 (v12a + v12c) + NeuralRRKM-V1
    if want_v12:
        t6 = time.time()
        try:
            v12_out, v12_by_model, v12_info = _score_gen_v12_rrkm(
                pool_by_mid, qspecs, device,
                max_specs=int(v22_cfg.get("v12_max_specs", 6)),
                wall_budget_s=float(v22_cfg.get("v12_wall_budget_s", 2100.0)),
            )
            audit["blocks"]["gen_v12_rrkm"] = v12_info
            print(f"[GOLD-V22] Block 6 GenFwdDAG-V12+RRKM: {v12_info}", flush=True)
        except Exception as e6:
            audit["blocks"]["gen_v12_rrkm"] = {"err": repr(e6)}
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

    taut_k = _taut_key_fn()
    # Optional GOLD V22 exact molecular properties (ik14, formula, exact_mass) + full prior lookup for B*+AN2+ISDB!
    v22_mol_props: dict[str, tuple[str, str, float]] = {}
    if v22_cfg:
        t_v22p = time.time()
        v22_mol_props = _v22_mol_props_cache(uniq_smis)
        missing_ks = {v[0] for v in v22_mol_props.values() if v[0] and v[0] not in priors_map}
        if missing_ks:
            priors_map.update(_v22_lookup_extra_priors(pool_p_st, annot_p_st, missing_ks))
        audit["blocks"]["v22_props"] = {
            "n_smis": len(v22_mol_props),
            "n_priors_total": len(priors_map),
            "n_an2_added": n_an2_added,
            "s": round(time.time() - t_v22p, 1),
        }

    ranked_by_mid: dict[str, list[str]] = {}
    n_r1_swaps = 0
    n_isdb_top25 = 0
    n_isdb_r1 = 0
    n_docs_active = 0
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
            "v12a": _arr(v12_by_model.get("v12a", {}), mid, smis),
            "v12c": _arr(v12_by_model.get("v12c", {}), mid, smis),
            "rrkm": _arr(v12_by_model.get("rrkm", {}), mid, smis),
            "d3_v2": _arr(cos_out.get("dreamsfp_d3", {}), mid, smis),
        }
        for ck in _v19core.COS_COLS:
            sdict[ck] = _arr(cos_out[ck], mid, smis)

        preds = _v19core.score_group_with_bundle(bp, lib, sdict, bundle, boosters)
        if v22_cfg:
            # 1. Optional extra COS8 weight (0.15 + 0.07 = 0.22 exact CV optimum)
            cos_ex = float(v22_cfg.get("cos_extra_w", 0.0))
            if cos_ex != 0.0:
                preds = preds + cos_ex * _v19core.compute_cos8_composite(sdict, len(smis))
            # 2. Per-query z-score for bit-exact scale parity with zero-leak CV!
            zv = _v19core.zscore_vec(preds)
            # 3. Pure-physics exact mass score (exp(-0.5*(ppm/5)^2))
            nm_q = neutral_masses.get(mid)
            fms = []
            m_scores = np.full(len(smis), 0.5, dtype=np.float64)
            docs_arr = np.zeros(len(smis), dtype=np.float64)
            for j_s, s in enumerate(smis):
                ik, fm, mw = v22_mol_props.get(s, ("", "", float("nan")))
                fms.append(fm)
                if nm_q and math.isfinite(float(nm_q)) and float(nm_q) > 1.0 and math.isfinite(mw):
                    ppm = abs(mw - float(nm_q)) / float(nm_q) * 1e6
                    m_scores[j_s] = math.exp(-0.5 * (ppm / 5.0) ** 2)
                pr = priors_map.get(ik)
                if pr is not None:
                    lsid, lpmid, lotus, _npf, src = pr
                    cit = min(1.0, float(lpmid) / 3.0)
                    ori = min(1.0, math.log1p(max(0.0, float(lotus))) / 2.0)
                    ls = min(1.0, float(lsid) / 5.0)
                    brd = min(1.0, int(src).bit_count() / 4.0)
                    docs_arr[j_s] = 0.46 * cit + 0.31 * ori + 0.13 * ls + 0.10 * brd
            if float(docs_arr.max()) > 0.0:
                n_docs_active += 1
            # 4. Spectral probability-weighted Formula Consensus (ZERO popularity bias!)
            mx_z = float(np.nanmax(zv)) if len(zv) else 0.0
            sw = np.exp(np.clip(zv - mx_z, -20.0, 0.0))
            sw /= max(float(sw.sum()), 1e-12)
            fw_map: dict[str, float] = {}
            for fm, wi in zip(fms, sw):
                if fm:
                    fw_map[fm] = fw_map.get(fm, 0.0) + float(wi)
            sfc = np.array([fw_map.get(fm, 0.0) if fm else 0.0 for fm in fms], dtype=np.float64)

            w_docs_eff = (
                float(v22_cfg["w_docs_hi"])
                if (lib >= float(v22_cfg.get("docs_lib_thr", 0.55)))
                else float(v22_cfg["w_docs_lo"])
            ) if ("w_docs_hi" in v22_cfg and "w_docs_lo" in v22_cfg) else float(v22_cfg.get("w_docs", 0.0))
            preds = (
                zv
                + float(v22_cfg.get("w_mass", 0.0)) * _v19core.zscore_vec(m_scores)
                + float(v22_cfg.get("w_spec_fc", 0.0)) * _v19core.zscore_vec(sfc)
                + w_docs_eff * docs_arr
            )
            w_v12 = float(v22_cfg.get("w_v12", 0.0))
            if w_v12 != 0.0:
                a_v12 = _arr(v12_out, mid, smis)
                if np.isfinite(a_v12).sum() >= 2:
                    preds = preds + w_v12 * _v19core.zscore_vec(a_v12)
            w_d3 = float(v22_cfg.get("w_d3", 0.0))
            if w_d3 != 0.0:
                a_d3 = _arr(cos_out.get("dreamsfp_d3", {}), mid, smis)
                if np.isfinite(a_d3).sum() >= 2:
                    preds = preds + w_d3 * _v19core.zscore_vec(a_d3)
        elif v21_cfg:
            is_hi = (lib >= float(v21_cfg.get("lib_cut", 0.85)))
            w_d3 = float(v21_cfg.get("d3_hi", 0.0) if is_hi else v21_cfg.get("d3_lo", 0.0))
            w_np4 = float(v21_cfg.get("np4_hi", 0.0) if is_hi else v21_cfg.get("np4_lo", 0.0))
            if w_d3 != 0.0:
                a_d3 = _arr(cos_out.get("dreamsfp_d3", {}), mid, smis)
                if np.isfinite(a_d3).sum() >= 2:
                    preds = preds + w_d3 * _v19core.zscore_vec(a_d3)
            if w_np4 != 0.0:
                a_np4 = _arr(np4_out, mid, smis)
                if np.isfinite(a_np4).sum() >= 2:
                    preds = preds + w_np4 * _v19core.zscore_vec(a_np4)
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
        n_docs_active=n_docs_active,
        elapsed_s=round(time.time() - t0_v19, 1),
    )
    ap = ROOT_P / "gold_v19_audit.json"
    prev = json.loads(ap.read_text()) if ap.is_file() else {}
    prev["cell_40_v19"] = audit
    ap.write_text(json.dumps(prev, indent=2, default=str))
    print("[GOLD-V19] DONE:", json.dumps(audit, indent=2), flush=True)

    # Strict commit smoke assertions
    if not is_rerun:
        assert len(ranked_by_mid) == len(active_mids) and len(ranked_by_mid) >= 1
        if "dreams_gine" in fam_spec:
            assert audit["blocks"].get("dreams_gine", {}).get("n_mols", 0) >= 1, f"DreaMS-GINE failed: {audit}"
        if "fwd_alladd" in fam_spec:
            assert audit["blocks"].get("fwd_alladd", {}).get("n_mols", 0) >= 1, f"FwdMS2 failed: {audit}"
        if float(bundle.get("cos_fixed_w", 0.0)) != 0.0:
            cm = audit["blocks"].get("cosmorin_8arch", {}).get("n_mols", {})
            for _ck in _v19core.COS_COLS:
                assert cm.get(_ck, 0) >= 1, f"cosmorin {_ck} failed: {audit}"
        if want_d3:
            assert audit["blocks"].get("cosmorin_8arch", {}).get("n_mols", {}).get("dreamsfp_d3", 0) >= 1, f"dreamsfp_d3 failed: {audit}"
        if want_np4:
            assert audit["blocks"].get("c0nn1e_np4ens", {}).get("n_mols", 0) >= 1, f"c0nn1e_np4ens failed: {audit}"
        if want_v12:
            v12m = audit["blocks"].get("gen_v12_rrkm", {})
            assert v12m.get("n_comp_mols", 0) >= 1, f"gen_v12_rrkm failed: {audit}"
            for _vn in ("v12a", "v12c", "rrkm"):
                assert v12m.get("models", {}).get(_vn, {}).get("n_mols", 0) >= 1, f"gen_v12_rrkm {_vn} failed: {audit}"
        if v22_cfg and v22_cfg.get("coconut_inject", False):
            cm_coc = audit["blocks"].get("v24_coconut", {})
            assert cm_coc.get("n_mols_scanned", 0) >= 1 and cm_coc.get("n_d3_mols", 0) >= 1, f"V24 COCONUT failed: {audit}"
        if v22_cfg and max(float(v22_cfg.get("w_docs", 0.0)), float(v22_cfg.get("w_docs_hi", 0.0))) > 0.0:
            assert n_docs_active >= 1, f"V22/V23 raw_docs active on 0 mols! priors={len(priors_map)}"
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
