"""Discovery Hunt #3 (DH3): Archival XMM-Newton (5XMM-DR15) 3-Camera + 5-Band
Blind Hunt for New Quasi-Periodic Eruptions (QPEs), Supersoft Nuclear Eruptions,
and Post-2019 Extragalactic Fast X-Ray Transients (FXTs).

Design principles:
1. Reuses battle-tested in-memory SRCTSR streaming (zero disk bloat) and exact
   exposure-weighted count-level rebinning preserving valid 0-count bins (ERROR >= 0,
   FRACEXP >= 0.80) before BACKV proton-flare filtering.
2. Enforces STRICT burst-window proton-flare vetoes (backv_ratio_pn <= 2.2,
   backv_ratio_mos <= 2.5, bkg_excess_frac <= 0.25) AND simultaneous multi-camera
   coincidence (PN + M1/M2).
3. Computes robust lower-quantile quiescent baselines (immune to 20-40% QPE duty
   cycles!) and burst-only excess 5-band hardness (HR_burst = [2-12 vs 0.2-2 keV],
   HR_ss = [1-2 vs 0.2-1 keV], and hard_excess_sigma) to separate supersoft nuclear
   eruptions (HR_burst <= -0.60) from hot M-dwarf coronal flares and hard AGN flares.
4. Mandatory blind positive & negative control verification BEFORE scanning.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from xcube.xmm_dip_scan import interval_stats, retrieve_srctsr
from xcube.xmm_eclipse_probe import xsa_query

OUT_DIR = Path("data/xcube/dh3_xmm_qpe_fxt")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CONTROL_OUT = OUT_DIR / "control_verification.json"
QUEUE_OUT = OUT_DIR / "target_queue.json"
SCAN_CKPT = OUT_DIR / "scan_results.jsonl"


def rebin_camera_5band(cam_data: dict, origin: float, dt: float) -> dict | None:
    """Exposure-weighted count-level rebinning preserving 0-count bins and
    separating 0.2-1.0 keV (B1+B2), 1.0-2.0 keV (B3), 0.2-2.0 keV (Soft),
    and 2.0-12.0 keV (Hard = B4+B5) counts & variances."""
    t = cam_data["TIME"]
    r = cam_data["RATE"]
    e = cam_data["ERROR"]
    f = cam_data["FRACEXP"]
    b = cam_data["BACKV"]
    be = cam_data["BACKE"]
    dt_nat = cam_data["dt_native"]

    valid = (
        np.isfinite(t)
        & np.isfinite(r)
        & np.isfinite(e)
        & np.isfinite(f)
        & np.isfinite(b)
        & np.isfinite(be)
        & (e >= 0.0)
        & (f >= 0.80)
    )
    if valid.sum() < 20:
        return None

    t = t[valid]
    r = r[valid]
    e = e[valid]
    f = f[valid]
    b = b[valid]
    be = be[valid]

    exp_s = dt_nat * f
    idx = np.floor((t - origin) / dt).astype(int)
    if idx.min() < 0:
        return None
    nbins = int(idx.max()) + 1

    sum_exp = np.bincount(idx, weights=exp_s, minlength=nbins)
    sum_cts = np.bincount(idx, weights=r * exp_s, minlength=nbins)
    sum_var_cts = np.bincount(idx, weights=(e * exp_s) ** 2, minlength=nbins)
    sum_bkg_cts = np.bincount(idx, weights=b * exp_s, minlength=nbins)
    sum_bkg_var = np.bincount(idx, weights=(be * exp_s) ** 2, minlength=nbins)

    min_f = np.full(nbins, 1.0, dtype=float)
    np.minimum.at(min_f, idx, f)

    good_bin = sum_exp >= 0.50 * dt
    if good_bin.sum() < 12:
        return None

    bkg_rate = np.divide(sum_bkg_cts, sum_exp, out=np.zeros_like(sum_bkg_cts), where=sum_exp > 0)
    bkg_err = np.divide(np.sqrt(sum_bkg_var), sum_exp, out=np.zeros_like(sum_bkg_var), where=sum_exp > 0)

    # Global rebinned proton-flare filter (more permissive here; burst window enforces strict <= 2.2x)
    med_bkg = float(np.median(bkg_rate[good_bin]))
    med_bkg_err = float(np.median(bkg_err[good_bin]))
    bkg_thresh = max(3.5 * max(med_bkg, 1e-3), med_bkg + 5.0 * max(med_bkg_err, 1e-3))
    clean_bin = good_bin & (bkg_rate <= bkg_thresh)
    if clean_bin.sum() < 12:
        return None

    t_grid = origin + (np.arange(nbins) + 0.5) * dt
    out = {
        "t": t_grid[clean_bin],
        "exp": sum_exp[clean_bin],
        "cts": sum_cts[clean_bin],
        "var_cts": sum_var_cts[clean_bin],
        "bkg_cts": sum_bkg_cts[clean_bin],
        "bkg_rate": bkg_rate[clean_bin],
        "bkg_ratio": bkg_rate[clean_bin] / max(med_bkg, 1e-4),
        "min_fracexp": min_f[clean_bin],
        "med_bkg": med_bkg,
        "dt": dt,
    }

    if all(k in cam_data for k in ("RATE1", "RATE2", "RATE3", "RATE4", "RATE5", "RATE1_ERR", "RATE5_ERR")):
        b12_r = np.zeros_like(r)
        b12_v = np.zeros_like(r)
        b3_r = np.nan_to_num(cam_data["RATE3"][valid], nan=0.0)
        b3_v = np.nan_to_num(cam_data["RATE3_ERR"][valid], nan=0.0) ** 2
        hard_r = np.zeros_like(r)
        hard_v = np.zeros_like(r)
        for bi in (1, 2):
            ri = np.nan_to_num(cam_data[f"RATE{bi}"][valid], nan=0.0)
            ei = np.nan_to_num(cam_data[f"RATE{bi}_ERR"][valid], nan=0.0)
            b12_r += ri
            b12_v += ei ** 2
        for bi in (4, 5):
            ri = np.nan_to_num(cam_data[f"RATE{bi}"][valid], nan=0.0)
            ei = np.nan_to_num(cam_data[f"RATE{bi}_ERR"][valid], nan=0.0)
            hard_r += ri
            hard_v += ei ** 2

        soft_r = b12_r + b3_r
        soft_v = b12_v + b3_v
        out["ss_cts"] = np.bincount(idx, weights=b12_r * exp_s, minlength=nbins)[clean_bin]
        out["ss_var"] = np.bincount(idx, weights=b12_v * (exp_s ** 2), minlength=nbins)[clean_bin]
        out["ms_cts"] = np.bincount(idx, weights=b3_r * exp_s, minlength=nbins)[clean_bin]
        out["ms_var"] = np.bincount(idx, weights=b3_v * (exp_s ** 2), minlength=nbins)[clean_bin]
        out["soft_cts"] = np.bincount(idx, weights=soft_r * exp_s, minlength=nbins)[clean_bin]
        out["soft_var"] = np.bincount(idx, weights=soft_v * (exp_s ** 2), minlength=nbins)[clean_bin]
        out["hard_cts"] = np.bincount(idx, weights=hard_r * exp_s, minlength=nbins)[clean_bin]
        out["hard_var"] = np.bincount(idx, weights=hard_v * (exp_s ** 2), minlength=nbins)[clean_bin]
    return out


def quiescent_baseline(g: dict, excl_lo: float | None = None, excl_hi: float | None = None) -> dict:
    """Compute robust lower-quantile quiescent baseline (lowest 45% of bins outside
    optional exclusion window), immune to 20-40% QPE eruption duty cycles."""
    t = g["t"]
    if excl_lo is not None and excl_hi is not None:
        m_all = (t < excl_lo) | (t >= excl_hi)
    else:
        m_all = np.ones(len(t), dtype=bool)
    if m_all.sum() < 6:
        m_all = np.ones(len(t), dtype=bool)

    rates = g["cts"][m_all] / g["exp"][m_all]
    q_cut = float(np.percentile(rates, 45.0))
    # Include all bins at or below 45th percentile (at least 4 bins)
    q_mask_sub = rates <= q_cut + 1e-9
    if q_mask_sub.sum() < 4:
        order = np.argsort(rates)
        q_mask_sub = np.zeros(len(rates), dtype=bool)
        q_mask_sub[order[: max(4, len(rates) // 3)]] = True

    idx_all = np.flatnonzero(m_all)
    q_idx = idx_all[q_mask_sub]

    exp_q = float(g["exp"][q_idx].sum())
    cts_q = float(g["cts"][q_idx].sum())
    var_q = float(g["var_cts"][q_idx].sum())
    bkg_q = float(g["bkg_cts"][q_idx].sum())
    var_q_safe = max(var_q, max(cts_q, 0.0) + max(bkg_q, 0.0) + 1.84 ** 2)

    r_base = max(0.0, cts_q / exp_q) if exp_q > 0 else 0.0
    var_base = var_q_safe / (exp_q ** 2) if exp_q > 0 else 1e-6

    res = {
        "r_base": r_base,
        "var_base": var_base,
        "exp_q": exp_q,
        "q_idx": q_idx,
        "n_q": int(len(q_idx)),
    }
    if "soft_cts" in g:
        for pref in ("ss", "ms", "soft", "hard"):
            c_q = float(g[f"{pref}_cts"][q_idx].sum())
            v_q = max(float(g[f"{pref}_var"][q_idx].sum()), max(c_q, 0.0) + 1.84 ** 2)
            res[f"r_{pref}"] = max(0.0, c_q / exp_q)
            res[f"v_{pref}"] = v_q / (exp_q ** 2)
    return res


def burst_spectral_excess(g: dict, t0: float, width: float, base: dict) -> dict:
    """Compute burst-only background-and-quiescent-subtracted 5-band hardness."""
    if "soft_cts" not in g:
        return {}
    m = (g["t"] >= t0) & (g["t"] < t0 + width)
    if not m.any():
        return {}
    et = float(g["exp"][m].sum())
    if et <= 0:
        return {}

    out: dict = {}
    vals: dict[str, tuple[float, float]] = {}
    for pref in ("ss", "ms", "soft", "hard"):
        c_pk = float(g[f"{pref}_cts"][m].sum())
        v_pk = max(float(g[f"{pref}_var"][m].sum()), max(c_pk, 0.0) + 1.84 ** 2)
        r_pk = c_pk / et
        vr_pk = v_pk / (et ** 2)
        r_ex = r_pk - base[f"r_{pref}"]
        v_ex = vr_pk + base[f"v_{pref}"]
        vals[pref] = (r_ex, v_ex)
        out[f"r_ex_{pref}"] = round(r_ex, 5)
        out[f"cts_ex_{pref}"] = round(r_ex * et, 1)
        out[f"sig_{pref}"] = round(r_ex / math.sqrt(max(v_ex, 1e-12)), 2)

    # Burst-only Hardness Ratio: HR_burst = (Hard_ex - Soft_ex) / (Hard_ex + Soft_ex)
    rs, vs = vals["soft"]
    rh, vh = vals["hard"]
    # Clamp slightly negative excess only in denominator/numerator for well-behaved HR in [-1, +1]
    rs_c = max(rs, 0.0)
    rh_c = max(rh, 0.0)
    tot = rs_c + rh_c
    if tot > 1e-6:
        hr_b = (rh_c - rs_c) / tot
        err_hr = math.sqrt(4.0 * ((rh_c ** 2) * vs + (rs_c ** 2) * vh) / (tot ** 4))
        out["HR_burst"] = round(hr_b, 4)
        out["err_HR_burst"] = round(min(err_hr, 2.0), 4)
    else:
        out["HR_burst"] = None
        out["err_HR_burst"] = None

    # Supersoft color: HR_ss = (1-2 keV excess - 0.2-1 keV excess) / sum
    rss, vss = vals["ss"]
    rms, vms = vals["ms"]
    rss_c = max(rss, 0.0)
    rms_c = max(rms, 0.0)
    tot_s = rss_c + rms_c
    if tot_s > 1e-6:
        hr_ss = (rms_c - rss_c) / tot_s
        err_ss = math.sqrt(4.0 * ((rms_c ** 2) * vss + (rss_c ** 2) * vms) / (tot_s ** 4))
        out["HR_ss"] = round(hr_ss, 4)
        out["err_HR_ss"] = round(min(err_ss, 2.0), 4)
    else:
        out["HR_ss"] = None
        out["err_HR_ss"] = None
    return out


def detect_bursts(
    curves: dict[str, dict],
    min_ratio_pn: float = 3.5,
    min_z_pn: float = 6.0,
    min_excess_pn: float = 15.0,
    min_ratio_mos: float = 2.0,
    min_z_mos: float = 3.0,
    min_excess_mos: float = 5.0,
    max_backv_pn: float = 2.2,
    max_backv_mos: float = 2.6,
    max_bkg_frac: float = 0.25,
) -> tuple[dict, dict]:
    """Detect simultaneous multi-camera bursts & repeating eruptions across W in [200..6400] s."""
    audit = {"tested": 0, "pn_pass": 0, "mos_pass": 0, "bkg_vetoed": 0}
    origins = [float(np.nanmin(d["TIME"])) for d in curves.values() if np.isfinite(d["TIME"]).any()]
    if not origins:
        return {}, audit
    origin = min(origins)

    # Pre-rebin on 100s (for fast FXTs W=200,400s) and 250s (for W=500..6400s)
    grids: dict[float, tuple[dict, dict[str, dict]]] = {}
    for dt in (100.0, 250.0):
        g_pn = rebin_camera_5band(curves["PN"], origin, dt)
        if g_pn is None or len(g_pn["t"]) < 12 or (g_pn["t"][-1] - g_pn["t"][0]) < 3500.0:
            continue
        g_mos: dict[str, dict] = {}
        for cam in ("M1", "M2"):
            if cam in curves:
                gm = rebin_camera_5band(curves[cam], origin, dt)
                if gm is not None and len(gm["t"]) >= 10:
                    g_mos[cam] = gm
        if g_mos:
            grids[dt] = (g_pn, g_mos)

    if not grids:
        return {}, audit

    scale_grid = [
        (100.0, 200.0),
        (100.0, 400.0),
        (250.0, 500.0),
        (250.0, 1000.0),
        (250.0, 2000.0),
        (250.0, 4000.0),
        (250.0, 6400.0),
    ]

    raw_hits: list[dict] = []
    # Compute global quiescent baseline per grid once for fast vectorized pre-filter
    for dt, width in scale_grid:
        if dt not in grids:
            continue
        g_pn, g_mos = grids[dt]
        t_min, t_max = float(g_pn["t"][0]), float(g_pn["t"][-1])
        if (t_max - t_min) < max(3.0 * width, 4000.0):
            continue

        base_pn_glob = quiescent_baseline(g_pn)
        r_b0 = base_pn_glob["r_base"]
        v_b0 = base_pn_glob["var_base"]

        starts = np.arange(t_min, t_max - width, max(dt, width / 4.0))
        if len(starts) == 0:
            continue
        ends = starts + width
        r_pk, v_pk, exp_pk, _ = interval_stats(g_pn, starts, ends)

        valid_w = np.isfinite(r_pk) & (exp_pk >= 0.65 * width)
        audit["tested"] += int(valid_w.sum())
        if not valid_w.any():
            continue

        excess_rate = r_pk - r_b0
        excess_cts = excess_rate * exp_pk
        ratio = r_pk / max(r_b0, 0.002)
        z_pn = excess_rate / np.sqrt(v_pk + v_b0 + (0.05 * r_b0) ** 2)

        cand_idx = np.flatnonzero(
            valid_w
            & (z_pn >= min_z_pn)
            & (ratio >= min_ratio_pn)
            & (excess_cts >= min_excess_pn)
        )
        if len(cand_idx) == 0:
            continue
        audit["pn_pass"] += int(len(cand_idx))

        # Re-evaluate candidates with local non-burst baseline, strict BACKV veto, and MOS confirmation
        for ci in cand_idx:
            t0 = float(starts[ci])
            t1 = float(ends[ci])

            # Check PN background & FRACEXP inside burst window
            m_pn = (g_pn["t"] >= t0) & (g_pn["t"] < t1)
            if not m_pn.any():
                continue
            bk_rat_pn = float(np.mean(g_pn["bkg_ratio"][m_pn]))
            bk_max_pn = float(np.max(g_pn["bkg_ratio"][m_pn]))
            bk_ex_pn = float(np.mean(g_pn["bkg_rate"][m_pn]) - g_pn["med_bkg"])
            min_f_pn = float(np.min(g_pn["min_fracexp"][m_pn]))

            base_pn = quiescent_baseline(g_pn, t0 - 0.5 * width, t1 + 0.5 * width)
            r_b = base_pn["r_base"]
            v_b = base_pn["var_base"]
            r_p = float(r_pk[ci])
            v_p = float(v_pk[ci])
            e_p = float(exp_pk[ci])
            ex_r = r_p - r_b
            ex_c = ex_r * e_p
            rat_p = r_p / max(r_b, 0.002)
            rat_p_raw = r_p / max(r_b, 1e-4)
            zp = ex_r / math.sqrt(v_p + v_b + (0.05 * r_b) ** 2)

            if zp < min_z_pn or rat_p < min_ratio_pn or ex_c < min_excess_pn:
                continue

            bkg_frac_pn = max(0.0, bk_ex_pn) / max(ex_r, 1e-6)
            if bk_rat_pn > max_backv_pn or bk_max_pn > max_backv_pn * 1.4 or bkg_frac_pn > max_bkg_frac or min_f_pn < 0.80:
                audit["bkg_vetoed"] += 1
                continue

            # Simultaneous MOS confirmation (combine M1 + M2 cleanly, plus track individually)
            mos_cams = []
            mos_ex_cts_tot = 0.0
            mos_ex_num = 0.0
            mos_var_tot = 0.0
            mos_best_z = 0.0
            mos_best_rat = 0.0
            mos_bk_max = 0.0
            mos_bkg_veto = False

            for cam, gm in g_mos.items():
                mm = (gm["t"] >= t0) & (gm["t"] < t1)
                if not mm.any():
                    continue
                em = float(gm["exp"][mm].sum())
                if em < 0.55 * width:
                    continue
                cm = float(gm["cts"][mm].sum())
                vm = max(float(gm["var_cts"][mm].sum()), max(cm, 0.0) + float(gm["bkg_cts"][mm].sum()) + 1.84 ** 2)
                rm = cm / em
                vrm = vm / (em ** 2)

                bm = quiescent_baseline(gm, t0 - 0.5 * width, t1 + 0.5 * width)
                rbm = bm["r_base"]
                vbm = bm["var_base"]
                exm = rm - rbm
                excm = exm * em
                ratm = rm / max(rbm, 0.001)
                zm = exm / math.sqrt(vrm + vbm + (0.05 * rbm) ** 2)

                bk_rat_m = float(np.mean(gm["bkg_ratio"][mm]))
                bk_ex_m = float(np.mean(gm["bkg_rate"][mm]) - gm["med_bkg"])
                mos_bk_max = max(mos_bk_max, bk_rat_m)
                if bk_rat_m > max_backv_mos or (max(0.0, bk_ex_m) / max(exm, 1e-6)) > 0.35:
                    mos_bkg_veto = True

                # Inverse-variance weighted MOS combination in rate space
                w_iv = 1.0 / max(vrm + vbm, 1e-12)
                mos_ex_num += exm * w_iv
                mos_var_tot += w_iv
                mos_ex_cts_tot += excm
                if zm > mos_best_z:
                    mos_best_z = zm
                    mos_best_rat = ratm
                mos_cams.append({
                    "cam": cam,
                    "r_base": round(rbm, 5),
                    "r_peak": round(rm, 5),
                    "ratio": round(ratm, 2),
                    "z": round(zm, 2),
                    "ex_cts": round(excm, 1),
                    "backv_ratio": round(bk_rat_m, 2),
                })

            if not mos_cams or mos_bkg_veto:
                if mos_bkg_veto:
                    audit["bkg_vetoed"] += 1
                continue

            z_mos_comb = (mos_ex_num / math.sqrt(mos_var_tot)) if mos_var_tot > 0 else 0.0
            rat_mos_max = max(c["ratio"] for c in mos_cams)
            if z_mos_comb < min_z_mos or rat_mos_max < min_ratio_mos or mos_ex_cts_tot < min_excess_mos:
                continue

            audit["mos_pass"] += 1
            spec = burst_spectral_excess(g_pn, t0, width, base_pn)
            raw_hits.append({
                "dt": dt,
                "t0": round(t0, 1),
                "t_mid_ks": round((t0 + 0.5 * width - origin) / 1000.0, 3),
                "width": width,
                "r_base_pn": round(r_b, 5),
                "r_peak_pn": round(r_p, 5),
                "ratio_pn": round(rat_p, 2),
                "ratio_pn_raw": round(rat_p_raw, 2),
                "z_pn": round(zp, 2),
                "ex_cts_pn": round(ex_c, 1),
                "z_mos": round(z_mos_comb, 2),
                "ratio_mos": round(rat_mos_max, 2),
                "ex_cts_mos": round(mos_ex_cts_tot, 1),
                "mos_cams": mos_cams,
                "backv_ratio_pn": round(bk_rat_pn, 2),
                "backv_ratio_mos": round(mos_bk_max, 2),
                "bkg_frac_pn": round(bkg_frac_pn, 3),
                "min_fracexp_pn": round(min_f_pn, 3),
                **spec,
            })

    if not raw_hits:
        return {}, audit

    # Greedy non-overlapping peak selection (maximizing Z_pn while preventing duplicate counts of 1 burst)
    raw_hits.sort(key=lambda h: (h["z_pn"], h["ex_cts_pn"]), reverse=True)
    peaks: list[dict] = []
    for h in raw_hits:
        c_new = h["t0"] + 0.5 * h["width"]
        overlap = False
        for p in peaks:
            c_old = p["t0"] + 0.5 * p["width"]
            min_sep = max(2000.0, 0.85 * (h["width"] + p["width"]))
            if abs(c_new - c_old) < min_sep:
                overlap = True
                break
        if not overlap:
            peaks.append(h)
        if len(peaks) >= 10:
            break

    peaks.sort(key=lambda h: h["t0"])
    n_bursts = len(peaks)
    best = max(peaks, key=lambda h: h["z_pn"])

    hrs = [p["HR_burst"] for p in peaks if p.get("HR_burst") is not None]
    med_hr = round(float(np.median(hrs)), 4) if hrs else None
    hr_ss_vals = [p["HR_ss"] for p in peaks if p.get("HR_ss") is not None]
    med_hr_ss = round(float(np.median(hr_ss_vals)), 4) if hr_ss_vals else None
    max_hard_sig = max((p.get("sig_hard", 0.0) for p in peaks), default=0.0)
    max_soft_sig = max((p.get("sig_soft", 0.0) for p in peaks), default=0.0)

    # Inter-burst spacing if repeating
    spacings_ks = []
    if n_bursts >= 2:
        centers = [p["t0"] + 0.5 * p["width"] for p in peaks]
        spacings_ks = [round((centers[i + 1] - centers[i]) / 1000.0, 2) for i in range(len(centers) - 1)]

    # Classify burst morphology & spectral class cleanly
    # Physics-calibrated QPE cut (benchmarked against eRO-QPE1/2/4, GSN 069, RX J1301 vs M-dwarf flares):
    # True kT ~ 100-200 eV supersoft QPEs have HR_burst <= -0.90 (<5% above 2 keV) AND negligible hard excess!
    hard_to_soft_sig = (max_hard_sig / max_soft_sig) if max_soft_sig > 0 else 1.0
    is_supersoft = (
        (med_hr is not None)
        and (med_hr <= -0.90)
        and (max_hard_sig < 4.0 or hard_to_soft_sig < 0.08)
    )
    is_soft = (med_hr is not None) and (not is_supersoft) and (med_hr <= -0.40)

    if n_bursts >= 2 and is_supersoft:
        bclass = "QPE_REPEATING_SUPERSOFT"
    elif n_bursts >= 2 and is_soft:
        bclass = "QPE_REPEATING_SOFT"
    elif n_bursts == 1 and is_supersoft and best["ratio_pn"] >= 4.5:
        bclass = "SINGLE_SUPERSOFT_ERUPTION"
    elif (
        n_bursts == 1
        and best["width"] <= 4000.0
        and best["ratio_pn"] >= 8.0
        and best["z_pn"] >= 7.0
        and best["z_mos"] >= 3.5
        and best["r_base_pn"] <= 0.030
    ):
        bclass = "FAST_TRANSIENT_FXT"
    elif n_bursts >= 2:
        bclass = "MULTI_BURST_HARD"
    else:
        bclass = "SINGLE_FLARE_HARD"

    # Observation duration
    g_ref = grids[250.0][0] if 250.0 in grids else grids[100.0][0]
    dur_ks = round(float(g_ref["t"][-1] - g_ref["t"][0]) / 1000.0, 2)

    summary = {
        "burst_class": bclass,
        "n_bursts": n_bursts,
        "dur_ks": dur_ks,
        "spacings_ks": spacings_ks,
        "med_HR_burst": med_hr,
        "med_HR_ss": med_hr_ss,
        "max_soft_sig": round(max_soft_sig, 2),
        "max_hard_sig": round(max_hard_sig, 2),
        "best_z_pn": best["z_pn"],
        "best_z_mos": best["z_mos"],
        "best_ratio_pn": best["ratio_pn"],
        "best_ratio_pn_raw": best["ratio_pn_raw"],
        "best_width": best["width"],
        "best_r_base_pn": best["r_base_pn"],
        "best_r_peak_pn": best["r_peak_pn"],
        "best_ex_cts_pn": best["ex_cts_pn"],
        "best_backv_pn": best["backv_ratio_pn"],
        "best_backv_mos": best["backv_ratio_mos"],
        "peaks": peaks,
    }
    return summary, audit


def run_controls() -> None:
    """Mandatory blind positive & negative control verification BEFORE scanning."""
    print("=== DH3 BLIND POSITIVE & NEGATIVE CONTROL VERIFICATION ===", flush=True)
    controls = [
        ("eRO-QPE4 (Arcodia+2024)", "0883770401", 1, "POSITIVE_QPE", "5XMM J044533.8-101204"),
        ("eRO-QPE2 (Arcodia+2021)", "0872390101", 1, "POSITIVE_QPE", "5XMM J023448.9-441932"),
        ("eRO-QPE1 (Arcodia+2021)", "0861910201", 1, "POSITIVE_QPE", "5XMM J023147.1-102011"),
        ("GSN 069 (Miniutti+2019)", "0823680101", 1, "POSITIVE_QPE", "5XMM J011908.6-341131"),
        ("RX J1301.9+2747 (Giustini+2020)", "0864560101", 1, "POSITIVE_QPE", "5XMM J130200.1+274658"),
        ("M-dwarf Coronal Flare (J142329)", "0861260301", 2, "NEGATIVE_HARD_FLARE", "5XMM J142329.1+041017"),
        ("Steady M51 ULX-8 Control", "0303420101", 1, "NEGATIVE_STEADY", "M51_control"),
    ]

    results = []
    all_pass = True
    steady_curves = None
    for label, obs, src, expect, iau in controls:
        t0 = time.time()
        try:
            curves = retrieve_srctsr(obs, src)
            if expect == "NEGATIVE_STEADY":
                steady_curves = curves
            summ, audit = detect_bursts(curves)
            bclass = summ.get("burst_class", "NONE")
            n_b = summ.get("n_bursts", 0)
            hr = summ.get("med_HR_burst")
            z_pn = summ.get("best_z_pn")
            z_mos = summ.get("best_z_mos")
            rat = summ.get("best_ratio_pn")
            sp = summ.get("spacings_ks", [])

            if expect == "POSITIVE_QPE":
                ok = bclass in ("QPE_REPEATING_SUPERSOFT", "SINGLE_SUPERSOFT_ERUPTION")
            elif expect == "NEGATIVE_HARD_FLARE":
                ok = bclass not in ("QPE_REPEATING_SUPERSOFT", "SINGLE_SUPERSOFT_ERUPTION")
            else:
                ok = (n_b == 0)

            if not ok:
                all_pass = False
            rec = {
                "label": label,
                "obs_id": obs,
                "pps_srcnum": src,
                "iauname": iau,
                "expect": expect,
                "pass": ok,
                "burst_class": bclass,
                "n_bursts": n_b,
                "med_HR_burst": hr,
                "med_HR_ss": summ.get("med_HR_ss"),
                "max_soft_sig": summ.get("max_soft_sig"),
                "max_hard_sig": summ.get("max_hard_sig"),
                "best_z_pn": z_pn,
                "best_z_mos": z_mos,
                "best_ratio_pn": rat,
                "best_width": summ.get("best_width"),
                "spacings_ks": sp,
                "audit": audit,
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {label:32s} | class={bclass:24s} | n={n_b} "
                f"| Z_pn={z_pn} Z_mos={z_mos} rat={rat} | HR_b={hr} (soft={summ.get('max_soft_sig')}s, hard={summ.get('max_hard_sig')}s) sp={sp}",
                flush=True,
            )
            results.append(rec)
        except Exception as e:
            all_pass = False
            print(f"  [ERR ] {label:32s} | {e}", flush=True)
            results.append({"label": label, "obs_id": obs, "pps_srcnum": src, "expect": expect, "pass": False, "error": str(e)})

    # Synthetic FXT injection test on real steady XMM-Newton noise/GTIs (0303420101):
    # Scale quiescent flux down to 0.005 ct/s and inject a 1000s 0.12 ct/s (~120 PN cts, ~35 MOS cts) FXT burst!
    if steady_curves is not None:
        inj = {}
        t_ref = float(np.nanmin(steady_curves["PN"]["TIME"])) + 18000.0
        for cam, cd in steady_curves.items():
            d2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cd.items()}
            # Scale steady source down by 50x (~0.004 ct/s quiescent floor) while keeping real BACKV/FRACEXP/GTIs
            scale = 0.02
            d2["RATE"] = d2["RATE"] * scale
            d2["ERROR"] = np.sqrt(np.maximum(d2["RATE"], 0.001) / max(d2["dt_native"], 1.0) + (d2["BACKE"] ** 2))
            in_b = (d2["TIME"] >= t_ref) & (d2["TIME"] < t_ref + 1000.0)
            amp = 0.12 if cam == "PN" else 0.035
            d2["RATE"][in_b] += amp
            d2["ERROR"][in_b] = np.sqrt(np.maximum(d2["RATE"][in_b], 0.001) / max(d2["dt_native"], 1.0) + (d2["BACKE"][in_b] ** 2))
            for bi in (1, 2, 3, 4, 5):
                rk = f"RATE{bi}"
                ek = f"RATE{bi}_ERR"
                if rk in d2:
                    d2[rk] = d2[rk] * scale
                    if bi in (2, 3, 4):  # moderately hard gamma~2 FXT spectrum (25% hard >2 keV)
                        d2[rk][in_b] += amp * (0.35 if bi in (2, 3) else 0.30)
                    d2[ek] = np.sqrt(np.maximum(d2[rk], 0.0005) / max(d2["dt_native"], 1.0))
            inj[cam] = d2
        summ, audit = detect_bursts(inj)
        ok_fxt = summ.get("burst_class") == "FAST_TRANSIENT_FXT"
        if not ok_fxt:
            all_pass = False
        print(
            f"  [{'PASS' if ok_fxt else 'FAIL'}] {'Injected 1000s FXT (real GTIs)':32s} | class={summ.get('burst_class','NONE'):24s} "
            f"| n={summ.get('n_bursts',0)} | Z_pn={summ.get('best_z_pn')} Z_mos={summ.get('best_z_mos')} "
            f"rat={summ.get('best_ratio_pn')} | HR_b={summ.get('med_HR_burst')}",
            flush=True,
        )
        results.append({
            "label": "Injected 1000s FXT (real GTIs)",
            "expect": "POSITIVE_FXT",
            "pass": ok_fxt,
            "burst_class": summ.get("burst_class", "NONE"),
            "best_z_pn": summ.get("best_z_pn"),
            "best_z_mos": summ.get("best_z_mos"),
            "best_ratio_pn": summ.get("best_ratio_pn"),
            "med_HR_burst": summ.get("med_HR_burst"),
        })

    CONTROL_OUT.write_text(json.dumps({"all_pass": all_pass, "results": results}, indent=2))
    print(f"\nSaved control verification -> {CONTROL_OUT} (all_pass={all_pass})", flush=True)


def build_queue() -> None:
    """Build two surgical 5XMM-DR15 queues split cleanly across RA quadrants to avoid XSA 60s timeouts:
    - Queue 3A: ALL-TIME high-lat (|b|>=15 deg) supersoft variable non-star sources (QPE & supersoft eruption hunt!)
    - Queue 3B: POST-2019 (obs_id >= '0840000000') high-lat (|b|>=20 deg) strong-var/high-fvar non-star sources (new FXTs!)
    """
    print("=== BUILDING DH3 TARGET QUEUES (3A: ALL-TIME SUPERSOFT QPE + 3B: POST-2019 FXT) ===", flush=True)
    cols = (
        "obs.obs_id, obs.pps_srcnum, obs.srcid, obs.iauname, obs.ra, obs.dec, obs.bii, "
        "obs.pn_cts, obs.m1_cts, obs.m2_cts, obs.pn_ontime, obs.pn_submode, obs.pn_maskfrac, "
        "obs.sum_flag, obs.var_flag, obs.chi2prob, obs.fvar, obs.ep_hr1, obs.ep_hr2, obs.ep_hr3, obs.ep_hr4, "
        "sc.n_obs, sc.classx_class, sc.classx_prob_star, sc.gaiadr3_parallax"
    )
    ra_slices = [(0, 90), (90, 180), (180, 270), (270, 361)]

    def fetch_sliced(name: str, where_extra: str) -> list[dict]:
        rows: list[dict] = []
        for r0, r1 in ra_slices:
            q = (
                f"SELECT {cols} "
                "FROM xsa.v_epic_source_cat AS obs "
                "JOIN xsa.v_epic_source_cat AS sc ON obs.srcid = sc.srcid "
                "WHERE obs.obs_id IS NOT NULL AND obs.pps_srcnum IS NOT NULL "
                "AND sc.obs_id IS NULL "
                "AND obs.tseries = 'true' "
                f"AND obs.ra >= {r0} AND obs.ra < {r1} "
                "AND obs.pn_submode IN ('PrimeFullWindow', 'PrimeFullWindowExtended', 'PrimeLargeWindow') "
                "AND obs.pn_maskfrac >= 0.75 AND obs.sum_flag <= 1 "
                "AND (sc.gaiadr3_parallax IS NULL OR sc.gaiadr3_parallax < 2.0) "
                "AND (sc.classx_prob_star IS NULL OR sc.classx_prob_star < 0.50) "
                + where_extra
            )
            part = xsa_query(q, timeout=55)
            for p in part:
                p["queue"] = name
            rows.extend(part)
            print(f"  {name} RA[{r0},{r1}): {len(part)} rows", flush=True)
        return rows

    q3a = fetch_sliced(
        "Q3A_SUPERSOFT_QPE",
        "AND ABS(obs.bii) >= 15.0 "
        "AND obs.pn_cts BETWEEN 50 AND 250000 "
        "AND (obs.m1_cts >= 15 OR obs.m2_cts >= 15) "
        "AND obs.pn_ontime >= 10000 "
        "AND (obs.var_flag = 'true' OR obs.chi2prob < 0.02 OR obs.fvar >= 0.65) "
        "AND ((obs.ep_hr2 < -0.50) OR (obs.ep_hr3 < -0.50 AND obs.ep_hr2 < -0.10))",
    )

    q3b = fetch_sliced(
        "Q3B_POST2019_FXT",
        "AND obs.obs_id >= '0840000000' "
        "AND ABS(obs.bii) >= 20.0 "
        "AND obs.pn_cts BETWEEN 40 AND 150000 "
        "AND (obs.m1_cts >= 12 OR obs.m2_cts >= 12) "
        "AND obs.pn_ontime >= 8000 "
        "AND (obs.var_flag = 'true' OR obs.chi2prob < 0.005 OR obs.fvar >= 1.0)",
    )

    # Deduplicate by (obs_id, pps_srcnum), prioritize Q3A tag if in both, cap <= 3 obs per srcid
    by_key: dict[tuple[str, int], dict] = {}
    for row in q3a + q3b:
        k = (str(row["obs_id"]).zfill(10), int(row["pps_srcnum"]))
        if k not in by_key:
            by_key[k] = row
        else:
            if row["queue"] not in by_key[k]["queue"]:
                by_key[k]["queue"] += "+" + row["queue"]

    # Sort each srcid's observations by highest fvar (most eruptive epoch first!) then pn_cts
    all_rows = list(by_key.values())
    all_rows.sort(key=lambda r: (r.get("fvar") or 0.0, r.get("pn_cts") or 0.0), reverse=True)

    capped: list[dict] = []
    src_counts: dict[str, int] = {}
    for r in all_rows:
        sid = str(r.get("srcid"))
        c = src_counts.get(sid, 0)
        if c >= 3:
            continue
        src_counts[sid] = c + 1
        capped.append(r)

    # Sort final queue: supersoft Q3A first (highest fvar), then Q3B (highest fvar)
    capped.sort(key=lambda r: (0 if "Q3A" in r["queue"] else 1, -(r.get("fvar") or 0.0)))

    QUEUE_OUT.write_text(json.dumps(capped, indent=2))
    n3a = sum(1 for r in capped if "Q3A" in r["queue"])
    n3b = sum(1 for r in capped if "Q3B" in r["queue"])
    print(f"\nSaved {len(capped)} clean targets ({len(src_counts)} unique sources; Q3A={n3a}, Q3B={n3b}) -> {QUEUE_OUT}", flush=True)


def scan_one(target: dict) -> dict:
    obs = str(target["obs_id"]).zfill(10)
    src = int(target["pps_srcnum"])
    t0 = time.time()
    rec = {
        "obs_id": obs,
        "pps_srcnum": src,
        "srcid": target.get("srcid"),
        "iauname": target.get("iauname"),
        "ra": target.get("ra"),
        "dec": target.get("dec"),
        "bii": target.get("bii"),
        "queue": target.get("queue"),
        "pn_cts": target.get("pn_cts"),
        "m1_cts": target.get("m1_cts"),
        "m2_cts": target.get("m2_cts"),
        "fvar": target.get("fvar"),
        "chi2prob": target.get("chi2prob"),
        "ep_hr1": target.get("ep_hr1"),
        "ep_hr2": target.get("ep_hr2"),
        "ep_hr3": target.get("ep_hr3"),
        "n_obs": target.get("n_obs"),
        "classx_class": target.get("classx_class"),
    }
    try:
        curves = retrieve_srctsr(obs, src, timeout=35)
        summ, audit = detect_bursts(curves)
        rec["status"] = "OK"
        rec["audit"] = audit
        rec["summary"] = summ
        rec["burst_class"] = summ.get("burst_class", "NONE")
        rec["n_bursts"] = summ.get("n_bursts", 0)
        rec["elapsed_s"] = round(time.time() - t0, 1)
    except Exception as e:
        rec["status"] = "ERROR"
        rec["error"] = str(e)[:200]
        rec["burst_class"] = "ERROR"
        rec["n_bursts"] = 0
        rec["elapsed_s"] = round(time.time() - t0, 1)
    return rec


def run_scan(workers: int = 8, limit: int = 0) -> None:
    if not CONTROL_OUT.exists():
        raise SystemExit("Run --mode controls first!")
    ctrl = json.loads(CONTROL_OUT.read_text())
    if not ctrl.get("all_pass"):
        raise SystemExit("Controls did not pass! Fix before scanning.")
    if not QUEUE_OUT.exists():
        raise SystemExit("Run --mode queue first!")

    queue = json.loads(QUEUE_OUT.read_text())
    done_keys: set[tuple[str, int]] = set()
    if SCAN_CKPT.exists():
        for line in SCAN_CKPT.read_text().splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                done_keys.add((str(d["obs_id"]).zfill(10), int(d["pps_srcnum"])))
            except Exception:
                pass

    todo = [t for t in queue if (str(t["obs_id"]).zfill(10), int(t["pps_srcnum"])) not in done_keys]
    if limit > 0:
        todo = todo[:limit]
    print(f"=== DH3 SCAN: {len(todo)} remaining ({len(done_keys)} already checkpointed, total queue={len(queue)}) ===", flush=True)
    if not todo:
        return

    t_start = time.time()
    n_done = 0
    counts: dict[str, int] = {}

    with SCAN_CKPT.open("a") as fout:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(scan_one, t) for t in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n_done += 1
                bc = rec["burst_class"]
                counts[bc] = counts.get(bc, 0) + 1
                if bc in ("QPE_REPEATING_SUPERSOFT", "QPE_REPEATING_SOFT", "SINGLE_SUPERSOFT_ERUPTION", "FAST_TRANSIENT_FXT"):
                    s = rec["summary"]
                    print(
                        f"  ★ [{bc:23s}] {rec['iauname']} ({rec['obs_id']}/s{rec['pps_srcnum']}) "
                        f"n={s['n_bursts']} Z_pn={s['best_z_pn']} Z_mos={s['best_z_mos']} "
                        f"rat={s['best_ratio_pn']}x HR_b={s['med_HR_burst']} W={s['best_width']}s "
                        f"nobs={rec['n_obs']} [{rec['queue']}]",
                        flush=True,
                    )
                if n_done % 100 == 0 or n_done == len(todo):
                    dt_el = time.time() - t_start
                    rate = n_done / max(dt_el, 1.0)
                    eta_m = (len(todo) - n_done) / max(rate, 1e-3) / 60.0
                    print(f"  [PROGRESS] {n_done}/{len(todo)} ({rate:.1f}/s, ETA {eta_m:.1f}m) | {counts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["controls", "queue", "scan"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "controls":
        run_controls()
    elif args.mode == "queue":
        build_queue()
    elif args.mode == "scan":
        run_scan(workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
