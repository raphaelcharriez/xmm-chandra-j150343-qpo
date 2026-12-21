"""Discovery Hunt #3 (DH3) Stage 4: 7-Gate Adversarial Vetting, Same-CCD Sibling Control,
and 4-Panel Diagnostic Dossiers for 5XMM-DR15 QPE / Supersoft Eruption / Post-2019 FXT Hits.
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from xcube.xmm_dip_scan import retrieve_srctsr
from xcube.xmm_dip_vet import curl_get, query_gaia, query_ned, query_vizier, sep_arcsec
from xcube.xmm_eclipse_probe import xsa_query
from xcube.xmm_qpe_fxt_scan import OUT_DIR, SCAN_CKPT, quiescent_baseline, rebin_camera_5band

VET_OUT = OUT_DIR / "vetted_hits.json"
DOSSIER_DIR = OUT_DIR / "dossiers"
DOSSIER_DIR.mkdir(parents=True, exist_ok=True)

# Known published QPEs & nuclear supersoft repeaters (coordinates in deg) for clean positive-recovery tagging
KNOWN_QPES = [
    ("GSN 069", 19.7858, -34.1919),
    ("RX J1301.9+2747", 195.4996, 27.7828),
    ("eRO-QPE1", 37.9462, -10.3364),
    ("eRO-QPE2", 38.7037, -44.3256),
    ("eRO-QPE3", 39.8925, -5.6611),
    ("eRO-QPE4", 71.3908, -10.2011),
    ("XMMSL1 J0249", 42.3196, -4.2122),
    ("AT2019qiz", 71.6578, -10.2264),
    ("ZTF19acnskyy (Ansky)", 203.8588, 13.7995),
    ("AT2022upj", 5.9838, -14.4222),
    ("Swift J0230", 37.5713, 28.6014),
    ("2XMM J123103.2+110648", 187.7635, 11.1135),
]


def query_simbad_polite(ra: float, dec: float, radius_arcsec: float = 15.0) -> dict:
    """Fast SIMBAD query (CDS Strasbourg, 8s timeout)."""
    r_deg = radius_arcsec / 3600.0
    q = (
        "SELECT TOP 6 main_id, otype, ra, dec FROM basic "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},{r_deg:.6f}))=1"
    )
    url = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
    )
    ok, raw = curl_get(url, timeout=8)
    if not ok:
        return {"status": "ERROR", "rows": []}
    try:
        js = json.loads(raw.decode("utf-8", "replace"))
        cols = [m["name"] for m in js.get("metadata", [])]
        rows = [dict(zip(cols, r)) for r in js.get("data", [])]
        for r in rows:
            r["sep_arcsec"] = round(sep_arcsec(ra, dec, float(r["ra"]), float(r["dec"])), 2)
        rows.sort(key=lambda r: r["sep_arcsec"])
        return {"status": "OK", "n": len(rows), "rows": rows[:5]}
    except Exception:
        return {"status": "ERROR", "rows": []}


def check_known_qpe(ra: float, dec: float) -> str | None:
    for name, kra, kdec in KNOWN_QPES:
        if sep_arcsec(ra, dec, kra, kdec) < 30.0:
            return name
    return None


def check_gaia_star(gaia_rows: list[dict]) -> tuple[bool, str]:
    """Strict 3.5-sigma parallax or proper motion foreground star veto (< 6\", or < 25\" for high-PM >150 mas/yr stars like Wolf 359)."""
    for g in gaia_rows:
        sep = float(g.get("sep_arcsec") or 99.0)
        plx = g.get("parallax")
        eplx = g.get("parallax_error")
        pmra = g.get("pmra")
        epmra = g.get("pmra_error")
        pmdec = g.get("pmdec")
        epmdec = g.get("pmdec_error")
        gmag = g.get("phot_g_mean_mag")
        bprp = g.get("bp_rp")

        plx_snr = (float(plx) / float(eplx)) if (plx is not None and eplx and float(eplx) > 0) else 0.0
        pm = math.hypot(float(pmra or 0.0), float(pmdec or 0.0))
        pm_err = math.hypot(float(epmra or 99.0), float(epmdec or 99.0))
        pm_snr = (pm / pm_err) if pm_err > 0 else 0.0

        # Allow wider radius only if proper motion * 20 yr can bridge the epoch offset!
        max_sep = 6.0 if pm < 150.0 else min(30.0, 6.0 + (pm / 1000.0) * 20.0)
        if sep > max_sep:
            continue

        if plx_snr >= 3.5 or (pm >= 5.0 and pm_snr >= 3.5):
            return True, (
                f"sep={sep:.2f}\" G={gmag} BP-RP={bprp} "
                f"plx={plx} ({plx_snr:.1f}s) pm={pm:.1f} ({pm_snr:.1f}s)"
            )
    return False, ""


def classify_dh3_candidate(rec: dict, vet: dict) -> tuple[str, str]:
    """Ruthless adversarial classification separating KNOWN_QPE, KNOWN_STAR/CV/AGN,
    vs genuinely promising CANDIDATE_QPE / CANDIDATE_SUPERSOFT / CANDIDATE_FXT."""
    ra = float(rec["ra"])
    dec = float(rec["dec"])
    bclass = rec["burst_class"]

    # Gate 2: Known published QPE benchmark?
    kq = check_known_qpe(ra, dec)
    if kq:
        return "KNOWN_QPE_RECOVERY", f"Blindly recovered {kq}"

    # Gate 1: Gaia DR3 foreground star (< 6", >=3.5-sigma plx or pm>=5 & >=3.5-sigma)?
    is_star, star_note = check_gaia_star(vet.get("gaia", {}).get("rows", []))
    if is_star:
        return "VETO_GAIA_STAR", star_note

    # Gate 3: Known CV / XRB / Galactic star in VizieR CV or SIMBAD
    if vet.get("vizier_cv", {}).get("n", 0) > 0:
        return "VETO_KNOWN_CV", f"VizieR B/cb CV match ({vet['vizier_cv']['rows'][0]})"

    sim_rows = vet.get("simbad", {}).get("rows", [])
    known_gal_types = {
        "LMX", "HMX", "XB*", "CV*", "DN*", "No*", "AM*", "DQ*", "BY*", "RS*",
        "Fl*", "Er*", "Y*O", "TT*", "EB*", "Al*", "bL*", "WU*", "SB*", "PM*",
        "*", "WR*", "Be*", "Sy*", "Psr", "Cat", "WD*", "LM*", "V*", "Ro*", "Or*",
        "BD*", "SN*", "SNR", "HII", "GlC", "OpC", "PN", "C*", "S*", "RG*", "AB*",
    }
    known_blazar_qso = {"QSO", "BLL", "Bla", "Sy1", "AGN"}
    if sim_rows and float(sim_rows[0]["sep_arcsec"]) <= 8.0:
        s0 = sim_rows[0]
        ot = str(s0.get("otype") or "")
        sid = str(s0.get("main_id") or "")
        if ot in known_gal_types:
            return "VETO_SIMBAD_GALACTIC", f"{sid} ({ot}) at {s0['sep_arcsec']}\""
        if ot in known_blazar_qso and bclass != "QPE_REPEATING_SUPERSOFT":
            # Note: keep repeating supersoft even if SIMBAD calls a Sy1/NLS1/AGN — QPEs live in weak-AGN/Sy2/dwarf hosts!
            # Only veto QSO/Blazar for non-repeating bursts or hard FXTs.
            if ot in ("QSO", "BLL", "Bla") or bclass == "FAST_TRANSIENT_FXT":
                return "VETO_KNOWN_QSO_BLAZAR", f"{sid} ({ot}) at {s0['sep_arcsec']}\""

    # Gate 4: Milliquas QSO check (keep repeating supersoft for human review, veto hard/single FXT on bright QSO)
    mq_rows = vet.get("vizier_mq", {}).get("rows", [])
    mq_note = ""
    if mq_rows:
        m0 = mq_rows[0]
        mtype = str(m0.get("Type") or m0.get("Cl") or "")
        mz = str(m0.get("z") or "")
        mq_note = f"MQ={m0.get('Name','')}({mtype},z={mz})"
        if bclass == "FAST_TRANSIENT_FXT" and ("Q" in mtype or "B" in mtype):
            return "VETO_MILLIQUAS_QSO", mq_note

    # Check NED host galaxy
    ned_rows = vet.get("ned", {}).get("rows", [])
    ned_note = ""
    if ned_rows:
        n0 = ned_rows[0]
        ned_note = f"NED={n0.get('Object Name','')}({n0.get('Type','')},z={n0.get('Redshift','')},sep={n0.get('Separation','')}\')"

    # CatWISE W1-W2 check for dusty AGN
    cw_rows = vet.get("vizier_catwise", {}).get("rows", [])
    cw_note = ""
    if cw_rows:
        try:
            w1 = float(cw_rows[0].get("W1mproPM") or cw_rows[0].get("W1mag") or "nan")
            w2 = float(cw_rows[0].get("W2mproPM") or cw_rows[0].get("W2mag") or "nan")
            if math.isfinite(w1) and math.isfinite(w2):
                cw_note = f"W1={w1:.2f},W1-W2={w1-w2:.2f}"
        except Exception:
            pass

    notes = "; ".join(x for x in [ned_note, mq_note, cw_note] if x) or "Blank sky / faint host"
    if bclass == "QPE_REPEATING_SUPERSOFT":
        return "CANDIDATE_QPE_TIER1", notes
    if bclass == "SINGLE_SUPERSOFT_ERUPTION":
        return "CANDIDATE_SUPERSOFT_TIER1", notes
    if bclass == "FAST_TRANSIENT_FXT":
        return "CANDIDATE_FXT_TIER1", notes
    return "CANDIDATE_SOFT_TIER2", notes


def check_same_ccd_siblings(obs_id: str, pps_srcnum: int, t0: float, width: float) -> list[dict]:
    """Gate 6: Check brightest same-observation siblings during [t0, t0+width] to veto
    unflagged global soft proton flares."""
    try:
        rows = xsa_query(
            f"SELECT TOP 4 obs_id, pps_srcnum, iauname, pn_cts FROM xsa.v_epic_source_cat "
            f"WHERE obs_id = '{obs_id}' AND pps_srcnum IS NOT NULL AND pps_srcnum <> {pps_srcnum} "
            f"AND tseries = 'true' AND pn_cts >= 200 ORDER BY pn_cts DESC",
            timeout=25,
        )
    except Exception:
        return []

    sib_out = []
    for r in rows[:2]:
        try:
            sc = retrieve_srctsr(obs_id, int(r["pps_srcnum"]), timeout=25)
            t_min = float(np.nanmin(sc["PN"]["TIME"]))
            gp = rebin_camera_5band(sc["PN"], t_min, 250.0)
            if gp is None:
                continue
            m = (gp["t"] >= t0) & (gp["t"] < t0 + width)
            if not m.any():
                continue
            et = float(gp["exp"][m].sum())
            ct = float(gp["cts"][m].sum())
            vt = max(float(gp["var_cts"][m].sum()), max(ct, 0.0) + 1.84 ** 2)
            r_in = ct / et
            v_in = vt / (et ** 2)
            base = quiescent_baseline(gp, t0 - 0.5 * width, t0 + 1.5 * width)
            r_b = base["r_base"]
            v_b = base["var_base"]
            z = (r_in - r_b) / math.sqrt(v_in + v_b + (0.05 * r_b) ** 2)
            rat = r_in / max(r_b, 1e-4)
            sib_out.append({
                "pps_srcnum": int(r["pps_srcnum"]),
                "iauname": r["iauname"],
                "r_base": round(r_b, 4),
                "r_in": round(r_in, 4),
                "ratio": round(rat, 2),
                "z": round(z, 2),
                "t": gp["t"],
                "rate": gp["cts"] / gp["exp"],
            })
        except Exception:
            continue
    return sib_out


def fetch_legacy_cutout(ra: float, dec: float) -> Image.Image | None:
    for layer in ("ls-dr10", "ls-dr9", "sdss"):
        url = (
            f"https://www.legacysurvey.org/viewer/jpeg-cutout?"
            f"ra={ra:.6f}&dec={dec:.6f}&size=200&layer={layer}&pixscale=0.30"
        )
        ok, raw = curl_get(url, timeout=18)
        if ok and len(raw) > 2500:
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if np.std(np.asarray(img)) > 5.0:
                    return img
            except Exception:
                pass
    return None


def make_dossier_png(rec: dict, verdict: str, note: str, siblings: list[dict], out_path: Path) -> None:
    """Create 4-panel publication-grade diagnostic plot for visual inspection."""
    obs = rec["obs_id"]
    src = int(rec["pps_srcnum"])
    summ = rec["summary"]
    peaks = summ["peaks"]
    best = max(peaks, key=lambda p: p["z_pn"])

    curves = retrieve_srctsr(obs, src, timeout=35)
    origin = min(float(np.nanmin(d["TIME"])) for d in curves.values() if np.isfinite(d["TIME"]).any())
    dt = 250.0 if best["width"] >= 500.0 else 100.0
    g_pn = rebin_camera_5band(curves["PN"], origin, dt)
    g_m1 = rebin_camera_5band(curves["M1"], origin, dt) if "M1" in curves else None
    g_m2 = rebin_camera_5band(curves["M2"], origin, dt) if "M2" in curves else None

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=140)
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel 1: 3-Camera Broadband Light Curve
    if g_pn is not None:
        t_ks = (g_pn["t"] - origin) / 1000.0
        r_pn = g_pn["cts"] / g_pn["exp"]
        e_pn = np.sqrt(np.maximum(g_pn["var_cts"], np.maximum(g_pn["cts"], 0) + 1.84 ** 2)) / g_pn["exp"]
        ax1.errorbar(t_ks, r_pn, yerr=e_pn, fmt="o-", ms=3, lw=1.0, color="#1f77b4", label="EPIC-pn (0.2-12 keV)")
    for gm, col, lab in ((g_m1, "#ff7f0e", "MOS1"), (g_m2, "#2ca02c", "MOS2")):
        if gm is not None:
            tm = (gm["t"] - origin) / 1000.0
            rm = gm["cts"] / gm["exp"]
            em = np.sqrt(np.maximum(gm["var_cts"], np.maximum(gm["cts"], 0) + 1.84 ** 2)) / gm["exp"]
            ax1.errorbar(tm, rm, yerr=em, fmt="s-", ms=2.5, lw=0.8, alpha=0.85, color=col, label=lab)
    for p in peaks:
        ax1.axvspan((p["t0"] - origin) / 1000.0, (p["t0"] + p["width"] - origin) / 1000.0, color="gold", alpha=0.28)
    ax1.axhline(best["r_base_pn"], color="gray", ls="--", lw=0.9, label=f"PN base={best['r_base_pn']:.4f}")
    ax1.set_title(f"1. 3-Camera Light Curve (dt={int(dt)}s, n_bursts={summ['n_bursts']})", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Time since obs start (ks)")
    ax1.set_ylabel("Count rate (ct/s)")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.25)

    # Panel 2: 5-Band Spectral Decomposition (Supersoft 0.2-1 vs 1-2 vs Hard 2-12 keV)
    if g_pn is not None and "ss_cts" in g_pn:
        t_ks = (g_pn["t"] - origin) / 1000.0
        for key, col, lab in (
            ("ss", "#0066cc", "0.2-1.0 keV (Supersoft)"),
            ("ms", "#00aa88", "1.0-2.0 keV (Mid-Soft)"),
            ("hard", "#cc2222", "2.0-12.0 keV (Hard)"),
        ):
            rr = g_pn[f"{key}_cts"] / g_pn["exp"]
            ee = np.sqrt(np.maximum(g_pn[f"{key}_var"], np.maximum(g_pn[f"{key}_cts"], 0) + 1.84 ** 2)) / g_pn["exp"]
            ax2.errorbar(t_ks, rr, yerr=ee, fmt="o-", ms=2.8, lw=1.0, color=col, label=lab, alpha=0.9)
        for p in peaks:
            ax2.axvspan((p["t0"] - origin) / 1000.0, (p["t0"] + p["width"] - origin) / 1000.0, color="gold", alpha=0.22)
    ax2.set_title(
        f"2. EPIC-pn Energy Bands | HR_burst={summ['med_HR_burst']} (soft={summ['max_soft_sig']}s, hard={summ['max_hard_sig']}s)",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_xlabel("Time since obs start (ks)")
    ax2.set_ylabel("PN band rate (ct/s)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(alpha=0.25)

    # Panel 3: Background BACKV + Same-CCD Sibling Control
    if g_pn is not None:
        t_ks = (g_pn["t"] - origin) / 1000.0
        ax3.plot(t_ks, g_pn["bkg_ratio"], "-", color="#666666", lw=1.1, label="PN BACKV / median")
        ax3.axhline(2.2, color="red", ls=":", lw=0.9, label="Veto thresh (2.2x)")
    for idx, sb in enumerate(siblings):
        ts = (sb["t"] - origin) / 1000.0
        norm = max(sb["r_base"], 1e-3)
        ax3.plot(
            ts,
            sb["rate"] / norm,
            "-",
            lw=1.0,
            alpha=0.85,
            label=f"Sibling s{sb['pps_srcnum']} (in/base={sb['ratio']}x, Z={sb['z']})",
        )
    for p in peaks:
        ax3.axvspan((p["t0"] - origin) / 1000.0, (p["t0"] + p["width"] - origin) / 1000.0, color="gold", alpha=0.25)
    ax3.set_title("3. Background BACKV & Same-Obs Sibling Controls", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Time since obs start (ks)")
    ax3.set_ylabel("Relative rate (normalized to median)")
    ax3.set_ylim(bottom=0)
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(alpha=0.25)

    # Panel 4: Optical Cutout (60" x 60")
    img = fetch_legacy_cutout(float(rec["ra"]), float(rec["dec"]))
    if img is not None:
        ax4.imshow(img, extent=[-30, 30, -30, 30])
        circ = plt.Circle((0, 0), 3.0, color="cyan", fill=False, lw=1.5)
        ax4.add_patch(circ)
        ax4.set_xlabel("Delta RA (arcsec)")
        ax4.set_ylabel("Delta Dec (arcsec)")
    else:
        ax4.text(0.5, 0.5, "No Legacy DR10 / SDSS cutout\n(check DSS/Pan-STARRS)", ha="center", va="center")
    ax4.set_title(f"4. Optical Cutout (60\"x60\", r=3\" XMM circle)", fontsize=10, fontweight="bold")

    fig.suptitle(
        f"[{verdict}] {rec['iauname']} | obs={obs}/s{src} | {rec['burst_class']} "
        f"| Z_pn={summ['best_z_pn']} Z_mos={summ['best_z_mos']} rat={summ['best_ratio_pn']}x "
        f"W={summ['best_width']}s | {note[:95]}",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def vet_one(rec: dict) -> dict:
    """Fast short-circuit 7-gate vetting for one candidate (no matplotlib here — plots run sequentially on main thread)."""
    ra, dec = float(rec["ra"]), float(rec["dec"])
    kq = check_known_qpe(ra, dec)
    if kq:
        return {**rec, "verdict": "KNOWN_QPE_RECOVERY", "note": f"Blindly recovered {kq}", "siblings": [], "vet": {}}

    # Gate 1 FIRST (0.4s): Gaia DR3 star veto (25" search catches high-PM stars like Wolf 359!)
    gaia = query_gaia(ra, dec, radius_arcsec=25.0)
    is_star, star_note = check_gaia_star(gaia.get("rows", []))
    if is_star:
        return {**rec, "verdict": "VETO_GAIA_STAR", "note": star_note, "siblings": [], "vet": {"gaia": gaia}}

    # Only non-star survivors hit VizieR + NED + SIMBAD!
    vet = {
        "gaia": gaia,
        "vizier_cv": query_vizier("B/cb", ra, dec, radius_arcsec=15.0),
        "vizier_mq": query_vizier("VII/294", ra, dec, radius_arcsec=12.0),
        "vizier_hecate": query_vizier("J/MNRAS/506/1896/hecate", ra, dec, radius_arcsec=45.0),
        "vizier_catwise": query_vizier("II/365/catwise", ra, dec, radius_arcsec=8.0),
        "ned": query_ned(ra, dec, radius_arcmin=0.25),
        "simbad": query_simbad_polite(ra, dec, radius_arcsec=15.0),
    }
    verdict, note = classify_dh3_candidate(rec, vet)

    siblings_meta = []
    if verdict.startswith("CANDIDATE_"):
        best = max(rec["summary"]["peaks"], key=lambda p: p["z_pn"])
        sibs = check_same_ccd_siblings(rec["obs_id"], int(rec["pps_srcnum"]), best["t0"], best["width"])
        siblings_meta = [{k: v for k, v in sb.items() if k not in ("t", "rate")} for sb in sibs]
        if any(sb["ratio"] >= 2.0 and sb["z"] >= 3.5 for sb in sibs):
            verdict = "VETO_SIBLING_PROTON_FLARE"
            note = f"Sibling jumped: {siblings_meta}"

    return {**rec, "verdict": verdict, "note": note, "siblings": siblings_meta, "vet": vet}


def main() -> None:
    if not SCAN_CKPT.exists():
        raise SystemExit(f"Missing {SCAN_CKPT}")

    rows = []
    for line in SCAN_CKPT.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        bc = d.get("burst_class", "NONE")
        s = d.get("summary") or {}
        if bc in ("QPE_REPEATING_SUPERSOFT", "SINGLE_SUPERSOFT_ERUPTION", "FAST_TRANSIENT_FXT"):
            rows.append(d)
        elif bc == "QPE_REPEATING_SOFT" and (s.get("med_HR_burst") or 0.0) <= -0.75 and (s.get("best_ratio_pn") or 0.0) >= 5.0:
            rows.append(d)

    # Deduplicate by iauname, keeping priority class & highest Z_pn
    prio = {
        "QPE_REPEATING_SUPERSOFT": 0,
        "SINGLE_SUPERSOFT_ERUPTION": 1,
        "FAST_TRANSIENT_FXT": 2,
        "QPE_REPEATING_SOFT": 3,
    }
    rows.sort(key=lambda r: (prio.get(r["burst_class"], 9), -(r["summary"]["best_z_pn"])))
    dedup: dict[str, dict] = {}
    for r in rows:
        key = r.get("iauname") or f"{r['obs_id']}_s{r['pps_srcnum']}"
        if key not in dedup:
            dedup[key] = r
    targets = list(dedup.values())

    print(f"=== DH3 FAST PARALLEL 7-GATE VETTING: {len(targets)} unique burst candidates ===", flush=True)
    vetted_map: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(vet_one, rec): idx for idx, rec in enumerate(targets)}
        done = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            res = fut.result()
            vetted_map[idx] = res
            done += 1
            if res["verdict"].startswith("CANDIDATE_") or res["verdict"] == "KNOWN_QPE_RECOVERY" or done % 25 == 0 or done == len(targets):
                s = res["summary"]
                print(
                    f"  [{done:3d}/{len(targets)}] {res['verdict']:26s} | {res['iauname']:22s} ({res['obs_id']}/s{res['pps_srcnum']}) "
                    f"| {res['burst_class']:23s} n={s['n_bursts']} Z={s['best_z_pn']}/{s['best_z_mos']} "
                    f"rat={s['best_ratio_pn']}x HR={s['med_HR_burst']} | {res['note'][:75]}",
                    flush=True,
                )

    vetted = [vetted_map[i] for i in range(len(targets))]

    # Generate 4-panel diagnostic PNGs sequentially on main thread for all CANDIDATE_* survivors!
    survivors = [v for v in vetted if v["verdict"].startswith("CANDIDATE_")]
    print(f"\nGenerating 4-panel diagnostic PNGs for {len(survivors)} CANDIDATE_* survivors...", flush=True)
    for v in survivors:
        safe_name = (v["iauname"] or v["obs_id"]).replace(" ", "_").replace("+", "p").replace("-", "m")
        png_path = DOSSIER_DIR / f"{v['verdict']}_{safe_name}_{v['obs_id']}_s{v['pps_srcnum']}.png"
        try:
            best = max(v["summary"]["peaks"], key=lambda p: p["z_pn"])
            sibs = check_same_ccd_siblings(v["obs_id"], int(v["pps_srcnum"]), best["t0"], best["width"])
            make_dossier_png(v, v["verdict"], v["note"], sibs, png_path)
            v["dossier"] = str(png_path)
            print(f"  [PNG] {png_path.name}", flush=True)
        except Exception as e:
            v["dossier"] = f"PLOT_ERR: {e}"

    VET_OUT.write_text(json.dumps(vetted, indent=2))
    vc: dict[str, int] = {}
    for v in vetted:
        vc[v["verdict"]] = vc.get(v["verdict"], 0) + 1
    print(f"\nSaved {len(vetted)} vetted records -> {VET_OUT}", flush=True)
    print("Verdict summary:", vc, flush=True)


if __name__ == "__main__":
    main()
