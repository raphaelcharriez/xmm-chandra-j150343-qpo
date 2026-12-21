# A 13-Year Multi-Mission Extragalactic X-Ray Quasi-Periodic Oscillation in 5XMM J150343.9-025205 / 2CXO J150343.8-025205

Reproducible analysis code, blind control verification, 10,000-trial Timmer–König red-noise Monte Carlo outputs, *XMM-Newton* + *Chandra* verification data, and RNAAS manuscript package for:

> **R. Charriez (2026)**, *"A 13-Year Multi-Mission Extragalactic X-Ray Quasi-Periodic Oscillation in 5XMM J150343.9-025205 / 2CXO J150343.8-025205"*

## Key Discovery Highlights
- **Source:** `5XMM J150343.9-025205` / `2CXO J150343.8-025205` (`RA = 225.93273°`, `Dec = -2.86815°`), serendipitously located `5.9'` off-axis in the `RXC J1504.1-0248` field.
- **Extragalactic Host:** Resolved `SDSS class=3` / DESI Legacy DR8 `REX` galaxy (`SDSS 1237655497600402092`, `p_star = 0.019`, `r = 20.35`, `u-g = +1.35`, `g-r = +0.86`, `z_phot = 0.395 ± 0.087`, `L_X ≈ 2×10^43 erg/s`), localized to **`0.34"`** in deep *Chandra* `ObsID 17670` (`P_chance ≈ 2.1×10^-4`).
- **13-Year *XMM-Newton* 3-Camera Persistence (2007, 2019, 2020; `274 ks`):**
  - Individual `EPIC-pn` epochs peak at `18.73 ± 1.86 ks` (`Δχ²=30.1`), `17.43 ± 0.35 ks` (`Δχ²=30.5`), and `18.46 ± 0.50 ks` (`Δχ²=31.3`; combined `Δχ² = 91.9`).
  - Three-epoch incoherent Lomb–Scargle sum peaks at **`P = 17.95 ks` (`4.99 hr`)** with **`0 / 10,000`** Timmer–König (1995) red-noise exceedances (`5,000` at Whittle MLE `β = 0.98`, `3,000` at `β = 1.50`, `2,000` at `β = 2.00`; global `P_red < 3×10^-4` at 95% CL).
  - Confirmed in exact phase by independent `MOS1+MOS2` (`χ² = 16.0 / 7 dof`), with flat `BACKV` and bright same-CCD sibling `s1` (`LS <= 0.020`).
- **Independent 2015 *Chandra* Confirmation (`110.7 ks`, `ObsIDs 17197, 17670, 17669`):**
  - Exposure-corrected unbinned Poisson likelihood confirms a coherent **`P = 14.426 ks` (`4.01 hr`)** modulation (`ΔC = 34.83`, `52.2%` amplitude, `p_single = 2.7×10^-8`), while the `51,623`-photon cluster-core sibling stays flat (`ΔC = 1.30`, `0.73%` amplitude).
  - The **`~20%` secular period drift** between 2015 (`14.43 ks`) and 2019–2020 (`17.43–18.46 ks`) rules out a clockwork Galactic binary/CV orbital period.

## Repository Contents
- `code/xmm_qpe_fxt_scan.py` — Blind 3-camera, 5-band `5XMM-DR15` scanner + 8/8 blind control verification.
- `code/xmm_qpe_fxt_vet.py` — 7-gate adversarial multi-wavelength & same-CCD sibling vetting pipeline.
- `code/j150343_deep_verify.py` — Multi-epoch *XMM-Newton* + *Chandra* raw `evt2` verification, 10,000-trial Timmer–König red-noise MC, and multi-wavelength catalog audit.
- `code/make_paper3_figure.py` — Reproduces publication 300-dpi Figure 1 (`paper/fig1_j150343_qpo.png`).
- `data/control_verification.json` — 8/8 blind control benchmark verification (`eRO-QPE1/2/4`, `GSN 069`, `RX J1301`, injected FXT, M-dwarf flare veto, steady control).
- `data/j150343_verified_data.json` — Complete verified multi-epoch timing, red-noise MC, phase-fold, and catalog results.
- `data/dh3_discovery_summary.json` — Full DH3 scan summary (including bonus post-2019 blank-sky FXT `5XMM J074648.2+274654` and ultra-supersoft AGN `5XMM J003043.0-585433`).
- `paper/` — Strict RNAAS LaTeX manuscript (`rnaas_paper3.tex`), `references.bib`, and 300-dpi Figure 1.
