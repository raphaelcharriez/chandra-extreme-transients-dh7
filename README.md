# Four Unreported Extreme Extragalactic X-Ray Transients in *Chandra* CSC 2.1

Reproducible data-analysis package and RNAAS manuscript accompanying *"Four Unreported Extreme Extragalactic X-Ray Transients in the Chandra Source Catalog 2.1---Including a 22-Year Shut-Off and Optical/Mid-IR Re-Ignition in PGC 146275 (AT 2021ahpm)"* by Raphael Charriez.

## Summary of Verified Discoveries
1. **2CXO J042534.3−083209 (`PGC 146275` / `2MASX J04253429-0832090` / `AT 2021ahpm`, `z = 0.04982`):** Edge-on spiral galaxy plunging `27.2×` (`38.8σ`) in raw `0.5–7 keV` count rate and `17.2×` (`20.7σ`) in `2–7 keV` hard X-rays between 2003 and 2017 (`L_X = 1.03×10^43 → ~7×10^41 erg/s`; same-FOV siblings flat `0.39–1.63×`), followed by 52 positive-flux ZTF nuclear alerts (`ZTF20aapslcw`, 2021–2025) synchronized with a `ΔW2 = −0.36 mag` (`>11σ`) NEOWISE-R mid-IR torus re-ignition peaking in 2022.65.
2. **2CXO J093200.7+082220 (`SDSS J093200.78+082221.1`, `z ≈ 0.125`):** Smooth elliptical/S0 galaxy quiescent in 2008, turning on to `L_X = 2.52×10^42 erg/s` (`155.8±12.7` sustained net photons) in 2016 April, and vanishing completely in 21 months (`−0.2±3.3` net photons across 4 active quadrants, `>28.6×` ARF-corrected, `12.0σ` raw; 3 siblings flat `0.65–1.52×`).
3. **2CXO J142721.8−251851 (`1eRASS J142721.8-251851` / `2RXS J142721.5-251856`):** Uncatalogued `W1−W2 = +1.03` quasar (`Gaia Plx = −0.001 mas`) plunging `20.0×` achromatically from 2002 to 2008 (`3` siblings flat `0.69–1.10×`) and rebounding `~12–22×` in 2020 eRASS1 (`F_{0.2–2.3} = 2.02×10^-13`) while its 2010–2024 MIR torus remained steady (`ΔW2 = 0.14 mag`).
4. **2CXO J071959.7+853605 (`WISEA J072000.19+853605.4`, `z ≈ 0.250`):** 16-year monotonic shut-off at fixed off-axis angle (`12.3'–12.6'`), dropping `18.4×` broad / `9.3×` hard (`>25.6×` CSC; sibling `0.65×`) with `ΔW2 = +0.28 mag` MIR cooling.

## Repository Contents
- `rnaas_submission/rnaas_paper6.tex` — Strict RNAAS LaTeX manuscript (`aastex631`).
- `fig1_dh7_chandra_transients.png` — 300-dpi multi-observatory figure with Legacy DR10 insets.
- `data/` — Raw `evt2` verification results, CSC 2.1 band fluxes, same-FOV siblings, 14-year AllWISE/NEOWISE-R and ZTF photometry.
- `scripts/` — End-to-end reproducible Python scripts (`dh7_chandra_interepoch_hlx.py`, `dh7_per_obs_sieve.py`, `dh7_forensic_sieve.py`, `dh7_raw_evt2_audit.py`, `dh7_top5_deepdive.py`, `dh7_top4_mir_ztf.py`, `paper6_dh7_verify.py`, `build_paper6_dh7.py`).
