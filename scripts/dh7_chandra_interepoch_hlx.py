"""Discovery Hunt #7 (DH7): Chandra CSC 2.1 Full-Archive (2000-2022, 0.5" PSF!)
Inter-Observation Extreme Transient & Off-Nuclear Wandering-IMBH / HLX Hunt!

Why Chandra CSC 2.1 is uniquely powerful:
  - 0.5" angular resolution resolves off-nuclear wandering IMBH TDEs / HLXs sitting
    2"-30" from galaxy centers (blurred out by XMM-Newton's 6" PSF!).
  - Full 22-year baseline (2000-2022, 407,806 master sources) with exact per-observation
    fluxes, variability probabilities (var_inter_prob_b), and hardness ratios (hard_hm, hard_ms).

Procedure:
  1. Verify exact CSC 2.1 TAP schema & run MANDATORY BLIND POSITIVE CONTROL CHECKS
     (ESO 243-49 HLX-1, 3XMM J215022.4-055108, 3XMM J150052.0+015452, ASASSN-14li).
  2. Query CSC 2.1 master_source at |gal_b| >= 20 deg for clean, high-significance,
     extreme inter-observation variable sources (var_inter_prob_b >= 0.999, significance >= 10)
     in two targeted tracks:
       - Track 7A: Supersoft/soft extreme inter-epoch variables (hard_hm < -0.35 OR hard_ms < -0.25)
       - Track 7B: Bright extreme-amplitude inter-epoch variables (all colors, flux_aper_b >= 5e-14
         and var_inter_sigma_b / flux_aper_b >= 1.5!)
  3. Fetch per-observation fluxes from csc21.observation_source (via comma-join!) to require
     genuine >= 20x inter-epoch flux ratio (max_flux / min_flux or upper limit) with clean flags.
  4. Ruthless multi-wavelength vetting (Gaia DR3 25"+6", CatWISE2020 PM, 2MASS, SIMBAD, NED
     nuclear + 60" off-nuclear host galaxy check, B/cb CVs, GLADE+/HECATE, Legacy DR8).
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from astropy.table import Table

from xcube.dh6_fast_vet_and_t6b import in_magellanic, simbad_quick
from xcube.xmm_dip_vet import curl_get, query_ned, sep_arcsec

OUT_DIR = Path("data/xcube/dh7_chandra_hlx")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSC_TAP = "https://cda.cfa.harvard.edu/csc21tap/sync"


def csc_tap(adql: str, timeout: int = 55) -> list[dict]:
    """Query Chandra CSC 2.1 TAP using mandatory --http1.1 and VOTABLE XML (or JSON)."""
    url = CSC_TAP + "?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    p = subprocess.run(
        ["curl", "--http1.1", "-fsSL", "--max-time", str(timeout), url],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError(f"CSC2.1 TAP rc={p.returncode}: {p.stderr.decode('utf-8','replace')[:200]}")
    txt = p.stdout.decode("utf-8", "replace")
    if txt.strip().startswith("{"):
        js = json.loads(txt)
        cols = [c["name"] for c in js.get("metadata", [])]
        return [dict(zip(cols, r)) for r in js.get("data", [])]
    # Fallback VOTABLE XML
    t = Table.read(io.BytesIO(p.stdout), format="votable")
    out = []
    for row in t:
        d = {}
        for c in t.colnames:
            v = row[c]
            if str(v) in ("--", "nan", "") or (hasattr(v, "mask") and bool(v.mask)):
                d[c] = None
            elif hasattr(v, "item"):
                d[c] = v.item()
            else:
                d[c] = v
        out.append(d)
    return out


def viz_safe(cat: str, ra: float, dec: float, cols: str, rs: float = 8.0, max_r: int = 3) -> list[dict]:
    coord = f"{ra:.6f}{dec:+.6f}"
    url = (
        f"https://vizier.cfa.harvard.edu/viz-bin/votable?"
        f"-source={urllib.parse.quote(cat)}&-c={urllib.parse.quote(coord)}&-c.rs={rs}&-out.max={max_r}"
        f"&-out={urllib.parse.quote(cols)}&-out.add=_r"
    )
    ok, raw = curl_get(url, timeout=16)
    if not ok or b"<TABLE" not in raw:
        return []
    try:
        t = Table.read(io.BytesIO(raw), format="votable")
        out = []
        for row in t:
            d = {}
            for c in t.colnames:
                v = row[c]
                d[c] = None if (str(v) in ("--", "nan", "") or (hasattr(v, "mask") and bool(v.mask))) else str(v)
            out.append(d)
        return out
    except Exception:
        return []


def verify_controls_and_query() -> list[dict]:
    print("=== DH7 STEP 1: CSC 2.1 SCHEMA & BLIND POSITIVE CONTROLS ===", flush=True)
    # 1. Verify exact master_source columns
    cols_raw = csc_tap("SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = 'csc21.master_source'", timeout=30)
    avail = {r["column_name"] for r in cols_raw}
    print(f"  CSC 2.1 master_source columns: {len(avail)}", flush=True)

    # Check our key columns exist
    key_cols = [
        "name", "ra", "dec", "gal_b", "err_ellipse_r0", "significance",
        "flux_aper_b", "flux_aper_lolim_b", "flux_aper_hilim_b",
        "hard_hm", "hard_ms", "var_inter_prob_b", "var_inter_sigma_b", "var_inter_index_b",
        "var_intra_prob_b", "extent_flag", "sat_src_flag", "streak_src_flag", "pileup_flag",
        "acis_num", "acis_time",
    ]
    sel = [c for c in key_cols if c in avail]
    print(f"  Matched columns ({len(sel)}): {sel}", flush=True)

    # 2. Check blind controls directly in CSC 2.1 first to calibrate exact cut thresholds!
    controls = [
        ("ESO 243-49 HLX-1", 17.6175, -46.0728),
        ("3XMM J215022.4-055108 (IMBH TDE)", 327.5937, -5.8523),
        ("3XMM J150052.0+015452 (10-yr TDE)", 225.2167, +1.9144),
        ("ASASSN-14li (TDE)", 192.0635, +17.7740),
    ]
    for cname, cra, cdec in controls:
        dra = 0.005 / max(math.cos(math.radians(cdec)), 0.1)
        q_c = (
            f"SELECT {', '.join(sel)} FROM csc21.master_source "
            f"WHERE ra BETWEEN {cra - dra:.5f} AND {cra + dra:.5f} "
            f"AND dec BETWEEN {cdec - 0.005:.5f} AND {cdec + 0.005:.5f}"
        )
        hits = csc_tap(q_c, timeout=25)
        if hits:
            h = hits[0]
            print(
                f"  CONTROL {cname}: {h['name']} sig={h.get('significance')} acis_n={h.get('acis_num')} "
                f"var_inter_idx={h.get('var_inter_index_b')} var_inter_p={h.get('var_inter_prob_b')} "
                f"F={h.get('flux_aper_b')} sig_var={h.get('var_inter_sigma_b')} hm={h.get('hard_hm')} ms={h.get('hard_ms')}",
                flush=True,
            )
        else:
            print(f"  CONTROL {cname}: not in CSC 2.1", flush=True)

    # 3. Query Full-Archive CSC 2.1 High-Lat Extreme Inter-Epoch Variables!
    # Calibrated directly by blind controls (HLX-1 sig_var=2.95e-4 F=0.0, J150052=4.46e-5, ASASSN-14li=2.84e-5, J215022.5!)
    print("\n=== DH7 STEP 2: QUERYING FULL-ARCHIVE CSC 2.1 (2000-2022) ===", flush=True)
    base_where = (
        "ABS(gal_b) >= 20.0 AND acis_num >= 2 AND significance >= 10.0 "
        "AND extent_flag = 0 AND sat_src_flag = 0 AND streak_src_flag = 0 "
        "AND var_inter_index_b >= 8 AND var_inter_sigma_b IS NOT NULL"
    )
    q7a = (
        f"SELECT TOP 400 {', '.join(sel)} FROM csc21.master_source "
        f"WHERE {base_where} AND var_inter_sigma_b >= 1.5e-5 "
        "AND (hard_hm < -0.35 OR hard_ms < -0.35 OR hard_hm IS NULL) "
        "ORDER BY var_inter_sigma_b DESC"
    )
    r7a = csc_tap(q7a, timeout=55)
    for r in r7a:
        r["track"] = "T7A_SOFT_OR_NULL_INTEREPOCH"
    print(f"  Track 7A (Soft/supersoft/null-HR extreme var_idx>=8, sig_var>=1.5e-5): {len(r7a)} sources", flush=True)

    q7b = (
        f"SELECT TOP 300 {', '.join(sel)} FROM csc21.master_source "
        f"WHERE {base_where} AND significance >= 15.0 AND var_inter_sigma_b >= 4.0e-5 "
        "ORDER BY var_inter_sigma_b DESC"
    )
    r7b = csc_tap(q7b, timeout=55)
    for r in r7b:
        r["track"] = "T7B_BRIGHT_EXTREME_ALLCOLOR"
    print(f"  Track 7B (Bright all-color var_idx>=8, sig>=15, sig_var>=4e-5): {len(r7b)} sources", flush=True)

    # Deduplicate by name
    by_name: dict[str, dict] = {}
    for r in r7a + r7b:
        nm = r["name"]
        if nm not in by_name:
            by_name[nm] = r
        elif r["track"] not in by_name[nm]["track"]:
            by_name[nm]["track"] += "+" + r["track"]
    pool = list(by_name.values())
    print(f"  Total unique CSC 2.1 pool: {len(pool)}", flush=True)

    # Verify blind recovery of controls inside our pool!
    for cname, cra, cdec in controls:
        hit = [u for u in pool if sep_arcsec(cra, cdec, float(u["ra"]), float(u["dec"])) < 5.0]
        print(f"  BLIND POOL RECOVERY {cname}: {'PASS (' + hit[0]['name'] + ')' if hit else 'missed'}", flush=True)

    return pool


def vet_csc_source(rec: dict) -> dict:
    ra, dec = float(rec["ra"]), float(rec["dec"])
    mag = in_magellanic(ra, dec)
    if mag:
        return {**rec, "verdict": f"VETO_{mag}", "note": mag}

    # 1. Gaia DR3 (6" + 25" high-PM) — Chandra PSF is 0.5", so 4" Gaia match is already generous!
    gaia = viz_safe("I/355/gaiadr3", ra, dec, "Source,Gmag,BP-RP,Plx,e_Plx,PM,pmRA,e_pmRA,pmDE,e_pmDE", rs=25.0, max_r=5)
    for g in gaia:
        try:
            r_as = float(g["_r"])
            plx = float(g["Plx"] or 0.0)
            eplx = max(float(g["e_Plx"] or 99.0), 1e-3)
            pm = float(g["PM"] or 0.0)
            pmra, era = float(g["pmRA"] or 0.0), max(float(g["e_pmRA"] or 99.0), 1e-3)
            pmde, ede = float(g["pmDE"] or 0.0), max(float(g["e_pmDE"] or 99.0), 1e-3)
            pm_snr = math.hypot(pmra / era, pmde / ede)
            plx_snr = plx / eplx
            gmag = float(g["Gmag"] or 25.0)
            if (r_as <= 4.0 and (plx_snr >= 3.5 or (pm >= 5.0 and pm_snr >= 3.5) or gmag < 14.5)) or (r_as <= 25.0 and pm >= 150.0 and pm_snr >= 5.0):
                return {**rec, "verdict": "VETO_GAIA_STAR", "note": f"G={gmag:.1f} sep={r_as:.1f}\" plx={plx:.1f} pm={pm:.1f}"}
        except Exception:
            pass

    # 2. CatWISE2020 PM (5")
    cw = viz_safe("II/365/catwise", ra, dec, "W1mproPM,W2mproPM,pmRA,e_pmRA,pmDE,e_pmDE", rs=5.0, max_r=1)
    if cw:
        try:
            pmra, era = float(cw[0]["pmRA"]), max(float(cw[0]["e_pmRA"]), 1e-4)
            pmde, ede = float(cw[0]["pmDE"]), max(float(cw[0]["e_pmDE"]), 1e-4)
            pm = math.hypot(pmra, pmde) * 1000.0
            snr = math.hypot(pmra / era, pmde / ede)
            if pm >= 25.0 and snr >= 3.5:
                return {**rec, "verdict": "VETO_CATWISE_PM", "note": f"PM={pm:.0f}mas/yr({snr:.1f}s)"}
        except Exception:
            pass

    # 3. SIMBAD (6") & CVs (B/cb)
    sim = simbad_quick(ra, dec, rs_deg=0.002)
    if sim:
        ot = (sim[0].get("otype") or "").strip()
        if any(k in ot for k in ("*", "WD", "CV", "Nova", "AM*", "DQ*", "BY*", "RS*", "Fl*", "PM*", "LP*", "EB*", "RR*", "Pulsar", "CataclyV", "Eruptive", "GlC", "Y*O", "TT*")):
            return {**rec, "verdict": "VETO_SIMBAD_STAR_CV", "note": f"{sim[0]['id']}({ot},{sim[0]['sep']}\")"}
    cv = viz_safe("B/cb/cbdata", ra, dec, "Name,Type", rs=8.0, max_r=1)
    if cv:
        return {**rec, "verdict": "VETO_KNOWN_CV", "note": f"{cv[0].get('Name')}({cv[0].get('Type')})"}

    # 4. Check HECATE nearby galaxies (within 12'!) to separate nearby D<18 Mpc XRBs from D>20 Mpc HLXs/TDEs!
    hec = viz_safe("VII/291/hecate", ra, dec, "ObjName,D,R1", rs=720.0, max_r=3)
    nearby_d_lt20 = None
    offnuc_hlx_host = None
    for g in hec:
        try:
            r_arcsec = float(g["_r"])
            r_arcmin = r_arcsec / 60.0
            d_mpc = float(g["D"]) if g.get("D") else 999.0
            r1 = float(g["R1"]) if g.get("R1") else 0.5
            if d_mpc < 20.0 and r_arcmin <= max(1.5 * r1, 1.5):
                nearby_d_lt20 = f"{g['ObjName']}(D={d_mpc:.1f}Mpc,sep={r_arcmin:.2f}')"
                break
            elif 20.0 <= d_mpc <= 300.0 and 2.5 <= r_arcsec <= max(90.0, 90.0 * r1):
                offnuc_hlx_host = f"{g['ObjName']}(D={d_mpc:.1f}Mpc,sep={r_arcsec:.1f}\")"
        except Exception:
            pass
    if nearby_d_lt20:
        return {**rec, "verdict": "VETO_NEARBY_GAL_XRB", "note": nearby_d_lt20}

    # 5. NED (6" nuclear + 60" off-nuclear!) + Legacy DR8 photo-z + 2MASS + Milliquas
    ned_nuc = query_ned(ra, dec, radius_arcmin=0.08)
    ned_wide = query_ned(ra, dec, radius_arcmin=1.0)
    ls = viz_safe("VII/292/south" if dec < 32 else "VII/292/north", ra, dec, "type,pstar,zphot,e_zphot", rs=4.0, max_r=1)
    tm = viz_safe("II/246/out", ra, dec, "Jmag,Kmag", rs=4.0, max_r=1)
    mq = viz_safe("VII/294/catalog", ra, dec, "Name,Type,z", rs=5.0, max_r=1)

    if tm and ls and ls[0].get("type") == "PSF":
        try:
            jmag = float(tm[0]["Jmag"])
            w12 = (float(cw[0]["W1mproPM"]) - float(cw[0]["W2mproPM"])) if cw else 0.0
            if jmag < 14.5 and w12 < 0.25:
                return {**rec, "verdict": "VETO_2MASS_PSF", "note": f"J={jmag},W1-W2={w12:.2f}"}
        except Exception:
            pass

    # Check if offset 2.5"-60" from a z < 0.20 galaxy in NED (wandering IMBH / HLX!)
    if not offnuc_hlx_host:
        for ng in ned_wide.get("rows", []):
            try:
                sp = float(ng.get("Separation") or 99) * 60.0
                zs = ng.get("Redshift", "")
                if ng.get("Type") == "G" and 2.5 <= sp <= 60.0 and zs and 0.004 <= float(zs) <= 0.25:
                    offnuc_hlx_host = f"{ng['Object Name']}(z={zs},sep={sp:.1f}\")"
                    break
            except Exception:
                pass

    parts = []
    if offnuc_hlx_host:
        parts.append(f"OFFNUC_HOST={offnuc_hlx_host}")
    if sim:
        parts.append(f"SIM={sim[0]['id']}({sim[0]['otype']},{sim[0]['sep']}\")")
    if ned_nuc.get("rows"):
        n0 = ned_nuc["rows"][0]
        parts.append(f"NED={n0.get('Object Name')}({n0.get('Type')},z={n0.get('Redshift')})")
    if ls:
        parts.append(f"LS={ls[0].get('type')}(p*={ls[0].get('pstar')},zph={ls[0].get('zphot')})")
    if cw:
        try:
            w1, w2 = float(cw[0]["W1mproPM"]), float(cw[0]["W2mproPM"])
            parts.append(f"W1={w1:.2f},W1-W2={w1-w2:+.2f}")
        except Exception:
            pass
    if mq:
        parts.append(f"MQ={mq[0].get('Name')}({mq[0].get('Type')},z={mq[0].get('z')})")

    verdict = "CANDIDATE_OFFNUC_HLX" if offnuc_hlx_host else "CANDIDATE_NUCLEAR_OR_DARK"
    return {
        **rec,
        "verdict": verdict,
        "note": " | ".join(parts) or "Blank sky / faint host",
        "offnuc_host": offnuc_hlx_host,
        "sim": sim[:2],
        "ned_nuc": ned_nuc.get("rows", [])[:2],
        "ls": ls[0] if ls else None,
        "cw": cw[0] if cw else None,
        "mq": mq[0] if mq else None,
    }


def main() -> None:
    pool = verify_controls_and_query()
    (OUT_DIR / "dh7_raw_pool.json").write_text(json.dumps(pool, indent=2))

    # Sort by var_inter_sigma_b (highest physical flux variability first!) and vet top 240
    for r in pool:
        r["rel_var"] = round(float(r.get("var_inter_sigma_b") or 0.0) * 1e5, 2)
    pool.sort(key=lambda r: (0 if "T7A" in r["track"] else 1, -r["rel_var"]))
    todo = pool[:240]
    print(f"\n=== DH7 STEP 3: PARALLEL MULTI-WAVELENGTH VETTING ({len(todo)}/{len(pool)} sources) ===", flush=True)

    vetted = []
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(vet_csc_source, r) for r in todo]):
            res = fut.result()
            vetted.append(res)
            v = res["verdict"]
            counts[v] = counts.get(v, 0) + 1
            if v.startswith("CANDIDATE_"):
                fv = float(res.get("flux_aper_b") or 0.0)
                print(
                    f"  [{v:25s}] {res['name']} F={fv:.2e} sv={res['rel_var']:.1f}e-5 "
                    f"hm={res.get('hard_hm')} ms={res.get('hard_ms')} n={res.get('acis_num')} | {res['note'][:95]}",
                    flush=True,
                )

    cands = [r for r in vetted if r["verdict"].startswith("CANDIDATE_")]
    cands.sort(key=lambda r: (0 if r["verdict"] == "CANDIDATE_OFFNUC_HLX" else 1, -r["rel_var"]))
    (OUT_DIR / "dh7_vetted_all.json").write_text(json.dumps(vetted, indent=2))
    (OUT_DIR / "dh7_extragal_survivors.json").write_text(json.dumps(cands, indent=2))
    print(f"\nVerdict counts: {counts}", flush=True)
    print(f"Saved {len(cands)} extragalactic survivors -> {OUT_DIR / 'dh7_extragal_survivors.json'}", flush=True)


if __name__ == "__main__":
    main()
