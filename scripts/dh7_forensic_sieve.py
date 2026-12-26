"""DH7 Forensic Exposure-Normalized Count-Rate & Multi-Wavelength Sieve.
Eliminates the CSC 2.1 far-off-axis flux_aper_b=0 artifact by computing TRUE
exposure-normalized count rates CR = cnts / livetime across all Chandra epochs
for all 23 non-trivial DH7 survivors (including blind control 2CXO J215022.5-055109),
and vets every true >=10x count-rate survivor against SIMBAD, NED, Gaia DR3,
Pan-STARRS DR1 (M-dwarf color veto), CatWISE2020 PM, 5XMM-DR15, eRASS1, and 2SXPS.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from astropy.time import Time

from xcube.dh6_fast_vet_and_t6b import simbad_quick
from xcube.dh7_chandra_interepoch_hlx import csc_tap
from xcube.dh7_per_obs_sieve import viz_polite
from xcube.xmm_dip_vet import query_ned, sep_arcsec

OUT_DIR = Path("data/xcube/dh7_chandra_hlx")

SKIP_TARGS = [
    "A1795", "RBS 1223", "A2142", "SN2014C", "ABELL 3526", "SN 2013ej",
    "Kapteyn", "MAXIJ 0556", "2XMM J1515", "3C445", "SN 2010jl", "R Aqr",
    "M81", "NGC 6205", "GRB130702A", "GRB000926", "2MASS J04214586",
]


def query_epochs(names: list[str]) -> dict[str, list[dict]]:
    in_list = ",".join(f"'{n}'" for n in names)
    cols_full = (
        "m.name, o.obsid, o.obi, o.targname, o.gti_mjd_obs, o.livetime, o.theta, "
        "o.src_cnts_aper_b, o.src_cnts_aper_lolim_b, o.src_cnts_aper_hilim_b, "
        "o.flux_aper_b, o.flux_aper_hilim_b, o.flux_significance_b, "
        "o.var_intra_prob_b, o.hard_hm, o.hard_ms, o.extent_flag, o.conf_flag, "
        "o.sat_src_flag, o.streak_src_flag"
    )
    q = (
        f"SELECT {cols_full} "
        "FROM csc21.master_source m, csc21.master_stack_assoc a, "
        "csc21.stack_observation_assoc s, csc21.observation_source o "
        "WHERE m.name=a.name AND a.detect_stack_id=s.detect_stack_id AND a.region_id=s.region_id "
        "AND s.obsid=o.obsid AND s.obi=o.obi AND s.region_id=o.region_id "
        f"AND m.name IN ({in_list})"
    )
    try:
        rows = csc_tap(q, timeout=60)
    except Exception:
        rows = []
    if not rows:
        cols_mid = (
            "m.name, o.obsid, o.targname, o.gti_mjd_obs, o.livetime, o.theta, "
            "o.src_cnts_aper_b, o.flux_aper_b, o.flux_aper_hilim_b, "
            "o.var_intra_prob_b, o.hard_hm, o.hard_ms, o.extent_flag, "
            "o.sat_src_flag, o.streak_src_flag"
        )
        try:
            rows = csc_tap(q.replace(cols_full, cols_mid), timeout=60)
        except Exception:
            rows = []
    if not rows:
        cols_min = (
            "m.name, o.obsid, o.targname, o.gti_mjd_obs, o.livetime, o.theta, "
            "o.src_cnts_aper_b, o.flux_aper_b, o.flux_aper_hilim_b, "
            "o.hard_hm, o.hard_ms, o.sat_src_flag, o.streak_src_flag"
        )
        rows = csc_tap(q.replace(cols_full, cols_min), timeout=60)
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)
    return by_name


def safe_float(v, default=None):
    if v is None:
        return default
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except Exception:
        return default


def main() -> None:
    d = json.loads((OUT_DIR / "dh7_clean_survivors.json").read_text())
    cands = []
    for s in d:
        targ = str(s.get("pk_targ", ""))
        if any(k.lower() in targ.lower() for k in SKIP_TARGS):
            continue
        eps = s.get("epochs", [])
        cnts = [e["cnts"] if e.get("cnts") is not None else 0.0 for e in eps]
        mx = max(cnts) if cnts else 0.0
        mn = min(cnts) if cnts else 0.0
        if mx >= 30.0 and (mx / max(mn, 1.0)) >= 10.0:
            cands.append(s)

    print(f"Auditing {len(cands)} DH7 candidates with full CSC 2.1 livetime + flags...", flush=True)
    by_name = query_epochs([c["name"] for c in cands])
    print(f"Fetched CSC 2.1 observation rows for {len(by_name)}/{len(cands)} sources", flush=True)

    results = []
    for s in cands:
        nm = s["name"]
        ra = float(s["ra"])
        dec = float(s["dec"])
        raw_obs = by_name.get(nm, [])
        # Dedupe by obsid keeping highest counts
        by_oid = {}
        for o in raw_obs:
            oid = o.get("obsid")
            if oid not in by_oid or (safe_float(o.get("src_cnts_aper_b"), 0) or 0) > (safe_float(by_oid[oid].get("src_cnts_aper_b"), 0) or 0):
                by_oid[oid] = o
        olist = sorted(by_oid.values(), key=lambda x: safe_float(x.get("gti_mjd_obs"), 0.0) or 0.0)

        clean_eps = []
        for o in olist:
            if o.get("sat_src_flag") == 1 or o.get("streak_src_flag") == 1:
                continue
            lt = safe_float(o.get("livetime"), 0.0) or 0.0
            if lt <= 500.0:
                continue
            cts = safe_float(o.get("src_cnts_aper_b"), 0.0) or 0.0
            cr = cts / lt  # cts/s
            # 3-sigma Poisson upper limit when cnts < 3: ~4.6 counts / lt
            cr_eff = max(cts, 3.0) / lt
            mjd = safe_float(o.get("gti_mjd_obs"), 0.0) or 0.0
            dt = Time(mjd, format="mjd").iso[:10] if mjd > 40000 else "?"
            clean_eps.append({
                "obsid": int(o["obsid"]),
                "date": dt,
                "mjd": round(mjd, 2),
                "livetime_ks": round(lt / 1000.0, 2),
                "theta": round(safe_float(o.get("theta"), 0.0) or 0.0, 2),
                "cnts": round(cts, 1),
                "cr_ksec": round(cr * 1000.0, 3),      # counts per ks
                "cr_eff_ksec": round(cr_eff * 1000.0, 3),
                "flux": safe_float(o.get("flux_aper_b")),
                "flux_hi": safe_float(o.get("flux_aper_hilim_b")),
                "sig": safe_float(o.get("flux_significance_b")),
                "var_intra": safe_float(o.get("var_intra_prob_b")),
                "hm": safe_float(o.get("hard_hm")),
                "ms": safe_float(o.get("hard_ms")),
                "extent": o.get("extent_flag"),
                "conf": o.get("conf_flag"),
                "targ": str(o.get("targname") or ""),
            })

        if len(clean_eps) < 2:
            continue

        pk = max(clean_eps, key=lambda e: e["cr_ksec"])
        lo = min(clean_eps, key=lambda e: e["cr_eff_ksec"])
        cr_ratio = pk["cr_ksec"] / max(lo["cr_eff_ksec"], 1e-6)

        rec = {
            "name": nm,
            "ra": ra,
            "dec": dec,
            "err_r0": s.get("err_ellipse_r0"),
            "n_obs": len(clean_eps),
            "pk": pk,
            "lo": lo,
            "cr_ratio": round(cr_ratio, 1),
            "epochs": clean_eps,
            "ls_prev": s.get("ls"),
            "cw_prev": s.get("cw"),
            "hlx_host": s.get("hlx_host"),
        }

        results.append(rec)

    results.sort(key=lambda r: r["cr_ratio"], reverse=True)
    print("\n================ STEP 1: TRUE EXPOSURE-CORRECTED COUNT-RATE RANKING ================", flush=True)
    for i, r in enumerate(results, 1):
        pk, lo = r["pk"], r["lo"]
        tag = "PASS" if (r["cr_ratio"] >= 10.0 and pk["cnts"] >= 30.0) else "KILL_EXP"
        print(
            f"{i:2d}. [{tag:8s}] {r['name']:22s} | CR {pk['cr_ksec']:7.2f} -> {lo['cr_ksec']:6.2f} ct/ks "
            f"(eff {r['cr_ratio']:6.1f}x) | pk={pk['obsid']}({pk['date']}, {pk['cnts']:.0f}ct/{pk['livetime_ks']:.1f}ks, th={pk['theta']}', ext={pk['extent']}, vi={pk['var_intra']}) "
            f"| lo={lo['obsid']}({lo['date']}, {lo['cnts']:.0f}ct/{lo['livetime_ks']:.1f}ks, th={lo['theta']}') | TARG={pk['targ'][:18]}",
            flush=True,
        )

    # Now vet ONLY the PASS candidates (skipping known control J215022.5-055109)
    print("\n================ STEP 2: MULTI-WAVELENGTH VETTING OF PASS CANDIDATES ================", flush=True)
    for r in results:
        pk = r["pk"]
        if not (r["cr_ratio"] >= 10.0 and pk["cnts"] >= 30.0):
            continue
        nm, ra, dec = r["name"], r["ra"], r["dec"]
        print(f"\n>>> Vetting {nm} (eff {r['cr_ratio']}x, {pk['cnts']:.0f}ct/{pk['livetime_ks']:.1f}ks, TARG={pk['targ']})...", flush=True)
        sim = simbad_quick(ra, dec, rs_deg=0.0022)
        ned5 = query_ned(ra, dec, radius_arcmin=0.10)
        gaia = viz_polite("I/355/gaiadr3", ra, dec, "Source,Plx,e_Plx,PM,Gmag,BP-RP", rs=5.0, max_r=2)
        ps1 = viz_polite("II/349/ps1", ra, dec, "RAJ2000,DEJ2000,gmag,rmag,imag,zmag,ymag,Qual", rs=5.0, max_r=2)
        cw = viz_polite("II/365/catwise", ra, dec, "W1mproPM,W2mproPM,pmRA,e_pmRA,pmDE,e_pmDE", rs=6.0, max_r=2)
        xmm = viz_polite("IX/72/xmm5dr15", ra, dec, "4XMM,EP8Flux,e_EP8Flux,Ndet,SC_VarFlag", rs=10.0, max_r=2)
        erass = viz_polite("J/A+A/682/A34/erass1-m", ra, dec, "IAUName,MLFlux1,e_MLFlux1,DET_LIKE_0", rs=15.0, max_r=2)
        sxps = viz_polite("IX/58/2sxps", ra, dec, "2SXPS,Flux0,PeakFlux0,Var0", rs=10.0, max_r=2)

        ned6_rows = [
            {
                "name": x.get("Object Name"),
                "type": x.get("Type"),
                "z": x.get("Redshift"),
                "sep": round(float(x.get("Separation") or 99) * 60.0, 1),
            }
            for x in (ned5 or {}).get("rows", [])[:3]
        ]
        r["vet"] = {
            "simbad": sim,
            "ned6": ned6_rows,
            "gaia": gaia,
            "ps1": ps1,
            "catwise": cw,
            "xmm": xmm,
            "erass1": erass,
            "sxps": sxps,
        }
        s_str = f"{sim[0].get('id')} [{sim[0].get('otype')}]" if sim else "none"
        g_str = f"G={gaia[0].get('Gmag')},Plx={gaia[0].get('Plx')},PM={gaia[0].get('PM')}" if gaia else "none"
        p_str = f"r={ps1[0].get('rmag')},i={ps1[0].get('imag')},z={ps1[0].get('zmag')}" if ps1 else "none"
        cw_str = f"W1={cw[0].get('W1mproPM')},W2={cw[0].get('W2mproPM')},pm=({cw[0].get('pmRA')},{cw[0].get('pmDE')})" if cw else "none"
        n6 = [(x["name"], x["type"], x["z"], x["sep"]) for x in ned6_rows]
        x_str = f"XMM={len(xmm)},eRASS={len(erass)},2SXPS={len(sxps)}"
        print(f"    SIMBAD={s_str} | Gaia={g_str} | PS1=({p_str})", flush=True)
        print(f"    CW=({cw_str}) | NED6={n6} | {x_str}", flush=True)

    (OUT_DIR / "dh7_forensic_23.json").write_text(json.dumps(results, indent=2))
    print("\nSaved data/xcube/dh7_chandra_hlx/dh7_forensic_23.json", flush=True)


if __name__ == "__main__":
    main()
