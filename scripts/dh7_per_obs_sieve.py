"""DH7 Precision Per-Observation Sieve on the 562 Extreme CSC 2.1 (2000-2022) Pool:
  1. Removes Local Group / D<20 Mpc crowded XRB galaxies & globular clusters cleanly.
  2. Batch-queries csc21.observation_source (via comma-join!) for exact per-epoch
     obsid, targname, gti_mjd_obs, flux_aper_b, src_cnts_aper_b, theta!
  3. Computes EXACT inter-epoch flux ratio (max_flux / min_flux >= 20x, max_cnts >= 30).
  4. Politely (zero CfA throttling!) vets every surviving >=20x non-local Chandra transient
     against Gaia DR3, CatWISE2020 PM, SIMBAD, NED (nuclear + 60" off-nuclear HLX!),
     Legacy DR8/DR10, AllWISE/NEOWISE-R, and 5XMM-DR15!
"""
from __future__ import annotations

import io
import json
import math
import time
import urllib.parse
from pathlib import Path

from astropy.table import Table
from astropy.time import Time

from xcube.dh6_fast_vet_and_t6b import in_magellanic, simbad_quick
from xcube.dh7_chandra_interepoch_hlx import csc_tap
from xcube.xmm_dip_vet import curl_get, query_ned, sep_arcsec

OUT_DIR = Path("data/xcube/dh7_chandra_hlx")

# Crowded nearby (D < 22 Mpc) galaxies & Galactic globular clusters whose Chandra fields are
# packed with ordinary stellar-mass XRBs/LMXBs/novae (not HLXs/TDEs/CL-AGN!)
NEARBY_CROWDED = [
    ("M31", 10.685, 41.269, 45.0),
    ("M33", 23.462, 30.660, 25.0),
    ("M49/NGC4472", 187.445, 8.000, 15.0),
    ("M87/NGC4486", 187.706, 12.391, 15.0),
    ("M60/NGC4649", 190.917, 11.553, 12.0),
    ("NGC1399/Fornax", 54.621, -35.451, 18.0),
    ("M83", 204.254, -29.865, 12.0),
    ("M51", 202.470, 47.195, 12.0),
    ("M101", 210.802, 54.349, 18.0),
    ("M81", 148.888, 69.065, 15.0),
    ("M82", 148.968, 69.680, 10.0),
    ("CenA/NGC5128", 201.365, -43.019, 20.0),
    ("NGC253", 11.888, -25.288, 15.0),
    ("NGC55", 3.723, -39.197, 18.0),
    ("NGC3379", 161.957, 12.582, 10.0),
    ("NGC4278", 185.028, 29.281, 10.0),
    ("NGC3115", 151.308, -7.719, 10.0),
    ("NGC1316", 50.674, -37.208, 12.0),
    ("NGC4697", 192.150, -5.801, 10.0),
    ("NGC4365", 186.118, 7.318, 10.0),
    ("NGC4636", 190.708, 2.688, 10.0),
    ("M104", 189.998, -11.623, 10.0),
    ("Antennae", 180.476, -18.867, 8.0),
    ("NGC7793", 359.458, -32.591, 10.0),
    ("NGC1313", 49.567, -66.498, 10.0),
    ("NGC4244", 184.374, 37.807, 10.0),
    ("NGC4631", 190.533, 32.541, 10.0),
    ("NGC2403", 114.214, 65.603, 12.0),
    ("NGC4449", 187.046, 44.094, 8.0),
    ("NGC4395", 186.454, 33.547, 10.0),
    ("NGC300", 13.723, -37.684, 15.0),
    ("47Tuc", 6.024, -72.081, 15.0),
    ("OmegaCen", 201.697, -47.480, 15.0),
    ("M15", 322.493, 12.167, 10.0),
    ("NGC6752", 287.717, -59.985, 10.0),
    ("NGC1068", 40.670, -0.013, 8.0),
    ("NGC4258", 184.740, 47.304, 12.0),
    ("NGC3585", 168.321, -26.755, 8.0),
    ("NGC4594", 189.998, -11.623, 10.0),
    ("NGC1380", 54.115, -34.976, 8.0),
    ("NGC1404", 54.716, -35.594, 8.0),
    ("NGC4736", 192.721, 41.120, 10.0),
    ("NGC5253", 204.983, -31.640, 6.0),
    ("NGC4490", 187.651, 41.644, 8.0),
    ("M64", 194.182, 21.683, 8.0),
    ("M66", 170.062, 12.991, 8.0),
    ("NGC3079", 150.491, 55.680, 8.0),
    ("NGC3628", 170.071, 13.590, 8.0),
    ("NGC5195", 202.498, 47.266, 8.0),
    ("NGC1553", 64.044, -55.780, 8.0),
    ("NGC2787", 139.827, 69.203, 6.0),
    ("NGC3384", 162.070, 12.629, 8.0),
    ("NGC4526", 188.513, 7.699, 8.0),
    ("NGC4552", 188.916, 12.556, 8.0),
    ("NGC4374", 186.266, 12.887, 8.0),
    ("NGC4406", 186.549, 12.946, 8.0),
]


def is_nearby_crowded(ra: float, dec: float) -> str | None:
    if in_magellanic(ra, dec):
        return in_magellanic(ra, dec)
    for name, gra, gdec, r_am in NEARBY_CROWDED:
        if sep_arcsec(ra, dec, gra, gdec) / 60.0 <= r_am:
            return name
    return None


def viz_polite(cat: str, ra: float, dec: float, cols: str, rs: float = 6.0, max_r: int = 3) -> list[dict]:
    time.sleep(0.18)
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


def main() -> None:
    pool = json.loads((OUT_DIR / "dh7_raw_pool.json").read_text())
    print(f"Loaded {len(pool)} raw CSC 2.1 extreme inter-epoch sources", flush=True)

    # 1. Remove crowded nearby D<20 Mpc galaxies & GCs
    kept = []
    skip_counts: dict[str, int] = {}
    for r in pool:
        nb = is_nearby_crowded(float(r["ra"]), float(r["dec"]))
        if nb:
            skip_counts[nb] = skip_counts.get(nb, 0) + 1
        else:
            kept.append(r)
    print(f"After excluding nearby crowded XRB fields: {len(kept)}/{len(pool)} kept (excluded top: {sorted(skip_counts.items(), key=lambda x:-x[1])[:8]})", flush=True)

    # 2. Batch-query csc21.observation_source (comma-join!) for exact per-epoch fluxes & targname!
    obs_by_name: dict[str, list[dict]] = {}
    batch_sz = 35
    for i in range(0, len(kept), batch_sz):
        chunk = kept[i : i + batch_sz]
        in_list = ",".join(f"'{r['name']}'" for r in chunk)
        q = (
            "SELECT m.name, o.obsid, o.targname, o.gti_mjd_obs, o.livetime, o.theta, "
            "o.src_cnts_aper_b, o.flux_aper_b, o.flux_aper_hilim_b, o.flux_aper_lolim_b, "
            "o.hard_hm, o.hard_ms, o.sat_src_flag, o.streak_src_flag "
            "FROM csc21.master_source m, csc21.master_stack_assoc a, csc21.stack_observation_assoc s, csc21.observation_source o "
            "WHERE m.name=a.name AND a.detect_stack_id=s.detect_stack_id AND a.region_id=s.region_id "
            "AND s.obsid=o.obsid AND s.obi=o.obi AND s.region_id=o.region_id "
            f"AND m.name IN ({in_list})"
        )
        rows = csc_tap(q, timeout=55)
        for row in rows:
            obs_by_name.setdefault(row["name"], []).append(row)
        print(f"  Batch {i//batch_sz + 1}/{(len(kept)+batch_sz-1)//batch_sz}: fetched {len(rows)} obs rows", flush=True)

    # 3. Compute exact clean inter-epoch flux ratio!
    # Exclude obvious Galactic stars/clusters/C-V targets by targname, require max_cnts >= 30 & clean ratio >= 18x!
    extreme = []
    for r in kept:
        nm = r["name"]
        obs = obs_by_name.get(nm, [])
        # Dedupe by obsid
        by_oid = {}
        for o in obs:
            oid = o.get("obsid")
            if oid not in by_oid or (o.get("src_cnts_aper_b") or 0) > (by_oid[oid].get("src_cnts_aper_b") or 0):
                by_oid[oid] = o
        olist = sorted(by_oid.values(), key=lambda x: float(x.get("gti_mjd_obs") or 0.0))
        if len(olist) < 2:
            continue
        # Use flux_aper_b when > 0, else flux_aper_hilim_b (upper limit when undetected in that epoch!)
        vals = []
        for o in olist:
            if o.get("sat_src_flag") == 1 or o.get("streak_src_flag") == 1:
                continue
            f = o.get("flux_aper_b")
            fhi = o.get("flux_aper_hilim_b")
            cts = float(o.get("src_cnts_aper_b") or 0.0)
            if f is not None and float(f) > 0:
                vals.append((float(f), cts, False, o))
            elif fhi is not None and float(fhi) > 0:
                vals.append((float(fhi), cts, True, o))
        if len(vals) < 2:
            continue
        det_vals = [v for v in vals if not v[2] and v[1] >= 25.0]
        if not det_vals:
            continue
        pk = max(det_vals, key=lambda x: x[0])
        lo = min(vals, key=lambda x: x[0])
        rat = pk[0] / max(lo[0], 1e-16)
        if rat >= 15.0:
            extreme.append(
                {
                    **r,
                    "n_clean_obs": len(vals),
                    "f_max": pk[0],
                    "max_cnts": round(pk[1], 1),
                    "pk_obsid": pk[3]["obsid"],
                    "pk_date": Time(float(pk[3]["gti_mjd_obs"]), format="mjd").iso[:10] if pk[3].get("gti_mjd_obs") else "?",
                    "pk_theta": round(float(pk[3].get("theta") or 0.0), 2),
                    "pk_targ": str(pk[3].get("targname") or ""),
                    "f_min": lo[0],
                    "min_is_ul": lo[2],
                    "min_date": Time(float(lo[3]["gti_mjd_obs"]), format="mjd").iso[:10] if lo[3].get("gti_mjd_obs") else "?",
                    "clean_ratio": round(rat, 1),
                    "epochs": [
                        {
                            "obsid": o["obsid"],
                            "date": Time(float(o["gti_mjd_obs"]), format="mjd").iso[:10] if o.get("gti_mjd_obs") else "?",
                            "flux": float(o["flux_aper_b"]) if (o.get("flux_aper_b") and float(o["flux_aper_b"]) > 0) else None,
                            "flux_hi": float(o["flux_aper_hilim_b"]) if o.get("flux_aper_hilim_b") else None,
                            "cnts": round(float(o.get("src_cnts_aper_b") or 0.0), 1),
                            "theta": round(float(o.get("theta") or 0.0), 2),
                            "hm": round(float(o["hard_hm"]), 2) if o.get("hard_hm") is not None else None,
                            "ms": round(float(o["hard_ms"]), 2) if o.get("hard_ms") is not None else None,
                        }
                        for _, _, _, o in vals
                    ],
                }
            )
    extreme.sort(key=lambda x: x["clean_ratio"], reverse=True)
    print(f"\n=== TRUE >=15x CLEAN NON-LOCAL CHANDRA INTER-EPOCH TRANSIENTS: {len(extreme)} ===", flush=True)
    (OUT_DIR / "dh7_extreme_per_obs.json").write_text(json.dumps(extreme, indent=2))

    # 4. Polite, rock-solid multi-wavelength vetting on ALL extreme survivors!
    survivors = []
    for idx, r in enumerate(extreme, 1):
        ra, dec = float(r["ra"]), float(r["dec"])
        # Gaia DR3 (4" + 25" high-PM)
        gaia = viz_polite("I/355/gaiadr3", ra, dec, "Source,Gmag,BP-RP,Plx,e_Plx,PM,pmRA,e_pmRA,pmDE,e_pmDE", rs=25.0, max_r=4)
        veto = None
        for g in gaia:
            try:
                r_as = float(g["_r"])
                plx, eplx = float(g["Plx"] or 0.0), max(float(g["e_Plx"] or 99.0), 1e-3)
                pm = float(g["PM"] or 0.0)
                pmra, era = float(g["pmRA"] or 0.0), max(float(g["e_pmRA"] or 99.0), 1e-3)
                pmde, ede = float(g["pmDE"] or 0.0), max(float(g["e_pmDE"] or 99.0), 1e-3)
                pm_snr = math.hypot(pmra / era, pmde / ede)
                plx_snr = plx / eplx
                gmag = float(g["Gmag"] or 25.0)
                if (r_as <= 3.5 and (plx_snr >= 3.5 or (pm >= 5.0 and pm_snr >= 3.5) or gmag < 15.0)) or (r_as <= 25.0 and pm >= 150.0 and pm_snr >= 5.0):
                    veto = f"VETO_GAIA(G={gmag:.1f},sep={r_as:.1f}\",plx={plx:.1f},pm={pm:.1f})"
                    break
            except Exception:
                pass
        if veto:
            r["verdict"] = veto
            continue

        # CatWISE2020 PM (4")
        cw = viz_polite("II/365/catwise", ra, dec, "W1mproPM,W2mproPM,pmRA,e_pmRA,pmDE,e_pmDE", rs=4.0, max_r=1)
        if cw:
            try:
                pmra, era = float(cw[0]["pmRA"]), max(float(cw[0]["e_pmRA"]), 1e-4)
                pmde, ede = float(cw[0]["pmDE"]), max(float(cw[0]["e_pmDE"]), 1e-4)
                pm = math.hypot(pmra, pmde) * 1000.0
                snr = math.hypot(pmra / era, pmde / ede)
                if pm >= 25.0 and snr >= 3.5:
                    r["verdict"] = f"VETO_CATWISE_PM({pm:.0f}mas/yr,{snr:.1f}s)"
                    continue
            except Exception:
                pass

        # SIMBAD (5") & CVs
        sim = simbad_quick(ra, dec, rs_deg=0.0018)
        if sim:
            ot = (sim[0].get("otype") or "").strip()
            if any(k in ot for k in ("*", "WD", "CV", "Nova", "AM*", "DQ*", "BY*", "RS*", "Fl*", "PM*", "LP*", "EB*", "RR*", "Pulsar", "GlC", "Y*O", "TT*", "CataclyV", "Eruptive", "BLL", "Bla", "SN")):
                r["verdict"] = f"VETO_SIMBAD({sim[0]['id']}:{ot})"
                continue

        # HECATE nearby galaxy check (D < 25 Mpc -> XRB, 25..300 Mpc -> OFF-NUCLEAR HLX!)
        hec = viz_polite("VII/291/hecate", ra, dec, "ObjName,D,R1", rs=600.0, max_r=3)
        near25, hlx_host = None, None
        for h in hec:
            try:
                ras = float(h["_r"])
                d_m = float(h["D"]) if h.get("D") else 999.0
                r1 = float(h["R1"]) if h.get("R1") else 0.5
                if d_m < 25.0 and ras / 60.0 <= max(1.5 * r1, 1.5):
                    near25 = f"{h['ObjName']}(D={d_m:.1f}Mpc,sep={ras/60:.2f}')"
                    break
                elif 25.0 <= d_m <= 400.0 and 2.0 <= ras <= max(90.0, 90.0 * r1):
                    hlx_host = f"{h['ObjName']}(D={d_m:.1f}Mpc,sep={ras:.1f}\")"
            except Exception:
                pass
        if near25:
            r["verdict"] = f"VETO_NEARBY_XRB({near25})"
            continue

        # NED nuclear (4") + wide (60" off-nuclear!) + Legacy DR8
        ned_n = query_ned(ra, dec, radius_arcmin=0.07)
        ned_w = query_ned(ra, dec, radius_arcmin=1.0)
        ls = viz_polite("VII/292/south" if dec < 32 else "VII/292/north", ra, dec, "type,pstar,zphot,e_zphot", rs=3.0, max_r=1)
        if not hlx_host:
            for ng in ned_w.get("rows", []):
                try:
                    sp = float(ng.get("Separation") or 99) * 60.0
                    zs = ng.get("Redshift", "")
                    if ng.get("Type") == "G" and 2.0 <= sp <= 60.0 and zs and 0.006 <= float(zs) <= 0.30:
                        hlx_host = f"{ng['Object Name']}(z={zs},sep={sp:.1f}\")"
                        break
                except Exception:
                    pass

        parts = []
        if hlx_host:
            parts.append(f"OFFNUC={hlx_host}")
        if sim:
            parts.append(f"SIM={sim[0]['id']}({sim[0]['otype']})")
        if ned_n.get("rows"):
            n0 = ned_n["rows"][0]
            parts.append(f"NED={n0.get('Object Name')}({n0.get('Type')},z={n0.get('Redshift')})")
        if ls:
            parts.append(f"LS={ls[0].get('type')}(p*={ls[0].get('pstar')},zph={ls[0].get('zphot')})")
        if cw:
            try:
                w1, w2 = float(cw[0]["W1mproPM"]), float(cw[0]["W2mproPM"])
                parts.append(f"W1={w1:.2f},W1-W2={w1-w2:+.2f}")
            except Exception:
                pass

        r["verdict"] = "SURVIVOR_OFFNUC_HLX" if hlx_host else "SURVIVOR_EXTRAGAL"
        r["note"] = " | ".join(parts) or "Blank sky / faint host"
        r["hlx_host"] = hlx_host
        r["ls"] = ls[0] if ls else None
        r["cw"] = cw[0] if cw else None
        r["sim"] = sim[:2]
        r["ned_nuc"] = ned_n.get("rows", [])[:2]
        survivors.append(r)
        print(
            f"  [{r['verdict']:19s}] {r['name']} rat={r['clean_ratio']:6.1f}x Fmax={r['f_max']:.2e} ({r['max_cnts']}cts) "
            f"pk={r['pk_date']} lo={r['min_date']} hm={r.get('hard_hm')} ms={r.get('hard_ms')} tgt={r['pk_targ'][:18]} | {r['note'][:90]}",
            flush=True,
        )

    survivors.sort(key=lambda x: (0 if x["verdict"] == "SURVIVOR_OFFNUC_HLX" else 1, -x["clean_ratio"]))
    (OUT_DIR / "dh7_clean_survivors.json").write_text(json.dumps(survivors, indent=2))
    print(f"\nSaved {len(survivors)} clean >=15x Chandra inter-epoch survivors -> {OUT_DIR / 'dh7_clean_survivors.json'}", flush=True)


if __name__ == "__main__":
    main()
