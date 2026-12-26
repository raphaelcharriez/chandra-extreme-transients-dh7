"""DH7 Top-5 Forensic Deep Dive:
For our 5 raw-evt2-verified extragalactic Chandra transients:
  - 2CXO J042534.3-083209 (z_phot~0.062 edge-on spiral, 29.4x raw, 19x hard!)
  - 2CXO J093200.7+082220 (z_phot~0.119 elliptical, >60x raw in 21 mo!)
  - 2CXO J142721.8-251851 (QSO/Sy1 W1-W2=+1.01, 17.7x raw, 16x hard + eRASS1!)
  - 2CXO J071959.7+853605 (16-yr monotonic >30x fade at Dec=+85.6)
  - 2CXO J142625.1+331709 (z_phot~0.269 Bootes galaxy, 21.4x raw)
Queries:
  1. CSC 2.1 ARF-corrected soft (0.5-1.2), medium (1.2-2.0), hard (2-7), broad (0.5-7 keV)
     fluxes for ALL epochs + SAME-OBSID bright sibling calibration control!
  2. Host IDs & spec-z: SIMBAD 15", NED 15", SDSS DR16/17 (V/154/sdss16), 2MASX (VII/233/xsc),
     6dFGS (VII/259/spectra), GLADE+ (VII/291/gladep), Milliquas (VII/294/catalog),
     EROSITA eRASS1 (J/A+A/682/A34/erass1-m), ROSAT 2RXS (J/A+A/588/A103/cat2rxs).
  3. 14-year AllWISE + NEOWISE-R seasonal W1/W2 light curves (IRSA TAP).
  4. ALeRCE ZTF cone search (5") for optical transients / alerts.
  5. Pan-STARRS color cutout for J071959.7+853605.
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import urllib.parse
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time

from xcube.dh6_fast_vet_and_t6b import simbad_quick
from xcube.dh7_chandra_interepoch_hlx import csc_tap
from xcube.dh7_per_obs_sieve import viz_polite
from xcube.xmm_dip_vet import curl_get, query_ned

OUT_DIR = Path("data/xcube/dh7_chandra_hlx")

TOP5 = [
    ("2CXO J042534.3-083209", 66.39293, -8.53596),
    ("2CXO J093200.7+082220", 143.00332, 8.37248),
    ("2CXO J142721.8-251851", 216.84095, -25.31420),
    ("2CXO J071959.7+853605", 109.99784, 85.60181),
    ("2CXO J142625.1+331709", 216.60468, 33.28581),
]


def irsa_neowise(ra: float, dec: float, rad_as: float = 4.0) -> list[dict]:
    """Fetch seasonal median W1/W2 from AllWISE (2010) + NEOWISE-R (2014-2024)."""
    rad_deg = rad_as / 3600.0
    q = (
        "SELECT mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, qual_frame, qi_fact, saa_sep, moon_masked "
        "FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},{rad_deg:.6f}))=1 "
        "AND qual_frame > 0"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync?QUERY=" + urllib.parse.quote(q) + "&FORMAT=CSV"
    ok, raw = curl_get(url, timeout=35)
    if not ok or b"mjd," not in raw:
        return []
    lines = raw.decode("utf-8", "replace").strip().splitlines()
    if len(lines) < 2:
        return []
    hdr = lines[0].split(",")
    idx = {k: i for i, k in enumerate(hdr)}
    pts = []
    for ln in lines[1:]:
        parts = ln.split(",")
        if len(parts) < len(hdr):
            continue
        try:
            mjd = float(parts[idx["mjd"]])
            w1 = float(parts[idx["w1mpro"]])
            ew1 = float(parts[idx["w1sigmpro"]])
            w2 = float(parts[idx["w2mpro"]])
            ew2 = float(parts[idx["w2sigmpro"]])
            pts.append((mjd, w1, ew1, w2, ew2))
        except Exception:
            continue
    if not pts:
        return []
    pts.sort()
    # Group into ~100-day visibility seasons
    seasons = []
    cur = [pts[0]]
    for p in pts[1:]:
        if p[0] - cur[-1][0] > 60.0:
            seasons.append(cur)
            cur = [p]
        else:
            cur.append(p)
    seasons.append(cur)
    out = []
    for s in seasons:
        if len(s) < 3:
            continue
        mjds = [x[0] for x in s]
        w1s = [x[1] for x in s]
        w2s = [x[3] for x in s]
        m_mjd = float(np.median(mjds))
        yr = 2000.0 + (m_mjd - 51544.5) / 365.25
        out.append({
            "yr": round(yr, 2),
            "mjd": round(m_mjd, 1),
            "n": len(s),
            "w1": round(float(np.median(w1s)), 3),
            "ew1": round(float(np.std(w1s) / math.sqrt(len(s))), 3),
            "w2": round(float(np.median(w2s)), 3),
            "ew2": round(float(np.std(w2s) / math.sqrt(len(s))), 3),
            "w1_w2": round(float(np.median(w1s) - np.median(w2s)), 3),
        })
    return out


def alerce_cone(ra: float, dec: float, rad_as: float = 5.0) -> list[dict]:
    url = f"https://api.alerce.online/ztf/v1/objects/?ra={ra:.6f}&dec={dec:.6f}&radius={rad_as}&page_size=5"
    ok, raw = curl_get(url, timeout=15)
    if not ok:
        return []
    try:
        j = json.loads(raw.decode("utf-8", "replace"))
        return [
            {
                "oid": x.get("oid"),
                "ndet": x.get("ndet"),
                "firstmjd": x.get("firstmjd"),
                "lastmjd": x.get("lastmjd"),
                "meanmag_g": x.get("meanmag_g"),
                "meanmag_r": x.get("meanmag_r"),
            }
            for x in j.get("items", [])
        ]
    except Exception:
        return []


def csc_band_fluxes_and_sibling(name: str, pk_obsid: int, lo_obsid: int) -> dict:
    q = (
        "SELECT o.obsid, o.gti_mjd_obs, o.livetime, o.theta, "
        "o.flux_aper_b, o.flux_aper_lolim_b, o.flux_aper_hilim_b, "
        "o.flux_aper_s, o.flux_aper_m, o.flux_aper_h, o.flux_aper_hilim_h, "
        "o.src_cnts_aper_b, o.src_cnts_aper_h "
        "FROM csc21.master_source m, csc21.master_stack_assoc a, "
        "csc21.stack_observation_assoc s, csc21.observation_source o "
        "WHERE m.name=a.name AND a.detect_stack_id=s.detect_stack_id AND a.region_id=s.region_id "
        "AND s.obsid=o.obsid AND s.obi=o.obi AND s.region_id=o.region_id "
        f"AND m.name='{name}'"
    )
    rows = csc_tap(q, timeout=45)
    # Find bright same-FOV sibling present in BOTH pk_obsid and lo_obsid
    q_sib = (
        "SELECT m.name, o.obsid, o.theta, o.src_cnts_aper_b, o.flux_aper_b "
        "FROM csc21.master_source m, csc21.master_stack_assoc a, "
        "csc21.stack_observation_assoc s, csc21.observation_source o "
        "WHERE m.name=a.name AND a.detect_stack_id=s.detect_stack_id AND a.region_id=s.region_id "
        "AND s.obsid=o.obsid AND s.obi=o.obi AND s.region_id=o.region_id "
        f"AND o.obsid IN ({pk_obsid},{lo_obsid}) AND o.src_cnts_aper_b >= 40 AND m.name <> '{name}'"
    )
    sib_rows = csc_tap(q_sib, timeout=45)
    by_s = {}
    for sr in sib_rows:
        by_s.setdefault(sr["name"], {})[int(sr["obsid"])] = sr
    siblings = []
    for snm, mp in by_s.items():
        if pk_obsid in mp and lo_obsid in mp:
            f1 = mp[pk_obsid].get("flux_aper_b")
            f2 = mp[lo_obsid].get("flux_aper_b")
            if f1 and f2 and float(f1) > 0 and float(f2) > 0:
                siblings.append({
                    "name": snm,
                    "f_pk": float(f1),
                    "f_lo": float(f2),
                    "ratio": round(float(f1) / float(f2), 2),
                    "cnts_pk": round(float(mp[pk_obsid].get("src_cnts_aper_b") or 0), 1),
                    "cnts_lo": round(float(mp[lo_obsid].get("src_cnts_aper_b") or 0), 1),
                })
    siblings.sort(key=lambda x: -(x["cnts_pk"] + x["cnts_lo"]))
    return {"band_rows": rows, "siblings": siblings[:5]}


def main() -> None:
    audit = json.loads((OUT_DIR / "dh7_raw_evt2_audit.json").read_text())
    by_nm = {x["name"]: x for x in audit}
    out = []

    for nm, ra, dec in TOP5:
        rec = by_nm[nm]
        print(f"\n==================== {nm} ({ra:.5f}, {dec:+.5f}) ====================", flush=True)
        csc_info = csc_band_fluxes_and_sibling(nm, rec["pk_obsid"], rec["lo_obsid"])
        print("  ARF-corrected CSC 2.1 fluxes:", flush=True)
        by_oid = {}
        for br in csc_info["band_rows"]:
            oid = int(br["obsid"])
            if oid not in by_oid or (br.get("src_cnts_aper_b") or 0) > (by_oid[oid].get("src_cnts_aper_b") or 0):
                by_oid[oid] = br
        for oid, br in sorted(by_oid.items(), key=lambda kv: float(kv[1].get("gti_mjd_obs") or 0)):
            dt = Time(float(br["gti_mjd_obs"]), format="mjd").iso[:10]
            print(
                f"    ObsID {oid:5d} ({dt}): F_b={br.get('flux_aper_b')} (hi={br.get('flux_aper_hilim_b')}) "
                f"| F_s={br.get('flux_aper_s')} F_m={br.get('flux_aper_m')} F_h={br.get('flux_aper_h')} (hi_h={br.get('flux_aper_hilim_h')}) "
                f"| cts_b={br.get('src_cnts_aper_b')} cts_h={br.get('src_cnts_aper_h')}",
                flush=True,
            )
        print(f"  Same-FOV siblings ({len(csc_info['siblings'])}): {csc_info['siblings'][:3]}", flush=True)

        sim15 = simbad_quick(ra, dec, rs_deg=0.0042)
        ned15 = query_ned(ra, dec, radius_arcmin=0.25)
        ned_rows = [(x.get("Object Name"), x.get("Type"), x.get("Redshift"), round(float(x.get("Separation") or 99) * 60.0, 1)) for x in (ned15 or {}).get("rows", [])[:6]]
        sdss = viz_polite("V/154/sdss16", ra, dec, "objID,cl,umag,gmag,rmag,imag,zmag,zsp,zph", rs=5.0, max_r=2)
        twomasx = viz_polite("VII/233/xsc", ra, dec, "2MASX,J.K20e,H.K20e,K.K20e,r.K20e", rs=8.0, max_r=2)
        sixdf = viz_polite("VII/259/spectra", ra, dec, "6dFGS,z,q_z", rs=10.0, max_r=2)
        glade = viz_polite("VII/291/gladep", ra, dec, "GWGC,HyperLEDA,2MASS,zhelio,dL,Bmag,Kmag", rs=15.0, max_r=2)
        mq = viz_polite("VII/294/catalog", ra, dec, "Name,Type,z,Rmag,Bmag", rs=6.0, max_r=2)
        erass = viz_polite("J/A+A/682/A34/erass1-m", ra, dec, "IAUName,MLFlux1,e_MLFlux1,DET_LIKE_0,MLFluxP1,MLFluxP2,MLFluxP3", rs=15.0, max_r=2)
        rxs = viz_polite("J/A+A/588/A103/cat2rxs", ra, dec, "2RXS,Cts,Exp,Flux,HR1", rs=30.0, max_r=2)
        ztf = alerce_cone(ra, dec, rad_as=5.0)
        neo = irsa_neowise(ra, dec, rad_as=4.0)

        print(f"  SIMBAD15={sim15}", flush=True)
        print(f"  NED15={ned_rows}", flush=True)
        print(f"  SDSS16={sdss} | 2MASX={twomasx} | 6dFGS={sixdf}", flush=True)
        print(f"  GLADE+={glade} | Milliquas={mq}", flush=True)
        print(f"  eRASS1={erass} | 2RXS={rxs} | ZTF_ALeRCE={ztf}", flush=True)
        if neo:
            w1s = [x["w1"] for x in neo]
            w2s = [x["w2"] for x in neo]
            print(f"  NEOWISE ({len(neo)} seasons, {neo[0]['yr']}..{neo[-1]['yr']}): dW1={max(w1s)-min(w1s):.3f}, dW2={max(w2s)-min(w2s):.3f}", flush=True)
            for s in neo:
                print(f"    {s['yr']:6.2f} (n={s['n']:2d}): W1={s['w1']:.3f}±{s['ew1']:.3f}, W2={s['w2']:.3f}±{s['ew2']:.3f}, W1-W2={s['w1_w2']:+.3f}", flush=True)
        else:
            print("  NEOWISE: none", flush=True)

        out.append({
            "name": nm,
            "ra": ra,
            "dec": dec,
            "csc_bands": list(by_oid.values()),
            "siblings": csc_info["siblings"],
            "simbad15": sim15,
            "ned15": ned_rows,
            "sdss16": sdss,
            "twomasx": twomasx,
            "sixdf": sixdf,
            "glade": glade,
            "milliquas": mq,
            "erass1": erass,
            "rxs": rxs,
            "ztf": ztf,
            "neowise": neo,
        })

    # Fetch Pan-STARRS cutout for J071959.7+853605 (Dec=+85.6)
    p = subprocess.run(
        ["curl", "-sL", "--max-time", "20",
         "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra=109.99784&dec=85.60181&filters=gri"],
        capture_output=True, text=True,
    )
    if p.returncode == 0 and ".fits" in p.stdout:
        fmap = {}
        for ln in p.stdout.strip().splitlines()[1:]:
            cols = ln.split()
            if len(cols) >= 8:
                fmap[cols[4]] = cols[7]
        if all(k in fmap for k in ("g", "r", "i")):
            url = (
                "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?"
                f"red={fmap['i']}&green={fmap['r']}&blue={fmap['g']}&ra=109.99784&dec=85.60181&size=120&output_size=240&autoscale=99.5"
            )
            outp = OUT_DIR / "cutouts" / "J071959_7p853605_ps1_30as.jpg"
            subprocess.run(["curl", "-sL", "--max-time", "25", "-o", str(outp), url], check=False)
            print(f"\nSaved PS1 cutout for J071959.7+853605: {outp} ({outp.stat().st_size if outp.exists() else 0} bytes)", flush=True)

    (OUT_DIR / "dh7_top5_deepdive.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/xcube/dh7_chandra_hlx/dh7_top5_deepdive.json", flush=True)


if __name__ == "__main__":
    main()
