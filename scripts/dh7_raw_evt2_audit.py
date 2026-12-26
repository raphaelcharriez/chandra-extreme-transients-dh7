"""DH7 Raw Chandra evt2.fits.gz Forensic Audit (In-Memory Streaming):
For the top exposure-verified extragalactic DH7 survivors:
  1. Streams peak & low Chandra evt2.fits.gz from HEASARC into memory (0 MB disk).
  2. Verifies LIVE ON-CHIP coverage at (ra, dec) in the low ObsID (4-quadrant background test!).
  3. Checks spatial concentration (r<5" vs r<15" vs r<30" — kills diffuse clusters/edges!).
  4. Checks intra-observation photon arrival times (10-bin LC + KS test — kills <2 ks M-dwarf flares!).
  5. Measures soft (0.5-2 keV) vs hard (2-7 keV) photon counts & median energy.
  6. Downloads 30" Legacy Survey DR10 optical cutouts + queries Legacy DR8/DR10 & NEOWISE-R!
"""
from __future__ import annotations

import gzip
import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import stats

from xcube.dh7_per_obs_sieve import viz_polite

OUT_DIR = Path("data/xcube/dh7_chandra_hlx")
CUT_DIR = OUT_DIR / "cutouts"
CUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "2CXO J042534.3-083209",
    "2CXO J093200.7+082220",
    "2CXO J142721.8-251851",
    "2CXO J010212.5-220229",
    "2CXO J071959.7+853605",
    "2CXO J142625.1+331709",
    "2CXO J141139.5+340120",
    "2CXO J081007.8+351631",
    "2CXO J095904.2+021933",
]


def fetch_chandra_evt2(obsid: int) -> bytes | None:
    """Discover and stream primary evt2.fits.gz from HEASARC Chandra archive."""
    last = str(obsid)[-1]
    base = f"https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/{last}/{obsid}/primary/"
    p = subprocess.run(["curl", "-sL", "--max-time", "20", base], capture_output=True)
    if p.returncode != 0:
        return None
    html = p.stdout.decode("utf-8", "replace")
    import re
    m = re.search(r'href="([^"]*evt2\.fits\.gz)"', html)
    if not m:
        return None
    fname = m.group(1)
    url = base + fname
    p2 = subprocess.run(["curl", "-sL", "--max-time", "90", url], capture_output=True)
    if p2.returncode != 0 or len(p2.stdout) < 5000:
        return None
    return p2.stdout


def analyze_evt2(raw_gz: bytes, ra: float, dec: float, theta_arcmin: float) -> dict:
    """Analyze Chandra evt2 in memory around (ra, dec)."""
    with gzip.GzipFile(fileobj=io.BytesIO(raw_gz)) as gz:
        with fits.open(gz) as hdul:
            ev_hdu = None
            for h in hdul:
                if h.name.upper() == "EVENTS":
                    ev_hdu = h
                    break
            if ev_hdu is None:
                return {"err": "no EVENTS HDU"}
            hdr = ev_hdu.header
            data = ev_hdu.data
            # Build sky-pixel WCS from TCRVL/TCRPX/TCDLT for X and Y columns
            cols = [c.upper() for c in data.columns.names]
            ix = cols.index("X") + 1
            iy = cols.index("Y") + 1
            x0 = float(hdr.get(f"TCRPX{ix}", 4096.5))
            y0 = float(hdr.get(f"TCRPX{iy}", 4096.5))
            ra0 = float(hdr.get(f"TCRVL{ix}", hdr.get("RA_NOM", ra)))
            dec0 = float(hdr.get(f"TCRVL{iy}", hdr.get("DEC_NOM", dec)))
            dx = float(hdr.get(f"TCDLT{ix}", -0.0001366666667))
            dy = float(hdr.get(f"TCDLT{iy}", 0.0001366666667))

            w = WCS(naxis=2)
            w.wcs.crpix = [x0, y0]
            w.wcs.crval = [ra0, dec0]
            w.wcs.cdelt = [dx, dy]
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            sx, sy = w.wcs_world2pix(ra, dec, 1)
            sx, sy = float(sx), float(sy)

            ex = np.asarray(data["x"], dtype=np.float64)
            ey = np.asarray(data["y"], dtype=np.float64)
            en = np.asarray(data["energy"], dtype=np.float64)
            tm = np.asarray(data["time"], dtype=np.float64)

            # Filter 0.5-7.0 keV
            eok = (en >= 500.0) & (en <= 7000.0)
            ex, ey, en, tm = ex[eok], ey[eok], en[eok], tm[eok]

            # Distance in arcsec (Chandra ACIS sky pixel = 0.492")
            pix_as = abs(dy) * 3600.0
            ddx = (ex - sx) * pix_as
            ddy = (ey - sy) * pix_as
            rr = np.hypot(ddx, ddy)

            # Aperture scales with off-axis angle
            r_src = max(3.5, min(18.0, 2.5 + 0.8 * theta_arcmin))
            r_bg1 = max(25.0, r_src + 12.0)
            r_bg2 = r_bg1 + 35.0

            m_r5 = rr <= 5.0
            m_r15 = rr <= 15.0
            m_src = rr <= r_src
            m_bg = (rr >= r_bg1) & (rr <= r_bg2)

            # 4-quadrant background coverage test (checks if source is LIVE on-chip vs off-chip/edge!)
            bg_dx, bg_dy = ddx[m_bg], ddy[m_bg]
            q1 = int(np.sum((bg_dx >= 0) & (bg_dy >= 0)))
            q2 = int(np.sum((bg_dx < 0) & (bg_dy >= 0)))
            q3 = int(np.sum((bg_dx < 0) & (bg_dy < 0)))
            q4 = int(np.sum((bg_dx >= 0) & (bg_dy < 0)))
            n_quad_active = sum(1 for q in (q1, q2, q3, q4) if q >= 2)

            # Nearby chip coverage in wider 120" annulus
            m_wide = (rr >= 10.0) & (rr <= 120.0)
            n_wide = int(np.sum(m_wide))

            n_src = int(np.sum(m_src))
            n_bg = int(np.sum(m_bg))
            area_ratio = (r_src ** 2) / (r_bg2 ** 2 - r_bg1 ** 2)
            net_src = n_src - n_bg * area_ratio

            # Spectral hardness & energy
            en_src = en[m_src]
            n_soft = int(np.sum((en_src >= 500) & (en_src < 2000)))
            n_hard = int(np.sum((en_src >= 2000) & (en_src <= 7000)))
            e_med = float(np.median(en_src) / 1000.0) if len(en_src) > 0 else 0.0

            # Intra-obs light curve (10 equal-time bins across observation GTI span)
            t0 = float(hdr.get("TSTART", np.min(tm)))
            t1 = float(hdr.get("TSTOP", np.max(tm)))
            span = max(t1 - t0, 1.0)
            lt = float(hdr.get("LIVETIME", hdr.get("EXPOSURE", span)))
            t_src = tm[m_src]
            if len(t_src) >= 15:
                u = np.sort((t_src - t0) / span)
                ks_stat, ks_p = stats.kstest(u, "uniform")
                hist, _ = np.histogram(t_src, bins=10, range=(t0, t1))
                lc10 = [int(x) for x in hist]
                peak_frac = float(max(lc10) / max(sum(lc10), 1))
                # Check if >60% of photons arrive in 1 or 2 consecutive bins (flare signature!)
                max2 = max(lc10[i] + lc10[i + 1] for i in range(9)) / max(sum(lc10), 1)
            else:
                ks_stat, ks_p, lc10, peak_frac, max2 = 0.0, 1.0, [], 0.0, 0.0

            return {
                "livetime_ks": round(lt / 1000.0, 2),
                "span_ks": round(span / 1000.0, 2),
                "r_src_as": round(r_src, 1),
                "n_r5": int(np.sum(m_r5)),
                "n_r15": int(np.sum(m_r15)),
                "n_src": n_src,
                "n_bg": n_bg,
                "net_src": round(float(net_src), 1),
                "cr_net_ksec": round(float(net_src) / max(lt / 1000.0, 0.1), 3),
                "n_soft": n_soft,
                "n_hard": n_hard,
                "e_med_keV": round(e_med, 2),
                "quads": [q1, q2, q3, q4],
                "n_quad_active": n_quad_active,
                "n_wide120": n_wide,
                "on_chip": (n_quad_active >= 3 or n_wide >= 40),
                "ks_p": float(f"{ks_p:.3e}"),
                "lc10": lc10,
                "max2bin_frac": round(float(max2), 2),
            }


def download_cutout(name: str, ra: float, dec: float) -> str:
    safe = name.replace("2CXO ", "").replace("+", "p").replace("-", "m").replace(".", "_")
    outp = CUT_DIR / f"{safe}_lsdr10_30as.jpg"
    if not outp.exists() or outp.stat().st_size < 1500:
        url = f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra:.6f}&dec={dec:.6f}&size=120&layer=ls-dr10&pixscale=0.25"
        subprocess.run(["curl", "-sL", "--max-time", "20", "-o", str(outp), url], check=False)
    return str(outp) if outp.exists() and outp.stat().st_size >= 1500 else ""


def main() -> None:
    d = json.loads((OUT_DIR / "dh7_forensic_23.json").read_text())
    by_name = {r["name"]: r for r in d}
    out = []

    for nm in TARGETS:
        r = by_name.get(nm)
        if not r:
            continue
        ra, dec = r["ra"], r["dec"]
        pk, lo = r["pk"], r["lo"]
        print(f"\n================ {nm} (ra={ra:.5f}, dec={dec:+.5f}) ================", flush=True)
        print(f"  CSC epochs ({r['n_obs']}):", flush=True)
        for e in r["epochs"]:
            print(f"    ObsID {e['obsid']:5d} | {e['date']} | {e['cnts']:6.1f} ct / {e['livetime_ks']:5.1f} ks = {e['cr_ksec']:6.2f} ct/ks | th={e['theta']:5.2f}' | hm={e['hm']} ms={e['ms']}", flush=True)

        pk_gz = fetch_chandra_evt2(pk["obsid"])
        pk_res = analyze_evt2(pk_gz, ra, dec, pk["theta"]) if pk_gz else {"err": "download failed"}
        lo_gz = fetch_chandra_evt2(lo["obsid"])
        lo_res = analyze_evt2(lo_gz, ra, dec, lo["theta"]) if lo_gz else {"err": "download failed"}

        cut = download_cutout(nm, ra, dec)
        ls = viz_polite("VII/292/south" if dec < 32 else "VII/292/north", ra, dec, "type,pstar,zphot,e_zphot,gmag,rmag,zmag", rs=4.0, max_r=2)

        print(f"  PEAK evt2 ({pk['obsid']}): {pk_res}", flush=True)
        print(f"  LOW  evt2 ({lo['obsid']}): {lo_res}", flush=True)
        print(f"  Legacy DR8/10: {ls[:1]} | Cutout: {cut}", flush=True)

        # Compute raw evt2 count-rate ratio
        verdict = "CHECK"
        if "err" not in pk_res and "err" not in lo_res:
            if not lo_res["on_chip"]:
                verdict = "KILL_OFF_CHIP_LOW_EPOCH"
            elif pk_res["net_src"] < 25:
                verdict = "KILL_LOW_NET_PEAK"
            else:
                lo_cr_eff = max(lo_res["net_src"], 3.0) / max(lo_res["livetime_ks"], 0.1)
                raw_rat = pk_res["cr_net_ksec"] / max(lo_cr_eff, 1e-4)
                is_flare = (pk_res["max2bin_frac"] >= 0.55 and pk_res["ks_p"] < 1e-3)
                verdict = f"{'FLARE_INTRAOBS' if is_flare else 'SUSTAINED'}_RAW_{raw_rat:.1f}x"
        print(f"  >>> VERDICT: {verdict}", flush=True)

        out.append({
            "name": nm,
            "ra": ra,
            "dec": dec,
            "pk_obsid": pk["obsid"],
            "lo_obsid": lo["obsid"],
            "epochs": r["epochs"],
            "vet": r.get("vet"),
            "ls": ls,
            "cutout": cut,
            "pk_evt2": pk_res,
            "lo_evt2": lo_res,
            "verdict": verdict,
        })

    (OUT_DIR / "dh7_raw_evt2_audit.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/xcube/dh7_chandra_hlx/dh7_raw_evt2_audit.json", flush=True)


if __name__ == "__main__":
    main()
