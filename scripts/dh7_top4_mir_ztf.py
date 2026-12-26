"""Fast Gator CGI 14-year AllWISE + NEOWISE-R MIR light curves for our 4 DH7 Chandra gems
+ full ALeRCE ZTF light curve for ZTF20aapslcw (AT 2021ahpm = 2CXO J042534.3-083209).
"""
from __future__ import annotations

import json
import math
import urllib.parse
from pathlib import Path

import numpy as np
from xcube.dh5_precision_deepdive import gator_neowise
from xcube.xmm_dip_vet import curl_get

OUT_DIR = Path("data/xcube/dh7_chandra_hlx")

TOP4 = [
    ("2CXO J042534.3-083209", 66.39293, -8.53596),
    ("2CXO J093200.7+082220", 143.00332, 8.37248),
    ("2CXO J142721.8-251851", 216.84095, -25.31420),
    ("2CXO J071959.7+853605", 109.99784, 85.60181),
]


def gator_allwise(ra: float, dec: float, rs: float = 3.0) -> list[dict]:
    url = (
        "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query?"
        + urllib.parse.urlencode(
            {
                "catalog": "allwise_p3as_mep",
                "spatial": "cone",
                "objstr": f"{ra:.6f} {dec:+.6f}",
                "radius": str(rs),
                "radunits": "arcsec",
                "outfmt": "1",
                "selcols": "mjd,w1mpro_ep,w1sigmpro_ep,w2mpro_ep,w2sigmpro_ep,qi_fact,saa_sep",
            }
        )
    )
    ok, raw = curl_get(url, timeout=25)
    if not ok:
        return []
    cols = []
    pts = []
    for ln in raw.decode("utf-8", "replace").splitlines():
        if ln.startswith("|") and not cols:
            cols = [c.strip() for c in ln.strip("|").split("|")]
            continue
        if ln.startswith("\\") or ln.startswith("|") or not ln.strip():
            continue
        parts = ln.split()
        if len(parts) < len(cols):
            continue
        rec = dict(zip(cols, parts))
        try:
            if float(rec.get("qi_fact", "0")) < 0.5 or float(rec.get("saa_sep", "0")) < 5:
                continue
            mjd = float(rec["mjd"])
            w1 = float(rec["w1mpro_ep"])
            w2 = float(rec["w2mpro_ep"])
            pts.append((mjd, w1, w2))
        except Exception:
            continue
    if not pts:
        return []
    pts.sort()
    vis = [[pts[0]]]
    for p in pts[1:]:
        if p[0] - vis[-1][-1][0] > 60:
            vis.append([p])
        else:
            vis[-1].append(p)
    out = []
    for v in vis:
        if len(v) < 3:
            continue
        m = float(np.median([x[0] for x in v]))
        w1 = float(np.median([x[1] for x in v]))
        w2 = float(np.median([x[2] for x in v]))
        e1 = float(np.std([x[1] for x in v]) / math.sqrt(len(v)))
        e2 = float(np.std([x[2] for x in v]) / math.sqrt(len(v)))
        out.append({
            "src": "AllWISE",
            "yr": round(2000.0 + (m - 51544.5) / 365.25, 2),
            "mjd": round(m, 1),
            "n": len(v),
            "w1": round(w1, 3),
            "ew1": round(e1, 3),
            "w2": round(w2, 3),
            "ew2": round(e2, 3),
            "w1_w2": round(w1 - w2, 3),
        })
    return out


def alerce_dets(oid: str) -> list[dict]:
    url = f"https://api.alerce.online/ztf/v1/objects/{oid}/detections"
    ok, raw = curl_get(url, timeout=20)
    if not ok:
        return []
    try:
        arr = json.loads(raw.decode("utf-8", "replace"))
        return [
            {
                "mjd": round(float(d["mjd"]), 2),
                "yr": round(2000.0 + (float(d["mjd"]) - 51544.5) / 365.25, 2),
                "fid": d.get("fid"),
                "magpsf": round(float(d["magpsf"]), 3) if d.get("magpsf") is not None else None,
                "magpsf_corr": round(float(d["magpsf_corr"]), 3) if d.get("magpsf_corr") is not None else None,
                "isdiffpos": d.get("isdiffpos"),
            }
            for d in arr
        ]
    except Exception:
        return []


def main() -> None:
    res = {}
    for nm, ra, dec in TOP4:
        print(f"\n================ {nm} ================", flush=True)
        aw = gator_allwise(ra, dec, rs=3.0)
        nw = gator_neowise(ra, dec, rs=3.0)
        nw_clean = []
        for v in nw:
            m = float(v["mjd"])
            w1 = float(v["w1"]) if v.get("w1") is not None else None
            w2 = float(v["w2"]) if v.get("w2") is not None else None
            if w1 is None or w2 is None:
                continue
            nw_clean.append({
                "src": "NEOWISE",
                "yr": round(2000.0 + (m - 51544.5) / 365.25, 2),
                "mjd": round(m, 1),
                "n": int(v["n"]),
                "w1": round(w1, 3),
                "ew1": round(float(v.get("w1_err", 0.02)), 3),
                "w2": round(w2, 3),
                "ew2": round(float(v.get("w2_err", 0.02)), 3),
                "w1_w2": round(w1 - w2, 3),
            })
        all_mir = sorted(aw + nw_clean, key=lambda x: x["mjd"])
        if all_mir:
            w1s = [x["w1"] for x in all_mir]
            w2s = [x["w2"] for x in all_mir]
            print(f"  MIR ({len(all_mir)} seasons, {all_mir[0]['yr']}..{all_mir[-1]['yr']}): dW1={max(w1s)-min(w1s):.3f}, dW2={max(w2s)-min(w2s):.3f}", flush=True)
            for s in all_mir:
                print(f"    {s['yr']:6.2f} [{s['src']:7s} n={s['n']:2d}]: W1={s['w1']:.3f}±{s['ew1']:.3f}  W2={s['w2']:.3f}±{s['ew2']:.3f}  W1-W2={s['w1_w2']:+.3f}", flush=True)
        else:
            print("  MIR: none", flush=True)
        res[nm] = {"mir": all_mir}

    ztf = alerce_dets("ZTF20aapslcw")
    print(f"\n================ ZTF20aapslcw (AT 2021ahpm) ({len(ztf)} dets) ================", flush=True)
    for fid, band in [(1, "g"), (2, "r")]:
        sub = [d for d in ztf if d["fid"] == fid]
        pos = [d for d in sub if d["isdiffpos"] == 1]
        neg = [d for d in sub if d["isdiffpos"] == -1]
        if sub:
            mags = [d["magpsf"] for d in sub if d["magpsf"] is not None]
            print(f"  Band {band}: {len(sub)} dets (+:{len(pos)}, -:{len(neg)}), yr={sub[0]['yr']}..{sub[-1]['yr']}, diff_mag={min(mags):.2f}..{max(mags):.2f}", flush=True)
            for d in sub[:5]:
                print(f"    {d['yr']} (MJD {d['mjd']}): diff_mag={d['magpsf']} (pos={d['isdiffpos']}), corr={d['magpsf_corr']}", flush=True)
            if len(sub) > 7:
                print("    ...", flush=True)
                for d in sub[-4:]:
                    print(f"    {d['yr']} (MJD {d['mjd']}): diff_mag={d['magpsf']} (pos={d['isdiffpos']}), corr={d['magpsf_corr']}", flush=True)
    res["ZTF20aapslcw"] = ztf

    (OUT_DIR / "dh7_top4_mir_ztf.json").write_text(json.dumps(res, indent=2))
    print("\nSaved data/xcube/dh7_chandra_hlx/dh7_top4_mir_ztf.json", flush=True)


if __name__ == "__main__":
    main()
