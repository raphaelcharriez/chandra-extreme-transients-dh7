"""Build Paper #6 (DH7: Three Extreme Extragalactic X-Ray Transients in Chandra CSC 2.1):
1. Generates publication-grade 300-dpi 3-panel multi-observatory figure
   data/xcube/paper6_dh7_chandra/fig1_dh7_chandra_transients.png
   (Panel A: 2CXO J042534.3-083209 / PGC 146275 / AT 2021ahpm 22-yr Chandra+WISE+ZTF cycle;
    Panel B: 2CXO J093200.7+082220 / SDSS J093200.78+082221.1 21-month on-axis turn-on/vanishing;
    Panel C: 2CXO J142721.8-251851 30-yr ROSAT->Chandra->eRASS1 shut-off & rebound + steady MIR;
    each panel with embedded 30" Legacy DR10 optical cutout!).
2. Writes strict RNAAS LaTeX manuscript (<=150w abstract, <=1500w total, 1 fig, 1 table,
   <=10 refs, zero undefined citations, zero brace errors) + README + Overleaf .zip!
"""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

DH7_DIR = Path("data/xcube/dh7_chandra_hlx")
OUT_DIR = Path("data/xcube/paper6_dh7_chandra")
SUB_DIR = OUT_DIR / "rnaas_submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def make_figure() -> Path:
    mir_ztf = json.loads((DH7_DIR / "dh7_top4_mir_ztf.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.labelsize": 8.6,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 6.9,
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(3, 1, figsize=(7.8, 9.1), dpi=300)
    plt.subplots_adjust(hspace=0.40, left=0.105, right=0.885, top=0.955, bottom=0.06)

    # ------------------------------------------------------------------
    # PANEL A: 2CXO J042534.3-083209 (PGC 146275 / AT 2021ahpm, z=0.0498)
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.errorbar([2003.62], [16.54], yerr=[0.47], fmt="o", color="#1b4f9c", ms=7, lw=1.4,
                capsize=3, zorder=6, label="Chandra 0.5–7 keV (×10⁻¹³)")
    ax.errorbar([2017.91], [1.22], yerr=[0.28], fmt="o", color="#1b4f9c", ms=7, lw=1.4,
                capsize=3, zorder=6)
    ax.plot([2003.62, 2017.91], [16.54, 1.22], "--", color="#1b4f9c", lw=1.1, alpha=0.65)
    ax.errorbar([2003.62, 2017.91], [9.52, 0.67], yerr=[0.50, 0.09], fmt="s", color="#0e8a8a",
                ms=5.2, lw=1.1, capsize=2.5, zorder=5, label="Chandra 2–7 keV (17× hard drop)")
    ax.set_yscale("log")
    ax.set_ylim(0.32, 95.0)
    ax.set_xlim(2002.0, 2026.8)
    ax.set_ylabel(r"$F_X$ ($10^{-13}$ erg s$^{-1}$ cm$^{-2}$)", color="#1b4f9c")
    ax.tick_params(axis="y", colors="#1b4f9c")
    ax.grid(True, alpha=0.22, lw=0.6)

    ax.axvspan(2021.78, 2025.86, color="#f5a623", alpha=0.15, zorder=1)
    ax.text(2023.82, 0.50, "ZTF20aapslcw\n(AT 2021ahpm)\n52 +flux alerts",
            ha="center", va="bottom", fontsize=6.7, color="#9a5b00", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#fff8eb", ec="#e09a2b", lw=0.7, alpha=0.92))

    ax2 = ax.twinx()
    m04 = mir_ztf["2CXO J042534.3-083209"]["mir"]
    myr = [s["yr"] for s in m04]
    mw2 = [s["w2"] for s in m04]
    me2 = [s["ew2"] for s in m04]
    ax2.errorbar(myr, mw2, yerr=me2, fmt="^-", color="#c0392b", ms=4.0, lw=1.1, capsize=2,
                 zorder=4, label="AllWISE/NEOWISE W2 (mag)")
    ax2.set_ylim(13.18, 12.02)
    ax2.set_ylabel("WISE W2 (mag)", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")
    ax2.annotate("2022.65 MIR peak\n(ΔW2 = −0.36 mag, >11σ)",
                 xy=(2022.65, 12.408), xytext=(2014.4, 12.22),
                 fontsize=6.9, color="#a82315", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))

    ax.annotate("27× raw / 17× hard drop\n(siblings: 0.4–1.6×)",
                xy=(2014.0, 2.2), xytext=(2008.2, 0.52),
                fontsize=7.0, color="#1b4f9c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1b4f9c", lw=0.6, alpha=0.9))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.13, 0.99),
              frameon=True, framealpha=0.92, ncol=1)
    ax.set_title(r"A. 2CXO J042534.3−083209 (PGC 146275 / AT 2021ahpm, $z=0.0498$): Shut-Off & Optical/MIR Re-Ignition",
                 fontweight="bold", pad=5)

    cpath = DH7_DIR / "cutouts" / "J042534_3m083209_lsdr10_30as.jpg"
    if cpath.exists():
        ins = inset_axes(ax, width="13.5%", height="50%", loc="lower left",
                         bbox_to_anchor=(0.015, 0.08, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        ins.imshow(mpimg.imread(cpath))
        ins.plot(60, 60, "+", color="#00ffff", ms=6, mew=1.0)
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(1.0)
        ins.set_xlabel("LS DR10 30″", fontsize=5.9, labelpad=1.5)

    # ------------------------------------------------------------------
    # PANEL B: 2CXO J093200.7+082220 (SDSS J093200.78+082221.1, z=0.125)
    # ------------------------------------------------------------------
    ax = axes[1]
    ax.errorbar([2008.01], [0.0528], yerr=[[0.025], [0.041]], fmt="o", color="#1b4f9c", ms=6.5, lw=1.3, capsize=3,
                label="Chandra 0.5–7 keV (×10⁻¹³)")
    ax.errorbar([2016.26], [0.5776], yerr=[0.054], fmt="o", color="#1b4f9c", ms=7.2, lw=1.4, capsize=3, zorder=6)
    ax.errorbar([2018.01], [0.0202], yerr=[0.008], uplims=True, fmt="v", color="#1b4f9c", ms=7, lw=1.4, zorder=6)
    ax.plot([2008.01, 2016.26, 2018.01], [0.0528, 0.5776, 0.0202], "--", color="#1b4f9c", lw=1.1, alpha=0.65)
    ax.errorbar([2016.26], [0.4267], yerr=[0.054], fmt="s", color="#0e8a8a", ms=5.5, lw=1.2, capsize=2.5,
                label="Chandra 2–7 keV (72 net cts → 0)")
    ax.errorbar([2018.01], [0.0331], yerr=[0.012], uplims=True, fmt="v", color="#0e8a8a", ms=5.5, lw=1.1)

    ax.set_yscale("log")
    ax.set_ylim(0.006, 3.2)
    ax.set_xlim(2006.5, 2025.5)
    ax.set_ylabel(r"$F_X$ ($10^{-13}$ erg s$^{-1}$ cm$^{-2}$)", color="#1b4f9c")
    ax.tick_params(axis="y", colors="#1b4f9c")
    ax.grid(True, alpha=0.22, lw=0.6)

    ax.annotate("Turn-on: 156 net cts\n" + r"($L_X = 2.5\times10^{42}$ erg/s)",
                xy=(2016.26, 0.62), xytext=(2010.8, 1.15),
                fontsize=7.0, color="#1b4f9c", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1b4f9c", lw=0.9))
    ax.annotate("Vanished >28.6× in 21 mo\n(−0.2±3.3 net cts; siblings 0.7–1.5×)",
                xy=(2018.01, 0.018), xytext=(2019.0, 0.011),
                fontsize=6.9, color="#1b4f9c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1b4f9c", lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#1b4f9c", lw=0.9))

    ax2 = ax.twinx()
    m09 = mir_ztf["2CXO J093200.7+082220"]["mir"]
    ax2.errorbar([s["yr"] for s in m09], [s["w2"] for s in m09], yerr=[s["ew2"] for s in m09],
                 fmt="^-", color="#c0392b", ms=3.8, lw=1.0, alpha=0.85, capsize=1.8, label="AllWISE/NEOWISE W2 (mag)")
    ax2.set_ylim(14.65, 13.50)
    ax2.set_ylabel("WISE W2 (mag)", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92)
    ax.set_title(r"B. 2CXO J093200.7+082220 (SDSS J093200.78+082221.1, $z\approx0.125$, E/S0): Turn-On & 21-Mo Vanishing",
                 fontweight="bold", pad=5)

    cpath2 = DH7_DIR / "cutouts" / "J093200_7p082220_lsdr10_30as.jpg"
    if cpath2.exists():
        ins2 = inset_axes(ax, width="13.5%", height="50%", loc="upper left",
                          bbox_to_anchor=(0.015, 0.36, 0.98, 0.58), bbox_transform=ax.transAxes, borderpad=0)
        ins2.imshow(mpimg.imread(cpath2))
        ins2.plot(60, 60, "+", color="#00ffff", ms=6, mew=1.0)
        ins2.set_xticks([]); ins2.set_yticks([])
        for sp in ins2.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(1.0)
        ins2.set_xlabel("LS DR10 30″", fontsize=5.9, labelpad=1.5)

    # ------------------------------------------------------------------
    # PANEL C: 2CXO J142721.8-251851 (Uncatalogued QSO: ROSAT -> Chandra -> eRASS1)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.errorbar([2002.49, 2008.44], [1.832, 0.0916], yerr=[0.125, 0.021], fmt="o-", color="#1b4f9c",
                ms=7, lw=1.3, capsize=3, zorder=6, label="Chandra 0.5–7 keV (20.0× drop)")
    ax.errorbar([2002.49, 2008.44], [1.318, 0.0712], yerr=[0.10, 0.018], fmt="s:", color="#0e8a8a",
                ms=5.2, lw=1.1, capsize=2.5, zorder=5, label="Chandra 0.5–2.0 keV (18.5× drop)")
    ax.errorbar([2020.12], [2.018], yerr=[0.345], fmt="D", color="#7d3c98", ms=7.2, lw=1.4, capsize=3,
                zorder=6, label="eRASS1 0.2–2.3 keV (22× rebound)")
    ax.errorbar([2020.12], [0.830], yerr=[0.18], fmt="d", color="#a569bd", ms=5.5, lw=1.1, capsize=2.5,
                zorder=5, label="eRASS1 0.6–2.3 keV (12× rebound)")
    ax.plot([2008.44, 2020.12], [0.0712, 0.830], "--", color="#7d3c98", lw=1.1, alpha=0.65)
    ax.text(2000.6, 4.0, "← 1990 ROSAT 2RXS\n   detected (19.4 cts)", fontsize=6.7, color="#444444", fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(0.025, 13.5)
    ax.set_xlim(2000.2, 2025.8)
    ax.set_xlabel("Year (UT)")
    ax.set_ylabel(r"$F_X$ ($10^{-13}$ erg s$^{-1}$ cm$^{-2}$)", color="#1b4f9c")
    ax.tick_params(axis="y", colors="#1b4f9c")
    ax.grid(True, alpha=0.22, lw=0.6)

    ax.annotate("Achromatic 20× plunge\n(3 siblings: 0.69–1.10×)",
                xy=(2008.44, 0.092), xytext=(2009.8, 0.042),
                fontsize=6.9, color="#1b4f9c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1b4f9c", lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#1b4f9c", lw=0.9))

    ax2 = ax.twinx()
    m14 = mir_ztf["2CXO J142721.8-251851"]["mir"]
    ax2.errorbar([s["yr"] for s in m14], [s["w2"] for s in m14], yerr=[s["ew2"] for s in m14],
                 fmt="^-", color="#c0392b", ms=3.8, lw=1.0, alpha=0.85, capsize=1.8, label="AllWISE/NEOWISE W2 (steady)")
    ax2.set_ylim(13.05, 11.85)
    ax2.set_ylabel("WISE W2 (mag)", color="#c0392b")
    ax2.tick_params(axis="y", colors="#c0392b")
    ax2.text(2019.2, 12.82, "Steady MIR torus\n(W1−W2 = +1.03, ΔW2 = 0.14)",
             fontsize=6.8, color="#a82315", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#fff7f6", ec="#c0392b", lw=0.5, alpha=0.88))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(0.995, 0.99),
              frameon=True, framealpha=0.92, ncol=2)
    ax.set_title("C. 2CXO J142721.8−251851 (Uncatalogued QSO, W1−W2 = +1.03, Gaia Plx = 0): 30-Yr Shut-Off & Rebound",
                 fontweight="bold", pad=5)

    cpath3 = DH7_DIR / "cutouts" / "J142721_8m251851_lsdr10_30as.jpg"
    if cpath3.exists():
        ins3 = inset_axes(ax, width="13.5%", height="50%", loc="lower left",
                          bbox_to_anchor=(0.015, 0.08, 0.98, 0.56), bbox_transform=ax.transAxes, borderpad=0)
        ins3.imshow(mpimg.imread(cpath3))
        ins3.plot(60, 60, "+", color="#00ffff", ms=6, mew=1.0)
        ins3.set_xticks([]); ins3.set_yticks([])
        for sp in ins3.spines.values():
            sp.set_edgecolor("white"); sp.set_linewidth(1.0)
        ins3.set_xlabel("LS DR10 30″", fontsize=5.9, labelpad=1.5)

    out_png = OUT_DIR / "fig1_dh7_chandra_transients.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    shutil.copy2(out_png, SUB_DIR / "fig1_dh7_chandra_transients.png")
    print(f"Generated {out_png} ({out_png.stat().st_size // 1024} KB)")
    return out_png


TEX_CONTENT = r"""\documentclass[modern]{aastex631}

\shorttitle{Extreme Extragalactic Transients in CSC 2.1}
\shortauthors{Charriez}

\begin{document}

\title{Four Unreported Extreme Extragalactic X-Ray Transients in the \textit{Chandra} Source Catalog 2.1---Including a 22-Year Shut-Off and Optical/Mid-IR Re-Ignition in PGC~146275 (AT~2021ahpm)}

\author{Raphael Charriez}
\affiliation{Independent Researcher}

\begin{abstract}
We conducted a blind inter-observation variability search of 562 high-latitude ($|b|\ge20^{\circ}$) \textit{Chandra} Source Catalog 2.1 (CSC~2.1) sources (\texttt{var\_inter\_index\_b}$\ge8$), blindly recovering tidal disruption events 2CXO~J215022.5$-$055109 and ASASSN-14li. Raw \texttt{evt2} checks exposed a pervasive far-off-axis ($\theta\ge10\arcmin$) CSC~2.1 artifact where catalog fluxes drop to zero despite hundreds of photons or cluster blending. Enforcing exposure-corrected \texttt{evt2} drops, live four-quadrant coverage, hard-band ($2$--$7$\,keV) confirmation, flat siblings, and stellar vetoes yields four unreported extragalactic transients: 2CXO~J042534.3$-$083209 (PGC~146275; $z=0.0498$), plunging $27\times$ ($17\times$ hard) before optical (AT~2021ahpm) and mid-IR ($\Delta W2=-0.36$\,mag) re-ignition; 2CXO~J093200.7+082220 ($z\approx0.125$), turning on in 2016 and vanishing $>28.6\times$ in 21\,months; uncatalogued quasar 2CXO~J142721.8$-$251851, plunging $20\times$ in 2008 and rebounding $22\times$ in eRASS1; and 2CXO~J071959.7+853605 ($z\approx0.25$), a 16-year $>18\times$ shut-off.
\end{abstract}

\keywords{Active galactic nuclei (16) --- X-ray transient sources (1852) --- Tidal disruption (1696) --- High energy astrophysics (739)}

\section{Introduction and CSC~2.1 Artifact Screening}
Multi-epoch archival X-ray searches with \textit{Chandra}'s sub-arcsecond angular resolution uniquely isolate nuclear changing-look active galactic nuclei (CL-AGNs), tidal disruption events (TDEs), and off-nuclear hyperluminous X-ray sources \citep{Lin2018,Evans2024}. However, automated inter-observation searches of the \textit{Chandra} Source Catalog 2.1 \citep[CSC~2.1;][]{Evans2024} face two severe failure modes: (1) far-off-axis ($\theta\ge10\arcmin$) epochs where \texttt{flux\_aper\_b} is reported as zero despite $10^{2}$--$10^{3}$ detected photons or where diffuse cluster emission (e.g., SPIDERS~1\_03330 at $z=0.280$, Abell~1795, Abell~2142) is detected as a point source at $\theta\sim15\arcmin$ but resolves out on-axis; and (2) secular ACIS low-energy contamination suppressing $<1$\,keV count rates across multi-decade baselines.

We queried all 562 high-latitude ($|b|\ge20^{\circ}$) CSC~2.1 master sources with \texttt{var\_inter\_index\_b}$\ge8$, excluding crowded $D<22$\,Mpc galaxies and globular clusters. Our pipeline blindly recovered the off-nuclear TDE 2CXO~J215022.5$-$055109 \citep{Lin2018} and ASASSN-14li. After removing known supernovae, GRBs, and Galactic stars/flaring M dwarfs using Gaia~DR3 \citep{Gaia2023}, CatWISE2020 proper motions, Pan-STARRS1 colors, and SIMBAD, we streamed raw primary \texttt{evt2.fits.gz} event files from HEASARC for every remaining $\ge10\times$ exposure-corrected candidate. We required: (i) live four-quadrant background coverage on-chip in the faint epoch; (ii) sustained intra-observation photon arrival times (eliminating $<2$\,ks coronal flares); (iii) a genuine $2$--$7$\,keV hard-band drop immune to ACIS contamination; and (iv) flat ($0.4$--$1.9\times$) same-FOV X-ray siblings in the exact same ObsIDs. This eliminated all off-axis catalog artifacts (e.g., 2CXO~J141139.5+340120, raw ratio $1.4\times$; 2CXO~J081007.8+351631, diffuse blob; 2CXO~J095904.2+021933, bright-neighbor wing) and left four unreported extragalactic X-ray state transitions (Table~\ref{tab:dh7}, Figure~\ref{fig:dh7}).

\section{Four Unreported Extragalactic \textit{Chandra} Transients}

\textbf{2CXO~J042534.3$-$083209 (PGC~146275 / AT~2021ahpm):} Centered $0\farcs18$ on the nucleus of the edge-on spiral galaxy 2MASX~J04253429$-$0832090 (PGC~146275; $z=0.04982$, $d_L=228.1\pm2.6$\,Mpc in GLADE+, axis ratio $4.2{:}1$, ${\rm PA}=121^{\circ}$), this source has no SIMBAD, NED, or Milliquas AGN classification. In 2003~August (ObsID~4183, $10.0$\,ks, $\theta=4\farcm4$), raw \texttt{evt2} extraction yields $1632.8\pm40.4$ net $0.5$--$7$\,keV photons ($490.9\pm22.2$ in $2$--$7$\,keV; CSC ARF-corrected $F_{0.5\text{--}7}=1.65\times10^{-12}$\,erg\,s$^{-1}$\,cm$^{-2}$, $L_X=1.03\times10^{43}$\,erg\,s$^{-1}$). Across three consecutive 2017~November observations (ObsIDs~19593, 20862, 20863; $54.5$\,ks combined, $\theta=4\farcm8$--$4\farcm9$), it plunged $27.2\times$ ($38.8\sigma$) in raw broad count rate and $17.2\times$ ($20.7\sigma$) in $2$--$7$\,keV ($F_{0.5\text{--}7}=0.87$--$1.51\times10^{-13}$\,erg\,s$^{-1}$\,cm$^{-2}$), while same-FOV siblings remained steady ($0.39$--$1.63\times$). AllWISE and NEOWISE-R \citep{Mainzer2014} confirm that 2017--2021 was a host-dominated mid-IR minimum ($W2=12.77$, $W1-W2=+0.06$). Starting 2021~October, ZTF \citep{Masci2019} detected 52 exclusively positive-flux nuclear alerts ($23\,g+29\,r$ through 2025~November; ZTF20aapslcw / unclassified TNS transient AT~2021ahpm, $0\farcs25$ from the \textit{Chandra} position), accompanied by a synchronized $\Delta W2=-0.36$\,mag ($>11\sigma$; $-0.53$\,mag relative to 2010) mid-IR dust re-ignition peaking in 2022.65 ($W2=12.408\pm0.012$, $W1-W2=+0.235$). This 22-year multi-wavelength cycle provides strong evidence for an edge-on changing-look or re-igniting AGN \citep{Ricci2023}.

\textbf{2CXO~J093200.7+082220 (SDSS~J093200.78+082221.1):} Located $0\farcs27$ from the center of a smooth elliptical/S0 galaxy ($r=17.34$, $z=0.1249$ in GLADE+, $z_{\rm phot}=0.119\pm0.015$ in Legacy~DR8, $d_L\approx604$\,Mpc) observed three times on-axis ($\theta=4\farcm6$--$5\farcm0$). Quiescent in 2008~January (ObsID~9096; $3.2\pm2.2$ net cts, $F_{0.5\text{--}7}<9.4\times10^{-15}$), it turned on in 2016~April (ObsID~18802, $35.6$\,ks) with $155.8\pm12.7$ sustained net photons ($72.4\pm8.7$ in $2$--$7$\,keV; $F_{0.5\text{--}7}=5.78\times10^{-14}$\,erg\,s$^{-1}$\,cm$^{-2}$, $L_X=2.52\times10^{42}$\,erg\,s$^{-1}$). Just 21\,months later (2018~January, ObsID~19298, $41.2$\,ks), it vanished completely ($-0.2\pm3.3$ net photons across four active quadrants; $F_{0.5\text{--}7}<2.02\times10^{-15}$, a $>28.6\times$ ARF-corrected and $12.0\sigma$ raw drop), while three same-FOV siblings remained flat ($0.65$--$1.52\times$). Its hard-dominated peak ($F_{2\text{--}7}=4.27\times10^{-14}$) and host-dominated mid-IR ($W1-W2\approx+0.25$) point to a brief obscured nuclear accretion episode or short-lived CL-AGN.

\textbf{2CXO~J142721.8$-$251851 (1eRASS~J142721.8$-$251851):} Coincident with an uncatalogued point-like quasar ($G=18.72$, Gaia parallax $-0.001$\,mas, ${\rm PM}=0.26$\,mas\,yr$^{-1}$, $W1-W2=+1.03$). Detected by ROSAT 2RXS in 1990 and bright in \textit{Chandra} 2002 (ObsID~3279, $289.9\pm17.1$ net cts, $F_{0.5\text{--}7}=1.83\times10^{-13}$, $F_{0.5\text{--}2}=1.32\times10^{-13}$), it plunged achromatically $20.0\times$ ($18.5\times$ in $0.5$--$2$\,keV; $15.7\sigma$ raw) in 2008 (ObsID~9373, $27.4\pm5.7$ cts, $F_{0.5\text{--}7}=9.16\times10^{-15}$; three siblings $0.69$--$1.10\times$). By 2020, eROSITA eRASS1 \citep{Merloni2024} recovered it $0\farcs08$ away at $F_{0.2\text{--}2.3}=2.02\pm0.35\times10^{-13}$ ($F_{0.6\text{--}2.3}=8.30\times10^{-14}$, ${\rm DET\_LIKE}=82.2$), a $\sim12$--$22\times$ rebound, while 2010--2024 WISE emission remained flat ($\Delta W2=0.14$\,mag)---indicating a temporary dust-free coronal quenching or X-ray-weak state.

\textbf{2CXO~J071959.7+853605 (WISEA~J072000.19+853605.4):} Associated with a $z\approx0.250$ compact galaxy ($d_L\approx1.30$\,Gpc) monitored four times at identical $\theta=12\farcm3$--$12\farcm6$. It faded monotonically over 16\,years from $198.7\pm14.7$ net photons ($F_{0.5\text{--}7}=7.60\times10^{-14}$, $L_X=1.54\times10^{43}$\,erg\,s$^{-1}$) in 2004, through $11.1\pm5.3$ cts in 2013, to $21.8\pm8.7$ cts across $91.8$\,ks combined in 2020 ($18.4\times$ broad and $9.3\times$ hard raw drop; CSC $F_{0.5\text{--}7}<2.97\times10^{-15}$, $>25.6\times$; sibling $0.65\times$), accompanied by $\Delta W2=+0.28$\,mag cooling from 2010 to 2016.

Optical spectroscopy of PGC~146275 (AT~2021ahpm) and 2CXO~J142721.8$-$251851, together with current-epoch X-ray follow-up of PGC~146275 during its ongoing optical high state, will directly test broad-line re-emergence and X-ray recovery.

\begin{deluxetable*}{lccccccc}
\tablecaption{Four Raw-\texttt{evt2}-Verified Extragalactic Transients in \textit{Chandra} CSC~2.1\label{tab:dh7}}
\tablehead{
\colhead{2CXO Source} & \colhead{Host / Counterpart} & \colhead{$z$} & \colhead{Peak Epoch} & \colhead{Low Epoch} & \colhead{Raw Drop} & \colhead{ARF $F_b$ Ratio} & \colhead{Multi-$\lambda$ / Siblings}
}
\startdata
J042534.3$-$083209 & PGC~146275 / AT~2021ahpm & 0.0498 & 2003.6 ($1633$\,ct) & 2017.9 ($327$\,ct/54.5\,ks) & $27.2\times$ ($17.2\times$ H) & $13.5$--$19.0\times$ & ZTF+MIR re-ignition; sib $0.4$--$1.6\times$ \\
J093200.7+082220 & SDSS~J093200.78+082221.1 & 0.125 & 2016.3 ($156$\,ct) & 2018.0 ($-0.2$\,ct/41.2\,ks) & $>60\times$ ($12.0\sigma$) & $>28.6\times$ & Off in 2008; sib $0.65$--$1.52\times$ \\
J142721.8$-$251851 & 1eRASS~J142721.8$-$251851 & QSO & 2002.5 ($290$\,ct) & 2008.4 ($27.4$\,ct/28.4\,ks) & $17.8\times$ ($15.7\sigma$) & $20.0\times$ & eRASS1 $22\times$ rebound; sib $0.69$--$1.10\times$ \\
J071959.7+853605 & WISEA~J072000.19+853605.4 & 0.250 & 2004.5 ($199$\,ct) & 2020.4 ($21.8$\,ct/91.8\,ks) & $18.4\times$ ($9.3\times$ H) & $>25.6\times$ & $\Delta W2=+0.28$\,mag; sib $0.65\times$ \\
\enddata
\tablecomments{Net $0.5$--$7$\,keV (and $2$--$7$\,keV hard, ``H'') counts extracted directly from primary \texttt{evt2.fits.gz} files. ARF-corrected $0.5$--$7$\,keV fluxes are from CSC~2.1. Sibling ranges give peak/low flux ratios of bright sources in the exact same ObsIDs.}
\end{deluxetable*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig1_dh7_chandra_transients.png}
\caption{Multi-observatory X-ray, mid-IR (AllWISE/NEOWISE-R $W2$, red triangles), and optical (ZTF; Legacy~DR10 $30\arcsec$ insets) light curves of our three on-axis CSC~2.1 transients: (A)~2CXO~J042534.3$-$083209 (PGC~146275 / AT~2021ahpm), (B)~2CXO~J093200.7+082220, and (C)~2CXO~J142721.8$-$251851 (showing the 2020 eRASS1 rebound and steady MIR torus). \label{fig:dh7}}
\end{figure*}

\acknowledgments
This work uses public data from the \textit{Chandra} Data Archive (CSC~2.1), eROSITA-DE (eRASS1), NEOWISE-R/AllWISE, ZTF/ALeRCE, Legacy Surveys DR10, and Gaia~DR3. Reproducible analysis scripts and verified tables are archived at \url{https://github.com/raphaelcharriez/chandra-extreme-transients-dh7}.

\begin{thebibliography}{}
\bibitem[Evans et al.(2024)]{Evans2024} Evans, I.~N., Evans, J.~D., Mart{\'\i}nez-Galarza, J.~R., et al.\ 2024, \apjs, 274, 22
\bibitem[Gaia Collaboration et al.(2023)]{Gaia2023} Gaia Collaboration, Vallenari, A., Brown, A.~G.~A., et al.\ 2023, \aap, 674, A1
\bibitem[Lin et al.(2018)]{Lin2018} Lin, D., Strader, J., Carrasco, E.~R., et al.\ 2018, Nature Astronomy, 2, 656
\bibitem[Mainzer et al.(2014)]{Mainzer2014} Mainzer, A., Bauer, J., Cutri, R.~M., et al.\ 2014, \apj, 792, 30
\bibitem[Masci et al.(2019)]{Masci2019} Masci, F.~J., Laher, R.~R., Rusholme, B., et al.\ 2019, \pasp, 131, 018003
\bibitem[Merloni et al.(2024)]{Merloni2024} Merloni, A., Lamer, G., Liu, T., et al.\ 2024, \aap, 682, A34
\bibitem[Ricci \& Trakhtenbrot(2023)]{Ricci2023} Ricci, C. \& Trakhtenbrot, B.\ 2023, Nature Astronomy, 7, 1282
\end{thebibliography}

\end{document}
"""


def validate_tex(tex: str) -> None:
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abs_txt = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", m_abs.group(1))
    abs_txt = re.sub(r"\\[a-zA-Z]+|[{}$~]", " ", abs_txt)
    abs_w = len(abs_txt.split())

    m_body = re.search(r"\\begin\{document\}(.*?)\\begin\{thebibliography\}", tex, re.S)
    body = re.sub(r"\\begin\{deluxetable\*?\}.*?\\end\{deluxetable\*?\}", " ", m_body.group(1), flags=re.S)
    body = re.sub(r"\\[a-zA-Z]+\[[^\]]*\]\{([^}]*)\}", r"\1", body)
    body = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", body)
    body = re.sub(r"\\[a-zA-Z]+|[{}$~%]", " ", body)
    tot_w = len(body.split())

    cites = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cites.add(k.strip())
    bibs = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    missing = cites - bibs
    unused = bibs - cites
    brace_bal = tex.count("{") - tex.count("}")

    print(f"RNAAS VALIDATION:")
    print(f"  Abstract words : {abs_w} / 150  ({'OK' if abs_w <= 150 else 'TOO LONG'})")
    print(f"  Total words    : {tot_w} / 1500 ({'OK' if tot_w <= 1500 else 'TOO LONG'})")
    print(f"  Citations      : {len(cites)} cited / {len(bibs)} bibitems | missing={missing} | unused={unused}")
    print(f"  Brace balance  : {brace_bal} ({'OK' if brace_bal == 0 else 'MISMATCH'})")
    assert abs_w <= 150, f"Abstract too long: {abs_w}"
    assert tot_w <= 1500, f"Body too long: {tot_w}"
    assert not missing and not unused, f"Citation mismatch: missing={missing}, unused={unused}"
    assert brace_bal == 0, f"Brace mismatch: {brace_bal}"


def main() -> None:
    make_figure()
    tex_path = SUB_DIR / "rnaas_paper6.tex"
    tex_path.write_text(TEX_CONTENT)
    validate_tex(TEX_CONTENT)

    # Copy aastex631.cls if present in previous paper submission folders
    for cls_cand in [
        Path("data/xcube/paper5_dh6_xmmsl_erass1/rnaas_submission/aastex631.cls"),
        Path("data/xcube/paper4_dh5_xmm_transients/rnaas_submission/aastex631.cls"),
        Path("data/xcube/paper/rnaas_submission/aastex631.cls"),
    ]:
        if cls_cand.exists():
            shutil.copy2(cls_cand, SUB_DIR / "aastex631.cls")
            print(f"Copied aastex631.cls from {cls_cand}")
            break

    # Build Overleaf .zip
    zpath = OUT_DIR / "rnaas_paper6_overleaf_upload.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["rnaas_paper6.tex", "fig1_dh7_chandra_transients.png", "aastex631.cls"]:
            p = SUB_DIR / fn
            if p.exists():
                zf.write(p, arcname=fn)
    print(f"Built Overleaf zip: {zpath} ({zpath.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
