# skrf-LNA

**`lna_report.py` – what can this transistor do in a low-noise amplifier?**

A Python script that reads the Touchstone (`.s2p`) model of a low-noise transistor – from any vendor,
with or without noise data – and writes a complete, self-contained **HTML report** on its LNA capability:
gains, stability, noise parameters, Smith charts with noise / gain / stability contours, optimum
source and load impedances for the NF/gain trade-off, a stabilization study and the effect of simple
matching networks.

The script does **not** try to design the final amplifier. It gives you the numbers you need to start
the real design in AWR Microwave Office, Keysight ADS or a similar simulator: impedance targets,
stability limits and the noise cost of every choice.

> ### 📄 Example report
> BFU725F (NXP SiGe HBT) at 2 V / 5 mA, design frequencies 0.9 / 2.4 / 4.8 GHz:
> - **[View the report in your browser](https://htmlpreview.github.io/?https://github.com/stan3c/skrf-LNA/blob/main/BFU725F_2V_5mA_S_N-example-report/report_BFU725F_2V_5mA_S_N.html)** (via htmlpreview.github.io)
> - **[Browse the folder](BFU725F_2V_5mA_S_N-example-report/)** – HTML report, all figures as 300-dpi PNG, CSV tables, the stabilized model as `.s2p`
>   (or download the repository and open `report_BFU725F_2V_5mA_S_N.html` locally).

---

## Example figures

**Smith charts at 0.9 GHz – device as measured.** Left: source plane with the unstable region (red),
constant-NF circles (blue) and constant available-gain contours (orange). Right: load plane with
constant power-gain contours. The raw BFU725F is potentially unstable (K = 0.12): even the noise
optimum Γ_opt lies outside the chosen stability margin.

![Smith charts, raw device, 0.9 GHz](BFU725F_2V_5mA_S_N-example-report/png/BFU725F_2V_5mA_S_N_06_smith_raw_900MHz.png)

**The same frequency after automatic stabilization** (feedback 4.7 kΩ + collector series 10 Ω +
collector shunt 47 Ω). The yellow dots are the best-gain source points for NFmin + 0.1 / 0.2 / 0.3 /
0.5 dB and the matching load points Γ_L = Γ_out*. These are the impedance targets listed in the
compromise table.

![Smith charts, stabilized device, 0.9 GHz](BFU725F_2V_5mA_S_N-example-report/png/BFU725F_2V_5mA_S_N_10_smith_stab_900MHz.png)

**Stabilization study.** Single resistors (collector shunt / series, feedback, base) and 274
combinations, ranked by the minimum stability factor μ over the whole model range (40 MHz – 26 GHz)
and by the system noise figure of the stage followed by a 3 dB second stage.

![Stabilization study](BFU725F_2V_5mA_S_N-example-report/png/BFU725F_2V_5mA_S_N_09_stab_sweep.png)

---

## Quick start

1. Install the requirements (WinPython already contains most of them):
   ```
   pip install numpy matplotlib scikit-rf
   ```
   Tested with Python 3.13 and 3.14, numpy 2.x, matplotlib 3.10, scikit-rf 2.3.0
   (Spyder 6 / WinPython on Windows and Linux).
2. Put your `.s2p` file next to `lna_report.py` (or give an absolute path).
3. Edit section **1. USER SETTINGS** at the top of the script – at least `MODELS`:
   ```python
   MODELS = [
       {"file": "BFU725F_2V_5mA_S_N.s2p",
        "label": "BFU725F  2 V / 5 mA",
        "design_freqs_hz": [0.9e9, 2.4e9, 4.8e9]},
       # {"file": "BFU520_05V0_010mA_NF_SP.s2p", "label": "BFU520 5 V / 10 mA"},
   ]
   ```
4. Run it – F5 in Spyder or `python lna_report.py`. A typical run takes 10–20 s per model:
   ```
   ==============================================================================
    LNA transistor report  v2.0   (scikit-rf 2.3.0, numpy 2.5.3)
   ==============================================================================
   [11:04:42] Model: ...\BFU725F_2V_5mA_S_N.s2p
   [11:04:45]    stabilization study ...
   [11:04:45]    stabilization: feedback 4.7 kΩ + collector series 10 Ω + collector shunt 47 Ω (min mu = 1.114)
   [11:04:54]    report: ...\lna_reports\BFU725F_2V_5mA_S_N\report_BFU725F_2V_5mA_S_N.html
   ```
5. Open the HTML report. Click any figure to open its 300-dpi PNG (handy for papers and documents).

### Output folder

```
lna_reports/
├── comparison.html                      (only if MODELS has more than one entry)
└── <model name>/
    ├── report_<model name>.html         self-contained report (figures embedded)
    ├── png/                             every figure as a separate 300-dpi PNG
    ├── csv/                             band data, compromise tables, stabilization study, matching
    └── s2p/<model name>_stabilized.s2p  model with the selected stabilization (incl. noise data)
```

CSV files use `;` as separator and `.` as decimal point.

---

## What the script computes

### Over the whole model frequency range
| Group | Quantities |
|---|---|
| S-parameters | S11, S21, S12, S22 (magnitude, phase, Smith chart), renormalized to Z0 = 50 Ω |
| Gains | \|S21\|², MSG = \|S21/S12\|, MAG (where K > 1), Mason's unilateral gain U, associated gain G_ass = G_A(Γ_opt) |
| Speed | f_T (from \|h21\|) and f_max (from U), extrapolated in the −20 dB/decade region |
| Stability | Rollett K, \|Δ\|, Edwards–Sinsky μ (source side) and μ′ (load side), bands with μ < 1 |
| Noise | NFmin, NF with a 50 Ω source, Γ_opt (magnitude/angle), Z_opt = R_opt + jX_opt, R_n, T_min, noise measure M = (F−1)/(1−1/G_A) |
| Input match vs noise match | trajectories of Γ_opt, S11* and S22* on the Smith chart |

### At each design frequency
| Group | Quantities |
|---|---|
| Smith chart – source plane | unstable region (\|Γ_out\| ≥ 1), constant-NF circles, constant-G_A contours, Γ_opt, S11*, Γ_ms |
| Smith chart – load plane | unstable region (\|Γ_in\| ≥ 1), constant-G_P contours, S22*, Γ_mL, Γ_L of the compromise points |
| **NF / G_A compromise table** | for every allowed NF penalty ΔNF: Γ_s, **Z_s**, NF, G_A, Γ_L = Γ_out\*, **Z_L**, G_T, \|S11\| of the amplifier, status (ok / limited by the stability margin) |
| NF / G_A trade-off curve | best available gain versus noise figure |
| Design variants side by side | 50 Ω source and load, noise match, compromise +0.1 / +0.2 dB, simultaneous conjugate match (if K > 1): Z_s, Z_L, NF, G_T, \|S11\|, \|S22\| |

All of these are computed both for the **device as measured** and for the **stabilized device**.

### Stabilization study
* Single elements (E12 values): collector shunt R, collector shunt R + L, collector series R,
  collector–base feedback R + C, feedback R + L + C and – for reference only – base series R.
* Combinations: feedback R + collector series R + collector shunt R (+ L).
* For each option: minimum μ over the stability range, NFmin, G_A at Γ_opt, MAG/MSG and the
  **system noise figure** F = F_min + (F₂ − 1)/G_A (next stage NF = `NEXT_STAGE_NF_DB`). This takes
  both the noise of the resistors and the lost gain into account.
* Automatic selection: the option with the lowest system NF that reaches `MU_TARGET`. A base
  resistor is used only as a last resort. Any option can be forced in the settings.

### Effect of simple matching
* Input matched to the compromise point (`MATCH_DNF_DB`), output to Γ_out*.
* Lumped L-sections: all four solutions per port, values ideal / rounded to the E-series / with
  finite Q of inductors and capacitors, NF and gain of each.
* Microstrip single-stub matching on a user-defined laminate: line width, stub and line lengths in mm
  and degrees.
* Complete amplifier response: |S21|, |S11|, |S22|, NF (50 Ω source) around the design frequency and
  μ over the whole model range.

### Several models
With more than one entry in `MODELS`, a `comparison.html` report compares NFmin, G_ass, MAG/MSG and μ of
all devices (different transistors or bias points) and lists the key values at the design frequencies.

---

## Report sections

| # | Section | Content |
|---|---|---|
| 1 | Summary | key numbers per design frequency (raw and stabilized), f_T, f_max, min μ |
| 2 | Model file and data checks | file info, bias read from the file comments, all data warnings |
| 3 | S-parameters | Smith chart of S11/S22, magnitudes of all S-parameters |
| 4 | Gains and transistor speed | \|S21\|², MSG/MAG, U, G_ass, f_T / f_max estimate |
| 5 | Stability | μ, μ′, K, \|Δ\| versus frequency, unstable bands |
| 6 | Noise parameters | NFmin, NF @ 50 Ω, R_n, Γ_opt, Z_opt, G_ass, noise measure, Γ_opt vs S11* trajectory, table at design frequencies |
| 7 | Smith charts – device as measured | source and load plane at each design frequency |
| 8 | Stabilization study | tables of single elements and the best combinations, overview figure |
| 9 | Smith charts – stabilized device | as section 7, with the stabilization included |
| 10 | Optimum source / load impedances | **the NF/G_A compromise table** (raw and stabilized) and trade-off curves |
| 11 | Design variants side by side | 50 Ω / noise match / compromise / max gain |
| 12 | Effect of simple matching | L-section solutions, microstrip stubs, amplifier response |
| 13 | Exported files | links to CSV and s2p files |
| 14 | Methods | formulas, how the figures are made, limitations |
| 15 | Warnings and notes | everything the script noticed (data problems, skipped frequencies, …) |
| 16 | Settings used | the configuration of the run |

---

## Settings (section 1 of the script)

| Setting | Default | Meaning |
|---|---|---|
| `MODELS` | BFU725F example | list of models: `file`, optional `label` and `design_freqs_hz` |
| `DESIGN_FREQS_HZ` | `[0.9e9, 2.4e9, 4.8e9]` | default design frequencies (a list of points; for a band use e.g. `list(np.linspace(0.8e9, 1.0e9, 5))`) |
| `SMITH_FREQS_HZ` | `None` | frequencies of the detailed Smith charts (`None` = all design frequencies) |
| `MAX_SMITH_FREQS` | `6` | maximum number of Smith-chart frequencies if chosen automatically |
| `OUTPUT_DIR` | `"lna_reports"` | output folder (relative to the script or absolute) |
| `Z0` | `50.0` | reference impedance of the report |
| `NF_CIRCLES_DB` | `[0.1, 0.2, 0.3, 0.5, 1.0]` | constant-NF circles: NFmin + these values |
| `GAIN_CONTOUR_OFFSETS_DB` | `[-3 … 2]` | G_A / G_P contours relative to the noise-match gain |
| `DNF_TABLE_DB` | `[0, 0.1, 0.2, 0.3, 0.5]` | NF penalties in the compromise table |
| `GAMMA_MARGIN` | `0.95` | \|Γ_in\| and \|Γ_out\| of a design must stay below this (distance from instability) |
| `MU_TARGET` | `1.05` | wanted minimum μ (soft target) |
| `STAB_F_RANGE_HZ` | `None` | frequency range of the stability check (`None` = whole model) |
| `STABILIZATION` | `"AUTO"` | `"AUTO"`, `None`, `{"topology": "C_SHUNT_R", "R": 220}` or `{"topology": "COMBO", "feedback_R": 4700, "series_R": 10, "shunt_R": 47, "shunt_L": 0}` |
| `ALLOW_BASE_RESISTOR` | `False` | allow a base series resistor in the automatic selection |
| `STAB_TOPOLOGIES` | 6 topologies | single-element options, resistor ranges, values of C_block and L |
| `STAB_COMBO` | grid | resistor values searched for the combined stabilization |
| `NEXT_STAGE_NF_DB` | `3.0` | NF of the following stage, used to rank the stabilization options |
| `MATCH_DNF_DB` | `0.1` | compromise point used for the simple input matching |
| `E_SERIES` | `"E24"` | E6 / E12 / E24 / E96 for component rounding |
| `Q_INDUCTOR`, `Q_CAPACITOR` | `40`, `300` | constant Q of matching components |
| `MICROSTRIP` | RO4003C 0.508 mm | laminate: `er`, `h_mm`, `t_um`, `tand`, `sigma`, stub type, on/off |
| `FONT`, `PNG_DPI`, `HTML_DPI` | DejaVu Sans, 300, 110 | figure style and resolution |
| `SMITH_ADMITTANCE_GRID` | `False` | admittance grid instead of impedance grid |

The settings are checked at start-up; wrong values give a readable message instead of a Python error.

---

## Structure of the script

| Section | What it does |
|---|---|
| **1. User settings** | everything you normally change |
| **2. Imports, constants, logging** | libraries, colour palette, `Issues` – collects warnings so that a report is always produced |
| **3. RF mathematics** | numpy-only, vectorised formulas: S ↔ ABCD ↔ Y conversions, Γ_in / Γ_out, G_A, G_P, G_T, K, μ, μ′, MSG, MAG, U, simultaneous conjugate match, noise / stability / gain circles, NF(Γ_s) |
| **4. Two-ports with noise** | class `Net`: ABCD matrix + chain noise-correlation matrix (Hillbrand & Russer). Cascade (`**`) and parallel connection with correct noise, passive elements (R, L, C with Q, transmission lines) with thermal noise |
| **5. Model loading and checks** | reads the file with scikit-rf, falls back to a built-in Touchstone v1/v2 parser, renormalizes to Z0, sorts / cleans the data, extracts noise parameters, reads bias info from comments, checks the data (\|S11\| > 1, spikes, physically impossible noise parameters) |
| **6. Analyses** | band data, f_T / f_max, NF/G_A compromise search, design variants, trade-off curves, stabilization study and selection, L-section and single-stub matching, microstrip model |
| **7. Plotting** | Smith chart grid drawn from scratch, contour-based stability / NF / gain maps, all band plots; every figure saved as PNG and embedded in the HTML |
| **8. HTML** | report layout, tables, figure blocks, warnings list |
| **9. Report for one model** | runs all analyses for one model; every report section runs separately – an error in one section is shown in the report and the rest is still produced |
| **10. Comparison and main** | multi-model comparison report, settings check, main loop |

---

## Robustness

Transistor models come from many vendors and in many flavours. The script:

* accepts Touchstone **v1 and v2**, `HZ/KHZ/MHZ/GHZ`, `MA/DB/RI`, any reference impedance (renormalized to 50 Ω);
* follows the Touchstone noise conventions (Γ_opt referred to the option-line R; R_n normalized in v1, in ohms in v2);
* uses a built-in parser when scikit-rf cannot read a file;
* works **without noise data** (the noise sections are omitted, the rest is complete);
* never extrapolates: a design frequency outside the S-parameter or noise range is skipped or analysed
  partly, with a warning;
* handles unusual devices: |S11| > 1, K < 1 everywhere, S12 ≈ 0, stability circles of infinite radius
  (all Smith-chart regions are evaluated point by point on a Γ grid, not drawn from circle formulas);
* skips unreadable, missing or non-2-port files with a short message and continues with the next model.

## Verification

The formulas were checked against:
* the low-noise amplifier example in Pozar, *Microwave Engineering* (noise circle centre and radius);
* scikit-rf (`nfmin`, `nf(50 Ω)`): identical to 1e-6 dB on the BFU725F model;
* consistency tests: points on the NF / G_A / stability circles, GT(Γ_ms, Γ_mL) = MAG, invariance of
  Mason's U under lossless feedback, Friis formula for an attenuator + amplifier, passive noise
  (Bosma's theorem), brute-force search of the compromise point;
* the same model written as MA/MHz, DB/GHz, RI/Hz, Touchstone v2 and with a 75 Ω reference – identical results.

The results have **not** been compared with a commercial simulator yet. Treat them as a well-founded
starting point and verify the final design in AWR / ADS.

## Limitations

* A model is valid only at its bias point and in its frequency range. Low-frequency stability below the
  first model point and the bias network must be checked in the real circuit.
* Passive elements are ideal apart from a constant Q; pads, vias, emitter-lead inductance and component
  parasitics are not included.
* The microstrip model is quasi-static (Hammerstad), without dispersion and without T-junction /
  open-end corrections.
* The simple matching is narrow-band and only shows trends – it is not a matching-network synthesis.

---

## History

| Version | File | Notes |
|---|---|---|
| 1.x (2021 – Nov 2025) | `lnacalc.py` | the original script by Przem, inspired by the scikit-rf LNA example by [rdireen](https://github.com/rdireen/scikit-rf). Console output, IEEE-style plots, basic input/output matching. Kept in the repository for reference. |
| 2.0 (Dec 2026) | `lna_report.py` | rewritten from scratch: HTML report, multi-frequency Smith charts, NF/G_A compromise table, stabilization study, noise-correlation-matrix network calculations, matching with real components and microstrip, multi-model comparison, robust file handling. |

Errors of version 1 corrected in version 2.0: noise temperature (83.6 K → 29.1 K for NFmin = 0.416 dB),
MSG/MAG converted with 20·log instead of 10·log (51.2 dB → 25.6 dB), noise-circle radius (1/(1−N) →
1/(1+N)), sign of the stability-circle centres, output impedance taken from Z22 instead of Γ_out,
output matching network connected in reverse, pF / nH values passed as F / H.

## Requirements

`numpy`, `matplotlib`, `scikit-rf` (tested with 2.3.0; it installs `scipy` itself). No other packages are needed;
the HTML report has no external dependencies and opens offline in any browser.
