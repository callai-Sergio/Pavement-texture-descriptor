# TextureLab Operating Manual (v3.7)

TextureLab describes the texture of pavement surfaces measured with a 3dT laser scanner (LAZ files).
Since v3.2 the work is split in two:

| Where | What | Tool |
|---|---|---|
| **Server** | computes every descriptor, once, for a whole batch of LAZ files | `pipeline/servidor.sh` (runs `pipeline/texturelab_batch.py`) |
| **PC** | opens the finished project and draws it; nothing is recomputed | viewer `TextureLab/app.py` (Streamlit, EN/DE/PT) |

The current calculation core is **3.7.0** and the current results are `dados/Resultados_v3.6` until `Resultados_v3.7` (with the `_sb` columns) is computed
(80/80 files, 8 Dec 2026; identical to v3.5 in every old column, plus the feature parameters and the top PSD). The method behind each parameter is in the white paper
([EN](docs/WHITE_PAPER_EN.md) · [PT](docs/WHITE_PAPER_PT.md)).

---

## 1. Compute on the server

Only needed when there are new LAZ files, a new configuration or a new core version.

```bash
cd /data/callai/workspace/tyron/texturelab/pipeline
git pull
./servidor.sh instalar      # only when pipeline/requirements.txt changed (3.6.0 added numba)
./servidor.sh iniciar /data/callai/workspace/tyron/dados/LAZ /data/callai/workspace/tyron/dados/Resultados_v3.7
./servidor.sh status        # progress, RAM/CPU, estimated end, errors
```

- About 4 min and 2.7 GB per file; a batch of 80 files takes about 80 min with 4 processes (3.6.0).
- CPU and RAM are capped (4 cores, 25 GB by default), so other users are not affected.
  `pausar`, `continuar`, `parar` and `log` control a running batch.
- Starting again skips files already computed with the **same recipe** (core version + configuration + LAZ).
  A new core version therefore recomputes everything; use a new output folder per version.
- At the end the project is also packed as `dados/Resultados_v3.7.tlproj`, which is what the PC downloads.
- After a new core version, `python tools/comparar_versoes.py dados/Resultados_v3.6 dados/Resultados_v3.7`
  checks that no old column changed (exit code 1 if one did).

Options and limits: [pipeline/README.md](pipeline/README.md).

## 2. Get the project on the PC

Install once and update as described in [docs/PC_LOCAL.md](docs/PC_LOCAL.md). In short, in
`C:\Users\<you>\TextureLab\app`:

| Step | Command |
|---|---|
| Update the app | `git pull` |
| Copy new projects from the server | `tools\baixar_resultados.bat` (needs network/VPN only now) |
| Open the viewer | `tools\abrir_app.bat` → http://localhost:8502 |

`baixar_resultados` copies only new or changed `.tlproj` packages to `C:\Users\<you>\TextureLab\projetos`.
After that the viewer works offline.

## 3. Open a project

In the sidebar:

- **Projects on this PC** lists the packages in the local `projetos` folder → *Open selected project*.
- Alternatively type a results folder or `.tlproj` path, or upload a `.tlproj`.
- **Language**: EN / DE / PT. Column names and Excel files stay in English.

Check the line under the project name, e.g. `80/80 files ok · core 3.7.0 · format 1`.
The viewer warns when files failed, when results from different core versions are mixed, or when the
project is older than the viewer expects (some charts are then missing).

**Filters** (top of the page) restrict every view to chosen road sections, surface courses, MPs, runs or dates.

## 4. Views

### 📋 Summary
Table of parameters per file and the mean / std per group.
- *Parameter groups* choose the columns (see section 5).
- *Group by*: pavement (section + surface course, the 5 MPs of one surface), section, surface course,
  MP, or section + MP. The four ISO 10844 tracks share the course name "ISO" and are kept apart as
  "ISO (<section>)".
- Downloads: full table (CSV) and Excel.

### 🔎 File
One measurement in detail, in tabs:

| Tab | Content |
|---|---|
| Surface | raw preview or SL5-filtered surface, as map or 3D; vertical exaggeration (1× = true scale) |
| Profiles | chain A profiles (0.5 mm, cleaned and low-passed) with the 100 mm segments; one line at native resolution |
| Spectrum | ISO 13473-4 third-octave texture spectrum |
| Abbott / heights | Abbott-Firestone curve with the ISO 13565-2 line and Smr1/Smr2; height PDF |
| PSD / Hurst | 1D PSD (Welch) and radial 2D PSD with the fitted Hurst slopes |
| Segments | MPD, MSD and g-factor per 100 mm segment |
| Wavelets | profile and 2D wavelet spectra, anisotropy |
| All parameters | every value of the file; the recipe (core, configuration, LAZ) in the expander |

Previews are thinned for drawing; the parameters were computed on the full grid.

### 📊 Compare
Groups side by side: bar charts (mean ± sd) or box plots of any parameters, third-octave spectra
per group, and the mean Abbott curve per group for a chosen areal chain (SF, SL5, MICRO), with the
Sk family table. Click a legend item to hide a curve; double-click to show only that one.

### 🧮 Statistics
Pearson correlation matrix, scatter plot of two parameters, and PCA on standardised parameters
(files missing a parameter are left out of the PCA).

### 🖥️ Compute on server
Read-only: the configuration used, and the status, core version and recipe hash of every file.

## 5. Parameter groups

| Group | Parameters | Standard |
|---|---|---|
| Chain A | MPD, MPD std, valid segments | ISO 13473-1:2019 |
| DIN ISO 10844 | g-factor mean/std, profile Rsk | DIN ISO 10844:2024 Annex B |
| Profile | Rq, Rsk, Rku, Rk, Rpk, Rvk, Rmr1, Rmr2 (mean per segment) | descriptive |
| Areal SF / SL5 / MICRO | Sa, Sq, **Ssk**, Ssk_trim05, Ssk_trim2, Ssk_bowley, Sku, Sp, Sv, Sz, Sdq, Sdr, Sk, Spk, Svk, Smr1, Smr2, Vmp, Vmc, Vvc, Vvv, Sal, Str, P50–P95, P90/P70 | ISO 25178-2/-3, ISO 13565-2 (robust skewness and percentiles descriptive) |
| Hurst / Hurst 2D | H and fractal dimension, micro and macro bands, from the 1D and radial 2D PSD | descriptive |
| 3D g-factor | g-factor on the SF and SL5 surfaces | descriptive |
| Features (3.6) | SL5: Spd, Spc, S5p, S5v, S10z and the Spd/Spc variants with pruning at 1 % and 10 % of Sz; MICRO: Spd, Spc; 3.7: the same without border motifs (`_sb`) | ISO 25178-2, Wolf pruning 5 % of Sz |
| Top PSD (3.6) | TOP_ (cut 0.5·Sq) and TOP20_ (cut at Smr 20 %): cut height, area fraction, RMS micro and macro of the part above the cut | descriptive (Sun et al. 2025) |
| Wavelets | rms micro/macro, micro fraction, 2D anisotropy | descriptive |

Areal chains: **SF** = S 0.05 mm + F plane; **SL5** = SF + L 5 mm (macrotexture); **MICRO** = L 0.5 mm (provisional).

## 6. Reading the skewness (new in 3.5)

Ssk is the normative value. It is a third moment, so a few very deep valleys or very high peaks can
decide its sign. Three robust measures sit next to it:

| Field | Meaning |
|---|---|
| `Ssk_trim05` | Ssk of the heights between the 0.5 % and 99.5 % percentiles (0.5 % cut from each tail) |
| `Ssk_trim2` | same with 2 % cut from each tail |
| `Ssk_bowley` | (Q3 + Q1 − 2·Q2) / (Q3 − Q1), uses only the quartiles |

How to read them:

- All four with the same sign: the bulk of the surface has that skewness (negative = dominated by voids,
  e.g. SMA; positive = dominated by peaks).
- Ssk negative but the robust measures positive: the negative Ssk comes from a small fraction of deep
  valleys, not from the bulk. This is the case of A1_WB (exposed aggregate concrete; SL5_Ssk −0.80 →
  +0.26 with 0.5 % cut, Bowley +0.18 on MP1) and, more weakly, A1_MALA (mastic asphalt; −0.17 → −0.07 at
  0.5 % and +0.03 at 2 %, Bowley +0.05 on MP1).
- Spk and Svk (ISO 13565-2) show the same thing from the Abbott curve: the size of the peak and valley
  tails outside the core.

Report Ssk as the normative result and use the robust measures to explain it.

## 7. Feature parameters and top PSD (new in 3.6)

Added for the study of texture and friction (paper B). Method in the white paper, sections 3.10 and 3.11.

| Field | Meaning |
|---|---|
| `SL5_Spd` | significant peaks per mm² (Wolf pruning at 5 % of Sz) |
| `SL5_Spc` | mean curvature at those peaks, 1/mm |
| `SL5_S5p`, `SL5_S5v`, `SL5_S10z` | mean of the 5 highest peaks, of the 5 deepest pits, and their sum (mm) |
| `SL5_Spd_w01` … `SL5_Spc_w10` | the same with pruning at 1 % and 10 % of Sz |
| `MICRO_Spd`, `MICRO_Spc` | the same on MICRO (provisional) |
| `…_sb` (3.7) | the same fields without the peaks (pits) whose hill (dale) touches the border of the evaluation area, as MountainsMap computes them by default |
| `TOP_*`, `TOP20_*` | the SF surface above a cut (0.5·Sq, or the 20 % highest area): cut height, area fraction above it, RMS in 0.05–0.5 and 0.5–5 mm |

How to read them:

- Open textures have few, high significant peaks (low Spd, high S5p); fine textures many, low ones.
  On the 80 scans Spd and S5p have Spearman −0.79, Spd and MPD −0.67.
- If Spd changes a lot between the 1 %, 5 % and 10 % variants, the result depends on the pruning:
  report the variants next to it.
- **Spc is still to be validated.** It is measured on the native 0.011 mm grid, so it includes the
  fine texture on top of the peaks (SL5 median 80 1/mm, tail up to 2,300). `MICRO_Spc` (thousands
  of 1/mm) is close to sensor noise. Compare 2 or 3 scans with MountainsMap before using it.
- The per-file `TOP_psd_radial.csv` and `TOP20_psd_radial.csv` hold the full curves (same columns as
  `psd_radial.csv`).

## 8. Export

- **In the viewer**: full table (CSV) and Excel from the Summary; spectra and Sk family (CSV) from Compare.
- **Excel of medians per pavement** (English, with an `All_data` sheet):
  `python tools/exportar_medianas.py dados/Resultados_v3.7` (includes the 3.6 and 3.7 columns)
- **Surfaces for the visual simulator** (separate project): `python tools/exportar_superficies.py dados/Resultados_v3.7`
  ([format](docs/FORMATO_SUPERFICIES.md)).

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Projects on this PC" is empty | run `tools\baixar_resultados.bat`; a batch still running is not listed until it ends |
| `baixar_resultados` cannot connect | network/VPN to the server, or the SSH password |
| "format N is newer than this app" | `git pull` in the app folder |
| "results from different core versions mixed" | recompute on the server with the same output folder (skips what is already current) |
| new fields (e.g. `SL5_Spd`) missing | the project was computed with an older core; open `Resultados_v3.7` |
| batch fails with `No module named 'numba'` | run `./servidor.sh instalar` once after `git pull` |
| 3D surface looks flat | raise *Vertical exaggeration* (display only) |

The previous v2.x interactive app (upload and compute in the browser) is kept as `TextureLab/app_legacy.py`
and is no longer maintained.
