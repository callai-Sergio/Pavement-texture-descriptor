# TextureLab Changelog

## [Unreleased]

### Added
- `tools/validar_features.py`: cuts a central square of the SL5 surface of chosen scans, writes it as ISO 25178-71 SDF (opens in MountainsMap) and computes Spd/Spc/S5p/S10z on the same crop, plus Spc with a wider S-filter (0.1, 0.25 mm), on 2×2 and 4×4 block means and from a 5×5 quadratic fit. For checking Spd and Spc against a reference implementation.

### Documentation
- Manual, README, pipeline README and white paper EN/PT updated to 3.6.0: new sections 3.10 (feature parameters, Wolf pruning by peak dynamics) and 3.11 (PSD of the surface top), output files, summary fields, equations, literature; run time and memory of the 3.6.0 batch (about 4 min and 2.7 GB per file, 80 scans in 79 min).
- Roadmap: `Resultados_v3.6` done (all v3.5 columns identical); the simulator quantities (contact area, retained water, drainage) moved out of TextureLab, since the simulator is a separate project.

### Changed
- `servidor.sh` default output folder and the viewer's help text point to `Resultados_v3.6` (3.7.0: `Resultados_v3.7`).

## [3.7.1] - 2026-12-08

### Added
- **Micro-texture MPD** (descriptive, following Zuniga-Garcia & Prozzi 2019, TRR 2673(1), who computed MPD on the micro-filtered profile): the ISO 13473-1 MPD algorithm (slope suppression per baseline, two halves, mean of the two peaks minus the baseline mean) on the MICRO surface (the same surface as the `MICRO_*` areal parameters: F plane, L 0.5 mm, no digital S-filter, border margin L removed). Profiles are native rows along the road, one every 0.5 mm across (the centre row of each 0.5 mm strip of chain A); no lateral averaging, 0.5 mm resampling, low-pass or spike removal, which at 1/100 scale would fall below two pixels or erase the micro-texture. Baselines are contiguous and centred as in chain A.
  - `MPD_MICRO_b1`: baseline 1.0 mm (= 2 × the 0.5 mm upper wavelength, the 100 mm / 50 mm ratio of ISO 13473-1).
  - `MPD_MICRO_b2`: baseline 2.0 mm (robustness variant).
  - `n_baselines_MICRO`: valid 1.0 mm baselines; a baseline is invalid when more than 10 % of its samples were dropouts in the original LAZ (the mask is taken before the gaps are filled).
  - `dropout_MICRO`: share of dropout samples in the extracted profiles.
  - Written after all other columns. Configuration `M_baselines_mm`, `M_profile_spacing_mm`, `M_max_dropout_frac`, `M_S_mm` (optional extra Gaussian S-filter for these profiles only; default none).
- Viewer group "Micro-texture MPD" (EN/DE/PT); Excel exporter columns and legend.
- Test: on a sinusoid with a strong ramp the result equals an independent ISO 13473-1 reference (np.polyfit per baseline) and does not depend on the ramp; baselines with more than 10 % dropout are left out.

### Changed
- Calculation core 3.7.1. Every 3.7.0 column (and so every 3.6.0 column) is computed by unchanged code (synthetic 6000 × 600 scan: 224 of 224 old values identical). Results need recomputing for the new columns (`Resultados_v3.7.1`); `servidor.sh` default output folder updated.

## [3.7.0] - 2026-12-08

### Added
- **Feature parameters without border motifs** (suffix `_sb`, "sem borda"), the convention of MountainsMap ("remove edge motifs", on by default) and of surfalize `exclude_edge=True`: `SL5_Spd_sb`, `SL5_Spc_sb`, `SL5_S5p_sb`, `SL5_S5v_sb`, `SL5_S10z_sb`, `SL5_Spd_w01_sb`, `SL5_Spd_w10_sb`, `SL5_Spc_w01_sb`, `SL5_Spc_w10_sb`, `SL5_feat_n_picos_sb`, `SL5_feat_n_vales_sb`, `MICRO_Spd_sb`, `MICRO_Spc_sb`, `MICRO_feat_n_picos_sb`. A significant peak (pit) is left out when its hill (dale) after Wolf pruning touches the border of the evaluation area; the hill is the union of the steepest-ascent basins merged into it, each insignificant hill being merged into the motif across its lowest saddle. Written after all other columns.
- Viewer group "Features without border motifs"; Excel exporter columns and legend.
- Test: the excluded peaks match an independent slow watershed + Wolf-pruning reference at three thresholds.

### Changed
- `BYTES_PER_POINT` raised to 48 (basin labels for the border test) for the worker estimate.
- Calculation core 3.7.0. Every 3.6.0 column, including `Spd`, `Spc`, `S5p`, `S5v`, `S10z` (which count the border motifs), is unchanged. Results need recomputing for the new columns (`Resultados_v3.7`).

### Validation
- On four synthetic 600 × 600 surfaces the peaks and pits kept by `_sb` are the same as surfalize 0.19.2 with `exclude_edge=True` (S5p, S5v identical; Spc equal to 5 digits). Spd differs by a constant 0.33 % because surfalize divides by (n − 1)² pixel areas and TextureLab by n². On a 25 mm crop of A9 PA08, surfalize with `exclude_edge=True` gave the same Spd, Spc and S10z as MountainsLab Premium.

## [3.6.0] - 2026-12-07

### Added
- **Feature parameters (ISO 25178-2)** for paper B (texture × friction): `SL5_Spd`, `SL5_Spc`, `SL5_S5p`, `SL5_S5v`, `SL5_S10z`, `MICRO_Spd`, `MICRO_Spc`, plus the robustness variants `SL5_Spd_w01`, `SL5_Spd_w10`, `SL5_Spc_w01`, `SL5_Spc_w10` (Wolf pruning at 1 % and 10 % of Sz). Significant peaks come from Wolf pruning of the watershed change tree at 5 % of Sz, computed as the peaks whose dynamic (descent needed to reach a higher peak, 8-neighbourhood) is at least the threshold; pits are the same on −z. Spc = mean of −(∂²z/∂x² + ∂²z/∂y²)/2 at the peaks (central differences on the native grid). Peaks near the edge count normally. Bookkeeping columns: `*_feat_poda_mm` (threshold), `*_feat_n_picos`, `SL5_feat_n_vales`. Configuration `F_wolf_pct`, `F_wolf_variants_pct`, `F_n_top`.
- **PSD of the surface top** (descriptive, Sun et al. 2025): the levelled SF surface is cut at c and z_top = max(z − c, 0) goes through the same radial PSD as `psd_radial.csv`. `TOP_*`: c = 0.5·Sq; `TOP20_*`: c at Smr = 20 %. Columns `*_corte_mm`, `*_frac_area`, `*_rms_micro` (0.05–0.5 mm) and `*_rms_macro` (0.5–5 mm), the RMS being the sum of the 2D PSD over the modes of the band. Per-scan files `TOP_psd_radial.csv` and `TOP20_psd_radial.csv` (included in the `.tlproj`). Configuration `T_cut_sq`, `T20_smr_pct`, `T_bands_mm`.
- `tools/comparar_versoes.py`: compares two results folders (or `.tlproj`) file by file and reports every old numeric column whose values changed (exit code 1), e.g. `Resultados_v3.5` against `Resultados_v3.6`.
- Viewer groups "Features – ISO 25178-2" and "PSD of the surface top" (EN/DE/PT); Excel exporter columns and legend.
- Tests: peak dynamics against the definition on a random surface; Gaussian bumps with known count, curvature A/σ², S5p and S5v at the three pruning levels; band RMS of a sinusoid; cut heights.

### Changed
- Calculation core 3.6.0: all existing columns are computed by unchanged code and written before the new ones (checked on a synthetic 22 M-point scan: 175 of 175 old values identical). Results need recomputing (`Resultados_v3.6`).
- New dependency of the pipeline venv: `numba` (only for the pruning; run `./servidor.sh instalar` after `git pull`). About +30 s per 22 M points; `BYTES_PER_POINT` raised to 40 for the worker estimate.

## Tools and documentation (core 3.5.0) - 2026-12-07

### Added
- `tools/exportar_superficies.py`: exports from a results folder one JSON (`texturelab-superficies` v1, ~5 MB for 16 surfaces) with the SL5 surface of one measurement per pavement (MPD closest to the median), the native profile, the chain-A profiles, the Abbott curves and histograms, and the official parameters. It is the only contact point with the standalone visual simulator, which no longer reads TextureLab result folders. Format in `docs/FORMATO_SUPERFICIES.md`; tests in `pipeline/tests/test_exportar_superficies.py`.

### Fixed
- `tools/baixar_resultados.ps1` looks for the `.tlproj` packages in `/data/callai/workspace/tyron/dados` (default `-PastaRemota`). Since the move of the working data to `dados/` the batch writes the packages there, so the old default no longer found new projects.

### Documentation
- `MANUAL.md` rewritten for the v3.5 workflow (compute on the server, view on the PC): views and tabs of the viewer, parameter groups, how to read Ssk next to the robust skewness, export and troubleshooting. The old text described the v2.x app (`app_legacy.py`).

### Changed
- Working-folder layout on the server: LAZ and results live in `dados/` (`servidor.sh` defaults, help text of the viewer and `pipeline/README.md` updated); the repository checkout is `texturelab/`.
- Old dated changelogs moved to `docs/historico/`, together with the 2026-11-10 summary of next steps (all done).
- Calculation core unchanged (3.5.0): no recomputation needed.

## [3.5.0] - 2026-11-10

### Added
- **Robust skewness** (descriptive, no standard) for SF, SL5 and MICRO, next to the normative Ssk: `Ssk_trim05` and `Ssk_trim2` (third moment of the heights between the 0.5/99.5 % and 2/98 % percentiles, i.e. 0.5 % or 2 % cut from each tail) and `Ssk_bowley` = (Q3 + Q1 − 2·Q2)/(Q3 − Q1). Ssk is dominated by the tails: on A1_WB_MP1 (exposed aggregate concrete) SL5_Ssk goes from −0.80 to +0.26 when 0.5 % of each tail is cut (Bowley +0.18); on A1_MALA_MP1 (mastic asphalt) from −0.17 to −0.07 at 0.5 % and +0.03 at 2 % (Bowley +0.05). Percentiles come from the Abbott curve; configuration `S_trim_pct`.
- Viewer areal groups and the Excel exporter include the three new fields. Unit tests with known answers (Bowley of the exponential distribution; trimmed skewness of a normal with 0.3 % deep valleys).

### Changed
- Calculation core 3.5.0: results need recomputing to get the new fields. Version 3.5.0 in pyproject, viewer and desktop wrapper.

## [3.4.2] - 2026-11-10

### Added
- **Viewer shows the 3.3.0 fields**: P50/P70/P90/P95 and P90/P70 in the SF, SL5 and MICRO areal groups; new groups "Hurst 2D" (`H2D_*`, `D2D_superficie_*`) and "3D g-factor" (`SF/SL5_g3D_pct`, `_desvio`); radial 2D PSD chart with the server's 2D Hurst fit lines in the "PSD / Hurst" tab (EN/DE/PT). Older projects without these fields open as before.

### Documentation
- README rewritten for v3.4 (version history, filter report, Excel exporter); the legacy v2.x feature list is now labelled as such.
- White paper EN/PT and PDFs updated to 3.4.1: new sections 3.7 radial 2D PSD and 2D Hurst, 3.8 3D g-factor, 3.9 wavelets; height percentiles; filter verification; ML5 note; new output files and summary fields; equations for the radial PSD, percentiles and (3D) g-factor; ETD references removed; DIN ISO 10844:2024-11 in the references.

### Tests
- `TextureLab/tests/test_app_smoke.py`: runs the viewer headless (Streamlit `AppTest`) on a real project in all views and EN/DE/PT, and checks that the radial PSD chart shows the H2D of the summary. Set `TEXTURELAB_TEST_PROJECT` to a results folder or `.tlproj`; skipped otherwise.
- `TextureLab/tests/test_descriptors.py` (legacy v2.x code) is skipped when numba is missing, so the viewer venv runs the suite without errors.

### Unchanged
- Calculation core stays 3.4.1, so existing results are not recomputed.

## [3.4.1] - 2026-10-27

### Removed
- **ML5 areal chain** (added in 3.4.0): it is redundant with SL5 (Ssk within 0.01, Sk within 0.001 mm), because the MICRO band is already inside SL5. Removed from the pipeline, viewer and exporter. Results computed with 3.4.0 still carry `ML5_*` columns; the viewer and exporter ignore them.

### Changed
- `tools/exportar_medianas.py` writes the Excel **in English** and adds an `All_data` sheet (one row per surface with every parameter and vector); the split sheets stay.
- Version 3.4.1 in pyproject, pipeline, viewer and desktop wrapper.

## [3.4.0] - 2026-10-26

### Added
- **Filter verification against the standards**: `tools/verificar_filtros.py` sends sine waves through the pipeline's own filter functions and compares the transmission with theory. It covers the ISO 16610-61 Gaussian (S 0.05 mm, L 0.5 mm, L 5 mm; 50 % at λc), SL5 = SF − G(SF), the ISO 13473-1 chain-A Butterworth low-pass (2.40 mm, forward-backward) and the ISO 13473-4 / IEC 61260-1 third-octave bands. All pass. Report and figure in `docs/verificacao_filtros/`, plus unit tests.
- ML5 areal chain (F plane + L 5 mm, no S filter), later removed in 3.4.1.

### Unchanged
- All other descriptors are identical to 3.3.0 (checked on the 80 3dT files).

## [3.3.0] - 2026-10-26

### Added
- **Radial 2D PSD and 2D Hurst** (descriptive, no standard) on SF: square tiles (2048 cells ≈ 22.5 mm, 2D Hann window, 50 % overlap), radial mean in 60 log bins, normalised so that sum(PSD)·df² = variance. `psd_radial.csv` per file; Hurst from the log-log slope PSD₂D ∝ q^-(2+2H) in the same micro/macro bands as the 1D Hurst: `H2D_micro`, `H2D_macro` (+ `_beta`, `_R2`).
- **Height percentiles** P50/P70/P90/P95 (relative to the mean, from the Abbott curve) and the ratio **P90/P70** for SF, SL5 and MICRO.
- **3D g-factor** (SF and SL5; an analogue of DIN ISO 10844 Annex B, no standard): surface averaged into 0.5 mm cells, 100 mm patches over the full width, Annex B in each patch, mean and std of the patches (`*_g3D_pct`, `*_g3D_desvio`, `*_g3D_n_trechos`). It runs above the profile g-factor, because each patch has ~85× more points and a deeper z_min.
- **Excel exporter of medians** per surface (section + surface course): `tools/exportar_medianas.py <project>` reads a folder or `.tlproj` and writes areal (SL5, MICRO) and normative profile parameters plus vectors (L_tx per third octave, 1D and radial PSD on a common 60-point log λ grid, height PDF), with readable column names and units.

### Known gaps
- The viewer did not show the new 3.3.0 fields (percentiles, g3D, 2D Hurst, radial PSD) until 3.4.2.

## [3.2.2] - 2026-10-22

### Changed
- PC scripts no longer assume drive `H:` (a university network drive): projects go to a `projetos` folder next to the app folder; install guide uses `%USERPROFILE%\TextureLab` on the local disk.

## [3.2.1] - 2026-10-22

### Added
- **Local viewing without the server**: `tools/baixar_resultados.ps1` (+ `.bat`) copies finished `.tlproj` packages from the server to the PC (`H:\TextureLab\projetos` by default), downloading only new or changed ones; `tools/abrir_app.ps1` (+ `.bat`) creates the viewer venv on first run and opens the app on `localhost:8502`. Guide in `docs/PC_LOCAL.md`.
- Viewer: "Projects on this PC" list (folder from `TEXTURELAB_PROJETOS`), newest first, opens `.tlproj` directly.

### Unchanged
- Calculation core stays 3.2.0, so existing results keep their recipe and are not recomputed.

## [3.2.0] - 2026-10-06

### Added
- **g-factor (shape factor)** per DIN ISO 10844:2024-11, clause 5.3.2 and Annex B: per 100 mm MPD segment (ISO 13473-1 processing without low-pass, zero mean), `g_pct` per segment in `cadeiaA_segmentos.csv`, `g_factor_media`/`g_factor_desvio`/`g_factor_n_segmentos` per file; example segment in `visualizacao.npz`. Unit tests with known answers.
- Viewer: "DIN ISO 10844" parameter group (g-factor + skewness), g-factor histogram and an Annex B Figure B.3-style plot in the Segments tab, g-factor in the metric cards and default comparisons.

- **Wavelet texture analysis** (descriptive, Daubechies db4): profile octave spectrum (`ondaletas_perfil.csv`, micro/macro shares) and 2D directional energies and anisotropy on SL5 (`ondaletas_2d.csv`). Pipeline dependency: PyWavelets.
- White paper PDFs in `docs/pdf/` and the generator `tools/md2pdf.py` (Markdown + KaTeX → headless Chrome).

### Fixed
- `.tlproj` name for output folders with a dot (`Resultados_v3.2` was packed as `Resultados_v3.tlproj`, overwriting it).

### Changed
- Version 3.2.0 in pyproject, pipeline, viewer and desktop wrapper.

### Removed
- ETD (it is only 1.1·MPD) from the pipeline output, configuration and viewer.

### Viewer (since 3.1.0)
- English/German/Portuguese with language switch; Abbott grid with Smr1/Smr2 lines and values; true-scale 3D with vertical exaggeration; pavement grouping (section + surface course), ISO tracks kept separate; PCA hidden (SHOW_PCA).

## [3.1.0] - 2026-10-06

### Added
- **Project format** (`docs/FORMATO_PROJETO.md`): the batch output folder (or a `.tlproj` zip) with `projeto.json` index, per-file `resumo.json`, CSVs, `previa.npz` and the new `visualizacao.npz` (Abbott curves, height histograms, chain-A profiles, native-resolution line, filtered SL5 preview). JSON/CSV/NPZ only, no pickle.
- **Recipe** per result (core version + configuration + LAZ identity, hashed). `--skip-done` now recomputes only files whose recipe changed.
- Pipeline options `--config` (JSON overrides, unknown keys rejected), `--zip` (pack `.tlproj`) and `--index-only` (index existing results, e.g. `Resultados_v2`, without recomputing).
- `TextureLab/components/project_reader.py`: read-only project access (folder or zip, `allow_pickle=False`).
- `pipeline/tests/test_pipeline.py`: synthetic LAZ end to end, recipe, folder/zip equivalence, legacy results, no unpickling, optional real-file regression.
- `TextureLab/requirements-viewer.txt` (viewer only, no laspy/numba).

### Changed
- **Single core**: `pipeline/texturelab_batch.py` merges the v3.0.0 calculations, the memory/CPU optimizations of the server's v2 script (chunked LAZ reading, shared strips, in-place areal filters, block statistics, one material-ratio curve per surface, one process per file) and Hurst. On a real file all 92 parameters of the v2 results match exactly.
- **`TextureLab/app.py` is now a viewer** of projects (summary, per-file surface/profiles/spectrum/Abbott/PSD/segments, group comparison, correlation and PCA). It no longer imports the v2.4.0 calculations. The desktop wrapper opens this viewer.
- Worker count from *available* RAM and file size; `streamlit>=1.45`.

### Moved
- The previous computing app is kept unchanged as `TextureLab/app_legacy.py` (v2.4.0 calculations, see `docs/DIAGNOSTICO.md`).

## [3.0.0] - 2026-10-05

### Added
- **Headless batch pipeline** (`pipeline/texturelab_batch.py`, `pipeline/requirements.txt`): single, standards-checked core for 3dT LAZ scans, parallel over files, no interface. Reference for reported values.
  - Chain A per ISO 13473-1:2019: 0.5 mm strips and resampling, Annex E spikes, Table D.2 low-pass (designed at 2.40 mm, forward-backward), slope suppression per 100 mm segment, MSD/MPD, ETD = 1.1·MPD.
  - Texture spectrum per ISO 13473-4:2024 method 1 (one-third-octave filters, re 1 µm, l ≥ 12·λmax, Annex F mirroring).
  - Areal parameters per ISO 25178-2/-3 on SF, SL5 and provisional MICRO surfaces (Gaussian ISO 16610-61): heights, Sdq, Sdr, Sk family, volumes, Sal, Str.
  - Rk/Sk family per ISO 13565-2 (least-squares line in the 40 % window, equal-area triangles).
  - Hurst exponent and fractal dimension (descriptive), micro (0.05–0.5 mm) and macro (0.5–20 mm) fitted separately.
- `docs/WHITE_PAPER_PT.md`, `docs/WHITE_PAPER_EN.md`, `docs/DIAGNOSTICO.md`.

### Changed
- About page: describes v3.0.0 and the pipeline; Acknowledgements section removed.
- Version bumped to 3.0.0 (app, desktop, pyproject, exports).

### Removed
- Tracked `__pycache__`, `*.egg-info`, `pytest_out.txt`, `test_output.txt`, `scratch_test_tk.py`, the broken self-referencing submodule entry and `tests/test_llm_utils.py` (imported a removed package). Added `.gitignore`.

### Known issues
- The Streamlit app still uses the v2.4.0 calculations (see `docs/DIAGNOSTICO.md`), including `pickle` for `.tlp` projects.

## [2.4.0] - 2026-08-07

### Added
- **Vectorized Figure Exports**: Added a ZIP export button to download all active plots (PCA, PSD, Abbott, 3D Surfaces) as high-quality `.svg` vector files using `kaleido`.
- **Raw Data Exports**: Added CSV and Excel export buttons specifically for PSD curves and PCA coordinates.
- **Two-Step Parameter Filtering**: Added a display filter ("1D Parameters", "3D Parameters", "All", "Custom") for both single file analysis and batch comparisons. The backend now calculates all parameters by default.
- **Always Export All Data**: Batch CSV/Excel exports now always contain all computed parameters, bypassing UI display filters.

### Changed
- **Realistic 3D Surfaces**: The 3D Surface Gallery now enforces a realistic 1:1:1 scale (`aspectmode='data'`). The Z-axis is explicitly labeled with physical units (mm), and the default vertical exaggeration is set to 1.0 (true scale).
- **Abbott Curve Enhancements**: Downsampled Abbott curve generation to 250 points to improve web browser rendering performance. Y-axis now explicitly states `Height (mm)`. Added visual grouping options (Combined, Separate, Group by Prefix).
- **PSD Plot Enhancements**: X-axis explicitly labeled as `Wavelength λ (mm)`. Added a Linear/Logarithmic toggle for the Y-axis. Standardized titles and grouping layouts.

## [2.3.0] - 2026-08-05

### Changed
- **High-Resolution Performance Optimization**: Added `numba` dependency to JIT-compile core mathematically intensive routines (`Sdr`, `Vv`, `Vm`). This reduces memory consumption to $O(1)$ during local gradient calculation and speeds up processing time by >100x for dense point clouds (e.g., 0.01mm resolution).
- **Abbott-Firestone Histogram Optimization**: Changed volume and material calculation logic (Vv/Vm) from $O(N \log N)$ sorting to $O(N)$ histogram distribution.


## [1.3.0] / [2.1.0 Desktop] - 2026-07-08

### Added
- **Save/Load Project Workspace**: Export and import complete analysis sessions (`.tlp` format) using `pickle` serialization. This ensures data is not lost between sessions or when navigating between tabs.
- **PDF Report Generation**: Export tabulated results to PDF using `fpdf2`. This is available in both the Web and Desktop versions.

### Removed
- **Ollama AI Assistant**: Removed `texturelab_llm` package, dependencies (`requests`), and all AI Assistant interface elements from both Web and Desktop applications to reduce bloat and improve system stability.

### Fixed
- Fixed state persistence issues in the Streamlit Web app by allowing users to save their session state directly to their local machine.
