# Physically admissible machine learning for concrete compressive strength

Code, data and archived results for the paper "Physically admissible machine learning for concrete compressive strength: auditing and enforcing Abrams' law and strength gain with age".

## Contents by item

| Item | Where |
|---|---|
| Source code for PCC, PGL and DCSR | `src/physics_v41_core.py` (PCC-1 to PCC-5 and PGL with the output floor), `src/physics_v40_all.py` (PGL fit and the GP engine of DCSR and SR-uncon), `src/physics_v39_gp.py` (GP search on the random splits) |
| Data preprocessing and duplicate removal | `src/prepare.py` (modelling tables built from the source sheets), `split`, `mix_keys` and `grouped_split` in `src/physics_v40_all.py` (random splits, mix keys, removal of exact duplicates), duplicate and shared-mix counts in RUN01 `leakage_audit.csv` |
| Random seeds and partition indices | `SEEDS` and `SEEDS30` in `src/physics_v40_all.py`, the indices of all 80 partitions in `reference/RUN18-v41-20261126/splits/all_split_indices.csv` |
| Model configurations and settings | `make_model`, `PGL` and `evolve` in `src/physics_v40_all.py`, the estimator settings in `reference/RUN18-v41-20261126/models_config.json` (Supplementary Table S2) |
| Figures and statistical comparisons | `src/figures.py` with `src/figure5.py` and `src/make_v41_figures.py` (Figs. 2-7 and S1-S4), `src/stats.py` and `src/run_phase1_gp.py` (Nadeau-Bengio tests and Holm adjustment) |
| External Guangxi dataset | `data/guangxi_strength.xlsx` and `data/guangxi_model.xlsx`, from https://doi.org/10.17632/zrsbhndz9f.1 (CC BY 4.0) |
| Results reported in the paper | `reference/`, one folder per run (see "Where the results are") |

## Folders

| Folder | Contents |
|---|---|
| `src/` | Python code |
| `data/` | The UCI and Guangxi data as used in the study |
| `archives/random/` | GP fronts of the five random UCI splits (DCSR, SR-uncon and the V0-V3 ablation) at full precision |
| `reference/` | Results of the runs reported in the paper, one folder per run (RUN00-RUN19) |
| `verification/` | Output expected from `python reproduce.py verify` |

## Files in `src/`

Shared code, imported by the scripts below:

| File | Contents |
|---|---|
| `physics_v40_all.py` | Data loading, the seven dimensionless groups (`build_pi`), random and mix-grouped splits (`split`, `mix_keys`, `grouped_split`), the GP engine (`evolve`), PGL, the baseline models (`make_model`) and the plotting routines of Figs. 2, 4, 6 and S1-S4 |
| `physics_v41_core.py` | PCC-1 with bounded differences (`pcc1_bounded`), PCC-2 to PCC-4, PCC-5 (`dim_audit`), PGL with the output floor (`PGLClip0`) and PGL-exp (`PGLExp`) |
| `study_paths.py` | File locations |

Analyses:

| File | Contents |
|---|---|
| `physics_v39_gp.py` | GP search on the five random splits (DCSR, SR-uncon, V0-V3). It wrote `archives/random` and is run only by `reproduce.py fresh` |
| `run_phase1_fast.py` | RUN00, RUN01, RUN04-RUN11, RUN13-RUN17 |
| `run_phase1_gp.py` | RUN02 (mix-grouped protocol, including the grouped GP searches) and RUN03 (30 repeated splits) |
| `run_phase1b_extra.py` | RUN18 (split indices, estimator settings), RUN12, RUN16 differential evolution |
| `run_phase1c_supplements.py` | RUN03b, RUN11b, RUN12b, RUN13b, RUN14b, RUN16b |
| `run_phase1d_tables.py` | RUN19: Table 1, strength between test ages, two PGL variants of Table 9, Table S8, the front-form counts of Section 4.5 |
| `published_eq8.py` | Audit of Eq. (8) of Zhang et al. (2026), Table 6 |

Figures, statistics and checks:

| File | Contents |
|---|---|
| `figures.py` | Figs. 2-7 and S1-S4, using `figure5.py` (Fig. 5), `make_v41_figures.py` (Figs. 3 and 7) and the plotting routines of `physics_v40_all.py`. Fig. 1 is a schematic and is not generated |
| `stats.py` | Nadeau-Bengio tests and Holm adjustment over the 30 splits, recomputed from the archived per-split results |
| `prepare.py` | Builds the modelling tables from the source sheets and checks them against `data/` |
| `verify.py` | Quick check against the archived results |

## Running the code

Python 3.13.5 with the versions in `requirements.txt` (NumPy 2.5.0, SciPy 1.18.0, scikit-learn 1.9.0, pandas 3.0.3, matplotlib 3.11.0). From the repository folder:

```text
python -m venv .venv
source .venv/bin/activate          (Windows: .venv\Scripts\activate)
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py full --build build-full
```

| Command | What it does | Time on a 2-core machine |
|---|---|---|
| `python reproduce.py verify` | Rebuilds the modelling tables and the Eq. (8) audit, regenerates and compares all 240 index lists, refits PGL and GB and re-evaluates the archived GP fronts on the main splits, recounts the GB tree nodes and recomputes the corrected comparisons. Stops at the first mismatch. | about 10 s |
| `python reproduce.py stats` | Corrected comparisons over the 30 splits | about 3 s |
| `python reproduce.py figures` | Figs. 2-7 and S1-S4 from the archived results | about 20 s |
| `python reproduce.py full --build DIR` | All runs. GP fronts are read from `archives/random` and `reference/RUN02-*/gp_grouped_runs` | about 20 min |
| `python reproduce.py fresh --build DIR` | As `full`, with new GP searches (`DIR` must be empty) | about 26 min |

Results are written to `DIR/runs` with the same folder and file names as in `reference/`. The tolerance of `verify` is 3e-6 (absolute) and 1e-6 (relative) for model results, and index lists must match exactly. Other patch versions of the libraries or other hardware can change the last digits of single fits, and training times depend on the machine.

## Splits and seeds

- Random splits: `numpy.random.default_rng(seed).permutation`, 70/20/10 by record. Seeds 42, 0, 1, 7 and 2024, and 100-129 for the repeated splits.
- Mix-grouped splits: exact duplicates are removed first (25 UCI and 52 Guangxi records). A mix is identified by w/c, BFS, FA, SP, CA and FIA rounded to 0.001. Mixes are shuffled with `default_rng(seed)` and assigned to training, validation and test sets by cumulative record count (70/20/10).
- `reference/RUN18-v41-20261126/splits/all_split_indices.csv` lists the zero-based row indices of all 80 partitions (240 lists) in the order used, for both datasets and protocols.
- The extrapolation partitions follow from their definitions (w/c > 0.80, age > 90 d, and age > 90 d with every record of these mixes removed from training) and are not stored.

## Where the results are

| Paper | Run folder and file |
|---|---|
| Table 1, Sections 3.3.1 and 5.4 (strength between test ages) | RUN19 `table1_descriptive.csv`, `age_comparisons.json` |
| Table 3, Table S18 | RUN08 `table3_cluster_bootstrap.csv`, RUN04, RUN05 |
| Table 4 Panel A, Table 5, Figs. 5 and 7, Tables S13 and S17 | RUN02 `grouped_all_models.csv`, RUN03 `test_cluster_bootstrap_2000.csv` |
| Table 4 Panel B, Figs. 5 and 7, Tables S1, S10, S14 and S15 | RUN09 `pcc1_bounded_random5.csv`, `step_sensitivity_all10.csv` |
| Table 6, Table S22 | RUN11, RUN11b |
| Table 7, Table S3 | `archives/random/main_DCSR_42.json` |
| Section 4.5, Table S23 | RUN12, RUN12b, RUN19 `dcsr_front_forms.csv`, `reference/RUN02-*/gp_grouped_runs` |
| Table 8, Table S5 | RUN17 `ablation_bounded.csv`, `archives/random/ablation_*.json` |
| Table 9, Table S19 | RUN07 `nonnegativity_variants.csv`, RUN19 `pgl_variants.csv` |
| Table S8 | RUN19 `tenfold_cv.csv` |
| Table 10, Table S24 | RUN13 `extrap_full_stats.csv`, RUN13b `extrap_cluster_ci.csv` |
| Table 11, Tables S4 and S26 | RUN14 `external_bounded.csv`, RUN14b |
| Table 12, Table S27 | RUN15 `pgl_vs_hgbmono_4d.csv` |
| Table 13, Table S28, Note S4 | RUN16, RUN16b |
| Tables S7 and S9 | RUN05 `pi_variants_and_wb.csv`, RUN06 `k_sensitivity_full.csv` |
| Section 4.4, Tables S6, S11, S12 and S25 | RUN03 `thirty_splits_bounded.csv`, RUN03b `nadeau_bengio_holm.csv` |
| Table S16 | RUN01 `leakage_audit.csv`, RUN18 |
| Table S20 | RUN02, RUN09 (columns `nonfin_*`, `adj_t`, `below_lb_t`) |
| Table S21 | RUN10 |
| Table S2 | RUN18 `models_config.json`, RUN00 `env.json` |

Model and variant names in the result files follow the paper. `PGL-lntau` is PGL-lnτ.

## Code versions

The numbers in the names `physics_v39_gp.py`, `physics_v40_all.py`, `physics_v41_core.py` and `make_v41_figures.py` are the code versions cited in Supplementary Note S5. All of these files belong to the current code and are used together. The random-split GP fronts in `archives/random` were generated with version 3.9 (`physics_v39_gp.py`). Version 4.0 (`physics_v40_all.py`) holds the shared functions and reads these fronts without a new search. Version 4.1 (`physics_v41_core.py`) adds the bounded PCC, the output floor of PGL and PGL-exp, and its drivers refitted all other models and re-evaluated the archived DCSR and SR-uncon expressions on the same splits. The grouped GP searches were run with `run_phase1_gp.py`. `python reproduce.py fresh` repeats all searches. The fronts it returned on the test machine had the same trees, complexities and training errors as the archived ones.

The `metrics` field of the files in `archives/random`, and the summary printed by `physics_v39_gp.py`, follow version 3.9 (the larger of the two directional rates, central differences without the 1 d bound). The rates reported in the paper are those recomputed in RUN09 and RUN17.

## Data

- UCI Concrete Compressive Strength, I.-C. Yeh, UCI Machine Learning Repository, 1998, https://doi.org/10.24432/C5PK67, CC BY 4.0. `uci_raw.xlsx` holds the nine columns of the source file. `uci_model.xlsx` holds the eight-column modelling table, with w/c rounded to three decimals.
- Guangxi highway concrete, K. Lu and M. Qiu, Mendeley Data, V1, 2024, https://doi.org/10.17632/zrsbhndz9f.1, CC BY 4.0. `guangxi_strength.xlsx` holds the compressive-strength sheet of the source repository, including the accelerator and silica fume contents. `guangxi_model.xlsx` holds the modelling table (BFS = 0). The 56 records with an accelerator or silica fume are left out only in RUN14b.

Both datasets are redistributed under CC BY 4.0. The numerical values are those of the sources, in the original row order. `reference/RUN00-v41-20261126/env.json` gives the checksums of the worksheets read in the original runs. The files in `data/` were written again for this package with the same values, so a new run reports other checksums. `SHA256SUMS` lists the checksums of all files (`shasum -a 256 -c SHA256SUMS`).

## Code permissions

The [code permission](LICENSE) allows downloading and running the authors' code
for non-commercial reproduction and verification of the paper. Commercial use
and redistribution require separate prior permission as set out in that file.
The UCI and Guangxi datasets are distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
