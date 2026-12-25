# Reproducing the figures

Run the commands from the repository root. The file keys used by [the plotting script](../src/make_publication_figures.py) predate the final manuscript order. Use the **file key** with `--only`.

## Render four figures from the release

The architecture diagram and the three benchmark figures require only NumPy, pandas, SciPy and Matplotlib. This command reads the bundled tables under `results/outputs/` and runs without a GPU, model weights, or data downloads.

```bash
python src/make_publication_figures.py --only 2,3,4,5
```

The default destination is `results/publication_figures/`. Each figure has a 300 dpi PNG, a PDF, an SVG and a CSV under `source_data/`. The manifest lists relative paths. The CSVs contain the plotted summaries or diagram descriptions. The scatter plots for file keys `6a` and `6b` also use the full local scatter tables.

| Manuscript | File key | Content | Inputs |
| --- | --- | --- | --- |
| Fig. 1 | `2` | Model architecture | Diagram code |
| Fig. 2 | `1` | Feeder profiles, archetypes and preprocessing | Processed FeederBW data and audit report |
| Fig. 3 | `3` | Ranks, sunny-to-cloudy (S2C) errors and ablations | Bundled summaries and statistical tests |
| Fig. 4 | `4` | Protocols B and C | Bundled main and stress-test summaries |
| Fig. 5 | `5` | Accuracy, latency and memory | Bundled FeederBW 1 h main summary and efficiency benchmark |
| Fig. 6 | `6a` | Ausgrid disaggregation | Layer 1 and the Ausgrid main summary |
| Fig. 7 | `6b` | PTProsumer disaggregation | Layer 1 and both hourly external main summaries |
| Fig. 8 | `8` | Installed PV capacity audit | Layer 2 |
| Fig. 9 | `7` | S2C example and branch attribution | Layers 3 and 4 |

**Reading Fig. 3(b).** The lines show S2C MAE. Stars refer to separate tests of **overall MAE** against DAG in `feederbw_1h_dm_tests_proto_a_main_bh_fdr.csv`. That file adjusts across the FeederBW 1 h main comparisons. The pooled main comparison table gives the same star category for all eight DAG comparisons in this release. Panel (c) uses `dm_tests_ablations_bh_fdr.csv`.

## Render the data figure without training

Follow [the data guide](DATA.md) to prepare FeederBW. The plot reads `feederbw_1h.npz`, `oracle_metadata.json` and `data_audit_report.json` under `data/processed/`. The preprocessing time and memory curves reflect the machine that ran preparation.

```bash
python src/download_and_prepare.py --datasets feederbw
python src/make_publication_figures.py --only 1
```

Skip the preparation step if those files already exist.

## Rebuild the diagnostics from trained models

The release omits weights, per-feeder records and time series. [The diagnostic script](../src/xai_engineering.py) uses PyTorch, NumPy, pandas, SciPy and the repository model and evaluation modules. It selects CUDA when available and accepts `--device cpu`.

After preparing all five datasets, the commands below create an independent run in `runs/full/`. Use a fresh directory to keep results from different training runs separate. Keep the default full horizons and seeds, with all ablations enabled. The last benchmark command measures local performance for Fig. 5 and requires GPU measurements for the neural models.

```bash
python src/run_experiments.py --npz data/processed/feederbw_1h.npz --mode full --out_dir runs/full
python src/run_experiments.py --npz data/processed/feederbw_15m.npz --mode full --out_dir runs/full
python src/run_experiments.py --npz data/processed/ausgrid_vf_1h.npz --mode full --out_dir runs/full
python src/run_experiments.py --npz data/processed/ptprosumer_1h.npz --mode full --out_dir runs/full
python src/run_experiments.py --npz data/processed/ptprosumer_15m.npz --mode full --out_dir runs/full
python src/run_experiments.py --aggregate_only --out_dir runs/full
python src/efficiency_benchmark.py --npz data/processed/feederbw_1h.npz --horizons 24 --out_dir runs/full
python src/xai_engineering.py --out_dir runs/full
python src/make_publication_figures.py --out_dir runs/full --fig_dir runs/full/figures
```

For Figs. 6–9 alone, the three hourly full runs suffice. Skip the two 15 min runs, global aggregation and efficiency measurement. Run the diagnostic command and add `--only 6a,6b,8,7` to the final plotting command. Both scripts resolve `--xai_dir` as `<out_dir>/xai/` unless supplied explicitly. Use `--data_dir` for a different processed data location. Keep generated diagnostics and their figure source tables local because they can contain individual meter readings.

### Diagnostic inputs and interpretation

- **Layer 1** uses Protocol A, H = 24, seed 42 weights for `desolar_dag`, `desolar_dag_wo_bottleneck` and `desolar_dag_wo_history_desolarize` on both hourly external datasets. Add `--only_layer1` to regenerate these tables alone. The seven-day examples are selected for observation coverage, PV strength, contrast and fit. The panel annotations use the three-seed summary where indicated.
- **Layer 2** uses `feederbw_1h.npz`, `oracle_metadata.json`, `feederbw_1h_oracle_kappa.json` and the 12 Protocol A records `ckpt/feederbw_1h_PA_H{horizon}_desolar_dag_s{seed}.json` for horizons 24, 48, 96, 168 and seeds 42, 2024, 2025. Add `--only_layer2` for this audit alone. The script computes each correlation across feeders for each seed and again for the per-feeder seed mean. The horizon plot shows the mean and sample standard deviation of the three seed correlations. Aggregate audit JSON files alone cannot regenerate the scatter plot.
- **Layers 3 and 4** use FeederBW 1 h Protocol A, H = 24, seed 42 weights for `desolar_dag`, `dag`, `dag_large` and `desolar_dag_wo_bottleneck`. Fig. 9 illustrates a selected C3 case with lower 24 h and midday MAE than DAG. The integrated gradients use 20 midpoint steps and up to 256 S2C windows from the broader candidate pool. Historical inputs and the daylight indicator stay fixed.

Weights follow the pattern `ckpt/{dataset}_PA_H24_{model}_s42_state.pt`. Missing inputs stop the requested calculation. Selection can fail if a rerun produces no qualifying case.

### Differences from the manuscript graphics

- Fig. 5 labels the one-time LightGBM CPU fit separately from GPU seconds per epoch. The fixed-width hatched background was removed. Device and precision labels come from the benchmark table.
- Figs. 6 and 7 identify the selected weeks as examples. Fig. 9 describes the input attribution directly.
- Fig. 8 distinguishes registered capacity from inferred gain for feeder 157 and reports the year-to-year sensitivity ratio for feeder 187. The C3 to zero-PV comparison uses group means. The separately displayed zero-PV value is a median.
- The Fig. 8 source table now carries the original three-seed `kappa_kw_std` from the run aggregator. An earlier export treated the aggregated row as one observation and wrote zero in that column. The plotted values and reported correlations are unchanged.
