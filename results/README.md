# Reference results

The [outputs](outputs/) contain 66 CSV files and two JSON summaries from the full run. The [statistics](statistics/) directory adds the evidence used by the paired tests. From the repository root run `python scripts/verify_results.py` to reconstruct the comparisons in a temporary directory. This leaves the reference tables unchanged.

## Which file answers which question?

| Question | Source | Unit of observation |
| --- | --- | --- |
| How accurate was each model? | [Global summary](outputs/global_main_summary.csv) | 220 dataset, horizon and model combinations |
| How much did performance vary across seeds? | `*_main_per_seed.csv` | 660 main-model fits |
| What changed when one mechanism was removed? | `*_ablation_summary.csv` | Six variants at two horizons with selected reference models |
| How sensitive were predictions to the weather inputs? | `*_protocol_b_per_seed.csv` | 1,176 results for eight perturbations by model, split and training seed |
| How well did masked models perform? | `*_protocol_c_per_seed.csv` | 105 fits across five datasets |
| Which differences met the threshold? | [Paired tests](outputs/dm_tests_bh_fdr.csv) | 280 main, 84 ablation and 42 masked comparisons |
| How consistent were ranks? | [Rank tests](outputs/friedman_nemenyi.json) | 20 primary settings and a secondary slice analysis |
| What did inference and training cost? | [Efficiency](outputs/efficiency_benchmark.csv) | 80 neural GPU and 8 LightGBM CPU measurements |
| Was inferred PV gain related to registered capacity? | [Capacity audit](outputs/oracle_audit_metrics.json) | Group-level diagnostics for FeederBW |

`MAE_mean` averages the reported seed-level MAE in kW. `Flip_MAE_S2C` and `Flip_MAE_C2S` refer to sunny-to-cloudy and cloudy-to-sunny windows. The `Unseen_` prefix denotes FeederBW sites held out of training. Empty fields can denote an unavailable component reference or an empty slice. They should stay missing. In the efficiency table, `train_s_per_epoch` is the duration of the entire CPU fit for LightGBM. Its GPU memory fields are zero.

## How to read the statistical evidence

[The index](statistics/index.csv) maps each array in `origin_mae.npz` to its dataset, protocol, forecast horizon in steps, site split, model, evaluation stride, seed count and origin count. Every array records the three-seed mean of the error at each ordered forecast origin. It contains no timestamps, site identifiers, predictions or targets. Open the archive with `numpy.load(..., allow_pickle=False)`.

Each two-sided Diebold–Mariano comparison uses matched overall MAE at the same origins, a Bartlett long-run variance estimate and the Harvey–Leybourne–Newbold correction. The lag parameter is `max(1, ceil(pred_len / eval_stride))`. A negative mean difference favors DeSolar-DAG. The pooled files apply Benjamini–Hochberg correction separately within [main](outputs/dm_tests_proto_a_main_bh_fdr.csv), [ablation](outputs/dm_tests_ablations_bh_fdr.csv) and [masked](outputs/dm_tests_proto_c_bh_fdr.csv) families. Files with dataset prefixes have smaller adjustment families. Use the pooled tables for the cross-dataset counts.

The primary rank analysis uses Protocol A overall MAE on seen sites. The secondary analysis also includes transition and transfer slices, some of which overlap. The available error series support rechecking the paired tests. Retraining and the original source data are needed to reconstruct forecasts, error aggregation within each origin and individual case studies.
