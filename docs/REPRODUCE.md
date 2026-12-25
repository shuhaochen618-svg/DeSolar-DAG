# Reproducing DeSolar-DAG

The [quick start](../README.md) checks the implementation and results without training. For the complete benchmark, prepare the five datasets with [the data guide](DATA.md). All commands below assume the repository root as the working directory.

## Full run

```bash
python scripts/run_suite.py
python scripts/run_suite.py --run
```

The first command previews the plan. The second checks for all five bundles and runs the experiments sequentially. It then pools the comparisons and exports the seed-averaged loss series. Allow sufficient disk space for checkpoints and a long training run. The default is one worker. GPU training uses the available CUDA device. Running all 945 fits on CPU is expensive.

The reference run used PyTorch 2.14.1+cu130 on NVIDIA A100 40 GB and 80 GB GPUs, with BF16 autocasting and selected FP32 computations. LightGBM ran on CPU. The [requirements](../requirements.txt) are compatibility ranges for running the code. Versions, GPU kernels, thread scheduling and updated upstream files can affect reruns. Record the software environment and input versions for each run. For example, use `python -m pip freeze > runs/full/environment.txt` after creating the run directory.

### Settings

| Bundle | History | Horizons | Train stride | Evaluation stride |
| --- | ---: | --- | ---: | ---: |
| `feederbw_1h` | 168 | 24, 48, 96, 168 | 6 | 24 |
| `feederbw_15m` | 192 | 4, 16, 32, 96 | 12 | 24 |
| `ausgrid_vf_1h` | 168 | 24, 48, 96, 168 | 1 | 6 |
| `ptprosumer_1h` | 168 | 24, 48, 96, 168 | 1 | 6 |
| `ptprosumer_15m` | 192 | 4, 16, 32, 96 | 4 | 24 |

Entries are in sampling steps. The suite uses seeds 42, 2024 and 2025. Neural models use AdamW with learning rate 0.0015, batch size 512, a ceiling of 35 epochs and early stopping with patience 7. The training loss uses observed target net load. Feeder identifiers group windows for sampling and evaluation. The model receives no categorical feeder identifier.

### What runs

| Experiment | Models and horizons per dataset | Total fits |
| --- | --- | ---: |
| A, target-time weather | 11 models at four horizons, three seeds | 660 |
| A, ablations | 6 variants at the shortest and longest horizons, three seeds | 180 |
| B, stress tests | Perturb weather for 7 fitted models at the shortest horizon | 0 |
| C, masked future weather | Retrain 7 models at the shortest horizon, three seeds | 105 |

The [experiment registry](../src/run_experiments.py) selects `lightgbm`, `dlinear`, `tide`, `patchtst`, `itransformer`, `timexer`, `timekan`, `srsnet`, `dag`, `dag_large` and `desolar_dag`. The two DAG sizes use the same backbone family. The neural adaptations for this benchmark are in [models.py](../src/models.py). The LightGBM feature pipeline, loss calculation and statistical functions are in [train_eval.py](../src/train_eval.py).

The six variant names start with `desolar_dag_`. Their suffixes are `wo_bottleneck`, `wo_history_desolarize`, `wo_identloss`, `wo_decorr`, `wo_nonneg` and `temp_derate`. The ablation tables also display selected main models for comparison. Those entries reuse the corresponding main fits.

Protocols B and C retain LightGBM, TiDE, TimeXer, SRSNet, DAG, DAG-Large and DeSolar-DAG. Protocol B applies three perturbation intensities, four time shifts and one missed sunny-to-cloudy transition condition. For the random perturbations, the full run averages over perturbation seeds 42, 2024, 2025, 2026 and 777. Protocol C retains calendar features, deterministic solar geometry and clear-sky irradiance.

### Resume and inspect output

Use `python scripts/run_suite.py --run --resume` only when continuing the same inputs and configuration. The checkpoint key contains the dataset, protocol, horizon, model and seed. It omits hyperparameters and input hashes. For a new experiment, choose another directory with `--name second_run`. Keep the reference outputs under `results/` separate.

For a single dataset, use the command below. The driver selects the horizon grid from the bundle. An output directory with one dataset gives only that dataset's comparisons.

```bash
python src/run_experiments.py --npz data/processed/ausgrid_vf_1h.npz --mode full --batch_size 512 --out_dir runs/ausgrid
```

The full driver runs both steps below automatically. Repeat them independently to reconstruct the global statistics and the [loss archive](../results/README.md) from a completed run. The exporter checks the seed set and requires all 945 runs.

```bash
python src/run_experiments.py --aggregate_only --out_dir runs/full
python scripts/export_errors.py --ckpt runs/full/ckpt --dest runs/full/statistics
```

### Efficiency and explanation figures

Profile the models separately on an idle machine. The default efficiency run covers FeederBW at both resolutions and the hourly Ausgrid and PTProsumer bundles at their shortest and longest horizons. The timing CSV is replaced on each invocation. Reproduce the reported GPU timing conditions on an A100 40 GB with one worker. A CPU run can check the pipeline but produces different timings.

```bash
python src/efficiency_benchmark.py --data_dir data/processed --batch_size 512 --out_dir runs/full
python src/xai_engineering.py --out_dir runs/full
python src/make_publication_figures.py --out_dir runs/full --fig_dir runs/full/figures
```

See the [figure guide](FIGURES.md) for partial commands, data requirements, corrections to figure annotations and file keys. Keep `runs/` private. Individual predictions and meter measurements can appear in the generated diagnostic tables.

## Method references

- [DAG](https://proceedings.mlr.press/v306/qiu26x.html), [RevIN](https://iclr.cc/virtual/2022/poster/6034) and [LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
- [DLinear](https://doi.org/10.1609/aaai.v37i9.26317), [TiDE](https://research.google/pubs/long-horizon-forecasting-with-tide-time-series-dense-encoder/), [PatchTST](https://iclr.cc/virtual/2023/poster/10876) and [iTransformer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html).
- [TimeXer](https://doi.org/10.52202/079017-0015), [TimeKAN](https://proceedings.iclr.cc/paper_files/paper/2025/hash/46362971bfc3a97e6a271f2eb90fba17-Abstract-Conference.html) and [SRSNet](https://doi.org/10.52202/085713-0789).
- [Integrated gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) for input attribution.
