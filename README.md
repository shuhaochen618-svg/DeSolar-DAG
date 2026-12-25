# DeSolar-DAG

**Net-load forecasting and blind separation of electricity demand and rooftop PV generation**

DeSolar-DAG estimates the solar generation hidden in a net meter reading. It adds that estimate back to the observed history, normalizes the reconstructed demand, and forecasts demand and PV separately. Subtracting the two forecasts gives the predicted net load. Training uses net load as the target. Separate demand and PV measurements are reserved for component evaluation.

[Reproduce the benchmark](docs/REPRODUCE.md) · [Prepare data](docs/DATA.md) · [Generate figures](docs/FIGURES.md) · [Inspect results](results/README.md)

![The historical and future PV estimators share weights. Estimated historical PV is added back before normalizing the load history. The model subtracts future PV from forecast demand.](docs/architecture.png)

## Verify the benchmark offline

Choose Python 3.11 or 3.12. Run these commands from the repository root in a new environment. For GPU training, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/verify_results.py
python src/make_publication_figures.py --only 2,3,4,5
```

Once the packages are installed, these checks work offline on a CPU. The tests use synthetic inputs and compare the planned training grid with the archived runs. For just the tests and statistical checks, install `requirements-checks.txt` in place of the full requirements and skip the figure command. The verification script reads the released tables and 441 series of mean absolute errors (MAE) and recomputes 406 paired tests, the multiple-testing corrections and the rankings. The figure command writes manuscript Figs. 1, 3, 4 and 5 to `results/publication_figures/`. File keys follow the original script order.

## What the benchmark measures

The five datasets cover German low-voltage feeders, Australian virtual feeders and Portuguese households. Each dataset contributes four horizons. With weather aligned to the target times, DeSolar-DAG had the lowest overall MAE on seen sites in **12 of 20 settings**, with a mean rank of **2.50** among 11 models. Horizons from one dataset share observations.

| Protocol A | Lower MAE | Higher MAE | Inconclusive |
| --- | ---: | ---: | ---: |
| Seen sites, 200 comparisons | 152 | 12 | 36 |
| Unseen FeederBW sites, 80 comparisons | 40 | 16 | 24 |

Each comparison pairs DeSolar-DAG with one baseline. The first two columns count differences with adjusted `q < 0.05`. These tests use overall MAE. Sunny-to-cloudy and cloudy-to-sunny errors are descriptive. Target-time weather provides a reference condition. Protocol B perturbs those inputs and Protocol C retrains with selected future weather channels masked.

## Train a small example

This example downloads the smallest source archive and retrieves historical weather. See the [data guide](docs/DATA.md) for source terms, caching and manual staging.

```bash
python src/download_and_prepare.py --datasets ausgrid
python src/run_experiments.py --npz data/processed/ausgrid_vf_1h.npz --mode pilot --models desolar_dag --skip_ablations --skip_proto_b --skip_proto_c --epochs 1 --horizons 24 --train_stride 96 --eval_stride 48 --batch_size 32 --out_dir runs/quick
```

Inspect `runs/quick/ausgrid_vf_1h_main_per_seed.csv`. This one-epoch example checks the training path. The [full protocol](docs/REPRODUCE.md) uses three seeds and up to 35 epochs. To preview all commands without starting training, run `python scripts/run_suite.py`.

## License and references

The [method references](docs/REPRODUCE.md#method-references) credit the baselines and diagnostic methods.

The code is available under the [MIT License](LICENSE). The release includes aggregate benchmark outputs. Third-party meter readings, weather caches, model checkpoints, per-site diagnostics and manuscript files are excluded. The original providers' terms apply to their data.
