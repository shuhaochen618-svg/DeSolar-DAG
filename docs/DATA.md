# Preparing the benchmark data

Run the commands from the repository root after installing the project dependencies.
The [preparation script](../src/download_and_prepare.py) uses public HTTPS endpoints
and requires no API key. The release excludes third-party data. Cite each source you
use and check the provider's current terms before redistributing any data.

## First run

Start with Ausgrid for the smallest download. The second command adds the four
remaining bundles to the same output directory.

```bash
python src/download_and_prepare.py --datasets ausgrid
python src/download_and_prepare.py --datasets feederbw ptprosumer
```

With an empty output directory, `python src/download_and_prepare.py` builds all
five bundles in one run. The default input cache is `data/raw` and the output
directory is `data/processed`. Run `python src/download_and_prepare.py --help`
for all dataset aliases.

| Dataset choice | Processed files | Coverage | Train / validation / test days |
| --- | --- | --- | --- |
| `feederbw` | `feederbw_1h.npz`, `feederbw_15m.npz`, `oracle_metadata.json` | Apr 2023 – Mar 2025, Europe/Berlin | 366 / 61 / 304 |
| `ausgrid` | `ausgrid_vf_1h.npz` | Jul 2010 – Jun 2013, Australia/Sydney | 767 / 110 / 219 |
| `ptprosumer` | `ptprosumer_1h.npz`, `ptprosumer_15m.npz` | Jan 2019 – Dec 2020, UTC | 511 / 73 / 147 |

All FeederBW aliases produce both resolutions. For PTProsumer, specify
`--datasets ptprosumer_1h` or `--datasets ptprosumer_15m` to save just one bundle.
Both choices cache both resolutions during aggregation.

**Transfer and storage.** The three source downloads total about 19.12 GB in
decimal units, plus the weather API responses. Allow extra disk space for extracted
FeederBW files, temporary downloads, caches and output bundles. FeederBW retains
the ZIP archives. PTProsumer processes one site and year at a time, reading up to
three gzip files concurrently. Available memory, CPU, storage and connection speed
affect runtime. The script prints elapsed time and records it in
`data_audit_report.json`.

## Rebuilding and resuming

The script checks for existing selected bundles before it starts. To use the same
cache and keep previous outputs, choose a different output directory.

```bash
python src/download_and_prepare.py --datasets ausgrid --raw_dir data/raw --out_dir data/rebuild
```

To replace selected outputs in place, add `--overwrite`. This flag leaves the
input cache in use. To retrieve new source files, choose a fresh `--raw_dir`.
The audit report is updated after each completed dataset and retains entries
for the other datasets. Run one writer per cache and output directory at a time.

After an interrupted run, select only the unfinished datasets. Completed downloads
and aggregate pairs are reused. If the interruption left an output from an
incomplete dataset, choose a fresh output directory or use `--overwrite` for that
dataset. A size mismatch or missing source file warrants checking the provider's
file list. Avoid mixing files from different releases in the same cache.

## Sources and manual staging

Paths below are relative to `--raw_dir`. To work offline, stage the inputs for
your chosen datasets, including the weather files described below. An incomplete
cache can trigger network requests.

### FeederBW

Use [FeederBW v1.1 on Zenodo](https://doi.org/10.5281/zenodo.19550073)
([data paper](https://doi.org/10.1038/s41597-026-08152-9)). The record lists
CC BY 4.0 and seven files totaling about 8.55 GB. The five measurement archives
cover feeders 001–040, 041–080, 081–120, 121–160 and 161–200.
For offline use, extract all 200 feeder files into a single directory.

```text
feederbw/
  feeder_metadata.csv
  weather_data.parquet
  feeders/
    feeder_*.parquet
```

Keeping only the ZIP archives requires access to the Zenodo file listing.
The script aggregates active power from one-minute measurements and reuses
hourly DWD ICON-D2 weather across the four quarter-hour intervals in each hour.
Substation IDs determine the held-out feeder groups. The code saves capacity
metadata separately in `oracle_metadata.json` for post-hoc evaluation.

### Ausgrid

The [Solar Home Electricity data paper](https://doi.org/10.1080/14786451.2015.1100196)
describes the household records. The script downloads the
[57 MB ZIP archive](https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip)
from [Pierre Haessig's mirror](https://github.com/pierre-haessig/ausgrid-solar-data).
For manual staging, supply `ausgrid/Ausgrid_solar_home_data.zip` or the three
original annual files matching `Solar home 20*.csv` anywhere under `ausgrid/`.
Keep the original headers and first note line. Include the Sydney weather JSON.

The script sums half-hour energy into hourly intervals and computes net demand
as general consumption plus controlled load minus gross generation. It screens
customers on the training period, sorts them by postcode and groups them into
virtual feeders. The reference run retained 296 of 300 homes in 12 groups.

### PTProsumer

Use the [PTProsumer OSF project](https://doi.org/10.17605/OSF.IO/9XS3A)
([data paper](https://doi.org/10.1038/s41597-025-06118-x)). The project lists
CC BY 4.0. The selected 42 compressed files total about 10.51 GB.
Use sites `PR_02`, `PR_03`, `PR_05`, `PR_06`, `PR_07`, `PR_09` and `PR_12`
for 2019 and 2020. The aggregate `PR_COMMUNITY` series is excluded.

Copy the three files per site and year into a single `ptprosumer/` directory.
The table shows the first site and year. Repeat for all 14 site–year combinations.

| OSF folder | Local file |
| --- | --- |
| `Net-load/PR_02/` | `ptprosumer/pr02_nl_2019.csv.gz` |
| `Production/PR_02/` | `ptprosumer/pr02_prod_2019.csv.gz` |
| `Irradiation/PR_02/` | `ptprosumer/pr02_irrad_2019.csv.gz` |

The script aggregates one-second meter readings and one-minute irradiance.
It preserves manually staged gzip files and removes each newly downloaded gzip
file after writing its two aggregates. Each local gzip file can be replaced by
its cache pair under `ptprosumer/agg_cache/`, for example
`PR_02_nl_2019_1h.parquet` and `PR_02_nl_2019_15m.parquet`.
A complete cache has 84 Parquet files. Include the Madeira weather JSON.

The reference gross load is derived as `max(net_load + PV, 0)`. Observations
with an accounting error above 0.05 kW are masked. The script also masks
`PR_07` from 2020-05-29 00:00 UTC because of a PV meter fault.

### Historical weather for Ausgrid and PTProsumer

Both datasets use the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
Review the [service terms](https://open-meteo.com/en/terms) for use limits and
attribution. For offline use, preserve the original JSON responses with these
filenames. Dates are inclusive.

| File | Latitude, longitude | UTC date range |
| --- | --- | --- |
| `ausgrid/sydney_era5_utc.json` | −33.8688, 151.2093 | 2010-06-30 to 2013-07-02 |
| `ptprosumer/madeira_era5_utc.json` | 32.6500, −16.9083 | 2018-12-30 to 2021-01-02 |

The request uses `timezone=UTC` and hourly fields `temperature_2m`,
`relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_gusts_10m`,
`direct_radiation`, `diffuse_radiation`, `shortwave_radiation` and `snow_depth`.
The legacy cache names contain `era5`. The query leaves `models` at the API
default, so fresh downloads can differ as the archive changes. The Sydney
pipeline assigns radiation reported at the end of each hour to that hour's
start. Historical target-time weather makes these experiments conditional on
the supplied weather. They do not replay forecasts available at issuance.

## Checking the output

Inspect `data_audit_report.json` for dimensions, split boundaries, observation
rates and alignment checks. Each bundle stores UTC timestamps in seconds, net
power in kW (`y_kW`), a filled series (`y_filled_kW`), an observation mask
(`obs_mask`) and feature arrays (`S_feats`, `E_feats`). The three entries in
`split_bounds` are the exclusive ends of training, validation and test.
Use the mask to distinguish observations from imputed values. Ausgrid and
PTProsumer provide `true_load_kW` and `true_pv_kW` for component evaluation.
Component measurements also inform the preprocessing checks described above.
