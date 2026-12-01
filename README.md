# STEP

Short-Term Earthquake Probability model (Gerstenberger et al., 2005), a Python
port of the OpenSHA Java STEP code as run by the floatCSEP wrapper. It needs
only numpy and pyyaml.

## Usage

    pip install .
    run input/step_config.yaml

or with Docker, mounting the floatCSEP input and forecast folders:

    docker build -t step .
    docker run --rm -v $PWD/input:/app/input -v $PWD/forecasts:/app/forecasts step input/step_config.yaml

With no argument, `run` reads `input/step_config.yaml`. The forecast is written
to `{output_dir}/{output_prefix}_{start}_{end}.dat`, in the same format as the
Java code.

## Configuration

`step_config.yaml` keeps the keys of the Java wrapper. Paths are relative to the
file.

| key | meaning |
| --- | --- |
| `start_date`, `end_date` | forecast window (UTC) |
| `paths.catalog_file` | `.csv`/`.csep` (CSEP catalog) or STEP text catalog |
| `paths.bg_rates` | background rates, one row per node |
| `catalog.start_date` | first event used |
| `catalog.min_magnitude` | mainshock threshold |
| `catalog.max_magnitude`, `delta_magnitude` | forecast magnitude bins |
| `forecast.min_magnitude` | lowest forecast bin |
| `forecast.region_code` | used as the forecast length in days, as in Java |
| `forecast.length_days` | forecast length in days, overrides the above |
| `forecast.parameters` | generic `a_value`, `b_value`, `p_value`, `c_value` |
| `grid` | `spacing`, `precision`, `anchor`, `cutoff`, `bounds` |

### Java behaviour

By default the output is byte-identical to the Java code, including the
following behaviour of the Java code and wrapper:

- The CSEP reader takes depth from the hour column and builds the time from
  the minute, second and depth columns. Times are read as GMT+8.
- Events are processed in file order, which is newest first for the wrapper.
- The sequence-specific and spatial models integrate the Omori law from 0 to
  0 days, so their rates are zero and only the generic model contributes,
  scaled by its AIC weight.
- The forecast length is `forecast.region_code` when set.
- The sequence a-value is passed where the b-value is expected, the Omori
  search step never shrinks (p and k usually end up NaN), Mc is fixed at 4.0,
  and the small-sample AIC uses integer division.

An optional `model` section switches some of these off. All are `false` by
default:

    model:
      fix_catalog: true   # read times and depths as written, in UTC
      sort_catalog: true  # process events oldest first
      fix_times: true     # integrate the sequence and spatial models over the window
      fix_length: true    # use end_date - start_date as the length

## Validation

`tests/test_regression.py` compares against Java forecasts (OpenSHA
step-aftershock.jar) for a Canterbury/Kaikoura subset with a synthetic
background, in 1- and 7-day windows, newest and oldest first. The second case
has the Type II zone and the sequence, spatial and AIC models active. All match
byte for byte. The full reference `forecasts/step_2018-05-07_2018-08-07.dat`
is also reproduced byte for byte from `input/step_config.yaml`.

    python3 -m pytest tests

## Notes

The package folder is `step/`. Remove the old `STEP/` folder, `setup.cfg` and
`requirements.txt` first: the folder names clash on case-insensitive file
systems (macOS), and `setup.cfg` would still point the `run` script at `STEP`.
