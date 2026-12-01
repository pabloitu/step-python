# STEP

Python port of the OpenSHA STEP model (Gerstenberger et al., 2005), as run by the
floatCSEP wrapper. Only needs numpy and pyyaml.

## Usage

    pip install .
    run input/step_config.yaml

Docker:

    docker build -t step .
    docker run --rm -v $PWD/input:/app/input -v $PWD/forecasts:/app/forecasts step input/step_config.yaml

Output goes to `{output_dir}/{output_prefix}_{start}_{end}.dat`, same format as Java.

## Config

Same keys as the old wrapper. `catalog.min_magnitude` is the mainshock threshold,
`catalog.max_magnitude`/`delta_magnitude` and `forecast.min_magnitude` set the bins,
`forecast.region_code` is the forecast length in days (as in Java), and
`forecast.length_days` overrides it.

## Java bugs

The output is byte-identical to the Java code, including its bugs:

- The sequence and spatial models integrate Omori from 0 to 0 days, so only the
  generic model counts (times its AIC weight).
- Catalog columns are shifted (depth read from the hour, etc.) and times are GMT+8.
- The catalog is not sorted, events go newest first.
- `region_code` is used as the forecast length.

These can be turned off with:

    model:
      fix_catalog: true
      sort_catalog: true
      fix_times: true
      fix_length: true

## Tests

    python3 -m pytest tests

Compared against Java runs on a Kaikoura subset, and the 2018-05-07 reference
forecast is reproduced exactly.

Remove the old `STEP/` folder and `setup.cfg` if upgrading in place.
