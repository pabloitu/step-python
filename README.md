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
`catalog.max_magnitude`/`delta_magnitude` and `forecast.min_magnitude` set the bins.
The forecast length is `end_date - start_date`, or `forecast.length_days`.
`paths.catalog_file` is relative to the config file. `paths.bg_rates` (static data,
e.g. in `data/`) and `paths.output_dir` (default `forecasts/`) are relative to the
folder it is run in. Leave `bg_rates` out (or null) for zero background rates on
every grid node.

The forecast covers the grid nodes found in `bg_rates`. A line with
only `0 lon lat` is a node with zero rates. The default config uses
`data/nz_csep_region.dat`, the 6343 cells of the pyCSEP NZ testing region
(0.1 deg, nodes at cell centres, so `anchor: 0.05`). Forecast bins are
`[m, m + delta_magnitude)` from `forecast.min_magnitude`.

Optional `model` section:

    model:
      mc: null        # fixed Mc for the sequence fits, null = max curvature + dmc
      dmc: 0.2
      mc_large: 4.5   # Mc floor for M >= 7 mainshocks
      nmin: 100       # events needed for the sequence and spatial models
      java: false     # true reproduces the Java code, bugs included

## Java bugs

Fixed by default, kept with `java: true`:

- The sequence and spatial models integrate Omori from 0 to 0 days, so only the
  generic model counts (times its AIC weight).
- Catalog columns are shifted (depth read from the hour, etc.) and times are GMT+8.
- The catalog is not sorted, events go newest first.
- `forecast.region_code` is used as the forecast length.
- Magnitude bins are written centred on m, half a bin below the CSEP bins.
- Nodes missing from `bg_rates` still get aftershock rates.
- Mc fixed at 4.0, the GR a-value used as b, the Omori fit uses inter-event times
  and never converges, sequence k not scaled to the forecast magnitude, AICc with
  integer division.

The fixed version fits Omori p and k by maximum likelihood on times since the
mainshock, scales the sequence and spatial productivity to `forecast.min_magnitude`,
and weights the three models with AICc on the events near each node.

## Tests

    python3 -m pytest tests

With `java: true` the output matches Java runs on a Kaikoura subset, and the
2018-05-07 reference forecast is reproduced exactly.

Remove the old `STEP/` folder and `setup.cfg` if upgrading in place.
