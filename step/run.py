import math
import sys
import time
from pathlib import Path

from . import catalog, config, forecast, geo, model


def forecast_window(cfg):
    """Run STEP for one configuration and write the forecast file.

    Parameters
    ----------
    cfg : config.Config

    Returns
    -------
    pathlib.Path
        The written forecast.
    """
    p = cfg.params
    bg = geo.Grid(geo.rect(p.lat_min, p.lon_min, p.lat_max, p.lon_max), p.spacing, (p.anchor, p.anchor))
    skip = 0 if p.mmin - 2.0 <= 0 else int(math.floor((p.mmin - 2.0) / p.dm + 0.5))
    rates = forecast.read_background(cfg.background, bg, p.nbins, skip, p.prec)
    t0 = catalog.millis(*cfg.cat_start.timetuple()[:6])
    tf = catalog.millis(*cfg.start.timetuple()[:6])
    box = (p.lat_min, p.lat_max, p.lon_min, p.lon_max)
    if cfg.catalog.suffix.lower() in (".csv", ".csep"):
        ev = catalog.read_csv(cfg.catalog, t0, tf, box, fix=cfg.fix_catalog)
    else:
        ev = catalog.read_step(cfg.catalog, t0, tf, box, fix=cfg.fix_catalog)
    if cfg.sort_catalog:
        ev = sorted(ev, key=lambda e: e.t)
    out, _ = model.run(ev, bg, rates, p, tf, cfg.days)
    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    forecast.write(cfg.output, bg, out, p.mmin, p.dm, p.spacing)
    return cfg.output


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0] if argv else "input/step_config.yaml")
    tic = time.time()
    out = forecast_window(config.read(path))
    print(f"STEP forecast written to {out} ({time.time() - tic:.1f} s)")


if __name__ == "__main__":
    main()
