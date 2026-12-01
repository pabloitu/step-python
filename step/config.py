import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .model import Params


@dataclass
class Config:
    start: datetime
    end: datetime
    cat_start: datetime
    catalog: Path
    background: Path
    output: Path
    params: Params = field(default_factory=Params)
    days: float = 0.0
    sort_catalog: bool = False
    fix_catalog: bool = False


def utc(s):
    t = s if isinstance(s, datetime) else datetime.fromisoformat(str(s))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def read(path):
    """Read a STEP ``step_config.yaml`` (the floatCSEP args file).

    Paths are relative to the file. Keys and their meaning follow the old
    Java wrapper: ``catalog.min_magnitude`` is the mainshock threshold,
    ``catalog.max_magnitude``/``delta_magnitude`` the forecast bins, and
    ``forecast.min_magnitude`` the lowest forecast bin.

    An optional ``model`` section switches off Java quirks, all False by
    default so that the Java output is reproduced:

    - ``fix_catalog``: read catalog times and depths as written (UTC).
    - ``sort_catalog``: process events oldest first.
    - ``fix_times``: integrate the sequence and spatial models over the
      forecast window instead of from 0 to 0 days.
    - ``fix_length``: use the window length even if ``forecast.region_code``
      is set (the Java wrapper passes ``region_code`` as the length in days).
    """
    path = Path(path).resolve()
    with open(path) as f:
        c = yaml.safe_load(f)
    root = path.parent
    pa, ca, fc, gr = c.get("paths", {}), c.get("catalog", {}), c.get("forecast", {}), c.get("grid", {})
    fp, bd = fc.get("parameters", {}), gr.get("bounds", {})
    p = Params()
    p.a = fp.get("a_value", p.a)
    p.b = fp.get("b_value", p.b)
    p.p = fp.get("p_value", p.p)
    p.c = fp.get("c_value", p.c)
    p.mmain = ca.get("min_magnitude", p.mmain)
    p.mmax = ca.get("max_magnitude", p.mmax)
    p.dm = ca.get("delta_magnitude", p.dm)
    p.mmin = fc.get("min_magnitude", p.mmin)
    p.spacing = gr.get("spacing", p.spacing)
    p.prec = gr.get("precision", p.prec)
    p.anchor = gr.get("anchor", p.anchor)
    p.cutoff = gr.get("cutoff", p.cutoff)
    p.lat_min = bd.get("lat_min", p.lat_min)
    p.lat_max = bd.get("lat_max", p.lat_max)
    p.lon_min = bd.get("lon_min", p.lon_min)
    p.lon_max = bd.get("lon_max", p.lon_max)
    md = c.get("model", {}) or {}
    p.fix_times = bool(md.get("fix_times", False))

    start, end = utc(c["start_date"]), utc(c["end_date"])
    win = (end - start).total_seconds() / 86400.0
    days = fc.get("length_days", win)
    if "length_days" not in fc and "region_code" in fc and not md.get("fix_length", False):
        days = float(fc["region_code"])
    if days != win:
        warnings.warn(f"forecast length is {days} days, the window is {win} days")
    out = (root / pa.get("output_dir", "../forecasts")).resolve()
    name = f"{pa.get('output_prefix', 'step')}_{start.date()}_{end.date()}.dat"
    return Config(start=start, end=end, cat_start=utc(ca.get("start_date", "1900-01-01T00:00:00")),
                  catalog=(root / pa.get("catalog_file", "catalog.csv")).resolve(),
                  background=(root / pa.get("bg_rates", "NZZeroRate05.dat")).resolve(),
                  output=out / name, params=p, days=days,
                  sort_catalog=bool(md.get("sort_catalog", False)),
                  fix_catalog=bool(md.get("fix_catalog", False)))
