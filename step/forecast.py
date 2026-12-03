import math
from decimal import Decimal

import numpy as np

from .geo import deg


def key(lat, lon, prec):
    return math.floor(lat / prec + 0.5), math.floor(lon / prec + 0.5)


def read_background(path, grid, nbins, skip, prec=0.01):
    """Rates per grid node (None if missing), first ``skip`` bins dropped. No file, zero rates."""
    if path is None:
        return [np.zeros(nbins) for _ in grid.lat]
    rows = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            r = np.zeros(nbins)
            v = p[3 + skip:3 + skip + nbins]
            r[:len(v)] = [float(x) for x in v]
            rows[key(deg(float(p[2])), deg(float(p[1])), prec)] = r
    return [rows.get(key(a, b, prec)) for a, b in zip(grid.lat, grid.lon)]


def jstr(x):
    """Java ``Double.toString``."""
    if x != x:
        return "NaN"
    if x in (math.inf, -math.inf):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0:
        return "-0.0" if math.copysign(1, x) < 0 else "0.0"
    if 1e-3 <= abs(x) < 1e7:
        return repr(x)
    sign, dg, e = Decimal(repr(x)).as_tuple()
    ds = "".join(map(str, dg))
    e10 = e + len(ds) - 1
    ds = ds.rstrip("0") or "0"
    return ("-" if sign else "") + ds[0] + "." + (ds[1:] or "0") + "E" + str(e10)


def write(path, grid, rates, mmin, dm, spacing, zmin=0.0, zmax=40.0, centred=False):
    """
    Write the forecast in the Java ascii format. Bins are ``[m, m + dm)``, or centred on m as
    in Java with ``centred``.
    """
    h = spacing / 2.0
    zs = f"{jstr(zmin)}    {jstr(zmax)}"
    with open(path, "w") as f:
        for la, lo, r in zip(grid.lat, grid.lon, rates):
            if r is None:
                continue
            c = f"{lo - h:.4f}    {lo + h:.4f}    {la - h:.4f}    {la + h:.4f}    {zs}"
            for i, v in enumerate(r):
                m = mmin + i * dm - (dm / 2.0 if centred else 0.0)
                v = 1.0e-11 if v == 0 else v
                f.write(f"{c}    {m:.2f}    {m + dm:.2f}    {jstr(float(v))}     1\n")
