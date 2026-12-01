import calendar
import csv
from dataclasses import dataclass
from datetime import datetime

from .geo import TR, deg

H8 = 8 * 3600 * 1000


@dataclass(eq=False)
class Event:
    lat: float
    lon: float
    depth: float
    mag: float
    t: int
    id: str = "-1"

    def __post_init__(self):
        self.y, self.x = deg(self.lat), deg(self.lon)
        self.ry, self.rx = self.lat * TR, self.lon * TR

    def same(self, o):
        return self.id == o.id and self.t == o.t and self.mag == o.mag


def millis(y, mo, d, h=0, mi=0, s=0):
    """UTC epoch milliseconds, lenient like java.util.GregorianCalendar."""
    y += (mo - 1) // 12
    mo = (mo - 1) % 12 + 1
    days = calendar.timegm((y, mo, 1, 0, 0, 0)) // 86400 + d - 1
    return ((days * 24 + h) * 60 + mi) * 60000 + s * 1000


def read_step(path, t0, t1, box, zmax=40.0, fix=False):
    """Read a STEP/CSEP text catalog in file order.

    Parameters
    ----------
    path : str
        Whitespace separated: lon lat year month day mag, four depth and time
        columns (see ``fix``), three error columns and an id.
    t0, t1 : int
        Catalog start and forecast start, UTC epoch milliseconds.
    box : tuple
        (lat_min, lat_max, lon_min, lon_max) search bounds.
    zmax : float
        Maximum depth.
    fix : bool
        Read hour, minute, second and depth from columns 6-9, as the file
        is written. By default the Java column order is kept: depth is
        column 6, hour 7, minute 8 and second 9.

    Notes
    -----
    Event times are read as GMT+8, as the Java code does, so every event is
    eight hours earlier than written. ``fix`` reads them as UTC.
    """
    cols = (9, 6, 7, 8) if fix else (6, 7, 8, 9)
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            lat, lon, z = float(p[1]), float(p[0]), float(p[cols[0]])
            if lat < box[0] or lat > box[1] or lon < box[2] or lon > box[3] or z > zmax:
                continue
            y, mo, d, h, mi, s = (int(float(v)) for v in (p[2], p[3], p[4], *(p[i] for i in cols[1:])))
            t = millis(y, mo, d, h, mi, s) - (0 if fix else H8)
            if t < t0 or t > t1:
                continue
            out.append(Event(lat, lon, z, float(p[5]), t, p[13] if len(p) > 13 else "-1"))
    return out


def read_csv(path, t0, t1, box, mmin=2.95, zmax=45.5, zstep=40.0, fix=False):
    """Read a pyCSEP csv catalog the way the old wrapper fed it to the Java code.

    Longitudes are tested in 0-360 but kept as written, magnitudes rounded
    to one decimal, seconds truncated, and the list is reversed (newest first
    for a sorted catalog). The id is column 5, as in the wrapper. Unless ``fix`` is set,
    the fields are then shifted as the Java reader shifts them: the hour
    becomes the depth, the minute the hour, the second the minute and the
    integer depth the second, and times are read as GMT+8.
    """
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r or r[0].strip().lower() in ("lon", "longitude", "#"):
                continue
            lon, lat, mag, z = float(r[0]), float(r[1]), float(r[2]), float(r[4])
            t = datetime.fromisoformat(r[3].strip())
            eid = r[5].strip() if len(r) > 5 else str(len(rows))
            if not (-47.0 <= lat <= -34.0 and 164.0 <= lon % 360.0 <= 181.0) or mag < mmin or z > zmax:
                continue
            rows.append((lon, lat, float(f"{mag:3.1f}"), t, z, eid))
    out = []
    for lon, lat, mag, t, z, eid in reversed(rows):
        if lat < box[0] or lat > box[1] or lon < box[2] or lon > box[3]:
            continue
        if fix:
            h, mi, sec, zz = t.hour, t.minute, t.second, z
        else:
            h, mi, sec, zz = t.minute, t.second, int(z), float(t.hour)
        if zz > zstep:
            continue
        ms = millis(t.year, t.month, t.day, h, mi, sec) - (0 if fix else H8)
        if t0 <= ms <= t1:
            out.append(Event(lat, lon, zz, mag, ms, eid))
    return out
