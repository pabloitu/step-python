import math

import numpy as np

TR = 0.017453292519943295
TD = 57.29577951308232
R = 6371.0072


def cos(x):
    """Element-wise libm cosine (numpy may use a SIMD cosine that differs in the last bit)."""
    x = np.asarray(x, dtype=float)
    return np.array([math.cos(v) for v in x.ravel()]).reshape(x.shape)


def r5(x):
    s = np.where(x >= 0, 1.0, -1.0)
    f = 100000.0 * s
    u = np.asarray(x * f, dtype=float)
    fl = np.floor(u)
    u = np.where(u - fl >= 0.5, np.ceil(u), fl)
    out = u / f
    return float(out) if out.ndim == 0 else out


def deg(x):
    """Degrees as returned by an OpenSHA Location built from ``x``."""
    return r5(np.asarray(x, dtype=float) * TR * TD)


def f32(x):
    return np.asarray(x, dtype=np.float32).astype(float)


def move(lat, lon, az, d):
    """Point at azimuth ``az`` (rad) and distance ``d`` (km), radians in and degrees out."""
    sl, cl = math.sin(lat), math.cos(lat)
    sd, cd = math.sin(d / R), math.cos(d / R)
    la = math.asin(sl * cd + cl * sd * math.cos(az))
    lo = lon + math.atan2(math.sin(az) * sd * cl, cd - sl * math.sin(la))
    return la * TD, lo * TD


def azimuth(lat1, lon1, lat2, lon2):
    if math.cos(lat1) < 1.0e-12:
        return math.pi if lat1 > 0 else 0.0
    dl = lon2 - lon1
    c2 = math.cos(lat2)
    a = math.atan2(math.sin(dl) * c2,
                   math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * c2 * math.cos(dl))
    return math.fmod(a + 2 * math.pi, 2 * math.pi)


class Poly:
    """Polygon with float32 vertices, tested like java.awt.geom.Area."""

    def __init__(self, lat, lon):
        y, x = f32(lat), f32(lon)
        y0, x0 = y, x
        y1, x1 = np.roll(y, -1), np.roll(x, -1)
        up = y1 > y0
        k = y1 != y0
        self.ya = np.where(up, y0, y1)[k]
        self.yb = np.where(up, y1, y0)[k]
        self.xa = np.where(up, x0, x1)[k]
        self.xb = np.where(up, x1, x0)[k]
        self.xmin = np.minimum(self.xa, self.xb)
        self.xmax = np.maximum(self.xa, self.xb)
        self.box = (x.min(), y.min(), x.max(), y.max())

    def bounds(self):
        return self.box

    def contains(self, lat, lon):
        y = np.atleast_1d(np.asarray(lat, dtype=float))[:, None]
        x = np.atleast_1d(np.asarray(lon, dtype=float))[:, None]
        bx0, by0, bx1, by1 = self.box
        inb = (x >= bx0) & (y >= by0) & (x < bx0 + (bx1 - bx0)) & (y < by0 + (by1 - by0))
        with np.errstate(divide="ignore", invalid="ignore"):
            xf = self.xa + (y - self.ya) * (self.xb - self.xa) / (self.yb - self.ya)
        c = (y >= self.ya) & (y < self.yb) & (x < self.xmax) & ((x < self.xmin) | (x < xf))
        return inb[:, 0] & (c.sum(axis=1) % 2 == 1)


class Union:

    def __init__(self, parts):
        self.parts = parts
        b = np.array([p.box for p in parts])
        self.box = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())

    def bounds(self):
        return self.box

    def contains(self, lat, lon):
        out = self.parts[0].contains(lat, lon)
        for p in self.parts[1:]:
            out |= p.contains(lat, lon)
        return out


def rect(lat1, lon1, lat2, lon2):
    la1, la2, lo1, lo2 = deg(lat1), deg(lat2), deg(lon1), deg(lon2)
    a, b = min(la1, la2), max(la1, la2)
    c, d = min(lo1, lo2), max(lo1, lo2)
    b += 1e-5 if b <= 90 - 1e-5 else 0.0
    d += 1e-5 if d <= 180 - 1e-5 else 0.0
    return Poly(deg([a, a, b, b]), deg([c, d, d, c]))


def ring(lat, lon, r):
    """36-gon of radius ``r`` km around a point given in radians."""
    pts = [move(lat, lon, a * TR, r) for a in np.arange(0.0, 360.0, 10.0)]
    la, lo = np.array(pts).T
    return deg(deg(la)), deg(deg(lo))


def circle(lat, lon, r):
    return Poly(*ring(lat, lon, r))


def box(p, q, r):
    a12 = azimuth(p[0], p[1], q[0], q[1])
    a21 = azimuth(q[0], q[1], p[0], p[1])
    pts = [move(p[0], p[1], a12 - math.pi / 2, r), move(p[0], p[1], a12 + math.pi / 2, r),
           move(q[0], q[1], a21 - math.pi / 2, r), move(q[0], q[1], a21 + math.pi / 2, r)]
    la, lo = np.array(pts).T
    return Poly(deg(la), deg(lo))


def buffer(pts, r):
    """Union of circles and boxes around a polyline of (lat, lon) radian points."""
    parts = [circle(*pts[0], r)]
    for p, q in zip(pts[:-1], pts[1:]):
        parts += [box(p, q, r), circle(*q, r)]
    return Union(parts)


def snap(mn, anchor, s):
    off = anchor - mn
    f = math.floor(off / s)
    v = mn + (off - f * s)
    return v + s if v < mn else v


def axis(start, mx, s):
    n = int(math.floor((mx - start) / s)) + 1
    v, out = start, []
    for _ in range(n):
        out.append(v)
        v += s
    return r5(np.array(out))


class Grid:
    """Gridded region: node centres (lat-major) of a polygon, like OpenSHA GriddedRegion."""

    def __init__(self, shape, s, anchor=(0.0, 0.0), clip=None):
        self.shape, self.s, self.clip = shape, s, clip
        b = shape.bounds() if clip is None else _common(shape.bounds(), clip.bounds())
        x0, y0, x1, y1 = (r5(v) for v in b)
        self.anchor = (deg(snap(y0, anchor[0], s)), deg(snap(x0, anchor[1], s)))
        la = axis(self.anchor[0], y1, s)
        lo = axis(self.anchor[1], x1, s)
        y, x = np.repeat(la, len(lo)), np.tile(lo, len(la))
        k = self.contains(y, x)
        self.lat, self.lon = deg(y[k]), deg(x[k])

    def contains(self, lat, lon):
        k = self.shape.contains(lat, lon)
        if self.clip is not None:
            k &= self.clip.contains(lat, lon)
        return k

    def __len__(self):
        return len(self.lat)


def _common(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def approx_dist(lat1, lon1, lat2, lon2):
    dy = (lat1 - lat2) * 111.111
    dx = (lon1 - lon2) * 111.111 * cos((lat1 + lat2) / 2.0 * 3.141592653589793 / 180.0)
    return np.sqrt(dy * dy + dx * dx)


def horz_dist(lat1, lon1, lat2, lon2):
    a, b = lat1 * TR, lon1 * TR
    c, d = lat2 * TR, lon2 * TR
    ca, sa, cc, sc = math.cos(a), math.sin(a), math.cos(c), math.sin(c)
    sd, cd = math.sin(d - b), math.cos(d - b)
    y = ca * cc * cd + sa * sc
    p = ca * sc - cc * sa * cd
    q = cc * sd
    return math.atan2(math.pow(p * p + q * q, 0.5), y) / TR * 111.11


def dist_to_line(p1, p2, lat, lon):
    """OpenSHA getApproxHorzDistToLine, ``p1``/``p2`` in radians, nodes in degrees."""
    la3, lo3 = lat * TR, lon * TR
    c = cos(0.5 * la3 + 0.25 * p1[0] + 0.25 * p2[0])
    x1, x2 = (p1[1] - lo3) * c, (p2[1] - lo3) * c
    y1, y2 = p1[0] - la3, p2[0] - la3
    d1, d2 = np.sqrt(x1 * x1 + y1 * y1), np.sqrt(x2 * x2 + y2 * y2)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (y2 - y1) / (x2 - x1)
        b = y2 - m * x2
        xp = -m * b / (1 + m * m)
        yp = m * xp + b
    on = np.where(x2 > x1, (xp <= x2) & (xp >= x1), (xp <= x1) & (xp >= x2))
    sl = np.where(on, np.sqrt(xp * xp + yp * yp), np.minimum(d1, d2))
    up = np.where(y2 <= 0, d2, np.where(y1 >= 0, d1, np.abs(x1)))
    dn = np.where(y1 <= 0, d1, np.where(y2 >= 0, d2, np.abs(x1)))
    vt = np.where(y2 > y1, up, dn)
    return np.where(np.abs(x1 - x2) > 1e-6, sl, vt) * R
