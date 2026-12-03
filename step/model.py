import math
from dataclasses import dataclass

import numpy as np

from . import fits, geo
from .forecast import key


@dataclass
class Params:
    a: float = -1.59
    b: float = 1.03
    p: float = 1.07
    c: float = 0.04
    mmain: float = 3.0
    mmin: float = 5.0
    mmax: float = 8.0
    dm: float = 0.1
    rmin: float = 10.0
    lat_min: float = -43.5
    lat_max: float = -40.7
    lon_min: float = 171.7
    lon_max: float = 175.5
    spacing: float = 0.05
    prec: float = 0.01
    anchor: float = 0.0
    cutoff: float = 0.5
    mc: float = None
    dmc: float = 0.2
    mc_large: float = 4.5
    addmc: float = 0.05
    nmin: int = 100
    kgen: int = 0
    kseq: int = 0
    kspa: int = 3
    java: bool = False

    @property
    def nbins(self):
        n = (self.mmax - self.mmin) / self.dm
        return 1 + (int(n) if self.java else round(n))

    @property
    def mags(self):
        d = (self.mmax - self.mmin) / (self.nbins - 1)
        return np.array([self.mmin + d * i for i in range(self.nbins)])


def seqsum(x, axis=-1):
    """Sequential sum, as in Java."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    s = np.zeros(x.shape[:-1])
    for i in range(x.shape[-1]):
        s = s + x[..., i]
    return s


def gr(b, n, mags):
    """Incremental GR rates with total n."""
    rel = np.array([fits.pw(10.0, -b * x) for x in mags])
    return (np.asarray(n, dtype=float) / seqsum(rel))[..., None] * rel


def omori(k, c, p, t0, t1):
    """Omori-Utsu number of events from t0 to t1 days."""
    if p == 1:
        return k * fits.log((t1 + c) / (t0 + c))
    q = 1 - p
    return k / q * (fits.pw(t1 + c, q) - fits.pw(t0 + c, q))


def density(ms, zone, fault=None, spacing=0.05, cutoff=0.5):
    """1/r^2 weights over the zone, r floored at the cutoff."""
    if fault is None:
        r = geo.approx_dist(ms.y, ms.x, zone.lat, zone.lon)
    else:
        d1 = geo.dist_to_line(fault[0], fault[1], zone.lat, zone.lon)
        d2 = geo.dist_to_line(fault[2], fault[1], zone.lat, zone.lon)
        r = np.where(d2 < d1, d2, d1)
    rc = geo.approx_dist(geo.deg(zone.lat + cutoff * spacing), zone.lon, zone.lat, zone.lon)
    r = np.where(r < rc, rc, r)
    s = np.cumsum(r ** 2.0)[-1]
    w = s / r ** 2.0
    return w / np.cumsum(w)[-1]


class Sequence:
    """One mainshock and its aftershock zone (STEP_CombineForecastModels)."""

    def __init__(self, ms, bg, par, t0, t1):
        self.ms, self.par, self.bg = ms, par, bg
        self.t0, self.t1 = t0, t1
        self.static, self.primary, self.sausage, self.updated = False, True, False, False
        self.after = []
        self.fault = None
        self.seq = self.spa = None
        r = 2.0 * 10.0 ** (-3.22 + 0.69 * ms.mag)
        self.radius = par.rmin if r < par.rmin else r
        self.poly = geo.circle(ms.ry, ms.rx, self.radius)
        self.zone = geo.Grid(self.poly, par.spacing, bg.anchor, bg.shape)
        i = 1
        while len(self.zone) == 0:
            d = geo.horz_dist(ms.y, ms.x, *self.zone.anchor)
            self.radius = d + 0.01 * i
            self.poly = geo.circle(ms.ry, ms.rx, self.radius)
            self.zone = geo.Grid(self.poly, par.spacing, bg.anchor, bg.shape)
            i += 1
        self.kscale = density(ms, self.zone, None, par.spacing, par.cutoff)

    def contains(self, ev):
        return bool(self.zone.contains(ev.y, ev.x)[0])

    def generic(self):
        p = self.par
        k = 10.0 ** (p.a + p.b * (self.ms.mag - p.mmin)) * self.kscale
        n = omori(k, p.c, p.p, self.t0, self.t1)
        return gr(p.b, n, p.mags)

    def typeii(self):
        """Type II zone from a synthetic fault."""
        n = len(self.after)
        n1, n9 = math.floor(0.01 * n + 0.5), math.floor(0.99 * n + 0.5)
        by = sorted(self.after, key=lambda e: (e.y, e.x))
        bx = sorted(self.after, key=lambda e: (e.x, e.y))
        if by[n9].y - by[n1].y > bx[n9].x - bx[n1].x:
            e1, e2 = (by[n9].y, by[n9].x), (by[n1].y, by[n1].x)
        else:
            e1, e2 = (bx[n9].y, bx[n9].x), (bx[n1].y, bx[n1].x)
        self.fault = [(e1[0] * geo.TR, e1[1] * geo.TR), (self.ms.ry, self.ms.rx),
                      (e2[0] * geo.TR, e2[1] * geo.TR)]
        self.poly = geo.buffer(self.fault, self.radius)
        self.zone = geo.Grid(self.poly, self.par.spacing, self.bg.anchor, self.bg.shape)
        self.sausage = self.updated = True
        self.after = [e for e in self.after if not self.static and self.contains(e)]

    def forecast(self):
        p = self.par
        if self.updated:
            self.kscale = density(self.ms, self.zone, self.fault, p.spacing, p.cutoff)
        gen = self.generic()
        if p.java:
            if len(self.after) < p.nmin or sum(e.mag >= 4.0 for e in self.after) <= p.nmin:
                return gen
            return self.combine(gen)
        mc = self.mcomp()
        if sum(e.mag >= mc - p.dm / 2 for e in self.after) < p.nmin:
            return gen
        return self.combine_fixed(gen, mc)

    def mcomp(self):
        p = self.par
        if p.mc is not None:
            mc = p.mc
        elif self.after:
            mc = fits.maxc([e.mag for e in self.after], p.dm) + p.dmc
        else:
            return math.inf
        return max(mc, p.mc_large) if self.ms.mag >= 7 else mc

    def combine(self, gen):
        """AIC weighted generic + sequence + spatial rates."""
        p, z, ms = self.par, self.zone, self.ms
        t0, t1 = 0.0, 0.0
        kgen = 10.0 ** (p.a + p.b * (ms.mag - p.mmin)) * self.kscale

        mc = 4.5 if ms.mag >= 7 else 4.0 + p.addmc
        ev = [e for e in self.after if e.mag >= mc]
        sa, _ = fits.gr_fit([e.mag for e in ev]) if ev else (math.nan, math.nan)
        sp, sc, sk = fits.omori_fit(ev) if len(ev) > 1 else (math.nan, 0.05, math.nan)
        kseq = sk * self.kscale
        kseq[-1] = 0.0
        seq = gr(sa, omori(kseq, sc, sp, t0, t1), p.mags)

        m2 = 4.2
        na = sum(e.mag >= m2 for e in self.after)
        r = 15.0 if na < 1000 else 12.0 if na < 1500 else 10.0 if na < 2000 else 75.0
        ey = np.array([e.y for e in self.after])
        ex = np.array([e.x for e in self.after])
        h = p.spacing / 2.0
        out = np.zeros_like(gen)
        for j in range(len(z)):
            c = geo.circle(z.lat[j] * geo.TR, z.lon[j] * geo.TR, r)
            b = c.bounds()
            k = np.nonzero((ex >= b[0]) & (ex <= b[2]) & (ey >= b[1]) & (ey <= b[3]))[0]
            k = k[c.contains(ey[k], ex[k])] if len(k) else k
            near = [self.after[i] for i in k]
            ab = [e for e in near if e.mag >= m2]
            if len(ab) >= p.nmin:
                pa, _ = fits.gr_fit([e.mag for e in ab])
                pp, pc, pk = fits.omori_fit(ab)
            else:
                pa = pp = pc = pk = math.nan
            spa = gr(pa, omori(pk, pc, pp, t0, t1), p.mags)

            sq = geo.Poly(geo.deg([z.lat[j] + h, z.lat[j] - h, z.lat[j] - h, z.lat[j] + h]),
                          geo.deg([z.lon[j] + h, z.lon[j] + h, z.lon[j] - h, z.lon[j] - h]))
            n = int(sq.contains(ey, ex).sum()) if len(ey) else 0
            evs = [ms] + near
            s = [fits.aic(n, p.kgen, fits.ogata(kgen[j], p.c, p.p, evs)),
                 fits.aic(n, p.kseq, fits.ogata(kseq[j], sc, sp, evs)),
                 fits.aic(n, p.kspa, fits.ogata(pk, pc, pp, evs))]
            w = fits.weights(*s)
            for i in range(gen.shape[1]):
                v = 0.0
                for x in (gen[j, i] * w[0], seq[j, i] * w[1], spa[i] * w[2]):
                    if x == x:
                        v += x
                out[j, i] = v
        return out

    def combine_fixed(self, gen, mc):
        """AIC weighted generic + sequence + spatial rates."""
        p, z, ms = self.par, self.zone, self.ms
        h = p.dm / 2
        tobs = self.t0
        dt = lambda evs: [(e.t - ms.t) / 86400000.0 for e in evs]
        kgen = 10.0 ** (p.a + p.b * (ms.mag - p.mmin))

        ev = [e for e in self.after if e.mag >= mc - h and e.t > ms.t]
        _, sb = fits.gr_fit([e.mag for e in ev], p.dm)
        sp, sc, sk = fits.omori_mle(dt(ev), tobs, p.c)
        kseq = sk * 10.0 ** (-sb * (p.mmin - mc))
        seq = gr(sb, omori(kseq * self.kscale, sc, sp, self.t0, self.t1), p.mags)

        m2 = mc + p.dmc
        al = [e for e in ev if e.mag >= m2 - h]
        na = len(al)
        r = 15.0 if na < 1000 else 12.0 if na < 1500 else 10.0 if na < 2000 else 75.0
        ey = np.array([e.y for e in al])
        ex = np.array([e.x for e in al])
        ta = np.array(dt(al))
        out = np.zeros_like(gen)
        for j in range(len(z)):
            c = geo.circle(z.lat[j] * geo.TR, z.lon[j] * geo.TR, r)
            k = np.nonzero(c.contains(ey, ex))[0] if na else np.array([], dtype=int)
            t, n = ta[k], len(k)
            f = self.kscale[c.contains(z.lat, z.lon)].sum()
            lg = fits.omori_ll(kgen * 10.0 ** (-p.b * (m2 - p.mmin)) * f, p.c, p.p, t, tobs)
            ls = fits.omori_ll(kseq * 10.0 ** (-sb * (m2 - p.mmin)) * f, sc, sp, t, tobs)
            spa = np.full(gen.shape[1], math.nan)
            lp = math.nan
            if n >= p.nmin:
                _, pb = fits.gr_fit([al[i].mag for i in k], p.dm)
                pp, pc, pk = fits.omori_mle(t, tobs, p.c)
                lp = fits.omori_ll(pk, pc, pp, t, tobs)
                area = (p.spacing * 111.19) ** 2 * math.cos(z.lat[j] * geo.TR) / (math.pi * r * r)
                kn = pk * area * 10.0 ** (-pb * (p.mmin - m2))
                spa = gr(pb, omori(kn, pc, pp, self.t0, self.t1), p.mags)
            a = np.array([fits.aicc(n, p.kgen, lg), fits.aicc(n, p.kseq, ls),
                          fits.aicc(n, p.kspa, lp)])
            ok = np.isfinite(a) & np.array([True, np.all(np.isfinite(seq[j])),
                                            np.all(np.isfinite(spa))])
            if not ok.any():
                out[j] = gen[j]
                continue
            w = np.where(ok, np.exp(-0.5 * (a - a[ok].min())), 0.0)
            w /= w.sum()
            out[j] = sum(y * x for x, y in zip((gen[j], seq[j], spa), w) if y > 0)
        return out


def run(events, bg, bgrates, par, tf, days):
    """
    Run STEP for one forecast window.

    Parameters
    ----------
    events : list of Event
        In processing order.
    tf : int
        Forecast start in ms.
    days : float

    Returns
    -------
    rates per bg node, sequences
    """
    n = len(events)
    box, info = np.zeros((n, 4)), np.zeros((n, 3))
    static = np.zeros(n, dtype=bool)
    ids = {}
    seqs = []
    for q in events:
        if not bg.shape.contains(q.y, q.x)[0]:
            continue
        m = len(seqs)
        qi = ids.setdefault(q.id, len(ids))
        eq = np.nonzero((info[:m, 0] == q.t) & (info[:m, 1] == q.mag) & (info[:m, 2] == qi))[0]
        e = eq[0] if len(eq) else m
        b = box[:e]
        near = np.nonzero(~static[:e] & (b[:, 0] <= q.x) & (b[:, 2] >= q.x)
                          & (b[:, 1] <= q.y) & (b[:, 3] >= q.y))[0]
        top, mmax = -1, 0.0
        for i in near:
            s = seqs[i]
            if not s.contains(q):
                continue
            if q.mag >= s.ms.mag:
                static[i] = True
            if s.ms.mag > mmax:
                if top > -1:
                    static[top] = True
                top, mmax = i, s.ms.mag
        if e < m:
            continue
        if top > -1:
            seqs[top].after.append(q)
        if q.mag >= par.mmain:
            t0 = (tf - q.t) / 1000.0 / 60.0 / 60.0 / 24.0
            s = Sequence(q, bg, par, t0, t0 + days)
            if top > -1:
                s.primary = False
            box[m], info[m] = s.poly.bounds(), (q.t, q.mag, qi)
            seqs.append(s)
    for i, s in enumerate(seqs):
        s.static = bool(static[i])

    for s in seqs:
        s.updated = False
        if not s.sausage and len(s.after) >= par.nmin:
            s.typeii()
    for m in [s for s in seqs if s.updated]:
        for s in seqs:
            if m.ms.same(s.ms) or any(e is s.ms for e in m.after):
                continue
            if not m.static and m.contains(s.ms):
                m.after.append(s.ms)
                m.after.extend(s.after)
                s.static = True

    idx = {key(a, b, par.prec): j for j, (a, b) in enumerate(zip(bg.lat, bg.lon))
           if par.java or bgrates[j] is not None}
    out = [None if r is None else r.copy() for r in bgrates]
    cum = np.array([-np.inf if r is None else seqsum(r) for r in out])
    for s in seqs:
        r = s.forecast()
        c = seqsum(r)
        for k, (a, b) in enumerate(zip(s.zone.lat, s.zone.lon)):
            j = idx.get(key(a, b, par.prec))
            if j is not None and c[k] > cum[j]:
                out[j], cum[j] = r[k], c[k]
    return out, seqs
