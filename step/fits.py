import math

nan, inf = math.nan, math.inf


def log(x):
    if x > 0:
        return math.log(x)
    return -inf if x == 0 else nan


def pw(x, y):
    """``Math.pow`` without Python exceptions."""
    try:
        return math.pow(x, y)
    except ValueError:
        return nan
    except OverflowError:
        return inf


def div(a, b):
    if b != 0:
        return a / b
    if a != a or a == 0:
        return nan
    return math.copysign(inf, a) * math.copysign(1.0, b)


def gr_fit(mags, binning=0.1):
    """Aki maximum likelihood a and b values (MaxLikeGR_Calc)."""
    mn = mags[0]
    for m in mags[1:]:
        if m < mn:
            mn = m
    s = 0.0
    for m in mags:
        s += m
    mean = s / len(mags)
    b = div(1.0, mean - (mn - binning / 2.0)) * 0.43429
    return log(len(mags)) * 0.43429 + b * mn, b


def by_time(events):
    return sorted(events, key=lambda e: e.t)


def intervals(events):
    ev = by_time(events)
    return [b.t - a.t for a, b in zip(ev[:-1], ev[1:])]


def omori_fit(events, c=0.05, p=1.2, step=0.05, minstep=1e-4, tol=0.001, nmax=500):
    """Fixed-c Omori p and k by the bisection-like search of MaxLikeOmori_Calc.

    Returns
    -------
    p, c, k : float
        ``p`` and ``k`` are NaN when the search does not converge.
    """
    t = [d * 0.001 for d in intervals(events)]
    n = len(t)
    e2 = old = 1.0
    k = 0.0
    i = 1
    while abs(e2) > tol and step >= minstep:
        mn = mx = t[0]
        for v in t[1:]:
            if v < mn:
                mn = v
            if v > mx:
                mx = v
        q = 1 - p
        k = div(q * n, pw(mx + c, q) - pw(mn + c, q))
        sl = 0.0
        for _ in range(n + 1):
            sl += log(t[0] + c)
        e = div(k, pw(q, 2.0))
        e = e * (pw(mx + c, q) * (1 - q * log(mx + c)) - pw(mn + c, q) * (1 - q * log(mn + c)))
        e2 = e + sl
        if e2 * old <= 0 and step <= minstep:
            step *= 0.9
        if e2 < 0:
            p += step
        if e2 > 0:
            p -= step
        old = e2
        if i >= nmax:
            p = k = nan
            break
        i += 1
    return p, c, k


def ogata(k, c, p, events):
    """Ogata log likelihood of a list of events, times in milliseconds."""
    t = sorted(float(d) for d in intervals(events)) if len(events) > 1 else []
    mn, mx = (t[0], t[-1]) if t else (0.0, 0.0)
    q = 1 - p
    s = 0.0
    for v in t:
        s += log(v + c)
    if p == 1:
        a = log(mx + c) - log(mn + c)
    else:
        a = div(pw(mx + c, q) - pw(mn + c, p), q)
    if t:
        return len(t) * log(k) - p * s - k * a
    return -p * s - k * a


def aic(n, k, ll):
    """Small sample AIC with Java integer division in the correction."""
    d = n - k - 1
    if d == 0:
        return -2.0 * ll + 2 * k
    a = 2 * k * (k + 1)
    return -2.0 * ll + 2 * k + float(abs(a) // abs(d) * (1 if (a >= 0) == (d > 0) else -1))


def weights(*s):
    m = s[0]
    for v in s[1:]:
        if v < m:
            m = v
    w = [0.0 if v != v else math.exp(-0.5 * (v - m)) for v in s]
    tot = w[0] + w[1] + w[2]
    return [div(v, tot) for v in w]
