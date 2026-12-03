import math
import unittest
from pathlib import Path

import numpy as np

from step import catalog, fits, forecast, geo, model
from step.catalog import Event


class TestGeo(unittest.TestCase):

    def test_r5_half_up(self):
        self.assertEqual(geo.r5(0.000005), 0.00001)
        self.assertEqual(geo.r5(-0.000005), -0.00001)
        self.assertEqual(geo.r5(1.2345678), 1.23457)
        self.assertEqual(geo.r5(171.7), 171.7)
        np.testing.assert_array_equal(geo.r5(np.array([0.000004, -0.000006])), [0.0, -0.00001])

    def test_poly_half_open(self):
        sq = geo.Poly([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0])
        k = sq.contains([0.0, 0.5, 1.0, 0.5, 0.5], [0.5, 0.0, 0.5, 1.0, 0.5])
        np.testing.assert_array_equal(k, [True, True, False, False, True])

    def test_background_grid(self):
        g = geo.Grid(geo.rect(-43.5, 171.7, -40.7, 175.5), 0.05)
        self.assertEqual(len(g), 57 * 77)
        self.assertEqual((g.lat[0], g.lon[0], g.lat[-1], g.lon[-1]), (-43.5, 171.7, -40.7, 175.5))

    def test_no_background_file(self):
        g = geo.Grid(geo.rect(-43.5, 171.7, -40.7, 175.5), 0.05)
        r = forecast.read_background(None, g, 51, 10)
        self.assertEqual(len(r), len(g))
        self.assertTrue(all(np.all(v == 0) and len(v) == 51 for v in r))

    def test_nbins(self):
        self.assertEqual(model.Params(mmin=2.0, mmax=8.1).nbins, 62)
        self.assertEqual(model.Params(mmin=2.0, mmax=8.1, java=True).nbins, 61)

    def test_circle_radius(self):
        lat, lon = -42.0 * geo.TR, 173.0 * geo.TR
        la, lo = geo.ring(lat, lon, 50.0)
        d = [geo.horz_dist(-42.0, 173.0, a, b) for a, b in zip(la, lo)]
        self.assertTrue(np.allclose(d, 50.0, rtol=2e-3))

    def test_dist_to_line(self):
        p1, p2 = (0.0, 0.0), (0.0, 1.0 * geo.TR)
        d = geo.dist_to_line(p1, p2, np.array([0.5, 0.0]), np.array([0.5, 2.0]))
        self.assertAlmostEqual(d[0], 0.5 * geo.TR * geo.R, places=6)
        self.assertAlmostEqual(d[1], 1.0 * geo.TR * geo.R, places=6)


class TestFits(unittest.TestCase):

    def test_gr_fit(self):
        a, b = fits.gr_fit([4.0, 4.5, 5.0])
        self.assertAlmostEqual(b, 0.43429 / (4.5 - 3.95))
        self.assertAlmostEqual(a, math.log(3) * 0.43429 + b * 4.0)

    def test_aic_integer_division(self):
        self.assertEqual(fits.aic(10, 3, -5.0), 10.0 + 6 + 4)
        self.assertEqual(fits.aic(0, 3, -5.0), 10.0 + 6 - 6)
        self.assertEqual(fits.aic(1, 0, -5.0), 10.0)

    def test_weights(self):
        w = fits.weights(10.0, math.nan, 12.0)
        self.assertEqual(w[1], 0.0)
        self.assertAlmostEqual(w[0] / w[2], math.exp(1.0))
        self.assertAlmostEqual(sum(w), 1.0)

    def test_omori_fit_no_convergence(self):
        # step never shrinks in java, so no convergence
        rng = np.random.default_rng(0)
        c, p = 0.05, 1.1
        t = c * ((1 - rng.random(3000)) ** (1 / (1 - p)) - 1)
        ev = [Event(0.0, 0.0, 0.0, 4.0, int(x * 86400000)) for x in np.sort(t[t < 1000])]
        pp, cc, k = fits.omori_fit(ev)
        self.assertEqual(cc, 0.05)
        self.assertTrue(math.isnan(pp) and math.isnan(k))

    def test_omori_mle(self):
        rng = np.random.default_rng(1)
        c, p, n, tobs = 0.05, 1.1, 5000, 30.0
        q = 1 - p
        u = rng.random(n)
        t = ((c ** q + u * ((tobs + c) ** q - c ** q)) ** (1 / q)) - c
        pp, cc, k = fits.omori_mle(t, tobs, c)
        self.assertAlmostEqual(pp, p, delta=0.03)
        self.assertAlmostEqual(k * fits.omori_int(c, pp, 0, tobs), n, delta=1e-6 * n)
        self.assertTrue(math.isnan(fits.omori_mle([1.0], tobs)[0]))

    def test_maxc_aicc(self):
        self.assertAlmostEqual(fits.maxc([3.0, 3.1, 3.1, 3.2, 4.0]), 3.1)
        self.assertAlmostEqual(fits.aicc(10, 3, -5.0), 16 + 24 / 6)
        self.assertEqual(fits.aicc(4, 3, -5.0), 16.0)
        self.assertEqual(fits.aicc(0, 0, -3.0), 6.0)
        self.assertTrue(math.isnan(fits.aicc(10, 3, math.nan)))

    def test_ogata_single_event(self):
        e = Event(0.0, 0.0, 0.0, 5.0, 0)
        q = 1 - 1.1
        self.assertEqual(fits.ogata(1.0, 0.05, 1.1, [e]), -((0.05 ** q - 0.05 ** 1.1) / q))


class TestModel(unittest.TestCase):

    def test_gr_total(self):
        p = model.Params()
        r = model.gr(1.0, np.array([2.0, 0.5]), p.mags)
        np.testing.assert_allclose(r.sum(axis=1), [2.0, 0.5])
        self.assertAlmostEqual(r[0, 0] / r[0, 1], 10 ** 0.1)

    def test_omori(self):
        self.assertAlmostEqual(model.omori(2.0, 0.1, 1.0, 0.0, 1.0), 2.0 * math.log(1.1 / 0.1))
        self.assertAlmostEqual(model.omori(2.0, 0.1, 1.2, 1.0, 2.0),
                               2.0 / -0.2 * (2.1 ** -0.2 - 1.1 ** -0.2))
        self.assertEqual(model.omori(2.0, 0.05, 1.07, 0.0, 0.0), 0.0)

    def test_density(self):
        g = geo.Grid(geo.rect(-43.0, 172.0, -42.0, 173.0), 0.05)
        e = Event(-42.5, 172.5, 10.0, 6.0, 0)
        d = model.density(e, g)
        self.assertAlmostEqual(d.sum(), 1.0)
        self.assertEqual(int(np.argmax(d)), int(np.argmin(geo.approx_dist(e.y, e.x, g.lat, g.lon))))

    def test_zone_radius(self):
        p = model.Params()
        bg = geo.Grid(geo.rect(p.lat_min, p.lon_min, p.lat_max, p.lon_max), p.spacing)
        s = model.Sequence(Event(-42.69, 173.02, 15.0, 7.8, 0), bg, p, 1.0, 2.0)
        self.assertAlmostEqual(s.radius, 2 * 10 ** (-3.22 + 0.69 * 7.8))
        s = model.Sequence(Event(-42.69, 173.02, 15.0, 3.0, 0), bg, p, 1.0, 2.0)
        self.assertEqual(s.radius, 10.0)


class TestIO(unittest.TestCase):

    def test_java_double(self):
        for v, s in [(1.650740485268872e-05, "1.650740485268872E-5"), (1e-11, "1.0E-11"),
                     (0.001, "0.001"), (12.5, "12.5"), (1e7, "1.0E7"), (0.0, "0.0")]:
            self.assertEqual(forecast.jstr(v), s)

    def test_millis_lenient(self):
        self.assertEqual(catalog.millis(2016, 11, 13, 11, 2, 56), 1479034976000)
        self.assertEqual(catalog.millis(2016, 12, 31, 23, 59, 60), catalog.millis(2017, 1, 1))
        self.assertEqual(catalog.millis(2016, 13, 1), catalog.millis(2017, 1, 1))

    def test_step_columns(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("173.0221 -42.6925 2016 11 13 7.8 11 2 56.0 15.1145 0 0 0 -1\n")
        box = (-43.5, -40.7, 171.7, 175.5)
        e = catalog.read_step(f.name, 0, 2 ** 62, box)[0]
        self.assertEqual((e.depth, e.t), (11.0, catalog.millis(2016, 11, 13, 2, 56, 15) - catalog.H8))
        e = catalog.read_step(f.name, 0, 2 ** 62, box, fix=True)[0]
        self.assertEqual((e.depth, e.t), (15.1145, catalog.millis(2016, 11, 13, 11, 2, 56)))

    def test_config_length(self):
        import tempfile
        import warnings
        from pathlib import Path
        from step import config
        d = Path(tempfile.mkdtemp())
        base = 'start_date: "2018-05-07T00:00:00"\nend_date: "2018-08-07T00:00:00"\n'
        cases = [("forecast: {region_code: 90}\nmodel: {java: true}\n", 90.0),
                 ("forecast: {region_code: 90}\n", 92.0),
                 ("forecast: {region_code: 90, length_days: 3}\n", 3.0), ("", 92.0)]
        for i, (txt, days) in enumerate(cases):
            (d / f"{i}.yaml").write_text(base + txt)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertEqual(config.read(d / f"{i}.yaml").days, days)

    def test_mag_bins(self):
        import tempfile
        from types import SimpleNamespace
        g = SimpleNamespace(lat=[-42.05], lon=[173.05])
        path = Path(tempfile.mkdtemp()) / "f.dat"
        for centred, (m0, m1) in [(False, (3.0, 3.1)), (True, (2.95, 3.05))]:
            forecast.write(path, g, [np.array([1.0, 0.5])], 3.0, 0.1, 0.1, centred=centred)
            m = np.loadtxt(path)[:, 6:8]
            np.testing.assert_allclose(m, [[m0, m1], [m0 + 0.1, m1 + 0.1]])

    def test_nz_region(self):
        from step import config
        root = Path(__file__).parents[1]
        p = config.read(root / "input" / "step_config.yaml").params
        g = geo.Grid(geo.rect(p.lat_min, p.lon_min, p.lat_max, p.lon_max), p.spacing,
                     (p.anchor, p.anchor))
        bg = forecast.read_background(root / "data" / "nz_csep_region.dat", g, p.nbins, 0)
        self.assertEqual(sum(r is not None for r in bg), 6343)
        ev = [Event(-42.69, 173.02, 15.0, 7.8, catalog.millis(2016, 11, 13, 11, 2, 56))]
        out, _ = model.run(ev, g, bg, p, catalog.millis(2016, 11, 14), 1.0)
        self.assertTrue(all((r is None) == (b is None) for r, b in zip(out, bg)))
        self.assertGreater(sum(r.sum() for r in out if r is not None), 0)


if __name__ == "__main__":
    unittest.main()
