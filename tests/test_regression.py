"""Compare against forecasts made by the Java OpenSHA STEP code on the same inputs.

The artifacts are a Canterbury/Kaikoura subset of input/catalog.csep (Nov 2016),
a synthetic non-zero background on a 0.1 degree grid, and the Java output
(OpenSHA step-aftershock.jar) for a 1-day window with the catalog newest first,
and 1- and 7-day windows oldest first (sequence and spatial models active).
"""
import gzip
import shutil
import unittest
from pathlib import Path

import yaml

from step import config, run

ART = Path(__file__).parent / "artifacts"


class TestJavaRegression(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        for f in ("catalog.csv", "cat_step.txt", "bg.dat"):
            shutil.copy(ART / f, self.tmp / f)
        lines = (ART / "cat_step.txt").read_text().splitlines(keepends=True)
        (self.tmp / "cat_sorted.txt").write_text("".join(reversed(lines)))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def forecast(self, cat, end, prefix, model=None):
        c = {
            "start_date": "2016-11-16T00:00:00",
            "end_date": end,
            "paths": {"catalog_file": cat, "bg_rates": "bg.dat", "output_dir": "out",
                      "output_prefix": prefix},
            "catalog": {"start_date": "2016-11-01T00:00:00", "min_magnitude": 3.0,
                        "max_magnitude": 6.0, "delta_magnitude": 0.1},
            "forecast": {"min_magnitude": 5.0,
                         "parameters": {"a_value": -1.59, "b_value": 1.03,
                                        "p_value": 1.07, "c_value": 0.04}},
            "grid": {"spacing": 0.1,
                     "bounds": {"lat_min": -43.0, "lat_max": -42.0,
                                "lon_min": 172.5, "lon_max": 174.0}},
        }
        if model:
            c["model"] = model
        path = self.tmp / f"{prefix}.yaml"
        path.write_text(yaml.safe_dump(c))
        return run.forecast_window(config.read(path)).read_bytes()

    def expected(self, name):
        with gzip.open(ART / f"java_{name}.dat.gz") as f:
            return f.read()

    def test_newest_first(self):
        self.assertEqual(self.forecast("cat_step.txt", "2016-11-17T00:00:00", "a"),
                         self.expected("newest"))

    def test_csv_input(self):
        self.assertEqual(self.forecast("catalog.csv", "2016-11-17T00:00:00", "b"),
                         self.expected("newest"))

    def test_sequence_and_spatial(self):
        self.assertEqual(self.forecast("cat_sorted.txt", "2016-11-17T00:00:00", "c"),
                         self.expected("sorted"))
        self.assertEqual(self.forecast("cat_sorted.txt", "2016-11-23T00:00:00", "d"),
                         self.expected("sorted7"))

    def test_fixes_change_output(self):
        a = self.forecast("catalog.csv", "2016-11-17T00:00:00", "e",
                          {"fix_times": True, "fix_catalog": True, "sort_catalog": True})
        self.assertNotEqual(a, self.expected("newest"))
        self.assertEqual(len(a.splitlines()), len(self.expected("newest").splitlines()))


if __name__ == "__main__":
    unittest.main()
