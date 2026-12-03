import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("portfolio_oil", ROOT / "analysis/oil_price_analysis.py")
oil = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oil)


class OilPriceTests(unittest.TestCase):
    def write_prices(self, directory, duplicate=False, zero=False):
        dates = pd.date_range("2019-01-01", "2019-12-31")
        frame = pd.DataFrame({"번호": "station-1", "지역": "서울 강남구", "기간": dates.strftime("%Y%m%d"), "휘발유": 1500})
        if duplicate:
            frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        if zero:
            frame.loc[0, "휘발유"] = 0
        frame.to_csv(Path(directory) / "주유소.csv", index=False, encoding="cp949")

    def test_parse_date_column_and_complete_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_prices(directory)
            frame = oil.load_station_prices(Path(directory))
        self.assertEqual(frame["date"].min(), pd.Timestamp("2019-01-01"))
        self.assertEqual(frame["date"].max(), pd.Timestamp("2019-12-31"))
        self.assertEqual(len(frame), 365)

    def test_duplicate_station_days_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_prices(directory, duplicate=True)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                oil.load_station_prices(Path(directory))

    def test_zero_price_breaks_full_year_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_prices(directory, zero=True)
            with self.assertRaisesRegex(ValueError, "No stations"):
                oil.load_station_prices(Path(directory))

    def test_lag_pairs_past_oil_with_current_retail(self):
        dates = pd.date_range("2019-01-01", periods=9)
        dubai = pd.Series([1, 4, 2, 8, 3, 7, 5, 9, 6], index=dates)
        retail = dubai.shift(2, freq="D") * 10 + 1000
        result = oil.lag_correlations(retail, dubai, lags=(0, 2)).set_index("lag_calendar_days")
        self.assertAlmostEqual(result.loc[2, "pearson_levels"], 1.0)
        self.assertEqual(result.loc[2, "paired_dates"], 9)
        self.assertLess(result.loc[0, "pearson_levels"], 0.99)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            oil.lag_correlations(retail, dubai, lags=(-1,))

    def test_region_test_uses_stations_as_samples(self):
        rows = []
        for station, region, price in [("a", "서울 강남구", 1700), ("b", "서울 강남구", 1750), ("c", "서울 강서구", 1400), ("d", "서울 강서구", 1450)]:
            for date in pd.date_range("2019-01-01", periods=4):
                rows.append({"station_id": station, "region": region, "gasoline": price, "date": date})
        summary, table = oil.summarize_regions(pd.DataFrame(rows))
        self.assertEqual(summary["gangnam_stations"], 2)
        self.assertEqual(summary["gangseo_stations"], 2)
        self.assertEqual(summary["observations"], 16)
        self.assertEqual(table.loc["서울 강남구", "mean_gasoline"], 1725)
        self.assertTrue(np.isfinite(summary["welch_t"]))


if __name__ == "__main__":
    unittest.main()
