"""Clean station-day prices and compare regional means and lagged oil prices.

Adapted from the November 25 learning notebook. No network requests or API keys
are required. Raw datasets are supplied by the person running the script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_ind

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {"번호", "지역", "기간", "휘발유"}


def load_station_prices(directory: Path, year: int = 2019) -> pd.DataFrame:
    paths = sorted(directory.glob("*주유소*.csv"))
    if not paths:
        raise FileNotFoundError(f"No station-price CSVs found in {directory}")
    frames = [pd.read_csv(path, encoding="cp949") for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Use the date column, never the DataFrame's row index.
    frame = frame.rename(columns={
        "번호": "station_id", "지역": "region", "기간": "date", "휘발유": "gasoline",
    })[["station_id", "region", "date", "gasoline"]].copy()
    frame["date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d", errors="raise")
    frame["gasoline"] = pd.to_numeric(frame["gasoline"], errors="coerce")
    frame = frame.loc[frame["date"].dt.year.eq(year)].copy()
    if frame.empty:
        raise ValueError(f"No observations for {year}")
    if frame.duplicated(["station_id", "date"]).any():
        raise ValueError("Duplicate station/date observations; resolve them before analysis")
    if frame[["station_id", "region"]].isna().any().any():
        raise ValueError("Missing station IDs or regions")
    if frame.groupby("station_id")["region"].nunique().gt(1).any():
        raise ValueError("A station ID belongs to multiple regions")

    # A zero price means no usable price observation, rather than free fuel.
    frame = frame.loc[frame["gasoline"].gt(0)].copy()
    expected_days = len(pd.date_range(f"{year}-01-01", f"{year}-12-31"))
    coverage = frame.groupby("station_id")["date"].nunique()
    complete_ids = coverage.index[coverage.eq(expected_days)]
    frame = frame.loc[frame["station_id"].isin(complete_ids)].copy()
    if frame.empty:
        raise ValueError("No stations have a valid positive price on every day of the year")
    return frame.sort_values(["date", "station_id"]).reset_index(drop=True)


def summarize_regions(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    # Each station contributes one annual mean. Daily repeated observations are
    # not treated as independent station samples in the regional t-test.
    station_means = frame.groupby(["station_id", "region"], as_index=False)["gasoline"].mean()
    region_table = station_means.groupby("region")["gasoline"].agg(
        station_count="size", mean_gasoline="mean",
    ).sort_values("mean_gasoline")
    gangnam = station_means.loc[station_means["region"].eq("서울 강남구"), "gasoline"]
    gangseo = station_means.loc[station_means["region"].eq("서울 강서구"), "gasoline"]
    if min(len(gangnam), len(gangseo)) < 2:
        raise ValueError("At least two stations in each comparison region are required")
    test = ttest_ind(gangnam, gangseo, equal_var=False, alternative="two-sided")
    summary = {
        "year": int(frame["date"].dt.year.iloc[0]),
        "observations": len(frame),
        "stations": int(frame["station_id"].nunique()),
        "regions": int(frame["region"].nunique()),
        "gangnam_stations": len(gangnam),
        "gangseo_stations": len(gangseo),
        "gangnam_mean": float(gangnam.mean()),
        "gangseo_mean": float(gangseo.mean()),
        "welch_t": float(test.statistic),
        "welch_p": float(test.pvalue),
        "note": "Exploratory comparison of station means; not a causal regional effect.",
    }
    return summary, region_table


def load_dubai_prices(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    if not {"date", "close"}.issubset(frame.columns):
        raise ValueError("Dubai CSV must contain date and close columns")
    dates = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    prices = pd.to_numeric(frame["close"], errors="raise")
    if dates.duplicated().any() or dates.isna().any() or prices.isna().any() or prices.le(0).any():
        raise ValueError("Dubai prices require unique dates and positive nonmissing prices")
    return pd.Series(prices.to_numpy(), index=pd.DatetimeIndex(dates), name="dubai").sort_index()


def lag_correlations(retail: pd.Series, dubai: pd.Series, lags=(0, 1, 3, 7, 14, 21, 28)) -> pd.DataFrame:
    """Pair retail(t) with Dubai(t - lag calendar days), without filling gaps."""
    rows = []
    for lag in lags:
        if lag < 0:
            raise ValueError("Lags must be nonnegative; future prices are not predictors")
        earlier_oil = dubai.shift(lag, freq="D").rename("dubai")
        paired = pd.concat([retail.rename("retail"), earlier_oil], axis=1, join="inner").dropna()
        changes = paired.diff().dropna()
        rows.append({
            "lag_calendar_days": lag,
            "paired_dates": len(paired),
            "pearson_levels": paired["retail"].corr(paired["dubai"]) if len(paired) >= 3 else float("nan"),
            "pearson_changes": changes["retail"].corr(changes["dubai"]) if len(changes) >= 3 else float("nan"),
        })
    return pd.DataFrame(rows)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oil-dir", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--dubai-csv", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "analysis" / "outputs")
    args = parser.parse_args(argv)
    frame = load_station_prices(args.oil_dir, args.year)
    summary, regions = summarize_regions(frame)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "oil_price_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    regions.to_csv(args.output / "regional_mean_prices.csv", encoding="utf-8-sig")
    if args.dubai_csv:
        daily_retail = frame.groupby("date")["gasoline"].mean()
        lag_correlations(daily_retail, load_dubai_prices(args.dubai_csv)).to_csv(
            args.output / "dubai_lag_correlations.csv", index=False,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
