'''

Time & Weather Condition Analyzer
Analyzes Philadelphia 2025 crash data to find peak crash hours, days of the week,
and weather conditions associated with higher-risk (fatal or serious injury) crashes.

'''

from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

CSV_PATH = Path("data/raw/CRASH_PHILADELPHIA_2025.csv")
OUT_CHART = Path("outputs/condition_analysis.png")

DAY_NAMES = {
    1: "Sun",
    2: "Mon",
    3: "Tue",
    4: "Wed",
    5: "Thu",
    6: "Fri",
    7: "Sat",
}

WEATHER_LABELS = {
    1: "Clear",
    2: "Rain",
    3: "Sleet/Hail",
    4: "Snow",
    5: "Fog/Smog",
    6: "Rain & Fog",
    7: "Sleet & Fog",
    8: "Other",
    9: "Unknown",
    98: "Other",
    99: "Unknown",
}


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    cols = [
        "CRN",
        "HOUR_OF_DAY",
        "DAY_OF_WEEK",
        "WEATHER1",
        "FATAL_COUNT",
        "SUSP_SERIOUS_INJ_COUNT",
    ]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["is_severe"] = (df["FATAL_COUNT"].fillna(0) > 0) | (
        df["SUSP_SERIOUS_INJ_COUNT"].fillna(0) > 0
    )
    return df


def summarize_with_counters(df: pd.DataFrame) -> None:
    hour_counts = Counter(df["HOUR_OF_DAY"].dropna().astype(int))
    # Ignore unknown hour code 99
    valid_hours = {h: c for h, c in hour_counts.items() if 0 <= h <= 23}
    top_hours = sorted(valid_hours.items(), key=lambda x: x[1], reverse=True)[:5]

    weather_counts = Counter(
        df["WEATHER1"].dropna().astype(int).map(lambda x: WEATHER_LABELS.get(x, f"Code {x}"))
    )

    print("=== Summary Statistics ===")
    print(f"Total crashes analyzed: {len(df):,}")
    print(f"Total severe crashes (fatal/serious injury): {df['is_severe'].sum():,}")
    print("\nTop 5 Crash Hours (24h):")
    for hour, count in top_hours:
        print(f"  {hour:02d}:00 - {count:,} crashes")

    print("\nCrashes by Weather Condition:")
    for condition, count in weather_counts.most_common():
        print(f"  {condition}: {count:,}")


def plot_charts(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. Crashes by Hour of Day
    hourly = df[df["HOUR_OF_DAY"].between(0, 23)].groupby("HOUR_OF_DAY").size()
    axes[0].bar(hourly.index, hourly.values, color="#2b5c8f")
    axes[0].set_title("Crashes by Hour of Day")
    axes[0].set_xlabel("Hour (0–23)")
    axes[0].set_ylabel("Crash Count")

    # 2. Crashes by Day of Week
    daily = df[df["DAY_OF_WEEK"].isin(DAY_NAMES)].groupby("DAY_OF_WEEK").size()
    axes[1].bar([DAY_NAMES[d] for d in daily.index], daily.values, color="#3b8ea5")
    axes[1].set_title("Crashes by Day of Week")
    axes[1].set_xlabel("Day")

    # 3. Severe Crash Rate (%) by Weather (for conditions with >= 20 crashes)
    df["weather_label"] = df["WEATHER1"].map(lambda x: WEATHER_LABELS.get(x, "Unknown"))
    weather_grp = df.groupby("weather_label").agg(
        total=("CRN", "count"), severe=("is_severe", "sum")
    )
    weather_grp = weather_grp[weather_grp["total"] >= 20].copy()
    weather_grp["severe_pct"] = (weather_grp["severe"] / weather_grp["total"]) * 100
    weather_grp = weather_grp.sort_values("severe_pct", ascending=True)

    axes[2].barh(weather_grp.index, weather_grp["severe_pct"], color="#d95f02")
    axes[2].set_title("Severe Crash Rate (%) by Weather")
    axes[2].set_xlabel("% Fatal or Serious Injury")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved chart to {out_path}")


def main() -> None:
    df = load_data(CSV_PATH)
    summarize_with_counters(df)
    plot_charts(df, OUT_CHART)


if __name__ == "__main__":
    main()