from pathlib import Path
import re

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FILE = SCRIPT_DIR / "Cycloidal_Robotic_Actuator_test1.txt"
OUTPUT_CLEAN = SCRIPT_DIR / "cleaned_actuator_data.csv"
OUTPUT_BINNED = SCRIPT_DIR / "binned_efficiency_data.csv"
OUTPUT_REGRESSION_SAMPLES = SCRIPT_DIR / "regression_filtered_efficiency_data.csv"
OUTPUT_REGRESSION_CURVE = SCRIPT_DIR / "regression_log_efficiency_curve.csv"

REGRESSION_SIGMA_LIMIT = 2.5
REGRESSION_ITERATIONS = 8
REGRESSION_CURVE_POINTS = 200


def clean_column_name(name):
    name = str(name).strip().replace('"', "")
    name = re.sub(r"\s+", "_", name)
    name = name.replace("__", "_")
    return name.lower()


def percent_to_float(series):
    return (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace("", np.nan)
        .astype(float)
    )


def to_float(series):
    return pd.to_numeric(series, errors="coerce")


def hampel_filter(series, window=9, n_sigma=3.0):
    rolling_median = series.rolling(window, center=True, min_periods=1).median()
    diff = (series - rolling_median).abs()
    mad = diff.rolling(window, center=True, min_periods=1).median()
    threshold = n_sigma * 1.4826 * mad

    filtered = series.copy()
    outlier_mask = diff > threshold
    filtered[outlier_mask] = rolling_median[outlier_mask]
    return filtered


def require_columns(dataframe, columns):
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        print("Available columns after cleanup:")
        for column in dataframe.columns:
            print(f"  {column}")
        raise KeyError(f"Missing required columns: {missing}")


def fit_log_efficiency(torque, efficiency):
    x = np.log(torque)
    design = np.column_stack([np.ones_like(x), x])
    intercept, slope = np.linalg.lstsq(design, efficiency, rcond=None)[0]
    return intercept, slope


def predict_log_efficiency(torque, intercept, slope):
    return intercept + slope * np.log(torque)


def robust_log_regression(
    dataframe,
    torque_column,
    efficiency_column,
    sigma_limit=REGRESSION_SIGMA_LIMIT,
    max_iterations=REGRESSION_ITERATIONS,
):
    valid = (
        dataframe[torque_column].notna()
        & dataframe[efficiency_column].notna()
        & (dataframe[torque_column] > 0.0)
        & np.isfinite(dataframe[torque_column])
        & np.isfinite(dataframe[efficiency_column])
    )
    fit_frame = dataframe.loc[valid, [torque_column, efficiency_column]].copy()
    if len(fit_frame) < 5:
        raise ValueError("Not enough valid points for log regression.")

    torque = fit_frame[torque_column].to_numpy(dtype=float)
    efficiency = fit_frame[efficiency_column].to_numpy(dtype=float)
    keep = np.ones(len(fit_frame), dtype=bool)
    robust_sigma = np.nan

    for _ in range(max_iterations):
        if keep.sum() < 5:
            break

        intercept, slope = fit_log_efficiency(torque[keep], efficiency[keep])
        predicted = predict_log_efficiency(torque, intercept, slope)
        residual = efficiency - predicted
        kept_residual = residual[keep]
        residual_center = np.median(kept_residual)
        mad = np.median(np.abs(kept_residual - residual_center))
        robust_sigma = 1.4826 * mad

        if not np.isfinite(robust_sigma) or robust_sigma < 1.0e-9:
            robust_sigma = np.std(kept_residual)
        if not np.isfinite(robust_sigma) or robust_sigma < 1.0e-9:
            break

        new_keep = np.abs(residual - residual_center) <= sigma_limit * robust_sigma
        if new_keep.sum() < 5 or np.array_equal(new_keep, keep):
            keep = new_keep if new_keep.sum() >= 5 else keep
            break
        keep = new_keep

    intercept, slope = fit_log_efficiency(torque[keep], efficiency[keep])
    predicted = predict_log_efficiency(torque, intercept, slope)
    residual = efficiency - predicted

    regression_frame = dataframe.copy()
    regression_frame["log_regression_keep"] = False
    regression_frame["log_fit_efficiency_pct"] = np.nan
    regression_frame["log_residual_pct"] = np.nan

    fit_indices = fit_frame.index
    regression_frame.loc[fit_indices, "log_regression_keep"] = keep
    regression_frame.loc[fit_indices, "log_fit_efficiency_pct"] = predicted
    regression_frame.loc[fit_indices, "log_residual_pct"] = residual

    kept_torque = torque[keep]
    curve_torque = np.linspace(
        kept_torque.min(), kept_torque.max(), REGRESSION_CURVE_POINTS
    )
    curve = pd.DataFrame({
        "torque_nm": curve_torque,
        "log_fit_efficiency_pct": predict_log_efficiency(
            curve_torque, intercept, slope
        ),
    })

    stats = {
        "intercept": intercept,
        "slope": slope,
        "sigma_limit": sigma_limit,
        "robust_sigma_pct": robust_sigma,
        "candidate_points": len(fit_frame),
        "kept_points": int(keep.sum()),
        "rejected_points": int(len(fit_frame) - keep.sum()),
    }
    return regression_frame, curve, stats


# Excel exported this as tab-separated text with quoted multi-line headers.
df = pd.read_csv(INPUT_FILE, sep="\t", engine="python")
df.columns = [clean_column_name(col) for col in df.columns]

print("Columns after cleanup:")
for column in df.columns:
    print(f"  {column}")

# Rename the columns we care about into short stable names.
df = df.rename(columns={
    "time(s)": "time_s",
    "torque_measured(nm)": "torque_nm",
    "angular_velocity(rad/s)": "angular_velocity_rad_s",
    "mechanical_power(w)": "mechanical_power_w",
    "eletrical_power(w)": "electrical_power_w",
    "electrical_power(w)": "electrical_power_w",
    "mech_efficiency(%)": "mech_efficiency_pct",
    "power_efficiency(%)": "power_efficiency_pct",
})

require_columns(
    df,
    [
        "time_s",
        "torque_nm",
        "angular_velocity_rad_s",
        "electrical_power_w",
    ],
)

# Convert numeric columns. The efficiency columns are optional because we can
# recalculate power efficiency from torque, velocity, and electrical power.
df["time_s"] = to_float(df["time_s"])
df["torque_nm"] = to_float(df["torque_nm"])
df["angular_velocity_rad_s"] = to_float(df["angular_velocity_rad_s"])
df["electrical_power_w"] = to_float(df["electrical_power_w"])

if "mechanical_power_w" in df.columns:
    df["mechanical_power_w"] = to_float(df["mechanical_power_w"])

if "mech_efficiency_pct" in df.columns:
    df["mech_efficiency_pct"] = percent_to_float(df["mech_efficiency_pct"])

if "power_efficiency_pct" in df.columns:
    df["power_efficiency_pct"] = percent_to_float(df["power_efficiency_pct"])

# Recalculate this instead of trusting the spreadsheet column.
df["mechanical_power_calc_w"] = (
    df["torque_nm"] * df["angular_velocity_rad_s"].abs()
)

df["power_efficiency_calc_pct"] = (
    100.0 * df["mechanical_power_calc_w"] / df["electrical_power_w"]
)

valid = (
    df["time_s"].notna()
    & df["torque_nm"].between(0.05, 10.0)
    & df["angular_velocity_rad_s"].abs().between(0.1, 100.0)
    & df["electrical_power_w"].between(0.5, 1000.0)
    & df["power_efficiency_calc_pct"].between(0.0, 100.0)
)

df = df.loc[valid].copy()

# Remove spike noise while keeping the real trend.
df["torque_filtered_nm"] = hampel_filter(df["torque_nm"], window=9)
df["velocity_filtered_rad_s"] = hampel_filter(
    df["angular_velocity_rad_s"], window=9
)
df["electrical_power_filtered_w"] = hampel_filter(
    df["electrical_power_w"], window=9
)

df["mechanical_power_filtered_w"] = (
    df["torque_filtered_nm"] * df["velocity_filtered_rad_s"].abs()
)

df["power_efficiency_filtered_pct"] = (
    100.0 * df["mechanical_power_filtered_w"]
    / df["electrical_power_filtered_w"]
)

max_torque = df["torque_filtered_nm"].max()
if pd.isna(max_torque):
    raise ValueError("No valid rows remained after filtering.")

df["torque_bin"] = pd.cut(
    df["torque_filtered_nm"],
    bins=np.arange(0.0, max_torque + 0.1, 0.1),
)

binned = (
    df.groupby("torque_bin", observed=True)
    .agg(
        torque_nm=("torque_filtered_nm", "median"),
        efficiency_pct=("power_efficiency_filtered_pct", "median"),
        efficiency_iqr_low=(
            "power_efficiency_filtered_pct",
            lambda x: x.quantile(0.25),
        ),
        efficiency_iqr_high=(
            "power_efficiency_filtered_pct",
            lambda x: x.quantile(0.75),
        ),
        sample_count=("power_efficiency_filtered_pct", "count"),
    )
    .reset_index(drop=True)
)

regression_df, regression_curve, regression_stats = robust_log_regression(
    df,
    torque_column="torque_filtered_nm",
    efficiency_column="power_efficiency_filtered_pct",
)

df.to_csv(OUTPUT_CLEAN, index=False)
binned.to_csv(OUTPUT_BINNED, index=False)
regression_df.to_csv(OUTPUT_REGRESSION_SAMPLES, index=False)
regression_curve.to_csv(OUTPUT_REGRESSION_CURVE, index=False)

print(f"\nSaved cleaned samples to: {OUTPUT_CLEAN}")
print(f"Saved binned efficiency curve to: {OUTPUT_BINNED}")
print(f"Saved regression-filtered samples to: {OUTPUT_REGRESSION_SAMPLES}")
print(f"Saved log regression curve to: {OUTPUT_REGRESSION_CURVE}")
print("\nLog regression model:")
print(
    "  efficiency_pct = "
    f"{regression_stats['intercept']:.4f} "
    f"+ ({regression_stats['slope']:.4f}) * ln(torque_nm)"
)
print(
    "  kept/rejected points = "
    f"{regression_stats['kept_points']}/"
    f"{regression_stats['rejected_points']}"
)
print(
    "  robust residual sigma = "
    f"{regression_stats['robust_sigma_pct']:.4f} percentage points"
)
if regression_stats["slope"] < 0.0:
    print("  curve direction: decaying with torque")
else:
    print("  curve direction: increasing with torque, not decaying")

print("\nBinned data preview:")
print(binned.head())
print("\nRegression curve preview:")
print(regression_curve.head())
