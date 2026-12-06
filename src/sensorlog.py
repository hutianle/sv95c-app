"""SensorLog CSV parsing, validation, and conversion to gaitmap DataFrame format.

Apple Watch SensorLog format specifications:
Accelerometer:
  - accelerometerTimestamp_sinceReboot (s)
  - accelerometerAccelerationX (G)
  - accelerometerAccelerationY (G)
  - accelerometerAccelerationZ (G)
Gyroscope:
  - gyroTimestamp_sinceReboot (s)
  - gyroRotationX (rad/s)
  - gyroRotationY (rad/s)
  - gyroRotationZ (rad/s)
"""

import io
import posixpath
import zipfile
from typing import Any, Dict, IO, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from src.resampling import resample_imu_dataframe


REQUIRED_COLUMNS: List[str] = [
    "accelerometerTimestamp_sinceReboot",
    "accelerometerAccelerationX",
    "accelerometerAccelerationY",
    "accelerometerAccelerationZ",
    "gyroTimestamp_sinceReboot",
    "gyroRotationX",
    "gyroRotationY",
    "gyroRotationZ",
]

SENSOR_LOGGER_COLUMNS: List[str] = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "gyr_z",
]

# Standard gravity constant for G -> m/s^2
G_TO_MPS2: float = 9.81

# Conversion factor for rad/s -> deg/s
RAD_TO_DEG: float = 57.2958

# Required files and columns for SensorLog watchOS zip exports
WATCH_ZIP_ACC_FILENAME: str = "WatchAccelerometerUncalibrated.csv"
WATCH_ZIP_GYR_FILENAME: str = "WristMotion.csv"
WATCH_ZIP_ACC_COLUMNS: List[str] = ["seconds_elapsed", "x", "y", "z"]
WATCH_ZIP_GYR_COLUMNS: List[str] = [
    "seconds_elapsed",
    "rotationRateX",
    "rotationRateY",
    "rotationRateZ",
]

# Size guard limit (rows): ~5.5 hours at 100 Hz
MAX_UNWINDOWED_ROWS: int = 2_000_000

# Predefined axis mapping options
AXIS_MAPPINGS: Dict[str, Dict[str, Any]] = {
    "Lateral Malleolus (Default) — Screen Out, Crown Up, Top Forward (+Y->+X, +Z->+Y, +X->+Z)": {
        "acc_x": "acc_y", "acc_y": "acc_z", "acc_z": "acc_x",
        "gyr_x": "gyr_y", "gyr_y": "gyr_z", "gyr_z": "gyr_x",
        "validated": True,
        "description": "Standard ankle placement: watch over lateral malleolus (ankle bone), screen facing outward, crown facing up, strap horizontal with 12 o'clock facing forward."
    },
    "Lateral Malleolus (Default) — Screen Out, Crown Down, Top Backward (-Y->+X, +Z->+Y, +X->+Z)": {
        "acc_x": "-acc_y", "acc_y": "acc_z", "acc_z": "acc_x",
        "gyr_x": "-gyr_y", "gyr_y": "gyr_z", "gyr_z": "gyr_x",
        "validated": True,
        "description": "Standard ankle placement: watch over lateral malleolus (ankle bone), screen facing outward, crown facing ground, strap horizontal with 12 o'clock facing backward."
    },
    "Lateral Ankle — Crown Forward (+Y->+X, +X->+Y, +Z->+Z)": {
        "acc_x": "acc_y", "acc_y": "acc_x", "acc_z": "acc_z",
        "gyr_x": "gyr_y", "gyr_y": "gyr_x", "gyr_z": "gyr_z",
        "validated": False,
        "description": "Swaps X and Y axes for lateral ankle placement with crown facing forward."
    },
    "Lateral Ankle — Inverted (-Y->+X, -X->+Y, -Z->+Z)": {
        "acc_x": "-acc_y", "acc_y": "-acc_x", "acc_z": "-acc_z",
        "gyr_x": "-gyr_y", "gyr_y": "-gyr_x", "gyr_z": "-gyr_z",
        "validated": False,
        "description": "Inverted lateral ankle mapping matching watch worn on lateral malleolus."
    },
    "Anterior Ankle — Screen Facing Forward (+X->+X, +Y->+Y, -Z->+Z)": {
        "acc_x": "acc_x", "acc_y": "acc_y", "acc_z": "-acc_z",
        "gyr_x": "gyr_x", "gyr_y": "gyr_y", "gyr_z": "-gyr_z",
        "validated": False,
        "description": "Inverts Z axis for anterior ankle mount with watch face pointing forward."
    },
    "Identity (Orientation unvalidated)": {
        "acc_x": "acc_x", "acc_y": "acc_y", "acc_z": "acc_z",
        "gyr_x": "gyr_x", "gyr_y": "gyr_y", "gyr_z": "gyr_z",
        "validated": False,
        "description": "Standard watch coordinate frame without axis remapping. Orientation is unvalidated."
    },
}


def detect_csv_format(df: pd.DataFrame) -> str:
    """Identify whether the DataFrame follows SensorLog or Sensor Logger format.

    Returns
    -------
    str
        'sensorlog', 'sensor_logger', or 'unknown'
    """
    if all(col in df.columns for col in REQUIRED_COLUMNS):
        return "sensorlog"
    if all(col in df.columns for col in SENSOR_LOGGER_COLUMNS):
        if "seconds_elapsed" in df.columns or "time" in df.columns or "timestamp" in df.columns:
            return "sensor_logger"
    return "unknown"


def validate_sensorlog_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Check if all required columns exist in DataFrame for either supported format.

    Parameters
    ----------
    df : pd.DataFrame
        Loaded CSV DataFrame.

    Returns
    -------
    Tuple[bool, List[str]]
        (is_valid, missing_columns)
    """
    fmt = detect_csv_format(df)
    if fmt == "sensorlog":
        return True, []
    elif fmt == "sensor_logger":
        return True, []
    else:
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        return False, missing


def compute_validation_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute data summary, sampling rate, duration, and time gaps.

    Parameters
    ----------
    df : pd.DataFrame
        Valid SensorLog or Sensor Logger DataFrame.

    Returns
    -------
    Dict[str, Any]
        Summary dictionary containing row_count, duration_s, detected_rate_hz,
        time_gaps_count, max_gap_s, missing_value_count, and needs_windowing.
    """
    is_valid, missing = validate_sensorlog_columns(df)
    if not is_valid:
        raise ValueError(f"Invalid sensor CSV format. Missing required column(s): {', '.join(missing)}")

    row_count = len(df)
    fmt = detect_csv_format(df)

    if fmt == "sensorlog":
        t_acc = df["accelerometerTimestamp_sinceReboot"].to_numpy(dtype=float)
        missing_value_count = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    else:
        # Sensor Logger format
        if "seconds_elapsed" in df.columns:
            t_acc = df["seconds_elapsed"].to_numpy(dtype=float)
        elif "time" in df.columns:
            t_raw = df["time"].to_numpy(dtype=float)
            t_acc = (t_raw - t_raw[0]) / 1e9 if t_raw[0] > 1e12 else (t_raw - t_raw[0])
        else:
            t_acc = np.arange(row_count, dtype=float) * 0.01
        missing_value_count = int(df[SENSOR_LOGGER_COLUMNS].isna().sum().sum())

    # Duration and sampling rate
    if row_count > 1:
        dt = np.diff(t_acc)
        # Filter non-positive or extreme dt for rate detection
        positive_dt = dt[dt > 0]
        median_dt = float(np.median(positive_dt)) if len(positive_dt) > 0 else 0.01
        detected_rate_hz = float(1.0 / median_dt) if median_dt > 0 else 0.0
        duration_s = float(t_acc[-1] - t_acc[0])

        # Gaps where dt exceeds 2x the median dt
        gap_mask = dt > (2.0 * median_dt)
        time_gaps_count = int(np.sum(gap_mask))
        max_gap_s = float(np.max(dt)) if len(dt) > 0 else 0.0
    else:
        duration_s = 0.0
        detected_rate_hz = 0.0
        time_gaps_count = 0
        max_gap_s = 0.0

    needs_windowing = row_count > MAX_UNWINDOWED_ROWS

    return {
        "row_count": row_count,
        "duration_s": duration_s,
        "detected_rate_hz": detected_rate_hz,
        "time_gaps_count": time_gaps_count,
        "max_gap_s": max_gap_s,
        "missing_value_count": missing_value_count,
        "needs_windowing": needs_windowing,
        "format": fmt,
    }


DEFAULT_AXIS_MAPPING: str = "Lateral Malleolus (Default) — Screen Out, Crown Up, Top Forward (+Y->+X, +Z->+Y, +X->+Z)"


def _find_zip_member(zf: zipfile.ZipFile, target_filename: str) -> Optional[str]:
    """Locate a CSV member inside a zip archive, ignoring macOS resource forks."""
    candidates = [
        name for name in zf.namelist()
        if not name.endswith("/")
        and not name.startswith("__MACOSX/")
        and not posixpath.basename(name).startswith("._")
    ]
    if target_filename in candidates:
        return target_filename
    for name in candidates:
        if posixpath.basename(name) == target_filename:
            return name
    return None


def parse_watch_zip_to_dataframe(zip_bytes: Union[bytes, bytearray, IO[bytes]]) -> pd.DataFrame:
    """Parse a raw SensorLog watchOS zip archive into a uniform 100 Hz device-frame DataFrame.

    Reads WatchAccelerometerUncalibrated.csv (negated G -> m/s^2) and WristMotion.csv
    (rotationRate rad/s -> deg/s), aligns both onto their overlapping uniform 100 Hz
    time grid, and returns a DataFrame ready for the generic branch of
    `parse_sensorlog_to_gaitmap`.
    """
    buf: IO[bytes] = io.BytesIO(zip_bytes) if isinstance(zip_bytes, (bytes, bytearray)) else zip_bytes
    try:
        zf = zipfile.ZipFile(buf, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded file is not a valid ZIP archive.") from exc

    with zf:
        acc_member = _find_zip_member(zf, WATCH_ZIP_ACC_FILENAME)
        gyr_member = _find_zip_member(zf, WATCH_ZIP_GYR_FILENAME)
        missing_files = [
            fname for fname, member in (
                (WATCH_ZIP_ACC_FILENAME, acc_member),
                (WATCH_ZIP_GYR_FILENAME, gyr_member),
            )
            if member is None
        ]
        if missing_files:
            raise ValueError(
                "Invalid SensorLog watchOS zip archive. Missing required file(s): "
                + ", ".join(missing_files)
            )

        with zf.open(acc_member) as acc_file:
            acc_df = pd.read_csv(acc_file)
        with zf.open(gyr_member) as gyr_file:
            gyr_df = pd.read_csv(gyr_file)

    missing_acc = [c for c in WATCH_ZIP_ACC_COLUMNS if c not in acc_df.columns]
    if missing_acc:
        raise ValueError(
            f"{WATCH_ZIP_ACC_FILENAME} missing required column(s): {', '.join(missing_acc)}"
        )
    missing_gyr = [c for c in WATCH_ZIP_GYR_COLUMNS if c not in gyr_df.columns]
    if missing_gyr:
        raise ValueError(
            f"{WATCH_ZIP_GYR_FILENAME} missing required column(s): {', '.join(missing_gyr)}"
        )

    acc_clean = (
        acc_df[WATCH_ZIP_ACC_COLUMNS]
        .dropna()
        .sort_values("seconds_elapsed")
        .drop_duplicates(subset=["seconds_elapsed"], keep="first")
    )
    gyr_clean = (
        gyr_df[WATCH_ZIP_GYR_COLUMNS]
        .dropna()
        .sort_values("seconds_elapsed")
        .drop_duplicates(subset=["seconds_elapsed"], keep="first")
    )

    if len(acc_clean) < 2 or len(gyr_clean) < 2:
        raise ValueError("Watch zip CSV files must each contain at least 2 valid samples.")

    t_acc = acc_clean["seconds_elapsed"].to_numpy(dtype=float)
    t_gyr = gyr_clean["seconds_elapsed"].to_numpy(dtype=float)

    t_start = max(float(t_acc[0]), float(t_gyr[0]))
    t_end = min(float(t_acc[-1]), float(t_gyr[-1]))
    if t_end <= t_start:
        raise ValueError("Watch accelerometer and gyroscope timestamps do not overlap.")

    grid_start = float(np.ceil(t_start * 100.0) / 100.0)
    t_grid = np.arange(grid_start, t_end, 0.01, dtype=float)
    t_grid = t_grid[(t_grid >= t_start) & (t_grid <= t_end)]
    if len(t_grid) < 2:
        raise ValueError("Overlapping watch recording is too short to resample at 100 Hz.")

    # SensorLog watchOS exports uncalibrated accelerometer sign-flipped relative to proper acceleration
    acc_mps2 = -acc_clean[["x", "y", "z"]].to_numpy(dtype=float) * G_TO_MPS2
    gyr_dps = gyr_clean[["rotationRateX", "rotationRateY", "rotationRateZ"]].to_numpy(dtype=float) * RAD_TO_DEG

    acc_uniform = interp1d(t_acc, acc_mps2, axis=0, kind="linear", bounds_error=True)(t_grid)
    gyr_uniform = interp1d(t_gyr, gyr_dps, axis=0, kind="linear", bounds_error=True)(t_grid)

    return pd.DataFrame({
        "seconds_elapsed": t_grid - t_grid[0],
        "acc_x": acc_uniform[:, 0],
        "acc_y": acc_uniform[:, 1],
        "acc_z": acc_uniform[:, 2],
        "gyr_x": gyr_uniform[:, 0],
        "gyr_y": gyr_uniform[:, 1],
        "gyr_z": gyr_uniform[:, 2],
    })


def apply_axis_mapping(
    acc_x: np.ndarray,
    acc_y: np.ndarray,
    acc_z: np.ndarray,
    gyr_x: np.ndarray,
    gyr_y: np.ndarray,
    gyr_z: np.ndarray,
    mapping_name: str = DEFAULT_AXIS_MAPPING
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply axis remapping to accelerometer and gyroscope signals."""
    if mapping_name not in AXIS_MAPPINGS:
        mapping_name = list(AXIS_MAPPINGS.keys())[0]

    raw_signals = {
        "acc_x": acc_x, "acc_y": acc_y, "acc_z": acc_z,
        "-acc_x": -acc_x, "-acc_y": -acc_y, "-acc_z": -acc_z,
        "gyr_x": gyr_x, "gyr_y": gyr_y, "gyr_z": gyr_z,
        "-gyr_x": -gyr_x, "-gyr_y": -gyr_y, "-gyr_z": -gyr_z,
    }

    mapping = AXIS_MAPPINGS[mapping_name]
    out_acc_x = raw_signals[mapping["acc_x"]]
    out_acc_y = raw_signals[mapping["acc_y"]]
    out_acc_z = raw_signals[mapping["acc_z"]]
    out_gyr_x = raw_signals[mapping["gyr_x"]]
    out_gyr_y = raw_signals[mapping["gyr_y"]]
    out_gyr_z = raw_signals[mapping["gyr_z"]]

    return out_acc_x, out_acc_y, out_acc_z, out_gyr_x, out_gyr_y, out_gyr_z


def parse_sensorlog_to_gaitmap(
    df: pd.DataFrame,
    sensor_name: str = "left_sensor",
    axis_mapping: str = DEFAULT_AXIS_MAPPING,
    window_start_min: Optional[float] = None,
    window_length_min: Optional[float] = None,
    target_sampling_rate_hz: float = 100.0
) -> Tuple[pd.DataFrame, float, Dict[str, Any]]:
    """Parse SensorLog DataFrame, convert units, align, remap axes, and resample to 100 Hz.

    Parameters
    ----------
    df : pd.DataFrame
        SensorLog DataFrame from CSV.
    sensor_name : str, default 'left_sensor'
        Name to give the single ankle sensor in the gaitmap MultiIndex.
    axis_mapping : str
        Key from AXIS_MAPPINGS.
    window_start_min : float, optional
        Start minute for window slicing if file is large.
    window_length_min : float, optional
        Duration in minutes for window slicing.
    target_sampling_rate_hz : float, default 100.0
        Target rate for uniform grid.

    Returns
    -------
    Tuple[pd.DataFrame, float, Dict[str, Any]]
        (gaitmap_dataframe, final_sampling_rate_hz, metadata)
    """
    is_valid, missing = validate_sensorlog_columns(df)
    if not is_valid:
        raise ValueError(f"Invalid sensor CSV format. Missing required column(s): {', '.join(missing)}")

    fmt = detect_csv_format(df)

    if fmt == "sensorlog":
        # Clean rows with NaNs in required columns
        clean_df = df.dropna(subset=REQUIRED_COLUMNS).copy()
        if len(clean_df) == 0:
            raise ValueError("SensorLog CSV contains no valid non-empty data rows.")

        # Apply windowing if requested
        t_acc = clean_df["accelerometerTimestamp_sinceReboot"].to_numpy(dtype=float)
        t_start = t_acc[0]
        if window_start_min is not None and window_length_min is not None:
            win_start_s = t_start + (window_start_min * 60.0)
            win_end_s = win_start_s + (window_length_min * 60.0)
            mask = (t_acc >= win_start_s) & (t_acc <= win_end_s)
            clean_df = clean_df[mask].copy()
            if len(clean_df) == 0:
                raise ValueError(f"No data in selected time window [{window_start_min} min, {window_start_min + window_length_min} min].")
            t_acc = clean_df["accelerometerTimestamp_sinceReboot"].to_numpy(dtype=float)

        # Unit conversion: G -> m/s^2 (multiply by 9.81)
        acc_x = clean_df["accelerometerAccelerationX"].to_numpy(dtype=float) * G_TO_MPS2
        acc_y = clean_df["accelerometerAccelerationY"].to_numpy(dtype=float) * G_TO_MPS2
        acc_z = clean_df["accelerometerAccelerationZ"].to_numpy(dtype=float) * G_TO_MPS2

        # Gyroscope is already rad/s
        gyr_x = clean_df["gyroRotationX"].to_numpy(dtype=float)
        gyr_y = clean_df["gyroRotationY"].to_numpy(dtype=float)
        gyr_z = clean_df["gyroRotationZ"].to_numpy(dtype=float)
    else:
        # Sensor Logger / Generic IMU format
        clean_df = df.dropna(subset=SENSOR_LOGGER_COLUMNS).copy()
        if len(clean_df) == 0:
            raise ValueError("Uploaded CSV contains no valid non-empty data rows.")

        if "seconds_elapsed" in clean_df.columns:
            t_acc = clean_df["seconds_elapsed"].to_numpy(dtype=float)
        elif "time" in clean_df.columns:
            t_raw = clean_df["time"].to_numpy(dtype=float)
            t_acc = (t_raw - t_raw[0]) / 1e9 if t_raw[0] > 1e12 else (t_raw - t_raw[0])
        else:
            t_acc = np.arange(len(clean_df), dtype=float) * 0.01

        t_start = t_acc[0]
        if window_start_min is not None and window_length_min is not None:
            win_start_s = t_start + (window_start_min * 60.0)
            win_end_s = win_start_s + (window_length_min * 60.0)
            mask = (t_acc >= win_start_s) & (t_acc <= win_end_s)
            clean_df = clean_df[mask].copy()
            if len(clean_df) == 0:
                raise ValueError(f"No data in selected time window [{window_start_min} min, {window_start_min + window_length_min} min].")
            if "seconds_elapsed" in clean_df.columns:
                t_acc = clean_df["seconds_elapsed"].to_numpy(dtype=float)
            elif "time" in clean_df.columns:
                t_raw = clean_df["time"].to_numpy(dtype=float)
                t_acc = (t_raw - t_raw[0]) / 1e9 if t_raw[0] > 1e12 else (t_raw - t_raw[0])
            else:
                t_acc = np.arange(len(clean_df), dtype=float) * 0.01

        acc_x = clean_df["acc_x"].to_numpy(dtype=float)
        acc_y = clean_df["acc_y"].to_numpy(dtype=float)
        acc_z = clean_df["acc_z"].to_numpy(dtype=float)

        # Scale G -> m/s^2 if dynamic range is small (e.g. <= 5.0 G)
        max_dyn = max(np.abs(acc_x).max(), np.abs(acc_y).max(), np.abs(acc_z).max())
        if max_dyn <= 5.0:
            acc_x = acc_x * G_TO_MPS2
            acc_y = acc_y * G_TO_MPS2
            acc_z = acc_z * G_TO_MPS2

        gyr_x = clean_df["gyr_x"].to_numpy(dtype=float)
        gyr_y = clean_df["gyr_y"].to_numpy(dtype=float)
        gyr_z = clean_df["gyr_z"].to_numpy(dtype=float)

    # Axis remapping
    acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z = apply_axis_mapping(
        acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z, mapping_name=axis_mapping
    )

    # Detect native rate from accelerometer timestamps
    dt = np.diff(t_acc)
    pos_dt = dt[dt > 0]
    median_dt = float(np.median(pos_dt)) if len(pos_dt) > 0 else (1.0 / target_sampling_rate_hz)
    native_rate = float(1.0 / median_dt) if median_dt > 0 else target_sampling_rate_hz

    # Build flat dictionary
    raw_data = {
        "acc_x": acc_x,
        "acc_y": acc_y,
        "acc_z": acc_z,
        "gyr_x": gyr_x,
        "gyr_y": gyr_y,
        "gyr_z": gyr_z,
    }
    raw_df = pd.DataFrame(raw_data)

    # Resampling rule (normative):
    # If native rate is already uniform 100 Hz (within 0.5 Hz tolerance), do not resample at all.
    if abs(native_rate - target_sampling_rate_hz) <= 0.5:
        final_df = raw_df
        final_rate = target_sampling_rate_hz
        resampling_used = "None (native uniform ~100 Hz)"
    else:
        # Use polyphase resampling
        final_df, final_rate = resample_imu_dataframe(
            raw_df, orig_rate=native_rate, target_rate=target_sampling_rate_hz
        )
        resampling_used = f"Polyphase resampling ({native_rate:.1f} Hz -> {final_rate:.1f} Hz)"

    # Format as gaitmap MultiSensorData MultiIndex DataFrame
    multi_cols = pd.MultiIndex.from_tuples(
        [(sensor_name, c) for c in ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]],
        names=["sensor", "axis"]
    )
    final_df.columns = multi_cols

    metadata = {
        "sensor_name": sensor_name,
        "axis_mapping": axis_mapping,
        "orientation_validated": AXIS_MAPPINGS.get(axis_mapping, {}).get("validated", False),
        "native_sampling_rate_hz": native_rate,
        "final_sampling_rate_hz": final_rate,
        "resampling_used": resampling_used,
        "row_count": len(final_df),
        "duration_s": float(len(final_df) / final_rate) if final_rate > 0 else 0.0,
    }

    return final_df, final_rate, metadata
