"""Acceptance tests for the SV95C analysis pipeline.

Verifies:
- 9.1 Demo mode Method A reproduces exact verified reference numbers
- 9.2 Method comparison on example data (spread < 0.10 m/s MCID)
- 9.3 Single-sensor path (Left only: 28 detected, 26 parameterized, SV95C 1.373 m/s)
- 9.4 Resampling regression test (100 Hz polyphase, no linear interpolation anywhere)
- 9.5 SensorLog upload validation and error messaging
- 9.6 Zero-stride handling (no crash, clear diagnostic banner)
"""

import io
import os
import re
import zipfile
import numpy as np
import pandas as pd
import pytest
from gaitmap.example_data import get_healthy_example_imu_data
from streamlit.testing.v1 import AppTest

from src.pipeline import (
    run_method_a,
    run_method_b,
    run_method_c,
    run_method_d,
    run_pipeline,
)
from src.analysis import compare_all_methods
from src.resampling import resample_imu_dataframe
from src.sensorlog import (
    AXIS_MAPPINGS,
    DEFAULT_AXIS_MAPPING,
    G_TO_MPS2,
    RAD_TO_DEG,
    REQUIRED_COLUMNS,
    validate_sensorlog_columns,
    compute_validation_summary,
    parse_sensorlog_to_gaitmap,
    parse_watch_zip_to_dataframe,
)


@pytest.fixture(scope="session")
def example_data():
    """Load gaitmap healthy example dataset (204.8 Hz, 2x20m walk)."""
    return get_healthy_example_imu_data()


def test_9_1_method_a_reference_numbers(example_data):
    """Criterion 9.1: Method A reproduces verified reference numbers to 3 decimals."""
    sr = 204.8
    result = run_method_a(example_data, sr)

    left_stats = result.per_sensor_stats["left_sensor"]
    right_stats = result.per_sensor_stats["right_sensor"]
    pooled_stats = result.pooled_stats

    # Left sensor: 28 detected, 26 parameterized, mean 1.252 m/s, SV95C 1.373 m/s
    assert left_stats["detected_strides"] == 28
    assert left_stats["parameterized_strides"] == 26
    assert np.isclose(left_stats["mean_velocity"], 1.252, atol=1e-3)
    assert np.isclose(left_stats["sv95c"], 1.373, atol=1e-3)

    # Right sensor: 28 detected, 26 parameterized, mean 1.257 m/s, SV95C 1.410 m/s
    assert right_stats["detected_strides"] == 28
    assert right_stats["parameterized_strides"] == 26
    assert np.isclose(right_stats["mean_velocity"], 1.257, atol=1e-3)
    assert np.isclose(right_stats["sv95c"], 1.410, atol=1e-3)

    # Pooled: 52 parameterized, mean 1.255 m/s, SV95C 1.393 m/s
    assert pooled_stats["parameterized_strides"] == 52
    assert np.isclose(pooled_stats["mean_velocity"], 1.255, atol=1e-3)
    assert np.isclose(pooled_stats["sv95c"], 1.393, atol=1e-3)


def test_9_2_method_comparison_spread_and_mcid(example_data):
    """Criterion 9.2: B pooled 1.393, C pooled 1.374, D pooled 1.392; spread 0.019 < 0.10 m/s MCID."""
    sr = 204.8
    comp_df, spread_metrics, results = compare_all_methods(example_data, sr)

    res_b = results["B"]
    res_c = results["C"]
    res_d = results["D"]

    assert np.isclose(res_b.pooled_stats["sv95c"], 1.393, atol=1e-3)
    assert np.isclose(res_c.pooled_stats["sv95c"], 1.374, atol=1e-3)
    assert np.isclose(res_d.pooled_stats["sv95c"], 1.392, atol=1e-3)

    assert np.isclose(spread_metrics["spread_mps"], 0.019, atol=1e-3)
    assert spread_metrics["spread_mps"] < 0.10
    assert spread_metrics["is_below_mcid"] is True


def test_9_3_single_sensor_left_path(example_data):
    """Criterion 9.3: Single-sensor left: 28 detected, 26 parameterized, SV95C 1.373 m/s."""
    sr = 204.8
    left_data = example_data[["left_sensor"]]
    result = run_method_a(left_data, sr, sensor_side="left")

    left_stats = result.per_sensor_stats["left_sensor"]
    assert left_stats["detected_strides"] == 28
    assert left_stats["parameterized_strides"] == 26
    assert np.isclose(left_stats["mean_velocity"], 1.252, atol=1e-3)
    assert np.isclose(left_stats["sv95c"], 1.373, atol=1e-3)
    assert np.isclose(result.pooled_stats["sv95c"], 1.373, atol=1e-3)


def test_9_4_resampling_regression_and_no_linear_interp(example_data):
    """Criterion 9.4: Polyphase resample to 100 Hz yields pooled SV95C 1.392 m/s.

    Also verifies no linear interpolation on IMU data exists anywhere in the codebase.
    """
    sr = 204.8
    # 1. Polyphase resample to 100 Hz
    resampled_data, new_sr = resample_imu_dataframe(example_data, orig_rate=sr, target_rate=100.0)
    assert np.isclose(new_sr, 100.0, atol=1e-2)
    assert not resampled_data.isna().any().any()

    # Run Method A
    result = run_method_a(resampled_data, new_sr)
    left_stats = result.per_sensor_stats["left_sensor"]
    right_stats = result.per_sensor_stats["right_sensor"]
    pooled_stats = result.pooled_stats

    assert left_stats["detected_strides"] == 28
    assert left_stats["parameterized_strides"] == 26
    assert right_stats["detected_strides"] == 30
    assert right_stats["parameterized_strides"] == 28
    assert pooled_stats["parameterized_strides"] == 54
    assert np.isclose(pooled_stats["sv95c"], 1.392, atol=1e-3)

    # 2. Grep test: ensure np.interp and .interpolate( do not appear on IMU data in src/
    root_src = os.path.join(os.path.dirname(__file__), "..", "src")
    forbidden_patterns = [r"\bnp\.interp\b", r"\bnumpy\.interp\b", r"\.interpolate\("]
    for root, _, files in os.walk(root_src):
        for f in files:
            if f.endswith(".py"):
                fpath = os.path.join(root, f)
                with open(fpath, "r", encoding="utf-8") as py_file:
                    content = py_file.read()
                    for pattern in forbidden_patterns:
                        matches = re.findall(pattern, content)
                        assert len(matches) == 0, f"Forbidden linear interpolation {pattern} found in {fpath}"


def test_9_5_upload_validation():
    """Criterion 9.5: Missing columns produce clear error; valid format gives summary panel."""
    # 1. Missing columns test
    bad_df = pd.DataFrame({
        "accelerometerTimestamp_sinceReboot": [0.0, 0.01, 0.02],
        "accelerometerAccelerationX": [0.1, 0.1, 0.1],
        # Missing gyro and other columns
    })
    is_valid, missing = validate_sensorlog_columns(bad_df)
    assert not is_valid
    assert "gyroTimestamp_sinceReboot" in missing
    assert "accelerometerAccelerationY" in missing

    with pytest.raises(ValueError) as excinfo:
        compute_validation_summary(bad_df)
    assert "Missing required column(s)" in str(excinfo.value)
    assert "gyroTimestamp_sinceReboot" in str(excinfo.value)

    # 2. Valid format test (native uniform 100 Hz)
    n_rows = 100
    timestamps = 100.0 + np.arange(n_rows) * 0.010
    valid_df = pd.DataFrame({
        "accelerometerTimestamp_sinceReboot": timestamps,
        "accelerometerAccelerationX": np.zeros(n_rows),
        "accelerometerAccelerationY": np.zeros(n_rows),
        "accelerometerAccelerationZ": np.ones(n_rows),
        "gyroTimestamp_sinceReboot": timestamps,
        "gyroRotationX": np.zeros(n_rows),
        "gyroRotationY": np.zeros(n_rows),
        "gyroRotationZ": np.zeros(n_rows),
    })

    summary = compute_validation_summary(valid_df)
    assert summary["row_count"] == 100
    assert np.isclose(summary["detected_rate_hz"], 100.0, atol=0.1)
    assert summary["missing_value_count"] == 0
    assert summary["needs_windowing"] is False

    gait_df, rate, meta = parse_sensorlog_to_gaitmap(valid_df)
    assert len(gait_df) == 100
    assert np.isclose(rate, 100.0, atol=0.1)
    assert "None (native uniform ~100 Hz)" in meta["resampling_used"]
    assert isinstance(gait_df.columns, pd.MultiIndex)
    assert ("left_sensor", "acc_x") in gait_df.columns

    # 3. Test non-100 Hz input triggers polyphase resampling
    non_100_timestamps = 100.0 + np.arange(200) * 0.020  # 50 Hz
    non_100_df = pd.DataFrame({
        "accelerometerTimestamp_sinceReboot": non_100_timestamps,
        "accelerometerAccelerationX": np.zeros(200),
        "accelerometerAccelerationY": np.zeros(200),
        "accelerometerAccelerationZ": np.ones(200),
        "gyroTimestamp_sinceReboot": non_100_timestamps,
        "gyroRotationX": np.zeros(200),
        "gyroRotationY": np.zeros(200),
        "gyroRotationZ": np.zeros(200),
    })
    gait_resampled, rate_resampled, meta_resampled = parse_sensorlog_to_gaitmap(non_100_df)
    assert np.isclose(rate_resampled, 100.0, atol=0.1)
    assert "Polyphase" in meta_resampled["resampling_used"]


def test_9_6_zero_stride_handling():
    """Criterion 9.6: Zero strides detected does not crash, returns structured warning."""
    # Constant zero IMU signal where DTW template will detect 0 strides
    zero_df = pd.DataFrame(
        np.zeros((500, 6)),
        columns=pd.MultiIndex.from_tuples(
            [("ankle_sensor", c) for c in ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]],
            names=["sensor", "axis"]
        )
    )

    result = run_pipeline(
        data=zero_df,
        sampling_rate_hz=100.0,
        segmenter_type="BarthDtw",
        trajectory_method_type="RtsKalman",
        sensor_side="left"
    )

    assert result.zero_strides is True
    assert result.pooled_stats["detected_strides"] == 0
    assert result.pooled_stats["parameterized_strides"] == 0
    assert np.isnan(result.pooled_stats["sv95c"])
    assert len(result.per_stride_df) == 0
    assert len(result.possible_causes) > 0
    assert "sampling rate" in result.possible_causes[0].lower()


def test_9_7_sensor_logger_calibrated_format_support():
    """Verify dual-format support for Sensor Logger / Calibrated combined IMU CSV files."""
    n_rows = 200
    t = np.arange(n_rows, dtype=float) * 0.01  # 100 Hz
    calibrated_df = pd.DataFrame({
        "time": (1700000000 + t) * 1e9,
        "seconds_elapsed": t,
        "acc_x": np.sin(t) * 5.0,
        "acc_y": np.cos(t) * 3.0,
        "acc_z": np.ones(n_rows) * 9.81,
        "gyr_x": np.sin(t) * 50.0,
        "gyr_y": np.cos(t) * 80.0,
        "gyr_z": np.sin(t) * 120.0,
    })

    is_valid, missing = validate_sensorlog_columns(calibrated_df)
    assert is_valid is True
    assert len(missing) == 0

    summary = compute_validation_summary(calibrated_df)
    assert summary["row_count"] == 200
    assert np.isclose(summary["detected_rate_hz"], 100.0, atol=0.1)
    assert summary["format"] == "sensor_logger"

    gait_df, rate, meta = parse_sensorlog_to_gaitmap(calibrated_df)
    assert len(gait_df) == 200
    assert np.isclose(rate, 100.0, atol=0.1)
    assert isinstance(gait_df.columns, pd.MultiIndex)
    assert ("left_sensor", "acc_x") in gait_df.columns
    assert ("left_sensor", "gyr_z") in gait_df.columns


def test_9_8_fixed_axis_mapping_upload_path():
    """Verify SensorLog CSV upload conversion applies the fixed validated axis mapping."""
    expected_mapping = (
        "Lateral Malleolus (Default) — Screen Out, Crown Up, Top Forward "
        "(+Y->+X, +Z->+Y, +X->+Z)"
    )
    assert DEFAULT_AXIS_MAPPING == expected_mapping
    assert "crown facing up" in AXIS_MAPPINGS[DEFAULT_AXIS_MAPPING]["description"]

    # Build a small 100 Hz SensorLog-format CSV with distinct axis values
    n_rows = 20
    header = ",".join(REQUIRED_COLUMNS)
    rows = [
        f"{i * 0.01:.4f},1.0,2.0,3.0,{i * 0.01:.4f},0.4,0.5,0.6"
        for i in range(n_rows)
    ]
    csv_text = "\n".join([header] + rows)
    raw_csv_df = pd.read_csv(io.StringIO(csv_text))

    is_valid, missing_cols = validate_sensorlog_columns(raw_csv_df)
    assert is_valid is True
    assert missing_cols == []

    summary = compute_validation_summary(raw_csv_df)
    assert summary["format"] == "sensorlog"
    assert summary["row_count"] == n_rows

    # Match app.py upload call: sensor_side defaults to left -> left_sensor, 100 Hz target
    gait_df, final_rate, meta = parse_sensorlog_to_gaitmap(
        df=raw_csv_df,
        sensor_name="left_sensor",
        axis_mapping=DEFAULT_AXIS_MAPPING,
        target_sampling_rate_hz=100.0,
    )

    assert np.isclose(final_rate, 100.0, atol=0.1)
    assert meta["axis_mapping"] == expected_mapping
    assert meta["orientation_validated"] is True

    # +Y->+X, +Z->+Y, +X->+Z and G -> m/s^2 (* 9.81)
    assert np.allclose(gait_df[("left_sensor", "acc_x")], 2.0 * G_TO_MPS2)
    assert np.allclose(gait_df[("left_sensor", "acc_y")], 3.0 * G_TO_MPS2)
    assert np.allclose(gait_df[("left_sensor", "acc_z")], 1.0 * G_TO_MPS2)
    assert np.allclose(gait_df[("left_sensor", "gyr_x")], 0.5)
    assert np.allclose(gait_df[("left_sensor", "gyr_y")], 0.6)
    assert np.allclose(gait_df[("left_sensor", "gyr_z")], 0.4)


def test_9_9_ui_fixed_watch_mounting_no_axis_selectbox():
    """Verify UI removes Watch Axis Alignment selectbox, shows static mounting caption, and keeps defaults."""
    app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        app_source = f.read()

    assert "Watch Axis Alignment" not in app_source
    assert "Default is unvalidated identity" not in app_source
    assert "Orientation unvalidated for this mapping" not in app_source

    at = AppTest.from_file(app_path, default_timeout=30).run()
    at.sidebar.radio[0].set_value("Upload SensorLog CSV").run()

    all_select_labels = [sb.label for sb in at.selectbox] + [sb.label for sb in at.sidebar.selectbox]
    assert all("Watch Axis Alignment" not in label for label in all_select_labels)

    sidebar_selects = {sb.label: sb.value for sb in at.sidebar.selectbox}
    assert sidebar_selects["Ankle Attachment Side:"] == "Left Ankle (Default)"
    assert sidebar_selects["Stride Segmentation:"] == "BarthDtw"
    assert sidebar_selects["Trajectory Reconstruction:"] == "RtsKalman with ZUPT"

    captions = [c.value for c in at.sidebar.caption]
    assert any("Watch mounting (fixed):" in c and "crown (3 o'clock) up" in c for c in captions)
    assert any("SensorLog watchOS" in c and ".zip" in c for c in captions)


def test_9_10_watch_zip_parser_synthetic_fixture():
    """Verify raw SensorLog watchOS zip parsing, units, sign, alignment, and gaitmap path."""
    fixture_path = os.path.join(
        os.path.dirname(__file__), "fixtures", "synthetic_watch_sensorlog.zip"
    )
    with open(fixture_path, "rb") as f:
        zip_bytes = f.read()

    device_df = parse_watch_zip_to_dataframe(zip_bytes)
    expected_cols = [
        "seconds_elapsed",
        "acc_x",
        "acc_y",
        "acc_z",
        "gyr_x",
        "gyr_y",
        "gyr_z",
    ]
    assert list(device_df.columns) == expected_cols
    assert len(device_df) > 250

    # Uniform 100 Hz grid starting at 0.0 s
    assert np.isclose(device_df["seconds_elapsed"].iloc[0], 0.0)
    assert np.allclose(np.diff(device_df["seconds_elapsed"]), 0.01, atol=1e-6)

    # Accelerometer is negated and in m/s^2 (including >5G peak at +56.898 m/s^2)
    assert np.isclose(device_df["acc_x"].iloc[0], 1.0 * G_TO_MPS2, atol=1e-4)
    assert device_df["acc_x"].max() > 5.0 * G_TO_MPS2
    assert np.allclose(device_df["acc_y"], 0.2 * G_TO_MPS2, atol=1e-4)
    assert np.allclose(device_df["acc_z"], -0.3 * G_TO_MPS2, atol=1e-4)

    # Gyroscope is NOT negated and converted rad/s -> deg/s
    assert np.allclose(device_df["gyr_x"], 0.4 * RAD_TO_DEG, atol=1e-4)
    assert np.allclose(device_df["gyr_y"], -0.5 * RAD_TO_DEG, atol=1e-4)
    assert np.allclose(device_df["gyr_z"], 0.6 * RAD_TO_DEG, atol=1e-4)

    # Flows through existing validation + generic parse_sensorlog_to_gaitmap path
    is_valid, missing = validate_sensorlog_columns(device_df)
    assert is_valid is True
    assert missing == []

    summary = compute_validation_summary(device_df)
    assert summary["format"] == "sensor_logger"
    assert np.isclose(summary["detected_rate_hz"], 100.0, atol=0.1)
    assert summary["time_gaps_count"] == 0

    gait_df, final_rate, meta = parse_sensorlog_to_gaitmap(
        df=device_df,
        sensor_name="left_sensor",
        axis_mapping=DEFAULT_AXIS_MAPPING,
        target_sampling_rate_hz=100.0,
    )
    assert np.isclose(final_rate, 100.0, atol=0.1)
    assert "None (native uniform ~100 Hz)" in meta["resampling_used"]
    assert meta["orientation_validated"] is True

    # Fixed FSF mapping (+Y->+X, +Z->+Y, +X->+Z) without double-scaling acc
    assert np.allclose(gait_df[("left_sensor", "acc_x")], 0.2 * G_TO_MPS2, atol=1e-4)
    assert np.allclose(gait_df[("left_sensor", "acc_y")], -0.3 * G_TO_MPS2, atol=1e-4)
    assert np.isclose(gait_df[("left_sensor", "acc_z")].iloc[0], 1.0 * G_TO_MPS2, atol=1e-4)
    assert gait_df[("left_sensor", "acc_z")].max() > 5.0 * G_TO_MPS2
    assert np.allclose(gait_df[("left_sensor", "gyr_x")], -0.5 * RAD_TO_DEG, atol=1e-4)
    assert np.allclose(gait_df[("left_sensor", "gyr_y")], 0.6 * RAD_TO_DEG, atol=1e-4)
    assert np.allclose(gait_df[("left_sensor", "gyr_z")], 0.4 * RAD_TO_DEG, atol=1e-4)

    # Error handling: non-zip bytes and non-watchOS (e.g. iPhone) zip archive
    with pytest.raises(ValueError, match="not a valid ZIP"):
        parse_watch_zip_to_dataframe(b"not a zip")

    iphone_buf = io.BytesIO()
    with zipfile.ZipFile(iphone_buf, "w") as zf:
        zf.writestr("Accelerometer.csv", "seconds_elapsed,x,y,z\n0.0,0,0,1\n")
    with pytest.raises(ValueError, match="Missing required file"):
        parse_watch_zip_to_dataframe(iphone_buf.getvalue())


def test_9_11_cached_pipeline_and_comparison_distinguish_datasets(example_data):
    """Regression test: cached pipeline/comparison functions key on data values, not just settings."""
    import app

    app.run_pipeline_cached.clear()
    app.run_comparison_cached.clear()

    # Same shape and column names, different IMU values (left vs right foot)
    df_a = example_data[["left_sensor"]]
    df_b = example_data[["right_sensor"]].rename(columns={"right_sensor": "left_sensor"})
    assert df_a.shape == df_b.shape
    assert list(df_a.columns) == list(df_b.columns)

    common_kwargs = dict(
        sampling_rate_hz=204.8,
        segmenter_type="BarthDtw",
        trajectory_method_type="RtsKalman",
        sensor_side="left",
        method_name="Method A",
        dtw_max_cost=4.0,
    )

    res_a = app.run_pipeline_cached(data=df_a, **common_kwargs)
    res_b = app.run_pipeline_cached(data=df_b, **common_kwargs)

    assert res_a is not res_b
    assert not np.isclose(res_a.pooled_stats["sv95c"], res_b.pooled_stats["sv95c"], atol=1e-3)
    assert not res_a.per_stride_df["gait_velocity_mps"].equals(
        res_b.per_stride_df["gait_velocity_mps"]
    )

    # Verify comparison cache also distinguishes datasets with identical settings
    comp_a_df, _, comp_a_res = app.run_comparison_cached(
        data=df_a, sampling_rate_hz=204.8, sensor_side="left", dtw_max_cost=4.0
    )
    comp_b_df, _, comp_b_res = app.run_comparison_cached(
        data=df_b, sampling_rate_hz=204.8, sensor_side="left", dtw_max_cost=4.0
    )

    assert comp_a_df is not comp_b_df
    assert not np.isclose(
        comp_a_res["A"].pooled_stats["sv95c"],
        comp_b_res["A"].pooled_stats["sv95c"],
        atol=1e-3,
    )
