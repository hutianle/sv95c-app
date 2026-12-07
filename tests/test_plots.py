"""Unit tests for raw IMU plotting with gyroscope and accelerometer subplots."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.plots import plot_raw_imu_with_strides


SEED = 42


def _make_synthetic_imu(include_acc: bool = True, n_samples: int = 500) -> pd.DataFrame:
    """Create a deterministic MultiIndex synthetic IMU DataFrame at 100 Hz."""
    rng = np.random.default_rng(SEED)
    t = np.arange(n_samples) / 100.0
    cols = {
        ("left_sensor", "gyr_x"): np.sin(2 * np.pi * t) + 0.05 * rng.standard_normal(n_samples),
        ("left_sensor", "gyr_y"): np.cos(2 * np.pi * t) + 0.05 * rng.standard_normal(n_samples),
        ("left_sensor", "gyr_z"): 2.0 * np.sin(2 * np.pi * t) + 0.05 * rng.standard_normal(n_samples),
    }
    if include_acc:
        cols.update(
            {
                ("left_sensor", "acc_x"): 1.5 * np.sin(2 * np.pi * t) + 0.1 * rng.standard_normal(n_samples),
                ("left_sensor", "acc_y"): 0.8 * np.cos(2 * np.pi * t) + 0.1 * rng.standard_normal(n_samples),
                ("left_sensor", "acc_z"): 9.81 + 0.5 * np.sin(4 * np.pi * t),
            }
        )
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["sensor", "axis"])
    return df


def _make_synthetic_strides() -> pd.DataFrame:
    """Create a small synthetic per-stride DataFrame within the 5 s window."""
    return pd.DataFrame(
        [
            {
                "sensor": "left_sensor",
                "s_id": 0,
                "start_time_s": 0.5,
                "end_time_s": 1.6,
                "gait_velocity_mps": 1.25,
            },
            {
                "sensor": "left_sensor",
                "s_id": 1,
                "start_time_s": 2.0,
                "end_time_s": 3.1,
                "gait_velocity_mps": 1.32,
            },
        ]
    )


def test_plot_raw_imu_two_panels_gyro_and_accel():
    """plot_raw_imu_with_strides renders gyro (row 1) and accel (row 2) with stride shading."""
    imu_df = _make_synthetic_imu(include_acc=True)
    stride_df = _make_synthetic_strides()

    fig = plot_raw_imu_with_strides(
        imu_data=imu_df,
        stride_df=stride_df,
        sampling_rate_hz=100.0,
        sensor_name="left_sensor",
        max_duration_s=30.0,
    )

    assert isinstance(fig, go.Figure)
    trace_names = [trace.name for trace in fig.data]
    gyro_traces = [t for t in fig.data if "Gyro" in t.name]
    acc_traces = [t for t in fig.data if "Acc" in t.name]

    assert len(gyro_traces) == 3
    assert len(acc_traces) == 3
    assert "Acc acc_x (m/s^2)" in trace_names
    assert "Acc acc_y (m/s^2)" in trace_names
    assert "Acc acc_z (m/s^2)" in trace_names

    # Gyro on first y-axis ("y"), accel on second y-axis ("y2")
    assert all(t.yaxis in (None, "y") for t in gyro_traces)
    assert all(t.yaxis == "y2" for t in acc_traces)

    layout = fig.to_dict()["layout"]
    assert "yaxis" in layout and "yaxis2" in layout
    assert layout["yaxis"]["title"]["text"] == "Angular Velocity (rad/s)"
    assert layout["yaxis2"]["title"]["text"] == "Acceleration (m/s^2)"
    assert layout["xaxis2"]["title"]["text"] == "Time (seconds)"
    assert layout["height"] >= 600

    # Stride shading spans both panels (2 strides * 2 rows = 4 shapes)
    shapes = layout.get("shapes", [])
    assert len(shapes) == 4
    yrefs = {s.get("yref") for s in shapes}
    assert yrefs == {"y domain", "y2 domain"}


def test_plot_raw_imu_gyro_only_fallback():
    """DataFrame without acc_* columns falls back cleanly to a single-panel gyro figure."""
    imu_df = _make_synthetic_imu(include_acc=False)
    stride_df = _make_synthetic_strides()

    fig = plot_raw_imu_with_strides(
        imu_data=imu_df,
        stride_df=stride_df,
        sampling_rate_hz=100.0,
        sensor_name="left_sensor",
        max_duration_s=30.0,
    )

    assert isinstance(fig, go.Figure)
    gyro_traces = [t for t in fig.data if "Gyro" in t.name]
    acc_traces = [t for t in fig.data if "Acc" in t.name]
    assert len(gyro_traces) == 3
    assert len(acc_traces) == 0

    layout = fig.to_dict()["layout"]
    assert "yaxis" in layout
    assert "yaxis2" not in layout
    assert layout["yaxis"]["title"]["text"] == "Angular Velocity (rad/s)"
    assert layout["xaxis"]["title"]["text"] == "Time (seconds)"
    assert len(layout.get("shapes", [])) == 2


def test_plot_raw_imu_partial_accel_columns():
    """Partial accelerometer columns are guarded and plotted without crashing."""
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame(
        {
            "gyr_z": rng.standard_normal(100),
            "acc_x": rng.standard_normal(100),
        }
    )
    stride_df = pd.DataFrame(
        [{"s_id": 0, "start_time_s": 0.1, "end_time_s": 0.5, "gait_velocity_mps": 1.1}]
    )

    fig = plot_raw_imu_with_strides(
        imu_data=df,
        stride_df=stride_df,
        sampling_rate_hz=100.0,
    )

    trace_names = [t.name for t in fig.data]
    assert trace_names == ["Gyro gyr_z (rad/s)", "Acc acc_x (m/s^2)"]
    assert "yaxis2" in fig.to_dict()["layout"]
