import pytest
import pandas as pd
from data.data_generator import generate_factory_data

EXPECTED_COLS = [
    "timestamp",
    "motor_rpm",
    "motor_current_a",
    "process_temp_c",
    "process_pressure_bar",
    "flow_rate_lpm",
    "equipment_kwh",
    "natural_gas_m3_hr",
    "chiller_cop",
    "is_anomaly",
]


def test_row_count():
    """30 days × 24h × 60min = exactly 43,200 rows."""
    assert len(generate_factory_data(days=30)) == 43_200


def test_columns_exact():
    """Must match PRD v2 Section 5.1 schema exactly — 8 signals + timestamp + is_anomaly."""
    df = generate_factory_data(days=30)
    assert list(df.columns) == EXPECTED_COLS, (
        f"Column mismatch.\n  Expected: {EXPECTED_COLS}\n  Got:      {list(df.columns)}"
    )


def test_anomaly_label_last_20_percent():
    """Last 20% of rows must all be is_anomaly=True (gradual degradation block)."""
    df = generate_factory_data(days=30)
    cut = int(0.80 * len(df))
    assert df.loc[cut:, "is_anomaly"].all()
    assert not df.loc[: cut - 1, "is_anomaly"].all()


def test_signal_ranges_within_clip_bounds():
    """All signals must stay within their PRD-defined clip() bounds."""
    df = generate_factory_data(days=30)
    assert df["motor_rpm"].between(1200, 1600).all()
    assert df["motor_current_a"].between(30, 100).all()
    assert df["process_temp_c"].between(50, 130).all()
    assert df["process_pressure_bar"].between(1.5, 5.0).all()
    assert df["flow_rate_lpm"].between(100, 300).all()
    assert df["equipment_kwh"].between(40, 200).all()
    assert df["natural_gas_m3_hr"].between(8, 50).all()
    assert df["chiller_cop"].between(1.5, 6.0).all()
