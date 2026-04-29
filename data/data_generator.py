import numpy as np
import pandas as pd


def generate_factory_data(
    days: int = 30, freq_min: int = 1, anomaly_rate: float = 0.03, seed: int = 42
) -> pd.DataFrame:
    """
    Generate realistic chemical plant sensor data.
    8 signals + is_anomaly ground-truth label. 43,200 rows at 1-min resolution.
    Anomaly (A): last 20% — gradual bearing wear, fouling, inefficiency (is_anomaly=True)
    Anomaly (B): random 3% spikes — overcurrent, pressure drops
    """
    np.random.seed(seed)
    n = days * 24 * 60 // freq_min
    t = pd.date_range(start="2026-01-01", periods=n, freq=f"{freq_min}min")

    daily = 2 * np.pi * np.arange(n) / (24 * 60 // freq_min)
    weekly = 2 * np.pi * np.arange(n) / (7 * 24 * 60 // freq_min)

    motor_rpm = 1450 + 15 * np.sin(daily) + np.random.normal(0, 5, n)
    motor_current = 50 + 5 * np.sin(daily) + np.random.normal(0, 1, n)
    process_temp = 80 + 8 * np.sin(daily + np.pi / 4) + np.random.normal(0, 1.5, n)
    process_pres = 3.0 + 0.1 * np.sin(daily) + np.random.normal(0, 0.05, n)
    flow_rate = 200 + 15 * np.sin(daily + np.pi / 6) + np.random.normal(0, 5, n)
    equip_kwh = (
        100 + 20 * np.sin(daily) + 10 * np.sin(weekly) + np.random.normal(0, 3, n)
    )
    natural_gas = 20 + 4 * np.sin(daily) + np.random.normal(0, 0.8, n)
    chiller_cop = 4.0 - 0.3 * np.sin(daily) + np.random.normal(0, 0.1, n)

    # Anomaly (A): gradual degradation — last 20%
    anomaly_start = int(0.80 * n)
    motor_rpm[anomaly_start:] -= np.linspace(0, 80, n - anomaly_start)
    process_temp[anomaly_start:] += np.linspace(0, 20, n - anomaly_start)
    equip_kwh[anomaly_start:] += np.linspace(0, 40, n - anomaly_start)

    # Anomaly (B): random spikes — ~3% of rows
    spike_idx = np.random.choice(n, size=int(n * anomaly_rate), replace=False)
    motor_current[spike_idx] += np.random.uniform(15, 30, len(spike_idx))
    process_pres[spike_idx] -= np.random.uniform(0.5, 1.0, len(spike_idx))

    df = pd.DataFrame(
        {
            "timestamp": t,
            "motor_rpm": motor_rpm.clip(1200, 1600),
            "motor_current_a": motor_current.clip(30, 100),
            "process_temp_c": process_temp.clip(50, 130),
            "process_pressure_bar": process_pres.clip(1.5, 5.0),
            "flow_rate_lpm": flow_rate.clip(100, 300),
            "equipment_kwh": equip_kwh.clip(40, 200),
            "natural_gas_m3_hr": natural_gas.clip(8, 50),
            "chiller_cop": chiller_cop.clip(1.5, 6.0),
            "is_anomaly": False,
        }
    )
    df.loc[anomaly_start:, "is_anomaly"] = True
    return df


if __name__ == "__main__":
    df = generate_factory_data(days=30)
    df.to_csv("data/factory_sensor_data.csv", index=False)
    print(f"✅ Generated {len(df):,} rows | Anomaly rows: {df['is_anomaly'].sum():,}")
    print(f"   Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"   Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
