import requests
import pandas as pd

PLANT_LOCATION = {"lat": 37.3382, "lon": -121.8863}  # San Jose, CA


def fetch_weather_forecast(days: int = 3) -> pd.DataFrame:
    """Fetch hourly forecast from Open-Meteo. No API key needed."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": PLANT_LOCATION["lat"],
        "longitude": PLANT_LOCATION["lon"],
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "direct_radiation",
            "wind_speed_10m",
            "apparent_temperature",
        ],
        "forecast_days": days,
        "timezone": "America/Los_Angeles",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["hourly"])
    df["timestamp"] = pd.to_datetime(df["time"])
    return df.drop(columns=["time"])


def fetch_weather_historical(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch historical hourly data. Call once, cache to CSV to avoid repeat calls."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": PLANT_LOCATION["lat"],
        "longitude": PLANT_LOCATION["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["temperature_2m", "relative_humidity_2m", "direct_radiation"],
        "timezone": "America/Los_Angeles",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["hourly"])
    df["timestamp"] = pd.to_datetime(df["time"])
    return df.drop(columns=["time"])


def get_current_weather_context() -> dict:
    """Returns single dict of current conditions — fed into IndustrialState each cycle."""
    latest = fetch_weather_forecast(days=1).iloc[0]
    return {
        "ambient_temp_c": float(latest["temperature_2m"]),
        "humidity_pct": float(latest["relative_humidity_2m"]),
        "solar_radiation_wm2": float(latest["direct_radiation"]),
        "wind_speed_ms": float(latest["wind_speed_10m"]),
        "apparent_temp_c": float(latest["apparent_temperature"]),
    }


if __name__ == "__main__":
    print("Testing weather client...")
    ctx = get_current_weather_context()
    print(f"✅ Current weather context: {ctx}")
    df = fetch_weather_forecast(days=3)
    print(f"✅ Forecast: {len(df)} hourly rows | Columns: {list(df.columns)}")
