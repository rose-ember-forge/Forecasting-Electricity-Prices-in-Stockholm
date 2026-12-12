import pandas as pd
import requests

from se3forecast import ingest


def _series(variable, station, name, start, end, value):
    t = pd.date_range(start, end, freq="h", tz="UTC")
    df = pd.DataFrame({"time_utc": t, "lead_1d": value, "lead_2d": value})
    df["variable"], df["station"], df["station_name"] = variable, station, name
    return df


def test_archive_fetches_only_recent_days_and_keeps_cache_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "RAW", tmp_path)
    monkeypatch.setattr(ingest, "TEMPERATURE_STATIONS", {1: "A"})
    monkeypatch.setattr(ingest, "WIND_STATIONS", {2: "B"})
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    cached = pd.concat([
        _series("temperature", 1, "A", "2024-01-01", "2026-12-01 23:00", 1.0),
        _series("wind_speed", 2, "B", "2024-01-01", "2026-12-01 23:00", 5.0),
    ])
    cached.to_parquet(tmp_path / "weather_forecasts.parquet", index=False)

    starts = {}

    def fake(param, station, variable, name, start, until):
        starts[station] = start
        if station == 2:
            raise requests.ConnectionError("slow server")
        return _series(variable, station, name, f"{start}", f"{until} 23:00", 2.0)

    monkeypatch.setattr(ingest, "_archive_series", fake)
    out = ingest.fetch_weather_forecasts(until=pd.Timestamp("2026-12-03").date())

    assert starts[1] == pd.Timestamp("2026-11-21").date()  # last cached day minus 10 days
    temp = out[out["station"] == 1].set_index("time_utc")["lead_1d"]
    assert temp.index.is_unique
    assert temp[pd.Timestamp("2024-06-01", tz="UTC")] == 1.0  # old history kept
    assert temp[pd.Timestamp("2026-12-03 12:00", tz="UTC")] == 2.0  # new days added
    wind = out[out["station"] == 2]
    assert len(wind) == len(cached[cached["station"] == 2])  # failed download falls back to cache
