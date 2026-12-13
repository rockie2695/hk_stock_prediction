"""Tests for projected future candles (src/chart_forecast.py)."""
from datetime import date

import pandas as pd
import pytest

from src.chart_forecast import build_forecast_candles


def _ohlcv(dates, closes):
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1000] * len(dates),
        }
    )


def _pred(**overrides):
    row = {
        "prediction_date": date(2026, 1, 2),  # Friday
        "signal": "Buy",
        "confidence": 0.7,
        "expected_return": 2.0,
        "stop_loss": -4.0,
        "take_profit": 3.0,
    }
    row.update(overrides)
    return row


def test_buy_projection_ohlc():
    preds = pd.DataFrame([{**_pred(), "timeframe": "1d"}])
    candles = build_forecast_candles(preds, _ohlcv(["2026-01-02"], [100.0]), holidays=set())
    assert len(candles) == 1
    candle = candles[0]
    assert candle["open"] == pytest.approx(100.0)
    assert candle["close"] == pytest.approx(102.0)
    assert candle["high"] == pytest.approx(103.0)  # take-profit level
    assert candle["low"] == pytest.approx(96.0)  # stop-loss level
    assert candle["date"] == pd.Timestamp("2026-01-05")  # Monday


def test_sell_projection_ohlc():
    preds = pd.DataFrame(
        [{**_pred(signal="Sell", expected_return=-2.0, take_profit=-3.0, stop_loss=4.0), "timeframe": "1d"}]
    )
    candle = build_forecast_candles(preds, _ohlcv(["2026-01-02"], [100.0]), holidays=set())[0]
    assert candle["close"] == pytest.approx(98.0)
    assert candle["high"] == pytest.approx(104.0)  # stop-loss level above
    assert candle["low"] == pytest.approx(97.0)  # take-profit level below


def test_holiday_is_skipped():
    preds = pd.DataFrame(
        [{**_pred(prediction_date=date(2026, 6, 30), expected_return=1.0), "timeframe": "1d"}]
    )
    candles = build_forecast_candles(
        preds, _ohlcv(["2026-06-30"], [100.0]), holidays={"2026-07-01"}
    )
    assert candles[0]["date"] == pd.Timestamp("2026-07-02")


def test_all_three_timeframes():
    preds = pd.DataFrame([{**_pred(expected_return=1.0), "timeframe": tf} for tf in ("1d", "5d", "20d")])
    candles = build_forecast_candles(preds, _ohlcv(["2026-01-02"], [100.0]), holidays=set())
    assert [c["timeframe"] for c in candles] == ["1d", "5d", "20d"]
    assert candles[0]["date"] == pd.Timestamp("2026-01-05")  # +1 trading day
    assert candles[1]["date"] == pd.Timestamp("2026-01-09")  # +5 trading days
    assert candles[2]["date"] == pd.Timestamp("2026-01-30")  # +20 trading days


def test_latest_prediction_per_timeframe_is_used():
    preds = pd.DataFrame(
        [
            {**_pred(prediction_date=date(2025, 12, 31), expected_return=5.0), "timeframe": "1d"},
            {**_pred(prediction_date=date(2026, 1, 2), expected_return=1.0), "timeframe": "1d"},
        ]
    )
    candle = build_forecast_candles(preds, _ohlcv(["2026-01-02"], [100.0]), holidays=set())[0]
    assert candle["expected_return"] == pytest.approx(1.0)
    assert candle["close"] == pytest.approx(101.0)


def test_missing_expected_return_is_skipped():
    preds = pd.DataFrame([{**_pred(expected_return=None), "timeframe": "1d"}])
    assert build_forecast_candles(preds, _ohlcv(["2026-01-02"], [100.0]), holidays=set()) == []


def test_past_horizon_is_skipped():
    # Prediction from 2026-01-02, but the last candle is 2026-02-02 -> not future.
    preds = pd.DataFrame([{**_pred(), "timeframe": "1d"}])
    candles = build_forecast_candles(
        preds, _ohlcv(["2026-01-02", "2026-02-02"], [100.0, 105.0]), holidays=set()
    )
    assert candles == []


def test_empty_inputs_return_empty_list():
    assert build_forecast_candles(pd.DataFrame(), _ohlcv(["2026-01-02"], [100.0])) == []
    assert build_forecast_candles(pd.DataFrame([{**_pred(), "timeframe": "1d"}]), pd.DataFrame()) == []
