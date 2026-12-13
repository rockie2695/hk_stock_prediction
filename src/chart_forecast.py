"""Projected candlesticks for the K-line chart (future prediction bars).

Each timeframe (1d / 5d / 20d) yields at most one hollow candle placed at its
horizon date — prediction date + N HK trading days (weekends and public
holidays skipped).

Projection model (all levels are percentages stored with the prediction):
- open  = actual close on the prediction date (fallback: latest close)
- close = base * (1 + expected_return / 100)
- high  = max(open, close, take_profit level, stop_loss level)
- low   = min(open, close, take_profit level, stop_loss level)

Only the latest prediction per timeframe is projected, and a candle is only
returned when its horizon is strictly after the last real candle (otherwise it
is no longer a "future" prediction).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable, Optional

import pandas as pd

TIMEFRAME_HORIZONS = {"1d": 1, "5d": 5, "20d": 20}


def _as_date(value) -> Optional[date]:
    """Coerce a date / Timestamp / string to datetime.date, or None if missing."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return None
    return ts.date()


def _add_trading_days(start: date, days: int, holidays: set) -> date:
    """Advance `days` HK trading days from `start` (exclusive of start)."""
    target = start
    count = 0
    guard = 0
    while count < days and guard < 400:
        target += timedelta(days=1)
        guard += 1
        if target.weekday() < 5 and target.isoformat() not in holidays:
            count += 1
    return target


def _load_holidays() -> set:
    """HK public-holiday strings; empty set if the calendar is unavailable."""
    try:
        from src.trading_calendar import fetch_hk_holidays

        return set(fetch_hk_holidays())
    except Exception:
        return set()


def build_forecast_candles(
    predictions: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    holidays: Optional[Iterable[str]] = None,
) -> list:
    """Build hollow future candles from stored predictions.

    Args:
        predictions: rows containing timeframe, prediction_date, signal,
            confidence, expected_return, stop_loss, take_profit.
        ohlcv_df: historical candles with Date and Close columns.
        holidays: explicit HK holiday strings (defaults to the local calendar).

    Returns:
        List of dicts (timeframe, horizon_days, date, open, high, low, close,
        confidence, signal, expected_return), ordered 1d -> 5d -> 20d.
    """
    if predictions is None or predictions.empty:
        return []
    if ohlcv_df is None or ohlcv_df.empty:
        return []
    if not {"timeframe", "prediction_date"}.issubset(predictions.columns):
        return []
    if "Date" not in ohlcv_df.columns or "Close" not in ohlcv_df.columns:
        return []

    holiday_set = set(holidays) if holidays is not None else _load_holidays()

    # Base-price lookup: actual close per date, plus the last real candle.
    close_by_date = {}
    for value, close in zip(ohlcv_df["Date"], ohlcv_df["Close"]):
        d = _as_date(value)
        if d is not None and pd.notna(close):
            close_by_date[d] = float(close)
    if not close_by_date:
        return []
    last_date = max(close_by_date)
    last_close = close_by_date[last_date]

    candles = []
    for timeframe, horizon in TIMEFRAME_HORIZONS.items():
        tf_preds = predictions[predictions["timeframe"] == timeframe]
        if tf_preds.empty:
            continue

        row = tf_preds.sort_values("prediction_date").iloc[-1]

        expected = row.get("expected_return")
        if expected is None or pd.isna(expected):
            continue

        pred_date = _as_date(row.get("prediction_date"))
        if pred_date is None:
            continue

        base_close = close_by_date.get(pred_date, last_close)
        if not base_close:
            continue

        close = base_close * (1 + float(expected) / 100.0)

        take_profit = row.get("take_profit")
        stop_loss = row.get("stop_loss")
        take_level = (
            base_close * (1 + float(take_profit) / 100.0)
            if take_profit is not None and pd.notna(take_profit)
            else close
        )
        stop_level = (
            base_close * (1 + float(stop_loss) / 100.0)
            if stop_loss is not None and pd.notna(stop_loss)
            else close
        )

        horizon_date = _add_trading_days(pred_date, horizon, holiday_set)
        if horizon_date <= last_date:
            # Horizon already in the past — not a future prediction anymore.
            continue

        open_ = base_close
        high = max(open_, close, take_level, stop_level)
        low = min(open_, close, take_level, stop_level)

        confidence = row.get("confidence")
        signal = row.get("signal")
        candles.append(
            {
                "timeframe": timeframe,
                "horizon_days": horizon,
                "date": pd.Timestamp(horizon_date),
                "prediction_date": pred_date,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "confidence": float(confidence)
                if confidence is not None and pd.notna(confidence)
                else None,
                "signal": signal if signal is not None and pd.notna(signal) else None,
                "expected_return": float(expected),
            }
        )

    return candles
