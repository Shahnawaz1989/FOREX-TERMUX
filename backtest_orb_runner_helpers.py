"""Runner helpers for the global HH/LL MOD-SQRT strategy (1H)."""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from backtest_orb_setup_builder import build_setup_for_day, calculate_lot_size


def compute_50d_h1_atr_threshold(df: pd.DataFrame, ref_time, atr_period: int = 14, lookback_days: int = 50):
    """
    Calculates the 50-day 1H Wilder ATR(14) average up to ref_time for volatility tagging.
    """
    if df is None or df.empty or ref_time is None or pd.isna(ref_time):
        return None

    ref_ts = pd.to_datetime(ref_time)
    x = df.copy()
    x["time"] = pd.to_datetime(x["time"], errors="coerce")
    x = x.dropna(subset=["time"]).sort_values("time")
    x = x[x["time"] <= ref_ts].copy()

    if len(x) < atr_period + 5:
        return None

    # Compute Wilder's ATR(14) on 1H OHLC for the full lookback window
    high = pd.to_numeric(x["high"], errors="coerce")
    low = pd.to_numeric(x["low"], errors="coerce")
    close = pd.to_numeric(x["close"], errors="coerce")
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    x["calc_atr"] = tr.ewm(
        alpha=1.0 / atr_period, min_periods=atr_period, adjust=False
    ).mean()

    # Filter last 50 unique trading days up to ref_ts
    x["date_only"] = x["time"].dt.date
    unique_days = sorted(x["date_only"].unique().tolist())
    recent_days = set(unique_days[-lookback_days:])
    recent_atr = x[x["date_only"].isin(recent_days)]["calc_atr"].dropna()
    recent_atr = recent_atr[recent_atr > 0]

    if recent_atr.empty:
        return None

    return round(float(recent_atr.mean()), 5)


def detect_day_gap(df: pd.DataFrame, day) -> Dict[str, Any]:
    if df is None or df.empty:
        return {"status": "NO_DATA"}

    x = df.copy()
    x["time"] = pd.to_datetime(x["time"], errors="coerce")
    for col in ["high", "low"]:
        if col in x.columns:
            x[col] = pd.to_numeric(x[col], errors="coerce")

    x = x.dropna(subset=["time", "high", "low"]).sort_values("time")
    if x.empty:
        return {"status": "NO_DATA"}

    x["date_only"] = x["time"].dt.date
    target = pd.Timestamp(day).date()
    days = sorted(x["date_only"].unique().tolist())

    if target not in days:
        return {"status": "NO_TODAY"}
    pos = days.index(target)
    if pos == 0:
        return {"status": "NO_PREV"}

    previous = x[x["date_only"] == days[pos - 1]].iloc[-1]
    today = x[x["date_only"] == target].iloc[0]
    previous_high = float(previous["high"])
    previous_low = float(previous["low"])
    today_high = float(today["high"])
    today_low = float(today["low"])

    if today_high < previous_low:
        gap = previous_low - today_high
        status = "GAP_DOWN"
        base = previous_low
    elif today_low > previous_high:
        gap = today_low - previous_high
        status = "GAP_UP"
        base = previous_high
    else:
        gap = 0.0
        status = "NO_GAP"
        base = previous_high

    return {
        "status": status,
        "prev_time": pd.Timestamp(previous["time"]),
        "today_time": pd.Timestamp(today["time"]),
        "prev_high": round(previous_high, 5),
        "prev_low": round(previous_low, 5),
        "today_high": round(today_high, 5),
        "today_low": round(today_low, 5),
        "gap_points": round(gap, 5),
        "gap_percent": round((gap / base) * 100.0, 4) if base else 0.0,
    }


def _print_total_setups_summary(all_setups: List[Dict]) -> None:
    buy = sum(str(x.get("side", "")).upper() in {
              "BUY", "B"} for x in all_setups)
    sell = sum(str(x.get("side", "")).upper() in {
               "SELL", "S"} for x in all_setups)
    valid = sum(str(x.get("status", "")).upper()
                == "VALID" for x in all_setups)
    rejected = sum(str(x.get("status", "")).upper()
                   == "REJECTED" for x in all_setups)
    print(
        f" -> TOTAL SETUPS: {len(all_setups)} | BUY={buy} | SELL={sell} | "
        f"VALID={valid} | REJECTED={rejected}"
    )


def prepare_backtest_data(engine, specs) -> Tuple[Dict[str, pd.DataFrame], List]:
    data_by_pair: Dict[str, pd.DataFrame] = {}
    dates = set()

    for spec in specs:
        pair = spec["pair"]
        path = spec["csv"]
        df = pd.read_csv(path)
        source_time = "datetime" if "datetime" in df.columns else "time"
        df["time"] = pd.to_datetime(df[source_time], errors="coerce")
        df = df.dropna(subset=["time"]).sort_values(
            "time").reset_index(drop=True)

        filtered = df.copy()
        if engine.start_date is not None:
            filtered = filtered[filtered["time"].dt.date >= engine.start_date]
        if engine.end_date is not None:
            filtered = filtered[filtered["time"].dt.date <= engine.end_date]

        if not filtered.empty:
            data_by_pair[pair] = df
            dates.update(filtered["time"].dt.date.tolist())

    return data_by_pair, sorted(dates)


def get_weekly_risk_percent(engine, day):
    week = (((day - engine.start_date).days // 7) +
            1) if engine.start_date else 1
    return week, min(engine.base_risk_percent + (week - 1) * 0.5, 5.0)


def get_day_df(engine, df: pd.DataFrame, day) -> pd.DataFrame:
    x = df[df["time"].dt.date == pd.Timestamp(day).date()].copy()
    if not x.empty and "atr" in x.columns:
        x["atr"] = pd.to_numeric(x["atr"], errors="coerce").ffill()
    return x.reset_index(drop=True)


def build_day_setups(engine, day_df, fund, risk_percent, gap_info=None):
    result = build_setup_for_day(
        engine=engine,
        day_df=day_df,
        fund=fund,
        risk_percent=risk_percent,
        verbose=False,
        hh_debug=False,
        gap_info=gap_info,
    )
    return (
        result.get("chosen_setups", []) or [],
        result.get("all_setups", []) or [],
    )


def _extract_cmp_value(setup: Dict):
    for k in ("cmp", "cmp_used", "pickup_cmp", "gann_cmp", "search_cmp"):
        v = setup.get(k)
        if v is not None and not pd.isna(v):
            return v
    return None


def _extract_atr_value(setup: Dict):
    for k in ("atr", "pickup_atr", "atr_used"):
        v = setup.get(k)
        if v is not None and not pd.isna(v):
            return v
    return None


def process_setup_candidate(
    engine,
    df: pd.DataFrame,
    day_df: pd.DataFrame,
    setup: Dict,
    last_exit_time=None,
):
    side = str(setup.get("side", "")).upper().strip()
    trigger_time = pd.to_datetime(setup.get("trigger_time"), errors="coerce")
    pivot_time = pd.to_datetime(
        setup.get("pivot_time", setup.get("trigger_time")),
        errors="coerce",
    )

    if pd.isna(trigger_time) or pd.isna(pivot_time):
        print(f" -> {side} INVALID SETUP: trigger/pivot time missing")
        return None

    if trigger_time < pivot_time:
        print(f" -> {side} INVALID SETUP: trigger before pivot")
        return None

    if last_exit_time is not None and trigger_time <= pd.Timestamp(last_exit_time):
        return None

    if engine._is_setup_in_hhll_disable_window(setup):
        return None

    if any(setup.get(key) is None for key in ["entry", "sl", "tp", "lot_size"]):
        print(f" -> {side} INVALID SETUP: entry/sl/tp/lot_size missing")
        return None

    cmp_val = _extract_cmp_value(setup)
    pickup_atr = _extract_atr_value(setup)

    # 50-Day 1H ATR Volatility Classification
    atr_50d_threshold = compute_50d_h1_atr_threshold(
        df, pivot_time, atr_period=14, lookback_days=50
    )
    if pickup_atr is not None and atr_50d_threshold is not None:
        day_volatility_status = (
            "HIGH VOLATILE DAY"
            if float(pickup_atr) > float(atr_50d_threshold)
            else "NORMAL DAY"
        )
    else:
        day_volatility_status = "UNKNOWN"

    # RETEST + NOT CROSS + NORMAL DAY -> Apply Normal Volatility SL (Sheet2 B50 / E50)
    setup_type_chk = str(setup.get("setup_type", "FRESH") or "FRESH").upper()
    normal_day_sl = setup.get("normal_day_sl")
    if (
        setup_type_chk == "RETEST"
        and (not bool(setup.get("is_cross", False)))
        and day_volatility_status == "NORMAL DAY"
        and normal_day_sl is not None
        and not pd.isna(normal_day_sl)
    ):
        old_sl = float(setup["sl"])
        new_sl = round(float(normal_day_sl), 5)
        setup["sl"] = new_sl
        setup["main_sl"] = new_sl
        setup["sl_source"] = "retest_normal_day_b50_e50"
        sizing_fund = float(getattr(engine, "current_fund", 0.0) or 0.0)
        risk_pct = float(
            setup.get("risk_percent", getattr(
                engine, "initial_risk_percent", 0.0)) or 0.0
        )
        setup["lot_size"] = calculate_lot_size(
            fund=sizing_fund,
            risk_percent=risk_pct,
            entry_price=float(setup["entry"]),
            sl_price=new_sl,
            pair=setup.get("pair") or getattr(engine, "pair", ""),
        )
        print(
            f" -> [RETEST NORMAL DAY SL] {setup.get('pair')} {side} | "
            f"SL updated: {old_sl:.5f} -> {new_sl:.5f} | new_lot={setup['lot_size']}"
        )

    day_end = pd.Timestamp.combine(
        trigger_time.date(),
        pd.Timestamp("23:50:00").time(),
    )

    entry_result = engine._wait_for_entry_in_window(
        day_df=day_df,
        setup=setup,
        window_start_server=pivot_time,
        window_end_server=day_end,
        session_atr=float(pickup_atr or 0.0),
    )

    if not entry_result:
        return None

    entry_idx = entry_result["entry_idx"]
    actual_entry = float(entry_result["actual_entry"])
    entry_time = pd.to_datetime(
        entry_result.get("entry_time"), errors="coerce")

    if pd.isna(entry_time) or entry_time <= pivot_time:
        print(
            f" -> {side} INVALID ENTRY BEFORE/AT HHLL PIVOT | "
            f"pivot_time={pivot_time} | entry_time={entry_time}"
        )
        return None

    pair_name = setup.get("pair") or getattr(engine, "pair", "")
    pickup_time = setup.get("pickup_candle_time") or pivot_time
    m12_triggered = bool(setup.get("m12_triggered", False))
    m12_status = "M12_ACTIVE" if m12_triggered else str(
        setup.get("m12_status", "") or "")
    zero_nc_status = str(setup.get("zero_nc_status", "") or "")
    setup_type = str(setup.get("setup_type", "FRESH") or "FRESH").upper()
    is_bo_candle_entry = bool(setup.get("is_bo_candle_entry", False))

    sim_setup = {
        "pair": pair_name,
        "symbol": pair_name,
        "side": side,
        "setup_type": setup_type,
        "entry": actual_entry,
        "sl": float(setup["sl"]),
        "main_sl": setup.get("main_sl"),
        "normal_day_sl": setup.get("normal_day_sl"),
        "temp_sl": setup.get("temp_sl"),
        "tp": float(setup["tp"]),
        "tp_18h": setup.get("tp_18h"),
        "ghb_touch": setup.get("ghb_touch"),
        "retest_ghb_1h_required": bool(setup.get("retest_ghb_1h_required", False)),
        "is_bo_candle_entry": is_bo_candle_entry,
        "is_cross": bool(setup.get("is_cross", False)),
        "is_color_based": bool(setup.get("is_color_based", False)),
        "ghb_required": bool(setup.get("ghb_required", False)),
        "m12_triggered": m12_triggered,
        "m12_status": m12_status,
        "zero_nc_status": zero_nc_status,
        "expiry_time": setup.get("expiry_time"),
        "trigger_time": trigger_time,
        "bo_time": setup.get("bo_time", trigger_time),
        "pickup_candle_time": pickup_time,
        "cmp": cmp_val,
        "cmp_used": cmp_val,
        "pickup_cmp": cmp_val,
        "atr": pickup_atr,
        "pickup_atr": pickup_atr,
        "atr_used": pickup_atr,
        "atr_50d_threshold": atr_50d_threshold,
        "day_volatility_status": day_volatility_status,
        "lot_size": float(setup["lot_size"]),
        "entry_mode": setup.get("entry_mode", ""),
        "tp_mode": setup.get("tp_mode", "NORMAL"),
        "target_result_price": setup.get("target_result_price"),
        "pivot_time": pivot_time,
        "entry_time_rule": "STRICTLY_AFTER_HHLL_PIVOT",
        "entry_must_be_after_pivot": True,
        "gann_cmp": setup.get("gann_cmp") if setup.get("gann_cmp") is not None else cmp_val,
        "gann_lookup_cmp": setup.get(
            "gann_lookup_cmp",
            setup.get("gann_cmp") if setup.get(
                "gann_cmp") is not None else cmp_val,
        ),
        "gann_raw_lookup_input": setup.get("gann_raw_lookup_input"),
        "gann_matched_price": setup.get("gann_matched_price"),
        "gann_levels": dict(setup.get("gann_levels") or {}),
        "middle": setup.get("middle"),
        "middle_source": setup.get("middle_source", "gann.middle"),
        "fab_range": setup.get("fab_range"),
        "fab_1_618": setup.get("fab_1_618"),
        "fab_2_618": setup.get("fab_2_618"),
        "fab_3_618": setup.get("fab_3_618"),
        "fab_4_000": setup.get("fab_4_000"),
        "sl_source": setup.get("sl_source", "middle"),
        "tp_source": setup.get("tp_source", "buy_t1" if side in {"BUY", "B"} else "sell_t1"),
    }

    print(
        f"SIM SETUP PASS | pair={pair_name} | type={setup_type} | side={side} | cross={sim_setup['is_cross']} | "
        f"m12={m12_status or 'OFF'} | nc={zero_nc_status or 'OFF'} | vol={day_volatility_status} "
        f"(CMP={cmp_val}, ATR={pickup_atr} vs 50D={atr_50d_threshold}) | "
        f"pivot_time={pivot_time} | entry_time={entry_time} | entry={actual_entry:.5f} | "
        f"sl={sim_setup['sl']:.5f} | main_sl={sim_setup['main_sl']} | tp={sim_setup['tp']:.5f}"
    )

    trade = engine._simulate_trade(
        df=df,
        setup=sim_setup,
        entry_idx=entry_idx,
        actual_entry=actual_entry,
        entry_time=entry_time,
    )

    if trade is None:
        return None

    for key in [
        "picked_candle_time", "pickup_candle_time", "trigger_time", "pivot_time",
        "breakout_candle_time", "pivot_type", "pickup_atr", "pickup_range",
        "pickup_ratio", "pickup_ratio_threshold", "pickup_ratio_pass", "pickup_low",
        "pickup_high", "pickup_cmp", "formula_angle", "cmp_multiple", "b3",
        "atr_roundoff", "b7", "atr_x_b7", "actual_atr", "search_cmp", "gann_cmp",
        "gann_lookup_mode", "gann_lookup_cmp", "gann_matched_price",
        "gann_raw_lookup_input", "gann_levels", "candidate_mode", "tp_source",
        "sl_source", "middle", "middle_source", "fab_range", "fab_1_618",
        "fab_2_618", "fab_3_618", "fab_4_000", "pivot_low", "pivot_high",
        "pivot_ref", "base_level", "breakout_extreme", "breakout_close", "pattern",
    ]:
        if key in setup:
            trade[key] = setup[key]

    trade["pair"] = pair_name
    trade["setup_type"] = setup_type
    trade["pickup_candle_time"] = pickup_time
    trade["bo_time"] = setup.get("bo_time", trigger_time)
    trade["is_bo_candle_entry"] = is_bo_candle_entry
    trade["tp_18h"] = setup.get("tp_18h")
    trade["ghb_touch"] = setup.get("ghb_touch")
    trade["retest_ghb_1h_required"] = bool(
        setup.get("retest_ghb_1h_required", False))
    trade["cmp"] = cmp_val
    trade["cmp_used"] = cmp_val
    trade["pickup_cmp"] = cmp_val
    trade["atr"] = pickup_atr
    trade["pickup_atr"] = pickup_atr
    trade["atr_50d_threshold"] = atr_50d_threshold
    trade["day_volatility_status"] = day_volatility_status
    trade["m12_triggered"] = m12_triggered
    trade["m12_status"] = m12_status
    trade["zero_nc_status"] = zero_nc_status
    trade["strategy_timeframe"] = "H1_HHLL"
    trade["entry_time"] = entry_time
    trade["trigger_time"] = trigger_time
    trade["pivot_time"] = pivot_time
    trade["entry_time_rule"] = "STRICTLY_AFTER_HHLL_PIVOT"
    trade["entry_must_be_after_pivot"] = True
    return trade


def process_pair_day(engine, day, pair, df):
    day_df = get_day_df(engine, df, day)
    if day_df.empty:
        return []

    engine.pair = pair
    engine.current_pair = pair
    if not engine._validate_day(day_df):
        return []

    week, risk = get_weekly_risk_percent(engine, day)
    candidates, attempts = build_day_setups(
        engine,
        day_df,
        engine.current_fund,
        risk,
        detect_day_gap(df, day),
    )
    _print_total_setups_summary(attempts)

    trades = []
    last_exit = {"BUY": None, "SELL": None}

    for setup in sorted(candidates, key=lambda item: pd.Timestamp(item["trigger_time"])):
        setup["pair"] = pair
        setup["symbol"] = pair
        if not setup.get("pickup_candle_time"):
            setup["pickup_candle_time"] = setup.get("pivot_time")

        trade = process_setup_candidate(
            engine=engine,
            df=df,
            day_df=day_df,
            setup=setup,
            last_exit_time=last_exit.get(str(setup.get("side", "")).upper()),
        )
        if trade is not None:
            trades.append(trade)
            last_exit[str(setup.get("side", "")).upper()
                      ] = trade.get("exit_time")

    return trades
