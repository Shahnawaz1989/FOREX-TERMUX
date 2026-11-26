import pandas as pd
import numpy as np
import MetaTrader5 as mt5


def fetch_m1_data_for_window(pair, start_time, end_time):
    """
    Fetches M1 data from MT5 with +/-12h padding to avoid local-vs-server timezone
    cutoff, then strictly filters to [start_time, end_time] in broker server time.
    """
    if not pair or pd.isna(start_time) or pd.isna(end_time):
        return pd.DataFrame()

    start_ts = pd.to_datetime(start_time)
    end_ts = pd.to_datetime(end_time)

    # Pad range to handle IST vs MT5 server timezone offset safely
    req_start = (start_ts - pd.Timedelta(hours=12)).to_pydatetime()
    req_end = (end_ts + pd.Timedelta(hours=12)).to_pydatetime()

    rates = mt5.copy_rates_range(pair, mt5.TIMEFRAME_M1, req_start, req_end)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df[(df["time"] >= start_ts) & (df["time"] <= end_ts)].copy()
    return df.sort_values("time").reset_index(drop=True)


def resolve_same_candle_exit_with_m1(setup, m1_df, **kwargs):
    return simulate_trade(setup=setup, m1_df=m1_df, **kwargs)


def compute_m1_mae_after_entry(m1_df, entry_time, side):
    if m1_df is None or m1_df.empty or entry_time is None or pd.isna(entry_time):
        return 0.0
    after_entry = m1_df[m1_df["time"] >= pd.to_datetime(entry_time)]
    if after_entry.empty:
        return 0.0
    return float(after_entry["low"].min()) if str(side).upper() == "BUY" else float(after_entry["high"].max())


def _resolve_pair_name(pair, trade, df, engine, kwargs):
    candidates = [
        pair,
        trade.get("pair"),
        trade.get("symbol"),
        kwargs.get("symbol"),
        kwargs.get("pair_name"),
        kwargs.get("instrument"),
    ]
    for c in candidates:
        if c is not None and str(c).strip():
            return str(c).strip()

    if df is not None and not df.empty:
        for col in ("pair", "symbol", "Pair", "Symbol"):
            if col in df.columns and not df[col].dropna().empty:
                val = str(df[col].dropna().iloc[0]).strip()
                if val:
                    return val

    if engine is not None:
        for attr in ("current_pair", "pair", "current_symbol", "symbol", "active_pair"):
            val = getattr(engine, attr, None)
            if val is not None and str(val).strip():
                return str(val).strip()

    return ""


def _estimate_pnl(side, entry_price, exit_price, lot_size=1.0, pair=""):
    diff = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
    if pair and ("JPY" in pair.upper() or pair.upper().startswith("USD")):
        return round((diff * 100000.0 * lot_size) / max(exit_price, 1e-6), 2)
    return round(diff * 100000.0 * lot_size, 2)


def _estimate_pips(side, entry_price, exit_price, pair=""):
    diff = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
    multiplier = 100.0 if (pair and "JPY" in pair.upper()
                           ) or entry_price > 20.0 else 10000.0
    return round(diff * multiplier, 2)


def _get_1h_close_series(df, sim_df):
    """
    Returns a clean DataFrame of 1H candles (time, close) to check exact 1H close
    for Temp SL -> Original Main SL shifting.
    """
    if df is not None and not df.empty and "time" in df.columns and "close" in df.columns:
        h1 = df[["time", "close"]].copy()
        h1["time"] = pd.to_datetime(h1["time"], errors="coerce")
        h1["close"] = pd.to_numeric(h1["close"], errors="coerce")
        h1 = h1.dropna().sort_values("time")
        if len(h1) >= 2:
            med_min = h1["time"].diff().dropna(
            ).dt.total_seconds().median() / 60.0
            if med_min >= 55.0:
                return h1.reset_index(drop=True)

    if sim_df is not None and not sim_df.empty:
        tmp = sim_df[["time", "close"]].copy()
        tmp["time"] = pd.to_datetime(tmp["time"], errors="coerce")
        tmp["close"] = pd.to_numeric(tmp["close"], errors="coerce")
        tmp = tmp.dropna().set_index("time").sort_index()
        h1 = tmp["close"].resample("1h").last().dropna().reset_index()
        return h1

    return pd.DataFrame(columns=["time", "close"])


def _find_tsl_shift_time(h1_df, entry_time, side, entry_price):
    """
    Finds the exact timestamp (next 1H candle open = h1_candle_time + 1 hour)
    when Temp SL should shift to Original Main SL based on 1H candle close.
    """
    if h1_df is None or h1_df.empty or entry_time is None or pd.isna(entry_time):
        return None

    entry_hour = pd.to_datetime(entry_time).floor("h")
    candidates = h1_df[h1_df["time"] >= entry_hour]

    for _, hrow in candidates.iterrows():
        h_close = float(hrow["close"])
        if side == "BUY" and h_close > entry_price:
            return pd.to_datetime(hrow["time"]) + pd.Timedelta(hours=1)
        if side == "SELL" and h_close < entry_price:
            return pd.to_datetime(hrow["time"]) + pd.Timedelta(hours=1)

    return None


def simulate_trade(
    setup=None,
    m1_df=None,
    engine=None,
    pair=None,
    df=None,
    entry_time=None,
    actual_entry=None,
    **kwargs,
):
    """
    Simulates trade execution on M1 data:
    - Always finds the exact M1 bar where entry_price is actually touched first.
    - RETEST: Pullback fill (BUY: low <= entry_price, SELL: high >= entry_price) +
      18-hour reduced TP (CROSS: Entry+18h -> B39/E39; NOT CROSS: Pickup+18h -> B43/E43).
    - CROSS: 12H expiry + Temp SL shifting to Original Main SL dynamically on 1H candle close.
    - NOT CROSS (G21/G22): 4H expiry starts from SL-line hit.
    """
    if setup is None:
        setup = kwargs.get("trade") or {}
    trade = dict(setup)

    pair = _resolve_pair_name(pair, trade, df, engine, kwargs)
    side = str(trade.get("side", "")).upper()
    setup_type = str(trade.get("setup_type", "FRESH") or "FRESH").upper()
    is_retest = setup_type == "RETEST"

    entry_price = float(actual_entry) if actual_entry is not None else float(
        trade.get("entry", 0.0))
    current_sl = float(trade.get("sl", 0.0))
    main_sl = trade.get("main_sl")
    main_sl = float(main_sl) if main_sl is not None and not pd.isna(
        main_sl) else None
    temp_sl = trade.get("temp_sl")
    temp_sl = float(temp_sl) if temp_sl is not None and not pd.isna(
        temp_sl) else None
    tp = float(trade.get("tp", 0.0))

    tp_18h = trade.get("tp_18h")
    tp_18h = float(tp_18h) if tp_18h is not None and not pd.isna(
        tp_18h) else None

    is_cross = bool(trade.get("is_cross", False))
    ghb_required = bool(trade.get("ghb_required", False))
    m12_triggered = bool(trade.get("m12_triggered", False))
    pickup_candle_time = trade.get(
        "pickup_candle_time") or trade.get("pivot_time")
    pickup_ts = pd.to_datetime(pickup_candle_time, errors="coerce")

    expiry_time = trade.get("expiry_time")
    if expiry_time is not None and not pd.isna(expiry_time):
        expiry_time = pd.to_datetime(expiry_time)
    else:
        expiry_time = None

    lot_size = float(trade.get("lot_size", kwargs.get("lot_size", 1.0)) or 1.0)
    h1_entry_hint = pd.to_datetime(entry_time) if (
        entry_time is not None and not pd.isna(entry_time)) else None

    # Start M1 scan from H1 entry candle open (if provided) or trigger_time
    start_t = h1_entry_hint if h1_entry_hint is not None else trade.get(
        "trigger_time") or trade.get("bo_time")
    if start_t is not None and not pd.isna(start_t):
        start_t = pd.to_datetime(start_t)

    sim_df = m1_df
    if sim_df is not None and not sim_df.empty and start_t is not None:
        sim_df = sim_df.copy()
        sim_df["time"] = pd.to_datetime(sim_df["time"], errors="coerce")
        sim_df = sim_df[sim_df["time"] >= start_t]

    if (sim_df is None or sim_df.empty) and start_t is not None and pair:
        end_t = start_t + pd.Timedelta(hours=48)
        if df is not None and not df.empty and "time" in df.columns:
            df_max = pd.to_datetime(df["time"], errors="coerce").max()
            if pd.notna(df_max) and df_max > start_t:
                end_t = max(end_t, df_max + pd.Timedelta(hours=1))
        sim_df = fetch_m1_data_for_window(pair, start_t, end_t)

    used_h1_fallback = False
    if (sim_df is None or sim_df.empty) and df is not None and not df.empty:
        used_h1_fallback = True
        sim_df = df.copy()
        sim_df["time"] = pd.to_datetime(sim_df["time"], errors="coerce")
        if start_t is not None:
            sim_df = sim_df[sim_df["time"] >= start_t]

    if sim_df is None or sim_df.empty:
        trade["pair"] = pair
        trade["symbol"] = pair
        trade["pickup_candle_time"] = pickup_candle_time
        trade["entry"] = entry_price
        trade["entry_price"] = entry_price
        trade["status"] = "EXPIRED"
        trade["result"] = "EXPIRED"
        trade["pnl_amount"] = 0.0
        trade["pnl_pips"] = 0.0
        trade["lot_size"] = lot_size
        return trade

    sim_df = sim_df.sort_values("time").reset_index(drop=True)

    # Build 1H close table for exact 1H-close TSL shifting
    h1_closes_df = _get_1h_close_series(df, sim_df)

    # Always start in_trade=False on M1 so we locate the exact M1 fill minute first
    in_trade = False
    actual_entry_time = h1_entry_hint
    trade_result = None
    exit_time = None
    exit_price = None
    sl_shifted = False
    tsl_shift_time = None

    tp_18h_applied = False
    tp_18h_trigger_time = pd.to_datetime(
        trade.get("tp_18h_trigger_time"), errors="coerce")

    sl_line_hit_time = None
    ghb_armed = False

    # If H1 already confirmed entry, we only wait for direct touch on M1 inside that candle
    use_ghb_now = ghb_required and (h1_entry_hint is None) and (not is_retest)

    for _, row in sim_df.iterrows():
        current_time = pd.to_datetime(row["time"])
        high = float(row["high"])
        low = float(row["low"])

        # 1. EXACT M1 ENTRY TRIGGER & EXPIRY CHECK
        if not in_trade:
            if h1_entry_hint is None:
                if (not is_cross) and (not m12_triggered) and sl_line_hit_time is None:
                    sl_touched = (low <= current_sl) if side == "BUY" else (
                        high >= current_sl)
                    if sl_touched:
                        sl_line_hit_time = current_time
                        expiry_time = sl_line_hit_time + pd.Timedelta(hours=4)

                if expiry_time is not None and current_time >= expiry_time:
                    trade["pair"] = pair
                    trade["symbol"] = pair
                    trade["pickup_candle_time"] = pickup_candle_time
                    trade["entry"] = entry_price
                    trade["entry_price"] = entry_price
                    trade["status"] = "EXPIRED"
                    trade["result"] = "EXPIRED"
                    trade["pnl_amount"] = 0.0
                    trade["pnl_pips"] = 0.0
                    trade["lot_size"] = lot_size
                    return trade

            if is_retest:
                # RETEST pullback fill after 1H GHB touch
                if side == "BUY" and low <= entry_price:
                    in_trade = True
                    actual_entry_time = current_time
                elif side == "SELL" and high >= entry_price:
                    in_trade = True
                    actual_entry_time = current_time
            elif use_ghb_now:
                if not ghb_armed:
                    if side == "BUY" and high >= entry_price:
                        ghb_armed = True
                    elif side == "SELL" and low <= entry_price:
                        ghb_armed = True
                else:
                    if low <= entry_price <= high:
                        in_trade = True
                        actual_entry_time = current_time
            else:
                if side == "BUY" and high >= entry_price:
                    in_trade = True
                    actual_entry_time = current_time
                elif side == "SELL" and low <= entry_price:
                    in_trade = True
                    actual_entry_time = current_time

            if in_trade:
                if is_cross and main_sl is not None:
                    tsl_shift_time = _find_tsl_shift_time(
                        h1_closes_df, actual_entry_time, side, entry_price
                    )

                # Set exact 18H reduced TP trigger time for RETEST
                if is_retest and tp_18h is not None:
                    if is_cross and pd.notna(actual_entry_time):
                        tp_18h_trigger_time = pd.to_datetime(
                            actual_entry_time) + pd.Timedelta(hours=18)
                    elif (not is_cross) and pd.notna(pickup_ts):
                        tp_18h_trigger_time = pickup_ts + \
                            pd.Timedelta(hours=18)

                # On M1 data, move to next M1 bar after fill so same-minute wick before fill doesn't falsely hit SL
                if not used_h1_fallback:
                    continue

        # 2. DYNAMIC 1H CLOSE TSL SHIFT CHECK (Apply BEFORE checking SL/TP on the new hour)
        if in_trade and is_cross and not sl_shifted and main_sl is not None and tsl_shift_time is not None:
            if current_time >= tsl_shift_time:
                current_sl = main_sl
                sl_shifted = True
                print(
                    f"  [TSL SHIFT] {pair} {side} | Shifted at {current_time} -> Original SL={main_sl:.5f}"
                )

        # 2B. RETEST 18-HOUR REDUCED TP CHECK (B39/E39 CROSS or B43/E43 NOT CROSS)
        if in_trade and is_retest and (not tp_18h_applied) and tp_18h is not None and pd.notna(tp_18h_trigger_time):
            if current_time >= tp_18h_trigger_time:
                old_tp = tp
                tp = tp_18h
                tp_18h_applied = True
                ref_label = "ENTRY+18H" if is_cross else "PICKUP+18H"
                print(
                    f"  [18H TP REDUCE] {pair} {side} ({ref_label}) at {current_time} | "
                    f"TP: {old_tp:.5f} -> {tp:.5f}"
                )

        # 3. M1 SL / TP EXIT CHECK
        if in_trade:
            if side == "BUY":
                if low <= current_sl:
                    trade_result = "T SL" if (
                        is_cross and not sl_shifted and temp_sl is not None) else "SL"
                    exit_time = current_time
                    exit_price = current_sl
                    break
                elif high >= tp:
                    trade_result = "TP"
                    exit_time = current_time
                    exit_price = tp
                    break
            elif side == "SELL":
                if high >= current_sl:
                    trade_result = "T SL" if (
                        is_cross and not sl_shifted and temp_sl is not None) else "SL"
                    exit_time = current_time
                    exit_price = current_sl
                    break
                elif low <= tp:
                    trade_result = "TP"
                    exit_time = current_time
                    exit_price = tp
                    break

    # 4. PACKAGING RESULTS
    trade["pair"] = pair
    trade["symbol"] = pair
    trade["pickup_candle_time"] = pickup_candle_time
    trade["entry"] = entry_price
    trade["entry_price"] = entry_price
    trade["lot_size"] = lot_size
    trade["sl_shifted"] = sl_shifted
    trade["final_sl_used"] = current_sl
    trade["sl"] = current_sl
    trade["tp"] = tp
    trade["tp_18h_applied"] = tp_18h_applied
    if tp_18h_applied:
        trade["tp_mode"] = "RETEST_18H_CROSS" if is_cross else "RETEST_18H_NOT_CROSS"

    if in_trade and trade_result:
        trade["status"] = "COMPLETED"
        trade["result"] = trade_result
        trade["sl_mode"] = trade_result if trade_result in (
            "SL", "T SL") else "NORMAL"
        trade["entry_time"] = actual_entry_time
        trade["exit_time"] = exit_time
        trade["exit_price"] = exit_price
        trade["pnl_amount"] = _estimate_pnl(
            side, entry_price, exit_price, lot_size, pair)
        trade["pnl_pips"] = _estimate_pips(side, entry_price, exit_price, pair)
    elif in_trade and not trade_result:
        last_close = float(sim_df.iloc[-1]["close"])
        trade["status"] = "OPEN_AT_END"
        trade["result"] = "OPEN"
        trade["sl_mode"] = "OPEN"
        trade["entry_time"] = actual_entry_time
        trade["exit_time"] = pd.to_datetime(sim_df.iloc[-1]["time"])
        trade["exit_price"] = last_close
        trade["pnl_amount"] = _estimate_pnl(
            side, entry_price, last_close, lot_size, pair)
        trade["pnl_pips"] = _estimate_pips(side, entry_price, last_close, pair)
    else:
        trade["status"] = "EXPIRED_NO_ENTRY"
        trade["result"] = "EXPIRED"
        trade["sl_mode"] = "EXPIRED"
        trade["pnl_amount"] = 0.0
        trade["pnl_pips"] = 0.0

    # 5. UPDATE ENGINE STATE
    if engine is not None and in_trade:
        if hasattr(engine, "current_fund"):
            engine.current_fund = round(
                float(engine.current_fund) + float(trade["pnl_amount"]), 2)
            trade["fund_after"] = engine.current_fund
        if hasattr(engine, "trades") and isinstance(engine.trades, list):
            engine.trades.append(trade)

    return trade
