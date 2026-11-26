import math
import numpy as np
import pandas as pd
from gann_engine import calculate_gann_all


def check_candle_reliability(open_price, close_price, atr_val):
    """
    Candle reliability check:
    - All HH/LL candles: body > threshold
    - 00:00 candle: body within [1.5x, 5.0x] of threshold
    """
    body_size = abs(float(open_price) - float(close_price))
    atr_val = float(atr_val)
    atr_threshold = atr_val / 12.0 if atr_val <= 0.0012 else atr_val / 10.0
    ratio = body_size / atr_threshold if atr_threshold > 0 else 0.0

    rule1_valid = body_size > atr_threshold
    rule2_valid = 1.5 <= ratio <= 5.0
    return rule1_valid, rule2_valid


def get_cmp_for_ll(row):
    time_str = pd.to_datetime(row["time"]).strftime("%H:%M")
    is_green = float(row["close"]) > float(row["open"])
    if time_str in ["03:00", "09:00", "10:00", "11:00"]:
        return float(row["high"]) if is_green else float(row["low"])
    return float(row["high"])


def get_cmp_for_hh(row):
    time_str = pd.to_datetime(row["time"]).strftime("%H:%M")
    is_green = float(row["close"]) > float(row["open"])
    if time_str in ["03:00", "09:00", "10:00", "11:00"]:
        return float(row["high"]) if is_green else float(row["low"])
    return float(row["low"])


def calculate_lot_size(fund, risk_percent, entry_price, sl_price, pair="", min_lot=0.01, max_lot=100.0):
    try:
        fund = float(fund or 0.0)
        risk_percent = float(risk_percent or 0.0)
        entry_price = float(entry_price or 0.0)
        sl_price = float(sl_price or 0.0)
    except (TypeError, ValueError):
        return min_lot

    if fund <= 0 or risk_percent <= 0:
        return min_lot

    sl_dist = abs(entry_price - sl_price)
    if sl_dist <= 0:
        return min_lot

    risk_amount = fund * (risk_percent / 100.0)
    pair_upper = str(pair or "").upper()

    if pair_upper and ("JPY" in pair_upper or pair_upper.startswith("USD")):
        loss_per_lot = (sl_dist * 100000.0) / max(sl_price, 1e-6)
    elif not pair_upper and entry_price > 20.0:
        loss_per_lot = (sl_dist * 100000.0) / max(sl_price, 1e-6)
    else:
        loss_per_lot = sl_dist * 100000.0

    if loss_per_lot <= 0:
        return min_lot

    raw_lot = risk_amount / loss_per_lot
    floored_lot = math.floor(raw_lot * 100.0) / 100.0
    return round(max(min_lot, min(max_lot, floored_lot)), 2)


def _package_setup(
    side,
    setup_type,
    gann_res,
    cmp_val,
    atr_val,
    pivot_row,
    bo_row,
    expiry_hours,
    sizing_fund,
    risk_percent,
    pair_name,
    is_color_exception=False,
    m12_triggered=False,
    zero_nc_status="",
):
    trigger_time = bo_row["time"]
    if setup_type == "RETEST":
        rec = gann_res["recalc"]
        if side == "BUY":
            is_cross = rec.get("b_stat", "") == "CROSS"
            ghb_touch = float(rec["b_touch"])
            entry_val = float(rec["b_entry"])
            initial_sl = float(rec["b_sl"])
            normal_day_sl = rec.get("b_sl_normal")
            tp_val = float(rec["b_tp"])
            tp_18h_val = float(rec["b_tp_18h"])
            temp_sl = gann_res["fresh"].get("b_tsl")
        else:
            is_cross = rec.get("s_stat", "") == "CROSS"
            ghb_touch = float(rec["s_touch"])
            entry_val = float(rec["s_entry"])
            initial_sl = float(rec["s_sl"])
            normal_day_sl = rec.get("s_sl_normal")
            tp_val = float(rec["s_tp"])
            tp_18h_val = float(rec["s_tp_18h"])
            temp_sl = gann_res["fresh"].get("s_tsl")

        active_sl = temp_sl if (
            is_cross and temp_sl is not None) else initial_sl
        ghb_required = True
    else:
        fr = gann_res["fresh"]
        normal_day_sl = None
        if side == "BUY":
            is_cross = fr.get("b_stat", "") == "CROSS"
            ghb_touch = None
            entry_val = float(fr["b_entry"])
            initial_sl = float(fr["b_sl"])
            tp_val = float(fr["b_tp"])
            tp_18h_val = None
            temp_sl = fr.get("b_tsl")
            if is_color_exception:
                tp_val = entry_val + (tp_val - entry_val) * 0.90
        else:
            is_cross = fr.get("s_stat", "") == "CROSS"
            ghb_touch = None
            entry_val = float(fr["s_entry"])
            initial_sl = float(fr["s_sl"])
            tp_val = float(fr["s_tp"])
            tp_18h_val = None
            temp_sl = fr.get("s_tsl")
            if is_color_exception:
                tp_val = entry_val - (entry_val - tp_val) * 0.90

        active_sl = temp_sl if (
            is_cross and temp_sl is not None) else initial_sl
        ghb_required = (not is_cross) and (
            not is_color_exception) and (not m12_triggered)

    calc_lot = calculate_lot_size(
        fund=sizing_fund,
        risk_percent=risk_percent,
        entry_price=entry_val,
        sl_price=initial_sl,
        pair=pair_name,
    )

    if m12_triggered or is_cross:
        expiry_time = pd.to_datetime(
            trigger_time) + pd.Timedelta(hours=1 + expiry_hours)
    else:
        expiry_time = None

    bo_low = float(bo_row["low"])
    bo_high = float(bo_row["high"])
    is_bo_candle_entry = bo_low <= entry_val <= bo_high

    return {
        "pair": pair_name,
        "symbol": pair_name,
        "side": side,
        "status": "PENDING",
        "setup_valid": True,
        "setup_type": setup_type,
        "entry": round(entry_val, 5),
        "sl": round(active_sl, 5),
        "main_sl": round(initial_sl, 5),
        "normal_day_sl": round(float(normal_day_sl), 5) if normal_day_sl is not None else None,
        "temp_sl": round(temp_sl, 5) if temp_sl is not None else None,
        "tp": round(tp_val, 5),
        "tp_18h": round(tp_18h_val, 5) if tp_18h_val is not None else None,
        "ghb_touch": round(ghb_touch, 5) if ghb_touch is not None else None,
        "retest_ghb_1h_required": setup_type == "RETEST",
        "is_cross": is_cross,
        "is_color_based": is_color_exception,
        "ghb_required": ghb_required,
        "is_bo_candle_entry": is_bo_candle_entry,
        "trigger_time": trigger_time,
        "pivot_time": pivot_row["time"],
        "pickup_candle_time": pivot_row["time"],
        "bo_time": trigger_time,
        "bo_low": bo_low,
        "bo_high": bo_high,
        "expiry_time": expiry_time,
        "pivot_low": float(pivot_row["low"]),
        "pivot_high": float(pivot_row["high"]),
        "lot_size": calc_lot,
        "risk_percent": float(risk_percent or 0.0),
        "risk_amount": round(sizing_fund * (float(risk_percent or 0.0) / 100.0), 2),
        "cmp_used": round(float(cmp_val), 5),
        "atr_used": round(float(atr_val), 5),
        "m12_triggered": m12_triggered,
        "m12_status": "M12_ACTIVE" if m12_triggered else "",
        "zero_nc_status": zero_nc_status,
    }


def _is_00_00_uncountable(pivot_time, rule1_valid, rule2_valid):
    """
    00:00 candle is Not Countable ONLY when:
    - 00:00 filter (rule2_valid) = Not Tradable
    - 2nd / normal filter (rule1_valid) = Tradable
    If both filters are Not Tradable, it is Countable (consumes FRESH).
    """
    time_str = pd.to_datetime(pivot_time).strftime("%H:%M")
    return time_str == "00:00" and (not rule2_valid) and rule1_valid


def build_setup_for_day(
    engine, day_df, fund=0.0, risk_percent=0.0,
    verbose=False, hh_debug=False, gap_info=None,
):
    if day_df is None or day_df.empty:
        return {"chosen_setups": [], "all_setups": []}

    try:
        xdf = day_df.copy()
        xdf["time"] = pd.to_datetime(xdf["time"], errors="coerce")
        for col in ["open", "high", "low", "close", "atr"]:
            if col in xdf.columns:
                xdf[col] = pd.to_numeric(xdf[col], errors="coerce")
        xdf = xdf.dropna(
            subset=["time", "open", "high", "low", "close", "atr"])
        xdf = xdf[(xdf["atr"] > 0) & np.isfinite(xdf["atr"])]
        xdf = xdf.sort_values("time").reset_index(drop=True)
    except Exception as exc:
        return {"chosen_setups": [], "all_setups": [{"side": "BOTH", "status": "REJECTED", "reason": str(exc)}]}

    if xdf.empty:
        return {"chosen_setups": [], "all_setups": [{"side": "BOTH", "status": "REJECTED", "reason": "no_valid_data"}]}

    pair_name = ""
    for col_name in ("pair", "symbol"):
        if col_name in xdf.columns and not xdf[col_name].dropna().empty:
            pair_name = str(xdf[col_name].dropna().iloc[0])
            break
    if not pair_name and engine is not None:
        pair_name = str(getattr(engine, "current_pair", "")
                        or getattr(engine, "pair", "") or "")

    sizing_fund = float(fund or 0.0)
    if sizing_fund <= 0 and engine is not None and hasattr(engine, "current_fund"):
        sizing_fund = float(getattr(engine, "current_fund", 0.0) or 0.0)

    setups = []
    attempts = []

    # ==========================================
    # 1. CHRONOLOGICAL BUY (LL) TRACKER (FRESH -> RETEST ON NEW LL)
    # ==========================================
    current_ll_idx = 0
    ll_state = "SEARCHING"
    ll_fresh_confirmed = False
    ll_retest_unlocked = False
    ll_retest_done = False
    ll_00_00_nc = False

    for i in range(1, len(xdf)):
        row = xdf.loc[i]
        pivot_row = xdf.loc[current_ll_idx]

        # 1) New Lower Low check FIRST -> invalidates old pivot immediately & becomes new pickup
        if float(row["low"]) < float(pivot_row["low"]):
            if ll_fresh_confirmed:
                ll_retest_unlocked = True
            current_ll_idx = i
            if ll_state != "RETEST_DONE":
                ll_state = "SEARCHING"
            continue

        # 2) Breakout check AFTER -> only if current candle did NOT make a new Lower Low
        if ll_state == "SEARCHING" and i > current_ll_idx and float(row["close"]) > float(pivot_row["high"]):
            ll_time = pivot_row["time"]
            bo_time_ll = row["time"]
            time_str_ll = pd.to_datetime(ll_time).strftime("%H:%M")
            diff_hours_ll = (bo_time_ll - ll_time).total_seconds() / 3600.0

            rule1_valid_ll, rule2_valid_ll = check_candle_reliability(
                pivot_row["open"], pivot_row["close"], pivot_row["atr"]
            )

            # 00:00 filter fail + 2nd filter pass -> Not Countable (next valid LL stays FRESH)
            if _is_00_00_uncountable(ll_time, rule1_valid_ll, rule2_valid_ll):
                ll_00_00_nc = True
                print(
                    f" -> [{pair_name}] BUY 00:00HRS NC triggered | pickup={ll_time} | bo={bo_time_ll}")
                attempts.append({"side": "BUY", "status": "REJECTED",
                                "reason": "LL_00_00_UNCOUNTABLE", "picked_candle_time": ll_time})
                ll_state = "WAIT_NEW_LL"
                continue

            if diff_hours_ll <= 7.0 and rule1_valid_ll:
                cmp_val_ll = get_cmp_for_ll(pivot_row)
                gann_res_ll = calculate_gann_all(cmp_val_ll, pivot_row["atr"])
                if gann_res_ll:
                    is_ce = time_str_ll in ["03:00", "09:00", "10:00", "11:00"]
                    nc_tag = "00:00HRS NC" if ll_00_00_nc else ""
                    if not ll_fresh_confirmed:
                        setup_ll = _package_setup(
                            side="BUY",
                            setup_type="FRESH",
                            gann_res=gann_res_ll,
                            cmp_val=cmp_val_ll,
                            atr_val=pivot_row["atr"],
                            pivot_row=pivot_row,
                            bo_row=row,
                            expiry_hours=12,
                            sizing_fund=sizing_fund,
                            risk_percent=risk_percent,
                            pair_name=pair_name,
                            is_color_exception=is_ce,
                            m12_triggered=False,
                            zero_nc_status=nc_tag,
                        )
                        setups.append(setup_ll)
                        ll_fresh_confirmed = True
                        ll_state = "FRESH_ACTIVE"
                        attempts.append(
                            {"side": "BUY", "status": "VALID", "reason": "valid_fresh_ll"})
                    elif ll_retest_unlocked and not ll_retest_done:
                        setup_ll = _package_setup(
                            side="BUY",
                            setup_type="RETEST",
                            gann_res=gann_res_ll,
                            cmp_val=cmp_val_ll,
                            atr_val=pivot_row["atr"],
                            pivot_row=pivot_row,
                            bo_row=row,
                            expiry_hours=12,
                            sizing_fund=sizing_fund,
                            risk_percent=risk_percent,
                            pair_name=pair_name,
                            is_color_exception=is_ce,
                            m12_triggered=False,
                            zero_nc_status=nc_tag,
                        )
                        setups.append(setup_ll)
                        ll_retest_done = True
                        ll_state = "RETEST_DONE"
                        attempts.append(
                            {"side": "BUY", "status": "VALID", "reason": "valid_retest_ll"})
                else:
                    attempts.append({"side": "BUY", "status": "REJECTED",
                                    "reason": "LL_GANN_NONE", "picked_candle_time": ll_time})
                    ll_state = "WAIT_NEW_LL"
            else:
                # Both filters Not Tradable on 00:00 -> Countable (consumes FRESH)
                if time_str_ll == "00:00" and (not rule1_valid_ll) and (not rule2_valid_ll):
                    ll_fresh_confirmed = True
                attempts.append({"side": "BUY", "status": "REJECTED",
                                "reason": "LL_INVALID_OR_GT_7H", "picked_candle_time": ll_time})
                ll_state = "WAIT_NEW_LL"

    # ==========================================
    # 2. CHRONOLOGICAL SELL (HH) TRACKER (FRESH -> RETEST ON NEW HH)
    # ==========================================
    current_hh_idx = 0
    hh_state = "SEARCHING"
    hh_fresh_confirmed = False
    hh_retest_unlocked = False
    hh_retest_done = False
    hh_00_00_nc = False

    for i in range(1, len(xdf)):
        row = xdf.loc[i]
        pivot_row = xdf.loc[current_hh_idx]

        # 1) New Higher High check FIRST -> invalidates old pivot immediately & becomes new pickup
        if float(row["high"]) > float(pivot_row["high"]):
            if hh_fresh_confirmed:
                hh_retest_unlocked = True
            current_hh_idx = i
            if hh_state != "RETEST_DONE":
                hh_state = "SEARCHING"
            continue

        # 2) Breakout check AFTER -> only if current candle did NOT make a new Higher High
        if hh_state == "SEARCHING" and i > current_hh_idx and float(row["close"]) < float(pivot_row["low"]):
            hh_time = pivot_row["time"]
            bo_time_hh = row["time"]
            time_str_hh = pd.to_datetime(hh_time).strftime("%H:%M")
            diff_hours_hh = (bo_time_hh - hh_time).total_seconds() / 3600.0

            rule1_valid_hh, rule2_valid_hh = check_candle_reliability(
                pivot_row["open"], pivot_row["close"], pivot_row["atr"]
            )

            # 00:00 filter fail + 2nd filter pass -> Not Countable (next valid HH stays FRESH)
            if _is_00_00_uncountable(hh_time, rule1_valid_hh, rule2_valid_hh):
                hh_00_00_nc = True
                print(
                    f" -> [{pair_name}] SELL 00:00HRS NC triggered | pickup={hh_time} | bo={bo_time_hh}")
                attempts.append({"side": "SELL", "status": "REJECTED",
                                "reason": "HH_00_00_UNCOUNTABLE", "picked_candle_time": hh_time})
                hh_state = "WAIT_NEW_HH"
                continue

            if diff_hours_hh <= 7.0 and rule1_valid_hh:
                cmp_val_hh = get_cmp_for_hh(pivot_row)
                gann_res_hh = calculate_gann_all(cmp_val_hh, pivot_row["atr"])
                if gann_res_hh:
                    is_ce = time_str_hh in ["03:00", "09:00", "10:00", "11:00"]
                    nc_tag = "00:00HRS NC" if hh_00_00_nc else ""
                    if not hh_fresh_confirmed:
                        setup_hh = _package_setup(
                            side="SELL",
                            setup_type="FRESH",
                            gann_res=gann_res_hh,
                            cmp_val=cmp_val_hh,
                            atr_val=pivot_row["atr"],
                            pivot_row=pivot_row,
                            bo_row=row,
                            expiry_hours=12,
                            sizing_fund=sizing_fund,
                            risk_percent=risk_percent,
                            pair_name=pair_name,
                            is_color_exception=is_ce,
                            m12_triggered=False,
                            zero_nc_status=nc_tag,
                        )
                        setups.append(setup_hh)
                        hh_fresh_confirmed = True
                        hh_state = "FRESH_ACTIVE"
                        attempts.append(
                            {"side": "SELL", "status": "VALID", "reason": "valid_fresh_hh"})
                    elif hh_retest_unlocked and not hh_retest_done:
                        setup_hh = _package_setup(
                            side="SELL",
                            setup_type="RETEST",
                            gann_res=gann_res_hh,
                            cmp_val=cmp_val_hh,
                            atr_val=pivot_row["atr"],
                            pivot_row=pivot_row,
                            bo_row=row,
                            expiry_hours=12,
                            sizing_fund=sizing_fund,
                            risk_percent=risk_percent,
                            pair_name=pair_name,
                            is_color_exception=is_ce,
                            m12_triggered=False,
                            zero_nc_status=nc_tag,
                        )
                        setups.append(setup_hh)
                        hh_retest_done = True
                        hh_state = "RETEST_DONE"
                        attempts.append(
                            {"side": "SELL", "status": "VALID", "reason": "valid_retest_hh"})
                else:
                    attempts.append({"side": "SELL", "status": "REJECTED",
                                    "reason": "HH_GANN_NONE", "picked_candle_time": hh_time})
                    hh_state = "WAIT_NEW_HH"
            else:
                # Both filters Not Tradable on 00:00 -> Countable (consumes FRESH)
                if time_str_hh == "00:00" and (not rule1_valid_hh) and (not rule2_valid_hh):
                    hh_fresh_confirmed = True
                attempts.append({"side": "SELL", "status": "REJECTED",
                                "reason": "HH_INVALID_OR_GT_7H", "picked_candle_time": hh_time})
                hh_state = "WAIT_NEW_HH"

    setups.sort(key=lambda item: pd.Timestamp(item["trigger_time"]))
    return {"chosen_setups": setups, "all_setups": attempts}


def invalidate_pending_setup_on_new_pivot(setup, intraday_df):
    if not setup or intraday_df is None or intraday_df.empty:
        return {"active_setup": setup, "cancelled": False}

    side = str(setup.get("side", "")).upper()
    trigger_time = setup.get("trigger_time")
    if pd.isna(trigger_time):
        return {"active_setup": setup, "cancelled": False}

    after_df = intraday_df[intraday_df["time"] > trigger_time]
    if after_df.empty:
        return {"active_setup": setup, "cancelled": False}

    if side == "SELL":
        if not after_df[after_df["high"] > setup.get("pivot_high", float("inf"))].empty:
            setup["status"] = "CANCELLED"
            return {"active_setup": setup, "cancelled": True}
    elif side == "BUY":
        if not after_df[after_df["low"] < setup.get("pivot_low", float("-inf"))].empty:
            setup["status"] = "CANCELLED"
            return {"active_setup": setup, "cancelled": True}

    return {"active_setup": setup, "cancelled": False}
