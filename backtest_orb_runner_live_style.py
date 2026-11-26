"""Live-style runner for global HH/LL MOD-SQRT Gann strategy (1H)."""

import pandas as pd

from backtest_orb_runner_helpers import (
    get_day_df,
    get_weekly_risk_percent,
    process_setup_candidate,
    detect_day_gap,
    _print_total_setups_summary,
)


def _dedup_live_candidates(candidates):
    """Keep only the latest calculation for each HH/LL pivot-side signature."""
    latest = {}

    for setup in candidates:
        side = str(setup.get("side", "")).upper().strip()
        pivot_time = pd.to_datetime(
            setup.get("pivot_time", setup.get("trigger_time")),
            errors="coerce",
        )
        pivot_price = setup.get("pivot_high") if side in {
            "SELL", "S"} else setup.get("pivot_low")

        try:
            pivot_price = round(float(pivot_price), 5)
        except Exception:
            pivot_price = None

        key = (side, pivot_time, pivot_price)
        latest[key] = setup

    unique = list(latest.values())
    unique.sort(key=lambda item: pd.Timestamp(item.get("trigger_time")))
    print(f" -> HHLL DEDUP: before={len(candidates)} | after={len(unique)}")
    return unique


def build_intraday_live_style_candidates(
    engine,
    day_df: pd.DataFrame,
    fund: float,
    risk_percent: float,
    gap_info=None,
):
    """
    Rebuild setup on every completed H1 candle.

    The builder always selects the running global HH and LL from the data
    available at that exact candle. Therefore, when a new HH/LL appears,
    it automatically creates a new pivot calculation. The prior pending
    setup gets cancelled by engine pending-pivot invalidation before fill.
    """
    xdf = day_df.copy()
    xdf["time"] = pd.to_datetime(xdf["time"], errors="coerce")
    xdf = xdf.dropna(subset=["time"]).sort_values(
        "time").reset_index(drop=True)

    all_candidates = []
    all_attempts = []

    for i in range(len(xdf)):
        partial_df = xdf.iloc[: i + 1].copy()
        result = engine._build_setup_for_day(
            partial_df,
            fund=fund,
            risk_percent=risk_percent,
            gap_info=gap_info,
        ) or {}

        chosen = result.get("chosen_setups", []) or []
        attempts = result.get("all_setups", []) or []

        if chosen:
            all_candidates.extend(chosen)
        if attempts:
            all_attempts.extend(attempts)

    return _dedup_live_candidates(all_candidates), all_attempts


def process_pair_day_live_style(engine, day, pair, df):
    """
    Run the strategy using H1 data for signal/setups and M1 simulation for execution.
    """
    day_df = get_day_df(engine, df, day)
    if day_df.empty:
        return []

    engine.pair = pair
    engine.current_pair = pair
    engine._debug_last_signature = {}
    engine._debug_seen_messages = set()

    print("\n" + "-" * 52)
    print(f"[{pair}] Processing LIVE-STYLE HH/LL: {day}")
    print(f"Current Fund: ${engine.current_fund:.2f}")

    gap_info = detect_day_gap(df, day)
    print(f" -> GAP_STATUS={gap_info.get('status')}")

    if not engine._validate_day(day_df):
        print(" -> Day invalid, skipping")
        return []

    week_num, risk_percent = get_weekly_risk_percent(engine, day)
    raw_fund = engine.current_fund

    print(f" -> Week {week_num}: Risk={risk_percent:.1f}%")
    print(f" -> Sizing Fund: ${raw_fund:,.2f}")
    print(" -> SIGNAL timeframe=H1 HH/LL | EXECUTION timeframe=H1 (M1 Sim)")

    candidates, all_setups = build_intraday_live_style_candidates(
        engine=engine,
        day_df=day_df,
        fund=raw_fund,
        risk_percent=risk_percent,
        gap_info=gap_info,
    )

    _print_total_setups_summary(all_setups)

    if not candidates:
        print(" -> No valid HH/LL MOD-SQRT candidates for this day")
        return []

    print(f" -> HH/LL candidate setups found: {len(candidates)}")

    trades = []
    last_exit_time_by_side = {"BUY": None, "SELL": None}

    candidates = sorted(
        candidates,
        key=lambda item: pd.Timestamp(item.get("trigger_time")),
    )

    for setup in candidates:
        if getattr(engine, "stop_requested", False):
            break

        # Ensure pair and pickup_candle_time are always preserved on every setup
        setup["pair"] = pair
        setup["symbol"] = pair
        if not setup.get("pickup_candle_time"):
            setup["pickup_candle_time"] = setup.get("pivot_time")

        side = str(setup.get("side", "")).upper().strip()

        trade = process_setup_candidate(
            engine=engine,
            df=df,
            day_df=day_df,
            setup=setup,
            last_exit_time=last_exit_time_by_side.get(side),
        )

        if trade is None:
            continue

        trades.append(trade)
        last_exit_time_by_side[side] = trade.get("exit_time")

    return trades
