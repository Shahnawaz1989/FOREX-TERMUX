import math
import pandas as pd

CSV_PATH = "gann_lookup_table.csv"

# Global dictionary to cache lookup table
lookup_dict = {}


def load_lookup_table(csv_path=CSV_PATH):
    global lookup_dict
    try:
        df_lookup = pd.read_csv(csv_path)
        lookup_dict = {
            round(float(r["lookup_key"]), 4): r
            for _, r in df_lookup.iterrows()
        }
    except Exception as e:
        print(f"Error loading CSV: {e}")


# Load at import
load_lookup_table()


def calculate_gann_all(cmp_val, atr_val):
    if not lookup_dict:
        load_lookup_table()

    key = round(float(cmp_val), 4)
    row = lookup_dict.get(key)
    if row is None:
        return None

    atr_val = float(atr_val)
    cmp_val = float(cmp_val)

    buy_at = float(row["buy_at"])
    sell_at = float(row["sell_at"])
    buy_t05 = float(row["buy_t05"])
    sell_t05 = float(row["sell_t05"])

    # Gann & ATR Core Math
    b3 = (math.sqrt(cmp_val) * 180 - 225) % 360
    c3 = b3 / 60
    g5 = atr_val / 2 if c3 < 2 else atr_val / c3

    b6 = atr_val * 2
    c6 = b6 / 5 if b6 < 0.001 else b6 / 10

    b11 = (buy_at + sell_at) / 2
    b13 = b11 - g5
    b24 = b11 + g5

    d16 = buy_at + c6
    d18 = buy_t05 + c6
    d27 = sell_at - c6
    d29 = sell_t05 - c6

    # '1 HR'!E16 and '1 HR'!E27 (Normal Volatility SL for RETEST NOT CROSS: Sheet2 B50 / E50)
    e16_sell_sl_normal = buy_at + (c6 * 3)
    e27_buy_sl_normal = sell_at - (c6 * 3)

    super_mid_buy_sl = (sell_at + b11) / 2   # '1 HR'!B15
    super_mid_sell_sl = (buy_at + b11) / 2   # '1 HR'!B26

    # Triggers
    c9_cross = (cmp_val + b6) > buy_at
    c10_cross = (cmp_val - b6) < sell_at

    # 1. HHLL FRESH - BUY
    if c9_cross:
        f_b_stat = "CROSS"
        f_b_entry = d18
        f_b_sl = d16
        c1 = abs(f_b_entry - f_b_sl)
        f_b_tp = f_b_entry + c1 * 2
        f_b_tsl = f_b_entry - c1 * 2.5
    else:
        f_b_stat = "NOT CROSS"
        f_b_entry = d16
        f_b_sl = b13
        b1 = abs(f_b_entry - f_b_sl)
        f_b_tp = f_b_entry + b1 * 2
        f_b_tsl = None

    # 1. HHLL FRESH - SELL
    if c10_cross:
        f_s_stat = "CROSS"
        f_s_entry = d29
        f_s_sl = d27
        f1 = abs(f_s_sl - f_s_entry)
        f_s_tp = f_s_entry - f1 * 2
        f_s_tsl = f_s_entry + f1 * 2.5
    else:
        f_s_stat = "NOT CROSS"
        f_s_entry = d27
        f_s_sl = b24
        e1 = abs(f_s_sl - f_s_entry)
        f_s_tp = f_s_entry - e1 * 2
        f_s_tsl = None

    # 2. HHLL RECALCULATE (GHB TOUCH) - BUY (Rows 29-50)
    ghb_b_touch = f_b_entry
    re_b_entry = f_b_sl
    if c9_cross:
        re_b_sl = super_mid_buy_sl
        re_b_sl_normal = None
        c28 = abs(re_b_entry - re_b_sl)
        re_b_tp = re_b_entry + c28 * 2
        re_b_tp_18h = re_b_entry + c28 * 1.75      # B39: CROSS -> Entry + 18h
    else:
        re_b_sl = sell_at
        # B50: NORMAL DAY SL ('1 HR'!E27)
        re_b_sl_normal = e27_buy_sl_normal
        b28 = abs(re_b_entry - re_b_sl)
        re_b_tp = re_b_entry + b28 * 3
        re_b_tp_18h = re_b_entry + b28 * 2.5       # B43: NOT CROSS -> Pickup + 18h

    # 2. HHLL RECALCULATE (GHB TOUCH) - SELL (Rows 29-50)
    ghb_s_touch = f_s_entry
    re_s_entry = f_s_sl
    if c10_cross:
        re_s_sl = super_mid_sell_sl
        re_s_sl_normal = None
        f28 = abs(re_s_sl - re_s_entry)
        re_s_tp = re_s_entry - f28 * 3
        re_s_tp_18h = re_s_entry - f28 * 1.75      # E39: CROSS -> Entry + 18h
    else:
        re_s_sl = buy_at
        # E50: NORMAL DAY SL ('1 HR'!E16)
        re_s_sl_normal = e16_sell_sl_normal
        e28 = abs(re_s_sl - re_s_entry)
        re_s_tp = re_s_entry - e28 * 3
        re_s_tp_18h = re_s_entry - e28 * 2.5       # E43: NOT CROSS -> Pickup + 18h

    return {
        "fresh": {
            "b_stat": f_b_stat,
            "b_entry": f_b_entry,
            "b_sl": f_b_sl,
            "b_tp": f_b_tp,
            "b_tsl": f_b_tsl,
            "s_stat": f_s_stat,
            "s_entry": f_s_entry,
            "s_sl": f_s_sl,
            "s_tp": f_s_tp,
            "s_tsl": f_s_tsl,
        },
        "recalc": {
            "b_stat": f_b_stat,
            "b_touch": ghb_b_touch,
            "b_entry": re_b_entry,
            "b_sl": re_b_sl,
            "b_sl_normal": re_b_sl_normal,
            "b_tp": re_b_tp,
            "b_tp_18h": re_b_tp_18h,
            "s_stat": f_s_stat,
            "s_touch": ghb_s_touch,
            "s_entry": re_s_entry,
            "s_sl": re_s_sl,
            "s_sl_normal": re_s_sl_normal,
            "s_tp": re_s_tp,
            "s_tp_18h": re_s_tp_18h,
        },
    }
