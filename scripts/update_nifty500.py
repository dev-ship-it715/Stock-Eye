import json
import os
from datetime import datetime, timezone, timedelta
from io import StringIO
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
NIFTY500_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
MICROCAP250_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_niftymicrocap250_list.csv"
FALLBACK_SYMBOLS = [
    ("RELIANCE", "Reliance Industries Ltd", "Energy"),
    ("TCS", "Tata Consultancy Services Ltd", "IT"),
    ("HDFCBANK", "HDFC Bank Ltd", "Banking"),
    ("ICICIBANK", "ICICI Bank Ltd", "Banking"),
    ("INFY", "Infosys Ltd", "IT"),
    ("SBIN", "State Bank of India", "Banking"),
    ("BHARTIARTL", "Bharti Airtel Ltd", "Telecom"),
    ("ITC", "ITC Ltd", "FMCG"),
    ("LT", "Larsen & Toubro Ltd", "Infrastructure"),
    ("BAJFINANCE", "Bajaj Finance Ltd", "Financial Services"),
    ("MARUTI", "Maruti Suzuki India Ltd", "Auto"),
    ("M&M", "Mahindra & Mahindra Ltd", "Auto"),
    ("HAL", "Hindustan Aeronautics Ltd", "Defence"),
]


def _fetch_csv_symbols(url, universe_tag):
    headers = {"User-Agent": "Mozilla/5.0"}
    rows = []
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        for _, r in df.iterrows():
            sym = str(r.get("Symbol", "")).strip()
            if sym and sym != "nan":
                rows.append((
                    sym,
                    str(r.get("Company Name", sym)).strip(),
                    str(r.get("Industry", "Other")).strip(),
                    universe_tag,
                ))
    except Exception as exc:
        print(f"Could not fetch CSV {url} ({exc})")
    return rows


def fetch_nifty500_list():
    n500 = _fetch_csv_symbols(NIFTY500_CSV_URL, "nifty500")
    if len(n500) < 50:
        n500 = [(s, n, sec, "nifty500") for s, n, sec in FALLBACK_SYMBOLS]
    seen = {r[0] for r in n500}
    micro = [r for r in _fetch_csv_symbols(MICROCAP250_CSV_URL, "microcap250") if r[0] not in seen]
    print(f"Loaded {len(n500)} Nifty 500 + {len(micro)} Microcap 250 symbols.")
    return n500 + micro


def resample_ohlc(df, rule, fmt, limit):
    has_vol = "Volume" in df.columns
    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if has_vol else [])
    if rule == "HALF_YEAR":
        clean = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
        hy_key = clean.index.map(lambda d: f"{d.year}-{'06' if d.month <= 6 else '12'}")
        agg_map = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if has_vol:
            agg_map["Volume"] = "sum"
        grouped = clean.groupby(hy_key, sort=True).agg(agg_map).tail(limit)
        return [
            [lbl, round(float(r["Open"]), 2), round(float(r["High"]), 2), round(float(r["Low"]), 2), round(float(r["Close"]), 2), int(r["Volume"]) if has_vol else 0]
            for lbl, r in grouped.iterrows()
        ]
    if rule:
        agg_map = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if has_vol:
            agg_map["Volume"] = "sum"
        res = df.resample(rule).agg(agg_map).dropna(subset=["Open", "High", "Low", "Close"])
    else:
        res = df[cols].dropna(subset=["Open", "High", "Low", "Close"])

    res = res.tail(limit)
    out = []
    for idx, row in res.iterrows():
        out.append([
            idx.strftime(fmt),
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]), 2),
            round(float(row["Close"]), 2),
            int(row["Volume"]) if has_vol and pd.notna(row["Volume"]) else 0,
        ])
    return out


def _candle_metrics(c):
    _, o, h, l, cl = c[:5]
    rng = max(0.01, h - l)
    body = abs(cl - o)
    return rng, body, body / rng


def _is_last_unclosed(candles, tf):
    if not candles:
        return False
    last_label = str(candles[-1][0])
    now = datetime.now(IST)
    if tf == "daily":
        today_str = now.strftime("%m-%d")
        if last_label == today_str and (now.hour < 15 or (now.hour == 15 and now.minute < 30)):
            return True
    if tf == "monthly":
        return last_label == now.strftime("%Y-%m") and now.day < 28
    if tf == "weekly":
        try:
            parts = [int(x) for x in last_label.split("-")]
            if len(parts) == 3:
                fri = (2000 + parts[0]) * 10000 + parts[1] * 100 + parts[2]
                today = now.year * 10000 + now.month * 100 + now.day
                return fri > today
        except Exception:
            pass
    return False


def find_alert_for_stock(stock, tf):
    candles = stock["ohlc"].get(tf, [])
    n = len(candles)
    if n < 6:
        return None
    closed_n = n - 1 if _is_last_unclosed(candles, tf) else n
    cmp = stock["price"]

    cfg = {
        "daily":   {"leg_out": 2, "min_out_body": 0.80, "min_pct": 15.0, "app_pct": 2.5, "max_risk": 10},
        "weekly":  {"leg_out": 1, "min_out_body": 0.80, "min_pct": 15.0, "app_pct": 4.0, "max_risk": 14},
        "monthly": {"leg_out": 1, "min_out_body": 0.80, "min_pct": 15.0, "app_pct": 6.0, "max_risk": 18},
    }[tf]

    leg_out_cnt = cfg["leg_out"]
    best = None
    for i in range(1, closed_n - 1 - leg_out_cnt + 1):
        _, lo_o, lo_h, lo_l, lo_c = candles[i - 1][:5]
        _, _, leg_in_ratio = _candle_metrics(candles[i - 1])
        if leg_in_ratio < 0.30:
            continue

        for base_len in (1, 2):  # Dev mode: max 2 base candles
            b_end = i + base_len - 1
            out_start = b_end + 1
            out_end = out_start + leg_out_cnt - 1
            if out_end >= closed_n:
                break

            base = candles[i : b_end + 1]
            if not all(_candle_metrics(b)[2] <= 0.52 for b in base):
                continue

            avg_base_rng = sum(max(0.01, b[2] - b[3]) for b in base) / len(base)
            avg_base_body = sum(abs(b[4] - b[1]) for b in base) / len(base)
            base_hi = max(b[2] for b in base)
            base_lo = min(b[3] for b in base)

            outs = candles[out_start : out_end + 1]
            first_dir = outs[0][4] > outs[0][1]
            ok = True
            has_expl = False
            for oc in outs:
                _, body, ratio = _candle_metrics(oc)
                pct = (body / max(1.0, oc[1])) * 100.0
                req = 0.60 if leg_out_cnt == 2 else cfg["min_out_body"]
                if (oc[4] > oc[1]) != first_dir or ratio < req or pct < cfg["min_pct"] * 0.45:
                    ok = False
                    break
                if ratio >= cfg["min_out_body"]:
                    has_expl = True
            if not ok or not has_expl:
                continue

            total_out_body = sum(abs(oc[4] - oc[1]) for oc in outs)
            if total_out_body < avg_base_rng * 1.1 or total_out_body < avg_base_body * 2.0:
                continue

            last_out_close = outs[-1][4]
            if first_dir and last_out_close <= base_hi:
                continue
            if not first_dir and last_out_close >= base_lo:
                continue

            is_demand = first_dir
            if is_demand:
                prox = round(max(max(b[1], b[4]) for b in base), 2)
                dist = round(min(b[3] for b in base), 2)
            else:
                prox = round(min(min(b[1], b[4]) for b in base), 2)
                dist = round(max(b[2] for b in base), 2)

            risk = abs(prox - dist)
            if risk <= 0 or (risk / max(1.0, cmp)) * 100.0 > cfg["max_risk"]:
                continue

            move = (last_out_close - prox) if is_demand else (prox - last_out_close)
            if move < risk * 0.9:
                continue

            violated = False
            tests = 0
            for k in range(out_end + 1, n):
                fc = candles[k]
                if is_demand:
                    if fc[4] < dist:
                        violated = True
                        break
                    if fc[3] <= prox:
                        tests += 1
                else:
                    if fc[4] > dist:
                        violated = True
                        break
                    if fc[2] >= prox:
                        tests += 1
            if violated or tests > 0:
                continue

            if is_demand and cmp < dist:
                continue
            if not is_demand and cmp > dist:
                continue

            dist_pct = ((cmp - prox) / cmp * 100.0) if is_demand else ((prox - cmp) / cmp * 100.0)
            if (is_demand and dist <= cmp <= prox) or (not is_demand and prox <= cmp <= dist):
                status = "IN ZONE"
            elif abs(dist_pct) <= cfg["app_pct"]:
                status = "APPROACHING"
            else:
                continue

            best = {
                "symbol": stock["symbol"],
                "tf": tf[0].upper(),
                "type": "DEMAND" if is_demand else "SUPPLY",
                "status": status,
                "cmp": cmp,
                "prox": prox,
                "dist": dist,
                "fresh": "Fresh" if tests == 0 else "1x",
            }
    return best


def send_telegram_alerts(stocks_out, now_ist):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram secrets not configured, skipping alert.")
        return

    hits = []
    for st in stocks_out:
        for tf in ("monthly", "weekly", "daily"):
            res = find_alert_for_stock(st, tf)
            if res:
                hits.append(res)
                break

    # Prioritize IN ZONE first, then Fresh
    hits.sort(key=lambda x: (0 if x["status"] == "IN ZONE" else 1, 0 if x["fresh"] == "Fresh" else 1))
    top = hits[:18]

    if not top:
        msg = f"Stock Eye Scan ({now_ist})\nNo Nifty 500 stocks currently In Zone or Approaching (D/W/M)."
    else:
        lines = [f"Stock Eye A+ Shandar Alert ({now_ist})", f"Found {len(hits)} setups (Top {len(top)}):", ""]
        for h in top:
            icon = "🟢" if h["type"] == "DEMAND" else "🔴"
            lines.append(
                f"{icon} {h['symbol']} [{h['tf']} · {h['status']} · {h['fresh']}]\n"
                f"   CMP: ₹{h['cmp']} | Entry: ₹{h['prox']} | SL: ₹{h['dist']}"
            )
        lines.append("\nOpen: https://dev-ship-it715.github.io/Stock-Eye/")
        msg = "\n".join(lines)

    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "disable_web_page_preview": True},
            timeout=15,
        )
        print("Telegram alert status:", resp.status_code)
    except Exception as exc:
        print(f"Telegram alert failed: {exc}")


def fetch_indices_status():
    index_defs = [
        ("NIFTY 50", ["^NSEI"], "NSE:NIFTY"),
        ("BANK NIFTY", ["^NSEBANK"], "NSE:BANKNIFTY"),
        ("SENSEX", ["^BSESN"], "BSE:SENSEX"),
        ("BANKEX", ["BSE-BANK.BO", "^BSEBANK"], "BSE:BANKEX"),
        ("NIFTY 500", ["^CRSLDX", "^CNX500"], "NSE:CNX500"),
        ("FINNIFTY", ["NIFTY_FIN_SERVICE.NS", "^CNXFIN"], "NSE:CNXFINANCE"),
        ("NIFTY NEXT 50", ["^NSMIDCP"], "NSE:NIFTYJR"),
        ("NIFTY 100", ["^CNX100"], "NSE:CNX100"),
        ("NIFTY 200", ["^CNX200"], "NSE:CNX200"),
        ("NIFTY MIDCAP 50", ["^NSEMDCP50"], "NSE:NIFTYMIDCAP50"),
        ("NIFTY MIDCAP 100", ["NIFTY_MIDCAP_100.NS"], "NSE:CNXMIDCAP"),
        ("NIFTY SMALLCAP 100", ["^CNXSC"], "NSE:CNXSMALLCAP"),
        ("NIFTY MICROCAP 250", ["NIFTY_MICROCAP250.NS"], "NSE:NIFTY_MICROCAP250"),
        ("NIFTY IT", ["^CNXIT"], "NSE:CNXIT"),
        ("NIFTY AUTO", ["^CNXAUTO"], "NSE:CNXAUTO"),
        ("NIFTY PHARMA", ["^CNXPHARMA"], "NSE:CNXPHARMA"),
        ("NIFTY FMCG", ["^CNXFMCG"], "NSE:CNXFMCG"),
        ("NIFTY METAL", ["^CNXMETAL"], "NSE:CNXMETAL"),
        ("NIFTY PSU BANK", ["^CNXPSUBANK"], "NSE:CNXPSUBANK"),
        ("NIFTY REALTY", ["^CNXREALTY"], "NSE:CNXREALTY"),
        ("NIFTY MEDIA", ["^CNXMEDIA"], "NSE:CNXMEDIA"),
        ("NIFTY ENERGY", ["^CNXENERGY"], "NSE:CNXENERGY"),
        ("NIFTY INFRA", ["^CNXINFRA"], "NSE:CNXINFRA"),
        ("NIFTY HEALTHCARE", ["NIFTY_HEALTHCARE.NS"], "NSE:CNXHEALTHCARE"),
        ("INDIA VIX", ["^INDIAVIX"], "NSE:INDIAVIX"),
    ]
    results = []
    index_stocks = []
    for name, tickers, tv_sym in index_defs:
        for t in tickers:
            try:
                idx = pd.DataFrame()
                for p_try in ("10y", "5y", "1y", "6mo", "5d"):
                    try:
                        cand = yf.Ticker(t).history(period=p_try, interval="1d", auto_adjust=True)
                        if cand is not None and not cand.empty:
                            idx = cand
                            break
                    except Exception:
                        continue
                idx = idx.dropna(subset=["Open", "High", "Low", "Close"])
                if len(idx) >= 2:
                    closes = idx["Close"].astype(float)
                    if isinstance(closes, pd.DataFrame):
                        closes = closes.iloc[:, 0]
                    price = round(float(closes.iloc[-1]), 2)
                    prev = round(float(closes.iloc[-2]), 2)
                    ema20 = round(float(closes.ewm(span=min(20, len(closes)), adjust=False).mean().iloc[-1]), 2)
                    trend = "Bullish" if price >= ema20 else "Bearish"
                    results.append({
                        "name": name,
                        "price": price,
                        "prevClose": prev,
                        "ema20": ema20,
                        "trend": trend,
                        "tv": tv_sym,
                    })
                    last_252 = idx.tail(252)
                    ohlc = {
                        "daily": resample_ohlc(idx, None, "%m-%d", 120),
                        "weekly": resample_ohlc(idx, "W-FRI", "%y-%m-%d", 52),
                        "monthly": resample_ohlc(idx, "ME", "%Y-%m", 48),
                        "quarterly": resample_ohlc(idx, "QE", "%Y-%m", 40),
                        "half_yearly": resample_ohlc(idx, "HALF_YEAR", "%Y-%m", 24),
                        "yearly": resample_ohlc(idx, "YE", "%Y", 25),
                    }
                    index_stocks.append({
                        "symbol": name,
                        "name": f"{name} Index",
                        "sector": "Index",
                        "tv": tv_sym,
                        "price": price,
                        "prevClose": prev,
                        "high52": round(float(last_252["High"].max()), 2),
                        "low52": round(float(last_252["Low"].min()), 2),
                        "pe": 0,
                        "volume": "Index",
                        "ohlc": ohlc,
                    })
                    break
            except Exception as exc:
                print(f"Could not fetch {name} ({t}): {exc}")
    return results, index_stocks


def main():
    constituents = fetch_nifty500_list()
    print(f"Scanning {len(constituents)} NSE symbols...")
    stocks_out = []

    batch_size = 25
    for i in range(0, len(constituents), batch_size):
        batch = constituents[i : i + batch_size]
        tickers = [f"{sym}.NS" for sym, _, _, _ in batch]
        try:
            data = yf.download(
                tickers,
                period="max",
                interval="1d",
                group_by="ticker",
                progress=False,
                threads=True,
                auto_adjust=True,
            )
        except Exception as exc:
            print(f"Batch {i} failed: {exc}")
            continue

        for sym, name, sector, universe in batch:
            t_key = f"{sym}.NS"
            try:
                df = data[t_key] if len(batch) > 1 else data
                df = df.dropna(subset=["Open", "High", "Low", "Close"])
                if len(df) < 20:
                    continue

                closes = df["Close"].astype(float)
                price = round(float(closes.iloc[-1]), 2)
                prev_close = round(float(closes.iloc[-2]), 2)
                last_252 = df.tail(252)
                high52 = round(float(last_252["High"].max()), 2)
                low52 = round(float(last_252["Low"].min()), 2)
                ema200 = round(float(closes.ewm(span=200, adjust=False).mean().iloc[-1]), 2) if len(closes) >= 50 else 0
                vol = int(df["Volume"].iloc[-1]) if "Volume" in df else 0
                vol_str = f"{vol / 1e6:.2f}M" if vol >= 1e6 else f"{vol / 1e3:.0f}K"

                ohlc = {
                    "daily": resample_ohlc(df, None, "%m-%d", 120),
                    "weekly": resample_ohlc(df, "W-FRI", "%y-%m-%d", 52),
                    "monthly": resample_ohlc(df, "ME", "%Y-%m", 48),
                    "quarterly": resample_ohlc(df, "QE", "%Y-%m", 40),
                    "half_yearly": resample_ohlc(df, "HALF_YEAR", "%Y-%m", 24),
                    "yearly": resample_ohlc(df, "YE", "%Y", 25),
                }

                stocks_out.append({
                    "symbol": sym,
                    "name": name,
                    "sector": sector,
                    "universe": universe,
                    "price": price,
                    "prevClose": prev_close,
                    "high52": high52,
                    "low52": low52,
                    "pe": 0,
                    "ema200": ema200,
                    "volume": vol_str,
                    "ohlc": ohlc,
                })
            except Exception as exc:
                print(f"Skipping {sym}: {exc}")

    os.makedirs("data", exist_ok=True)
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    with open("data/stocks.json", "w") as f:
        indices, index_stocks = fetch_indices_status()
        nifty50 = indices[0] if indices else None
        json.dump({"updatedAt": now_ist, "nifty50": nifty50, "indices": indices, "indexStocks": index_stocks, "stocks": stocks_out}, f)
    print(f"Saved {len(stocks_out)} stocks to data/stocks.json at {now_ist}")
    send_telegram_alerts(stocks_out, now_ist)


if __name__ == "__main__":
    main()
