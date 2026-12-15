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


def _compute_zone_score(tests, base_len, max_out_ratio, cmp_price, ema200, is_demand):
    score = 50
    score += 20 if tests == 0 else 10
    score += 10 if base_len == 1 else 5
    if max_out_ratio >= 0.88:
        score += 10
    if ema200 and ((is_demand and cmp_price > ema200) or (not is_demand and cmp_price < ema200)):
        score += 10
    grade = "A+" if score >= 85 else ("A" if score >= 75 else "B")
    return score, grade


def find_zones_for_stock(stock, tf):
    candles = stock["ohlc"].get(tf, [])
    n = len(candles)
    if n < 6:
        return None
    closed_n = n - 1 if _is_last_unclosed(candles, tf) else n
    cmp = stock["price"]
    ema200 = stock.get("ema200", 0)

    # Synced with Website rules (2.5% approaching across D/W/M, tight risk caps)
    cfg = {
        "daily":   {"leg_out": 2, "min_out_body": 0.80, "min_pct": 15.0, "app_pct": 2.5, "max_risk": 10},
        "weekly":  {"leg_out": 1, "min_out_body": 0.80, "min_pct": 15.0, "app_pct": 2.5, "max_risk": 14},
        "monthly": {"leg_out": 1, "min_out_body": 0.80, "min_pct": 15.0, "app_pct": 2.5, "max_risk": 18},
    }[tf]

    leg_out_cnt = cfg["leg_out"]
    best = None
    for i in range(1, closed_n - 1 - leg_out_cnt + 1):
        _, _, leg_in_ratio = _candle_metrics(candles[i - 1])
        if leg_in_ratio < 0.30:
            continue

        for base_len in (1, 2):  # Max 2 base candles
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
            max_out_ratio = 0.0
            for oc in outs:
                _, body, ratio = _candle_metrics(oc)
                max_out_ratio = max(max_out_ratio, ratio)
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
            risk_pct = round((risk / max(1.0, cmp)) * 100.0, 2)
            if risk <= 0 or risk_pct > cfg["max_risk"]:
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
            if violated or tests > 1:  # Allow Fresh (0) and 1x tested
                continue

            if is_demand and cmp < dist:
                continue
            if not is_demand and cmp > dist:
                continue

            dist_pct = round(((cmp - prox) / cmp * 100.0) if is_demand else ((prox - cmp) / cmp * 100.0), 2)
            if (is_demand and dist <= cmp <= prox) or (not is_demand and prox <= cmp <= dist):
                status = "IN ZONE"
            elif abs(dist_pct) <= cfg["app_pct"]:
                status = "APPROACHING"
            else:
                continue

            score, grade = _compute_zone_score(tests, base_len, max_out_ratio, cmp, ema200, is_demand)
            best = {
                "symbol": stock["symbol"],
                "sector": stock.get("sector", "Other"),
                "universe": stock.get("universe", "nifty500"),
                "tf": tf[0].upper(),
                "type": "DEMAND" if is_demand else "SUPPLY",
                "status": status,
                "cmp": cmp,
                "prox": prox,
                "dist": dist,
                "distPct": dist_pct,
                "riskPct": risk_pct,
                "tests": tests,
                "fresh": "Fresh" if tests == 0 else "1x",
                "score": score,
                "grade": grade,
            }
    return best


def build_synced_alerts_and_lifecycle(stocks_out, now_dt):
    price_map = {s["symbol"]: s["price"] for s in stocks_out}

    # Load previous state for Bounced / Violated lifecycle tracking
    prev_alerts = []
    prev_bounced = []
    prev_violated = []
    if os.path.exists("data/stocks.json"):
        try:
            with open("data/stocks.json", "r") as f:
                old_data = json.load(f)
                prev_alerts = old_data.get("alerts", [])
                prev_bounced = old_data.get("bouncedZones", [])
                prev_violated = old_data.get("violatedZones", [])
        except Exception as exc:
            print(f"Could not read previous data/stocks.json: {exc}")

    # Evaluate current active alerts across M/W/D + MTF confluence
    hits = []
    for st in stocks_out:
        tf_matches = []
        for tf in ("monthly", "weekly", "daily"):
            res = find_zones_for_stock(st, tf)
            if res:
                tf_matches.append(res)
        if tf_matches:
            primary = tf_matches[0]
            primary["mtfCount"] = len(tf_matches)
            primary["tfs"] = [m["tf"] for m in tf_matches]
            if len(tf_matches) >= 2:
                primary["score"] = min(100, primary["score"] + 10)
                if primary["score"] >= 85:
                    primary["grade"] = "A+"
            hits.append(primary)

    hits.sort(key=lambda x: (
        0 if x["status"] == "IN ZONE" else 1,
        -x["score"],
        abs(x["distPct"]),
    ))

    # Track Bounced & Violated zones from previous scan
    today_str = now_dt.strftime("%Y-%m-%d %H:%M")
    cutoff_7d = (now_dt - timedelta(days=7)).strftime("%Y-%m-%d")

    bounced_map = {b["symbol"] + "_" + b["tf"]: b for b in prev_bounced if b.get("date", "") >= cutoff_7d}
    violated_map = {v["symbol"] + "_" + v["tf"]: v for v in prev_violated if v.get("date", "") >= cutoff_7d}

    for pa in prev_alerts:
        sym = pa["symbol"]
        key = f"{sym}_{pa['tf']}"
        cmp = price_map.get(sym)
        if cmp is None:
            continue
        is_demand = pa["type"] == "DEMAND"
        prox, dist = pa["prox"], pa["dist"]

        # Check Violation
        if (is_demand and cmp < dist) or (not is_demand and cmp > dist):
            violated_map[key] = {
                "symbol": sym,
                "tf": pa["tf"],
                "type": pa["type"],
                "prox": prox,
                "dist": dist,
                "cmp": cmp,
                "date": today_str,
            }
        # Check Bounce (was IN ZONE and moved >= 2% away in favorable direction)
        elif pa["status"] == "IN ZONE":
            move_pct = ((cmp - prox) / prox * 100.0) if is_demand else ((prox - cmp) / prox * 100.0)
            if move_pct >= 2.0:
                bounced_map[key] = {
                    "symbol": sym,
                    "tf": pa["tf"],
                    "type": pa["type"],
                    "entry": prox,
                    "cmp": cmp,
                    "bouncePct": round(move_pct, 2),
                    "date": today_str,
                }

    return hits, list(bounced_map.values())[-30:], list(violated_map.values())[-30:]


def send_telegram_alerts(hits, now_dt, now_ist_str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram secrets not configured, skipping alert.")
        return

    # 8:45 AM IST Pre-Market Morning Brief (08:40 to 09:05 IST)
    is_morning_brief = (now_dt.hour == 8 and now_dt.minute >= 40) or (now_dt.hour == 9 and now_dt.minute <= 5)

    if is_morning_brief:
        near_1pct = [h for h in hits if abs(h["distPct"]) <= 1.0 or h["status"] == "IN ZONE"]
        mtf_aplus = [h for h in hits if h.get("mtfCount", 1) >= 2 and h.get("grade") == "A+"]

        lines = [
            f"🌅 Stock-Eye Pre-Market Brief ({now_dt.strftime('%d %b %Y')})",
            f"Total Active Setups: {len(hits)}",
            "",
            f"🎯 Immediate Zone / Within 1% ({len(near_1pct)}):",
        ]
        for h in near_1pct[:12]:
            icon = "🟢" if h["type"] == "DEMAND" else "🔴"
            lines.append(f"{icon} {h['symbol']} [{h['tf']}·{h['grade']}({h['score']})] CMP ₹{h['cmp']} | Entry ₹{h['prox']}")
        if not near_1pct:
            lines.append("None")

        lines.append("")
        lines.append(f"🔥 A+ MTF Confluence ({len(mtf_aplus)}):")
        for h in mtf_aplus[:10]:
            tfs_str = "+".join(h.get("tfs", [h["tf"]]))
            lines.append(f"⭐ {h['symbol']} [{tfs_str} · {h['fresh']}] Entry ₹{h['prox']} | SL ₹{h['dist']}")
        if not mtf_aplus:
            lines.append("None")

        lines.append("\n🔗 Live Dashboard: https://dev-ship-it715.github.io/Stock-Eye/")
        msg = "\n".join(lines)
    else:
        top = hits[:18]
        if not top:
            msg = f"Stock Eye Scan ({now_ist_str})\nNo Nifty 500/Microcap 250 stocks In Zone or Approaching (2.5% D/W/M)."
        else:
            lines = [f"Stock Eye A+ Alert ({now_ist_str})", f"Found {len(hits)} setups (Top {len(top)}):", ""]
            for h in top:
                icon = "🟢" if h["type"] == "DEMAND" else "🔴"
                mtf_tag = f"·{'+'.join(h['tfs'])}" if h.get("mtfCount", 1) >= 2 else ""
                lines.append(
                    f"{icon} {h['symbol']} [{h['tf']}{mtf_tag} · {h['status']} · {h['fresh']} · {h['grade']}({h['score']})]\n"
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
        ("NIFTY 500", ["^CRSLDX"], "NSE:CNX500"),
        ("NIFTY MICROCAP 250", ["NIFTY_MICROCAP250.NS"], "NSE:NIFTY_MICROCAP250"),
    ]
    results = []
    index_stocks = []
    for name, tickers, tv_sym in index_defs:
        for t in tickers:
            try:
                idx = yf.Ticker(t).history(period="25y", interval="1d", auto_adjust=True)
                if idx is None or idx.empty:
                    idx = yf.Ticker(t).history(period="5y", interval="1d", auto_adjust=True)
                if idx is None or idx.empty:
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

    batch_size = 75
    for i in range(0, len(constituents), batch_size):
        batch = constituents[i : i + batch_size]
        tickers = [f"{sym}.NS" for sym, _, _, _ in batch]
        try:
            data = yf.download(
                tickers,
                period="25y",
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
    now_dt = datetime.now(IST)
    now_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")

    hits, bounced_zones, violated_zones = build_synced_alerts_and_lifecycle(stocks_out, now_dt)
    indices, index_stocks = fetch_indices_status()
    nifty50 = indices[0] if indices else None

    with open("data/stocks.json", "w") as f:
        json.dump({
            "updatedAt": now_ist,
            "nifty50": nifty50,
            "indices": indices,
            "indexStocks": index_stocks,
            "alerts": hits,
            "bouncedZones": bounced_zones,
            "violatedZones": violated_zones,
            "stocks": stocks_out,
        }, f)

    print(f"Saved {len(stocks_out)} stocks & {len(hits)} alerts to data/stocks.json at {now_ist}")
    send_telegram_alerts(hits, now_dt, now_ist)


if __name__ == "__main__":
    main()
