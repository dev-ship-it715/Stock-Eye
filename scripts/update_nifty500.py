import json
import os
from datetime import datetime, timezone, timedelta
from io import StringIO
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
NIFTY500_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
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


def fetch_nifty500_list():
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(NIFTY500_CSV_URL, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        rows = []
        for _, r in df.iterrows():
            sym = str(r.get("Symbol", "")).strip()
            if sym and sym != "nan":
                rows.append((
                    sym,
                    str(r.get("Company Name", sym)).strip(),
                    str(r.get("Industry", "Other")).strip(),
                ))
        if len(rows) >= 50:
            return rows
    except Exception as exc:
        print(f"Could not fetch Nifty 500 CSV ({exc}), using fallback list.")
    return FALLBACK_SYMBOLS


def resample_ohlc(df, rule, fmt, limit):
    if rule:
        res = df.resample(rule).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
        }).dropna()
    else:
        res = df[["Open", "High", "Low", "Close"]].dropna()

    res = res.tail(limit)
    out = []
    for idx, row in res.iterrows():
        out.append([
            idx.strftime(fmt),
            round(float(row["Open"]), 2),
            round(float(row["High"]), 2),
            round(float(row["Low"]), 2),
            round(float(row["Close"]), 2),
        ])
    return out


def main():
    constituents = fetch_nifty500_list()
    print(f"Scanning {len(constituents)} NSE symbols...")
    stocks_out = []

    batch_size = 25
    for i in range(0, len(constituents), batch_size):
        batch = constituents[i : i + batch_size]
        tickers = [f"{sym}.NS" for sym, _, _ in batch]
        try:
            data = yf.download(
                tickers,
                period="15y",
                interval="1d",
                group_by="ticker",
                progress=False,
                threads=True,
                auto_adjust=True,
            )
        except Exception as exc:
            print(f"Batch {i} failed: {exc}")
            continue

        for sym, name, sector in batch:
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
                vol = int(df["Volume"].iloc[-1]) if "Volume" in df else 0
                vol_str = f"{vol / 1e6:.2f}M" if vol >= 1e6 else f"{vol / 1e3:.0f}K"

                ohlc = {
                    "daily": resample_ohlc(df, None, "%m-%d", 120),
                    "weekly": resample_ohlc(df, "W-FRI", "%y-%m-%d", 52),
                    "monthly": resample_ohlc(df, "ME", "%Y-%m", 48),
                    "quarterly": resample_ohlc(df, "QE", "%Y-%m", 40),
                    "half_yearly": resample_ohlc(df, "2QE", "%Y-%m", 24),
                    "yearly": resample_ohlc(df, "YE", "%Y", 15),
                }

                stocks_out.append({
                    "symbol": sym,
                    "name": name,
                    "sector": sector,
                    "price": price,
                    "prevClose": prev_close,
                    "high52": high52,
                    "low52": low52,
                    "pe": 0,
                    "volume": vol_str,
                    "ohlc": ohlc,
                })
            except Exception as exc:
                print(f"Skipping {sym}: {exc}")

    os.makedirs("data", exist_ok=True)
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    with open("data/stocks.json", "w") as f:
        json.dump({"updatedAt": now_ist, "stocks": stocks_out}, f)
    print(f"Saved {len(stocks_out)} stocks to data/stocks.json at {now_ist}")


if __name__ == "__main__":
    main()
