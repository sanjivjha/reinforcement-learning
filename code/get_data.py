"""Download the DE_LU day-ahead prices used in the book from SMARD and save two small CSV files.

Run once:  python code/get_data.py   (about 90 small requests, under a minute)

Source: Bundesnetzagentur | SMARD.de, "Großhandelspreise", day-ahead price for the
Germany-Luxembourg bidding zone (DE-LU), hourly resolution, EUR/MWh (SMARD series 4169).
SMARD publishes its data under CC BY 4.0 but says the licensing of wholesale prices is still
under review, so the book does not ship the prices: this script downloads them.

Extract, on a fixed CET clock (UTC+1 all year, no daylight-saving shift), so every day has 24 hours:
  data/de_lu_2024.csv      1 Jan 2024 00:00 to 31 Dec 2024 23:00 CET, 8,784 rows (training year, a leap year)
  data/de_lu_2023_dec.csv  25 to 31 Dec 2023, 168 rows: only the week of history that seeds the forecast of section 8.5
  data/de_lu_2025_q1q3.csv 1 Jan 2025 to 30 Sep 2025 23:00 CET, 6,552 rows: held-out test period.
                           It ends where the day-ahead auction still priced whole hours; from delivery
                           day 1 Oct 2025 it prices every 15 minutes. (On the fixed CET clock the last hour,
                           30 Sep 23:00 CET, is already the first hour of 1 Oct in local time; SMARD's hourly value
                           for it is the mean of its four quarter-hours.)
Columns: cet_time, price.
"""
import os
import json
import hashlib
import urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
os.makedirs(RAW, exist_ok=True)
BASE = "https://www.smard.de/app/chart_data/4169/DE-LU/"
START, END = pd.Timestamp("2024-01-01", tz="UTC") - pd.Timedelta(days=8), pd.Timestamp("2025-10-01", tz="UTC")


def get(url, cache):
    path = os.path.join(RAW, cache)
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=60) as r:
            open(path, "wb").write(r.read())
    return json.load(open(path))


index = get(BASE + "index_hour.json", "index_hour.json")["timestamps"]
weeks = [t for t in index if START.value // 10**6 <= t < END.value // 10**6]
rows = []
for t in weeks:
    rows += get(BASE + f"4169_DE-LU_hour_{t}.json", f"week_{t}.json")["series"]
h = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
print(f"downloaded {len(weeks)} weekly files from SMARD, {len(rows)} hourly rows, sha256 {h[:16]}")

df = pd.DataFrame(rows, columns=["ms", "price"]).drop_duplicates("ms")
df["cet_time"] = pd.to_datetime(df.ms, unit="ms") + pd.Timedelta(hours=1)
df = df.set_index("cet_time").sort_index()

for name, lo, hi in (("de_lu_2023_dec.csv", "2023-12-25", "2024-01-01"),
                     ("de_lu_2024.csv", "2024-01-01", "2025-01-01"),
                     ("de_lu_2025_q1q3.csv", "2025-01-01", "2025-10-01")):
    full = pd.date_range(lo, hi, freq="h", inclusive="left")
    d = df.reindex(full)[["price"]]
    gaps = d[d.price.isna()].index.tolist()
    print(name, "rows", len(d), "| missing prices", len(gaps), [str(g) for g in gaps])
    d["price"] = d.price.interpolate(limit_direction="both")
    assert len(d) % 24 == 0 and d.price.notna().all()
    d.index.name = "cet_time"
    d.reset_index().to_csv(os.path.join(DATA, name), index=False, float_format="%.2f")
    print(f"  saved {name}: {len(d)//24} days, price mean {d.price.mean():.2f}, median {d.price.median():.2f}, "
          f"min {d.price.min():.2f}, max {d.price.max():.2f} EUR/MWh, negative hours {(d.price < 0).sum()}")
