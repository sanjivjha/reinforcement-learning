"""Download the Open Power System Data hourly time series and save the small extract used in the book.

Run once:  python code/get_data.py   (about 130 MB download, under a minute)

Source: Open Power System Data. 2020. Data Package Time series. Version 2020-10-06.
https://doi.org/10.25832/time_series/2020-10-06. (Primary data from various sources, for a complete list see URL.)
The price column originates from the ENTSO-E Transparency Platform. The package states no license for it,
so this script downloads the data from Open Power System Data instead of the book shipping a copy.
Extract: bidding zone DE_LU (Germany-Luxembourg), day-ahead price in EUR/MWh, hourly,
on a fixed CET clock (UTC+1 all year, no daylight-saving shift), so every day has exactly 24 hours.
  data/de_lu_2019.csv      1 Jan 2019 00:00 to 31 Dec 2019 23:00 CET, 8,760 rows (the book's year)
  data/de_lu_2020_q1q3.csv 1 Jan 2020 to 30 Sep 2020 23:00 CET (the package ends there): held-out test period
Columns: cet_time, price, load_mw, solar_mw, wind_mw (German load, solar and wind, ENTSO-E actuals).
"""
import os
import hashlib
import urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
os.makedirs(RAW, exist_ok=True)
URL = ("https://data.open-power-system-data.org/time_series/2020-10-06/"
       "time_series_60min_singleindex.csv")
RAWFILE = os.path.join(RAW, "ts60.csv")

if not os.path.exists(RAWFILE):
    print("downloading", URL)
    urllib.request.urlretrieve(URL, RAWFILE)
h = hashlib.sha256(open(RAWFILE, "rb").read()).hexdigest()
print("raw file", os.path.getsize(RAWFILE), "bytes, sha256", h[:16])

cols = {"DE_LU_price_day_ahead": "price", "DE_load_actual_entsoe_transparency": "load_mw",
        "DE_solar_generation_actual": "solar_mw", "DE_wind_generation_actual": "wind_mw"}
df = pd.read_csv(RAWFILE, usecols=["utc_timestamp"] + list(cols), parse_dates=["utc_timestamp"])
df = df.rename(columns=cols)
df["cet_time"] = df.utc_timestamp.dt.tz_convert(None) + pd.Timedelta(hours=1)
df = df[["cet_time"] + list(cols.values())]

for name, lo, hi in (("de_lu_2019.csv", "2019-01-01", "2020-01-01"),
                     ("de_lu_2020_q1q3.csv", "2020-01-01", "2020-10-01")):
    d = df[(df.cet_time >= lo) & (df.cet_time < hi)].copy().reset_index(drop=True)
    gaps = d[d.price.isna()].cet_time.tolist()
    print(name, "rows", len(d), "| missing prices", len(gaps), [str(g) for g in gaps])
    d[list(cols.values())] = d[list(cols.values())].interpolate(limit_direction="both")
    assert len(d) % 24 == 0 and d.price.notna().all()
    d.to_csv(os.path.join(DATA, name), index=False, float_format="%.2f")
    print(f"  saved {name}: {len(d)//24} days, price mean {d.price.mean():.2f}, "
          f"min {d.price.min():.2f}, max {d.price.max():.2f} EUR/MWh, negative hours {(d.price < 0).sum()}")
