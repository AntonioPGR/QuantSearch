# Market Data Inventory Report

**Generated:** 2026-11-30  
**Schema (all files):** `Date,Close,High,Low,Open,Volume`  
**Total Datasets:** 76 CSV files (18 existing B3 + 20 next-top B3 + 19 top crypto daily + 19 top crypto hourly)

> [!NOTE]
> New datasets are stored in `_data/b3_top20/`, `_data/crypto_top20/`, and `_data/crypto_top20_1h/` because `TradingEnv::loadData()` in `src/environment/trading_env.cpp` loads all `*.csv` files directly inside `_data/` non-recursively and requires every file in `_data/` to share the exact same `Date` array.

---

## Binance Daily Candle Timing (`interval=1d`)

- **Reference timezone:** **UTC** (`00:00:00 UTC` open to `23:59:59.999 UTC` close).
- **Local conversion (BRT / UTC-3):** Each Binance daily bar opens at **21:00:00 BRT** of the previous local calendar day and closes at **20:59:59 BRT**.
- **Latest row (`2026-11-28`):** Because the download ran at ~22:15 BRT (`01:15 UTC` on 2026-11-28), the `2026-11-28` row represents the **currently open** UTC daily candle (opened at `21:00 BRT` on 2026-11-27).

---

## 1. Existing B3 Stocks (`_data/*.csv`)

- **Count:** 18 files
- **Source:** Yahoo Finance (`.SA`)
- **Date Range (aligned):** `2000-01-03` to `2026-08-14` (6,682 trading days each)

| Ticker | File | Rows | Start Date | End Date | Zero-Volume Rows |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `AXIA3` | `_data/AXIA3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 121 |
| `BBDC3` | `_data/BBDC3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 123 |
| `BRAP4` | `_data/BRAP4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 229 |
| `CMIG4` | `_data/CMIG4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 238 |
| `CPLE3` | `_data/CPLE3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 204 |
| `CSNA3` | `_data/CSNA3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 160 |
| `EMBJ3` | `_data/EMBJ3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 124 |
| `GGBR4` | `_data/GGBR4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 533 |
| `ISAE4` | `_data/ISAE4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 287 |
| `ITSA4` | `_data/ITSA4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 128 |
| `PETR3` | `_data/PETR3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 116 |
| `PETR4` | `_data/PETR4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 146 |
| `POMO4` | `_data/POMO4.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 196 |
| `SBSP3` | `_data/SBSP3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 174 |
| `USIM5` | `_data/USIM5.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 168 |
| `VALE3` | `_data/VALE3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 123 |
| `VIVT3` | `_data/VIVT3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 118 |
| `WEGE3` | `_data/WEGE3.csv` | 6,682 | 2000-01-03 | 2026-08-14 | 1,814 |

---

## 2. Next Top 20 B3 Stocks (`_data/b3_top20/*.csv`)

- **Count:** 20 files
- **Source:** Yahoo Finance (`.SA`, auto-adjusted daily OHLCV, `period="max"`)
- **End Date:** `2026-11-27`

| Ticker | File | Rows | Start Date | End Date | Zero-Volume Rows |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `ABEV3` | `_data/b3_top20/ABEV3.csv` | 6,751 | 2000-01-05 | 2026-11-27 | 242 |
| `B3SA3` | `_data/b3_top20/B3SA3.csv` | 4,736 | 2007-10-26 | 2026-11-27 | 34 |
| `BBAS3` | `_data/b3_top20/BBAS3.csv` | 6,753 | 2000-01-03 | 2026-11-27 | 122 |
| `BBDC4` | `_data/b3_top20/BBDC4.csv` | 4,697 | 2008-01-02 | 2026-11-27 | 457 |
| `BPAC11` | `_data/b3_top20/BPAC11.csv` | 2,430 | 2017-02-24 | 2026-11-27 | 29 |
| `ENGI11` | `_data/b3_top20/ENGI11.csv` | 4,240 | 2009-11-03 | 2026-11-27 | 825 |
| `EQTL3` | `_data/b3_top20/EQTL3.csv` | 4,633 | 2008-04-07 | 2026-11-27 | 39 |
| `ITUB4` | `_data/b3_top20/ITUB4.csv` | 6,500 | 2000-12-21 | 2026-11-27 | 110 |
| `LREN3` | `_data/b3_top20/LREN3.csv` | 6,752 | 2000-01-04 | 2026-11-27 | 1,518 |
| `PRIO3` | `_data/b3_top20/PRIO3.csv` | 3,999 | 2010-10-25 | 2026-11-27 | 48 |
| `RADL3` | `_data/b3_top20/RADL3.csv` | 6,750 | 2000-01-06 | 2026-11-27 | 1,887 |
| `RAIL3` | `_data/b3_top20/RAIL3.csv` | 2,901 | 2015-04-02 | 2026-11-27 | 17 |
| `RDOR3` | `_data/b3_top20/RDOR3.csv` | 1,482 | 2020-12-15 | 2026-11-27 | 0 |
| `RENT3` | `_data/b3_top20/RENT3.csv` | 5,354 | 2005-05-23 | 2026-11-27 | 40 |
| `SANB11` | `_data/b3_top20/SANB11.csv` | 4,257 | 2009-10-07 | 2026-11-27 | 36 |
| `SUZB3` | `_data/b3_top20/SUZB3.csv` | 5,555 | 2004-08-05 | 2026-11-27 | 3,310 |
| `TIMS3` | `_data/b3_top20/TIMS3.csv` | 5,321 | 2005-07-08 | 2026-11-27 | 180 |
| `TOTS3` | `_data/b3_top20/TOTS3.csv` | 5,152 | 2006-03-09 | 2026-11-27 | 32 |
| `UGPA3` | `_data/b3_top20/UGPA3.csv` | 5,986 | 2002-12-11 | 2026-11-27 | 2,170 |
| `VBBR3` | `_data/b3_top20/VBBR3.csv` | 2,165 | 2018-03-14 | 2026-11-27 | 0 |

---

## 3. Top Crypto Trading Pairs (`_data/crypto_top20/*.csv`)

- **Count:** 19 files (`TONUSDT` removed as requested)
- **Source:** Binance Spot Public API (`data-api.binance.vision/api/v3/klines`, `interval=1d`, UTC)
- **End Date:** `2026-11-28` UTC (0 missing calendar days across all pairs)

| Pair | File | Rows | Start Date | End Date | Zero-Volume Rows |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `ADAUSDT` | `_data/crypto_top20/ADAUSDT.csv` | 3,148 | 2018-04-17 | 2026-11-28 | 0 |
| `APTUSDT` | `_data/crypto_top20/APTUSDT.csv` | 1,502 | 2022-10-19 | 2026-11-28 | 0 |
| `AVAXUSDT` | `_data/crypto_top20/AVAXUSDT.csv` | 2,259 | 2020-09-22 | 2026-11-28 | 0 |
| `BCHUSDT` | `_data/crypto_top20/BCHUSDT.csv` | 2,558 | 2019-11-28 | 2026-11-28 | 0 |
| `BNBUSDT` | `_data/crypto_top20/BNBUSDT.csv` | 3,310 | 2017-11-06 | 2026-11-28 | 0 |
| `BTCUSDT` | `_data/crypto_top20/BTCUSDT.csv` | 3,391 | 2017-08-17 | 2026-11-28 | 0 |
| `DOGEUSDT` | `_data/crypto_top20/DOGEUSDT.csv` | 2,704 | 2019-07-05 | 2026-11-28 | 0 |
| `DOTUSDT` | `_data/crypto_top20/DOTUSDT.csv` | 2,294 | 2020-08-18 | 2026-11-28 | 0 |
| `ETHUSDT` | `_data/crypto_top20/ETHUSDT.csv` | 3,391 | 2017-08-17 | 2026-11-28 | 0 |
| `LINKUSDT` | `_data/crypto_top20/LINKUSDT.csv` | 2,874 | 2019-01-16 | 2026-11-28 | 0 |
| `LTCUSDT` | `_data/crypto_top20/LTCUSDT.csv` | 3,273 | 2017-12-13 | 2026-11-28 | 0 |
| `NEARUSDT` | `_data/crypto_top20/NEARUSDT.csv` | 2,237 | 2020-10-14 | 2026-11-28 | 0 |
| `PEPEUSDT` | `_data/crypto_top20/PEPEUSDT.csv` | 1,304 | 2023-05-05 | 2026-11-28 | 0 |
| `SHIBUSDT` | `_data/crypto_top20/SHIBUSDT.csv` | 2,029 | 2021-05-10 | 2026-11-28 | 0 |
| `SOLUSDT` | `_data/crypto_top20/SOLUSDT.csv` | 2,301 | 2020-08-11 | 2026-11-28 | 0 |
| `SUIUSDT` | `_data/crypto_top20/SUIUSDT.csv` | 1,306 | 2023-05-03 | 2026-11-28 | 0 |
| `TRXUSDT` | `_data/crypto_top20/TRXUSDT.csv` | 3,093 | 2018-06-11 | 2026-11-28 | 0 |
| `UNIUSDT` | `_data/crypto_top20/UNIUSDT.csv` | 2,264 | 2020-09-17 | 2026-11-28 | 0 |
| `XRPUSDT` | `_data/crypto_top20/XRPUSDT.csv` | 3,131 | 2018-05-04 | 2026-11-28 | 0 |

---

## 4. Top Crypto Trading Pairs — Hourly (`_data/crypto_top20_1h/*.csv`)

- **Count:** 19 files (`1,160,473` total hourly candles)
- **Source:** Binance Spot Public API (`data-api.binance.vision/api/v3/klines`, `interval=1h`, UTC)
- **End Timestamp:** `2026-11-30 16:00:00` UTC
- **Common Aligned Window (all 19 pairs):** `2023-05-05 18:00:00` to `2026-11-30 16:00:00` UTC (**31,319 hours** / ~3.57 years, 0 missing hours in the common window)
- **Note on pre-2023 gaps:** Earlier years (2017–2023) contain historical Binance exchange maintenance downtime windows (up to 128 hours total on 2017 listings like `BTCUSDT`/`ETHUSDT`).

| Pair | File | Rows (Hours) | Span (Years) | Start Timestamp (UTC) | End Timestamp (UTC) | Maintenance Gaps (hrs) | Zero-Volume Rows |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `ADAUSDT` | `_data/crypto_top20_1h/ADAUSDT.csv` | 75,501 | 8.61y | 2018-04-17 04:00:00 | 2026-11-30 16:00:00 | 88 | 3 |
| `APTUSDT` | `_data/crypto_top20_1h/APTUSDT.csv` | 36,087 | 4.12y | 2022-10-19 01:00:00 | 2026-11-30 16:00:00 | 1 | 1 |
| `AVAXUSDT` | `_data/crypto_top20_1h/AVAXUSDT.csv` | 54,231 | 6.19y | 2020-09-22 06:00:00 | 2026-11-30 16:00:00 | 20 | 2 |
| `BCHUSDT` | `_data/crypto_top20_1h/BCHUSDT.csv` | 61,391 | 7.00y | 2019-11-28 10:00:00 | 2026-11-30 16:00:00 | 32 | 2 |
| `BNBUSDT` | `_data/crypto_top20_1h/BNBUSDT.csv` | 79,356 | 9.05y | 2017-11-06 03:00:00 | 2026-11-30 16:00:00 | 122 | 4 |
| `BTCUSDT` | `_data/crypto_top20_1h/BTCUSDT.csv` | 81,293 | 9.27y | 2017-08-17 04:00:00 | 2026-11-30 16:00:00 | 128 | 4 |
| `DOGEUSDT` | `_data/crypto_top20_1h/DOGEUSDT.csv` | 64,881 | 7.40y | 2019-07-05 12:00:00 | 2026-11-30 16:00:00 | 44 | 2 |
| `DOTUSDT` | `_data/crypto_top20_1h/DOTUSDT.csv` | 55,054 | 6.28y | 2020-08-18 23:00:00 | 2026-11-30 16:00:00 | 20 | 2 |
| `ETHUSDT` | `_data/crypto_top20_1h/ETHUSDT.csv` | 81,293 | 9.27y | 2017-08-17 04:00:00 | 2026-11-30 16:00:00 | 128 | 6 |
| `LINKUSDT` | `_data/crypto_top20_1h/LINKUSDT.csv` | 68,947 | 7.87y | 2019-01-16 10:00:00 | 2026-11-30 16:00:00 | 60 | 4 |
| `LTCUSDT` | `_data/crypto_top20_1h/LTCUSDT.csv` | 78,468 | 8.95y | 2017-12-13 03:00:00 | 2026-11-30 16:00:00 | 122 | 3 |
| `NEARUSDT` | `_data/crypto_top20_1h/NEARUSDT.csv` | 53,704 | 6.13y | 2020-10-14 05:00:00 | 2026-11-30 16:00:00 | 20 | 2 |
| `PEPEUSDT` | `_data/crypto_top20_1h/PEPEUSDT.csv` | 31,319 | 3.57y | 2023-05-05 18:00:00 | 2026-11-30 16:00:00 | 0 | 0 |
| `SHIBUSDT` | `_data/crypto_top20_1h/SHIBUSDT.csv` | 48,719 | 5.56y | 2021-05-10 11:00:00 | 2026-11-30 16:00:00 | 7 | 1 |
| `SOLUSDT` | `_data/crypto_top20_1h/SOLUSDT.csv` | 55,239 | 6.30y | 2020-08-11 06:00:00 | 2026-11-30 16:00:00 | 20 | 2 |
| `SUIUSDT` | `_data/crypto_top20_1h/SUIUSDT.csv` | 31,373 | 3.58y | 2023-05-03 12:00:00 | 2026-11-30 16:00:00 | 0 | 0 |
| `TRXUSDT` | `_data/crypto_top20_1h/TRXUSDT.csv` | 74,174 | 8.46y | 2018-06-11 11:00:00 | 2026-11-30 16:00:00 | 88 | 3 |
| `UNIUSDT` | `_data/crypto_top20_1h/UNIUSDT.csv` | 54,354 | 6.20y | 2020-09-17 03:00:00 | 2026-11-30 16:00:00 | 20 | 2 |
| `XRPUSDT` | `_data/crypto_top20_1h/XRPUSDT.csv` | 75,089 | 8.57y | 2018-05-04 08:00:00 | 2026-11-30 16:00:00 | 88 | 3 |
