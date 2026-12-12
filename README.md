# 19-Sheet Stock Strategy Router & Screener (Python Web App)

This web application turns your 19-sheet Excel stock research framework (`171 unique indicators`) into an interactive stock screener and strategy-routing engine.

## Features
- **All 171 Indicators Loaded:** Uses `strategy_rules_config.json` generated directly from your 19 sheets.
- **Automated NSE/BSE Data Ingestion:** Pulls live prices, 52W High/Low, 50/200-SMA, 20/50-EMA, MACD, RSI, Stochastic, Bollinger Bands, ATR, Volume MA, OBV, Pivot Points, Sharpe Ratio, and core fundamentals (`P/E`, `P/B`, `PEG`, `EV/EBITDA`, `ROE`, `D/E`, `Current/Quick Ratio`, `FCF`, `Promoter/Institutional Holding`).
- **11-Rule Forensic Knock-Out Gate:** Automatically overrides bullish signals and flags **AVOID / EXIT** if any critical forensic or promoter pledge red flag is triggered.
- **Multi-Strategy Routing:** Scores and routes each stock into **Long-Term Compounding**, **Swing / Positional**, **Intraday Trading**, **Options / Derivatives**, or **Watchlist / Avoid**.
- **Built-In Risk & Position Sizing (Sheet 19):** Calculates Risk-to-Reward (`R:R`) and exact share quantity using your `1% Max Risk per Trade` and single-stock allocation cap.

## How to Run Locally (3 Commands)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the web app:
   ```bash
   streamlit run app.py
   ```
3. Your browser will automatically open at `http://localhost:8501`.
