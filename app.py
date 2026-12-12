import json
import math
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False

st.set_page_config(
    page_title="19-Sheet Stock Strategy Router & Screener",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# CUSTOM STYLING
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .verdict-buy {
        background-color: #dcfce7;
        border-left: 6px solid #16a34a;
        padding: 16px;
        border-radius: 8px;
        color: #14532d;
    }
    .verdict-avoid {
        background-color: #fee2e2;
        border-left: 6px solid #dc2626;
        padding: 16px;
        border-radius: 8px;
        color: #7f1d1d;
    }
    .verdict-watch {
        background-color: #fef3c7;
        border-left: 6px solid #d97706;
        padding: 16px;
        border-radius: 8px;
        color: #78350f;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_rules(path: str = "strategy_rules_config.json") -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


# ------------------------------------------------------------------------------
# LIVE NSE/BSE DATA FETCHER & TECHNICAL/FUNDAMENTAL AUTO-EVALUATOR
# ------------------------------------------------------------------------------
def normalize_ticker(raw_ticker: str) -> str:
    t = raw_ticker.strip().upper()
    if t.startswith("NSE:"):
        return t.replace("NSE:", "") + ".NS"
    if t.startswith("BSE:"):
        return t.replace("BSE:", "") + ".BO"
    if not (t.endswith(".NS") or t.endswith(".BO")):
        return t + ".NS"
    return t


@st.cache_data(ttl=300)
def fetch_stock_snapshot(ticker_input: str) -> dict:
    """Fetches 1-year OHLCV + fundamental info via yfinance when available."""
    yf_ticker = normalize_ticker(ticker_input)
    result = {
        "ticker": ticker_input.upper(),
        "yf_ticker": yf_ticker,
        "fetched": False,
        "error": None,
        "price": 0.0,
        "high_52w": 0.0,
        "low_52w": 0.0,
        "volume": 0,
        "avg_volume": 0,
        "info": {},
        "technicals": {},
        "history": pd.DataFrame(),
    }
    if not HAS_YF:
        result["error"] = "yfinance not installed. Running in offline/manual scoring mode."
        return result

    try:
        tk = yf.Ticker(yf_ticker)
        hist = tk.history(period="1y", interval="1d")
        if hist is None or hist.empty:
            result["error"] = f"No price history returned for {yf_ticker}. Using manual mode."
            return result

        close = hist["Close"]
        high = hist["High"]
        low = hist["Low"]
        vol = hist["Volume"]

        cmp_val = float(close.iloc[-1])
        sma_50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else cmp_val
        sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma_50
        ema_20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        ema_50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

        # MACD (12, 26, 9)
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()

        # RSI (14)
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_14 = float((100 - (100 / (1 + rs))).iloc[-1]) if not rs.isna().all() else 50.0

        # Stochastic (14)
        low_14 = low.rolling(14).min()
        high_14 = high.rolling(14).max()
        stoch_k = float((((close - low_14) / (high_14 - low_14).replace(0, np.nan)) * 100).iloc[-1])

        # Bollinger Bands (20, 2)
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = float((bb_mid + 2 * bb_std).iloc[-1])
        bb_lower = float((bb_mid - 2 * bb_std).iloc[-1])

        # ATR (14)
        tr = pd.concat(
            [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
            axis=1,
        ).max(axis=1)
        atr_14 = float(tr.rolling(14).mean().iloc[-1])

        # Volume MA (20) & OBV
        vol_ma20 = float(vol.rolling(20).mean().iloc[-1])
        obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()
        obv_trend = 1 if obv.iloc[-1] > obv.iloc[-10] else -1

        # Pivot Point (Classic from prior day)
        prev_h = float(high.iloc[-2]) if len(high) >= 2 else float(high.iloc[-1])
        prev_l = float(low.iloc[-2]) if len(low) >= 2 else float(low.iloc[-1])
        prev_c = float(close.iloc[-2]) if len(close) >= 2 else cmp_val
        pivot = (prev_h + prev_l + prev_c) / 3.0

        # ROC (12)
        roc_12 = float(((cmp_val - close.iloc[-13]) / close.iloc[-13]) * 100) if len(close) >= 13 else 0.0

        # Annualized Sharpe (approx)
        daily_ret = close.pct_change().dropna()
        sharpe = float(((daily_ret.mean() * 252) - 0.065) / (daily_ret.std() * np.sqrt(252))) if daily_ret.std() > 0 else 0.0

        info = {}
        try:
            info = tk.info or {}
        except Exception:
            info = {}

        result.update(
            {
                "fetched": True,
                "price": round(cmp_val, 2),
                "high_52w": round(float(high.max()), 2),
                "low_52w": round(float(low.min()), 2),
                "volume": int(vol.iloc[-1]),
                "avg_volume": int(vol_ma20) if not math.isnan(vol_ma20) else int(vol.mean()),
                "info": info,
                "history": hist,
                "technicals": {
                    "SMA_50": round(sma_50, 2),
                    "SMA_200": round(sma_200, 2),
                    "EMA_20": round(ema_20, 2),
                    "EMA_50": round(ema_50, 2),
                    "MACD": round(float(macd_line.iloc[-1]), 2),
                    "MACD_Signal": round(float(macd_sig.iloc[-1]), 2),
                    "RSI_14": round(rsi_14, 2),
                    "Stoch_K": round(stoch_k, 2),
                    "BB_Upper": round(bb_upper, 2),
                    "BB_Lower": round(bb_lower, 2),
                    "ATR_14": round(atr_14, 2),
                    "Vol_MA20": round(vol_ma20, 0),
                    "OBV_Trend": obv_trend,
                    "Pivot": round(pivot, 2),
                    "ROC_12": round(roc_12, 2),
                    "Sharpe": round(sharpe, 2),
                    "Beta": round(float(info.get("beta", 1.0) or 1.0), 2),
                },
            }
        )
    except Exception as e:
        result["error"] = f"Data fetch warning: {e}. Running with manual/preset inputs."
    return result


def auto_score_rules(rules_df: pd.DataFrame, snap: dict, preset_mode: str) -> pd.DataFrame:
    """Maps live fetched metrics & presets to +1 (BUY), 0 (HOLD), -1 (SELL/AVOID) across all 171 rules."""
    df = rules_df.copy()
    scores = []
    notes = []

    info = snap.get("info", {})
    tech = snap.get("technicals", {})
    cmp_val = snap.get("price", 0.0)

    # Extract available fundamentals safely
    pe = info.get("trailingPE")
    pb = info.get("priceToBook")
    peg = info.get("pegRatio")
    ev_ebitda = info.get("enterpriseToEbitda")
    ps = info.get("priceToSalesTrailing12Months")
    div_yield = (info.get("dividendYield") or 0) * 100
    roe = (info.get("returnOnEquity") or 0) * 100 if info.get("returnOnEquity") is not None else None
    net_margin = (info.get("profitMargins") or 0) * 100 if info.get("profitMargins") is not None else None
    gross_margin = (info.get("grossMargins") or 0) * 100 if info.get("grossMargins") is not None else None
    de_ratio = (info.get("debtToEquity") or 0) / 100.0 if info.get("debtToEquity") is not None else None
    curr_ratio = info.get("currentRatio")
    quick_ratio = info.get("quickRatio")
    fcf = info.get("freeCashflow")
    held_insiders = (info.get("heldPercentInsiders") or 0) * 100 if info.get("heldPercentInsiders") is not None else None
    held_inst = (info.get("heldPercentInstitutions") or 0) * 100 if info.get("heldPercentInstitutions") is not None else None

    for idx, row in df.iterrows():
        ind = row["Indicator"]
        prim = row["Primary_Strategy"]
        sc = 0
        note = "Manual / Neutral (0)"

        if snap.get("fetched"):
            # --- Technical Indicators (Sheet 9) ---
            if ind == "Simple Moving Average (SMA)":
                if cmp_val > tech["SMA_200"] and tech["SMA_50"] > tech["SMA_200"]:
                    sc, note = 1, f"CMP ({cmp_val}) > 200-SMA ({tech['SMA_200']})"
                elif cmp_val < tech["SMA_200"]:
                    sc, note = -1, f"CMP ({cmp_val}) < 200-SMA ({tech['SMA_200']})"
            elif ind == "Exponential Moving Average (EMA)":
                if cmp_val > tech["EMA_20"] >= tech["EMA_50"]:
                    sc, note = 1, f"Above 20-EMA ({tech['EMA_20']}) & 50-EMA ({tech['EMA_50']})"
                elif cmp_val < tech["EMA_50"]:
                    sc, note = -1, f"Below 50-EMA ({tech['EMA_50']})"
            elif ind == "MACD Line":
                sc = 1 if tech["MACD"] > tech["MACD_Signal"] else -1
                note = f"MACD {tech['MACD']} vs Sig {tech['MACD_Signal']}"
            elif ind == "RSI":
                rsi = tech["RSI_14"]
                if rsi < 35:
                    sc, note = 1, f"Oversold bounce zone (RSI={rsi})"
                elif rsi > 75:
                    sc, note = -1, f"Overbought exhaustion (RSI={rsi})"
                else:
                    sc, note = 0, f"Neutral momentum (RSI={rsi})"
            elif ind == "Stochastic Oscillator":
                sk = tech["Stoch_K"]
                if sk < 25:
                    sc, note = 1, f"Oversold (Stoch={sk})"
                elif sk > 80:
                    sc, note = -1, f"Overbought (Stoch={sk})"
            elif ind == "Bollinger Bands (Upper)":
                if cmp_val > tech["BB_Upper"]:
                    sc, note = 1, f"Upper BB Breakout ({tech['BB_Upper']})"
            elif ind == "Bollinger Bands (Lower)":
                if cmp_val <= tech["BB_Lower"] * 1.01:
                    sc, note = 1, f"Lower BB Support ({tech['BB_Lower']})"
            elif ind == "Average True Range (ATR)":
                note = f"14D ATR = ₹{tech['ATR_14']} (Stop buffer = ₹{round(2*tech['ATR_14'], 2)})"
            elif ind == "Volume Moving Average":
                if snap["volume"] > 1.5 * tech["Vol_MA20"]:
                    sc, note = 1, f"High Volume ({snap['volume']:,} vs 20MA {int(tech['Vol_MA20']):,})"
                elif snap["volume"] < 0.6 * tech["Vol_MA20"]:
                    sc, note = -1, "Dry volume (<0.6x 20MA)"
            elif ind == "On-Balance Volume (OBV)":
                sc = tech["OBV_Trend"]
                note = "OBV Rising (Accumulation)" if sc == 1 else "OBV Falling (Distribution)"
            elif ind == "Support & Resistance":
                if cmp_val <= snap["low_52w"] * 1.05:
                    sc, note = 1, f"Near 52W Floor (₹{snap['low_52w']})"
                elif cmp_val >= snap["high_52w"] * 0.98:
                    sc, note = -1, f"Testing 52W Ceiling (₹{snap['high_52w']})"
            elif ind == "Pivot Points (Classic)":
                sc = 1 if cmp_val > tech["Pivot"] else -1
                note = f"CMP vs Pivot (₹{tech['Pivot']})"
            elif ind == "Rate of Change (ROC)":
                sc = 1 if tech["ROC_12"] > 0 else -1
                note = f"12D ROC = {tech['ROC_12']}%"
            elif ind == "Sharpe Ratio":
                if tech["Sharpe"] > 1.0:
                    sc, note = 1, f"Strong Sharpe ({tech['Sharpe']})"
                elif tech["Sharpe"] < 0.5:
                    sc, note = -1, f"Weak Sharpe ({tech['Sharpe']})"

            # --- Fundamental Indicators (Sheet 8) ---
            elif ind == "P/E Ratio" and pe is not None:
                if 0 < pe < 22:
                    sc, note = 1, f"Reasonable P/E ({round(pe, 2)})"
                elif pe > 50:
                    sc, note = -1, f"Stretched P/E ({round(pe, 2)})"
            elif ind == "P/B Ratio" and pb is not None:
                if pb < 2.2:
                    sc, note = 1, f"Attractive P/B ({round(pb, 2)})"
                elif pb > 6.0:
                    sc, note = -1, f"High P/B ({round(pb, 2)})"
            elif ind == "PEG Ratio" and peg is not None:
                if 0 < peg < 1.0:
                    sc, note = 1, f"Growth at Value (PEG={round(peg, 2)})"
                elif peg > 2.0:
                    sc, note = -1, f"Expensive Growth (PEG={round(peg, 2)})"
            elif ind == "EV / EBITDA" and ev_ebitda is not None:
                if 0 < ev_ebitda < 12.0:
                    sc, note = 1, f"EV/EBITDA ({round(ev_ebitda, 2)}) < 12"
                elif ev_ebitda > 25.0:
                    sc, note = -1, f"High EV/EBITDA ({round(ev_ebitda, 2)})"
            elif ind == "Price-to-Sales (P/S)" and ps is not None:
                if ps < 3.0:
                    sc, note = 1, f"P/S ({round(ps, 2)}) < 3.0"
                elif ps > 15.0:
                    sc, note = -1, f"Bubble P/S ({round(ps, 2)})"
            elif ind == "Dividend Yield" and div_yield > 0:
                if div_yield >= 2.5:
                    sc, note = 1, f"Yield = {round(div_yield, 2)}%"
            elif ind == "ROE" and roe is not None:
                if roe >= 15.0:
                    sc, note = 1, f"Strong ROE ({round(roe, 1)}%)"
                elif roe < 10.0:
                    sc, note = -1, f"Weak ROE ({round(roe, 1)}%)"
            elif ind == "Net Profit Margin" and net_margin is not None:
                if net_margin >= 10.0:
                    sc, note = 1, f"Net Margin ({round(net_margin, 1)}%)"
                elif net_margin < 4.0:
                    sc, note = -1, f"Thin Net Margin ({round(net_margin, 1)}%)"
            elif ind == "Gross Profit Margin" and gross_margin is not None:
                if gross_margin >= 35.0:
                    sc, note = 1, f"Gross Margin ({round(gross_margin, 1)}%)"
                elif gross_margin < 15.0:
                    sc, note = -1, f"Low Gross Margin ({round(gross_margin, 1)}%)"
            elif ind == "Debt-to-Equity" and de_ratio is not None:
                if de_ratio < 1.0:
                    sc, note = 1, f"Low D/E ({round(de_ratio, 2)})"
                elif de_ratio > 1.5:
                    sc, note = -1, f"High Leverage D/E ({round(de_ratio, 2)})"
            elif ind == "Current Ratio" and curr_ratio is not None:
                if 1.2 <= curr_ratio <= 2.5:
                    sc, note = 1, f"Healthy Current Ratio ({round(curr_ratio, 2)})"
                elif curr_ratio < 1.0:
                    sc, note = -1, f"Liquidity Crunch (<1.0: {round(curr_ratio, 2)})"
            elif ind == "Quick Ratio (Acid Test)" and quick_ratio is not None:
                if quick_ratio >= 1.0:
                    sc, note = 1, f"Quick Ratio ({round(quick_ratio, 2)}) >= 1.0"
                elif quick_ratio < 0.5:
                    sc, note = -1, f"Weak Quick Ratio ({round(quick_ratio, 2)})"
            elif ind == "Free Cash Flow (FCF)" and fcf is not None:
                if fcf > 0:
                    sc, note = 1, f"Positive FCF (₹{fcf/1e7:,.0f} Cr)"
                else:
                    sc, note = -1, "Negative Free Cash Flow"
            elif ind in ["Promoter Holding", "Promoter Holding %"] and held_insiders is not None:
                if held_insiders >= 50.0:
                    sc, note = 1, f"Insider/Promoter Holding {round(held_insiders, 1)}%"
                elif held_insiders < 35.0:
                    sc, note = -1, f"Low Insider Holding ({round(held_insiders, 1)}%)"
            elif ind == "FII / DII Holding" and held_inst is not None:
                if held_inst >= 25.0:
                    sc, note = 1, f"Strong Institutional Backing ({round(held_inst, 1)}%)"

        # Apply scenario presets if user selects a demo profile
        if preset_mode == "Forensic Trap Demo (High Pledge + RPT)":
            if "Pledg" in ind or "Related Party" in ind or "CFO-to-PAT" in ind:
                sc, note = -1, "RED FLAG TRIGGERED (Preset Demo)"
        elif preset_mode == "Long-Term Compounder Preset":
            if prim == "Long-Term Compounding" and row["Knock_Out_Rule"] == "NO" and sc == 0 and idx % 2 == 0:
                sc, note = 1, "Preset Bullish Fundamental/Moat"
        elif preset_mode == "Swing Breakout Preset":
            if prim == "Swing / Positional" and sc == 0 and idx % 2 == 0:
                sc, note = 1, "Preset Earnings + Institutional Flow Catalyst"
        elif preset_mode == "Intraday Momentum Preset":
            if prim == "Intraday Trading" and sc == 0:
                sc, note = 1, "Preset High-Volume Momentum Breakout"
        elif preset_mode == "Options F&O Setup Preset":
            if prim == "Options / Derivatives" and sc == 0 and idx % 2 == 0:
                sc, note = 1, "Preset Favorable PCR + VIX + Rollover"

        scores.append(sc)
        notes.append(note)

    df["Signal_Score"] = scores
    df["Auto_Eval_Note"] = notes
    return df


# ------------------------------------------------------------------------------
# SIDEBAR: TICKER, CAPITAL & PORTFOLIO RISK CONFIG (SHEET 1 & SHEET 19)
# ------------------------------------------------------------------------------
st.sidebar.header("1. Target Stock & Data Mode")
ticker_input = st.sidebar.text_input("NSE / BSE Ticker", value="NSE:BEL", help="Examples: NSE:RELIANCE, NSE:HDFCBANK, NSE:SBIN, NSE:IRFC, NSE:BEL")
preset_mode = st.sidebar.selectbox(
    "Evaluation Mode / Scenario Preset",
    [
        "Live Data + Manual Override",
        "Long-Term Compounder Preset",
        "Swing Breakout Preset",
        "Intraday Momentum Preset",
        "Options F&O Setup Preset",
        "Forensic Trap Demo (High Pledge + RPT)",
    ],
)

st.sidebar.header("2. Portfolio & Risk Rules (Sheet 19)")
total_capital = st.sidebar.number_input("Total Trading Capital (₹)", min_value=10000, value=1000000, step=50000)
risk_per_trade_pct = st.sidebar.slider("Max Risk per Trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
max_stock_alloc_pct = st.sidebar.slider("Max Single-Stock Allocation (%)", min_value=2.0, max_value=20.0, value=8.0, step=1.0)
min_rr_ratio = st.sidebar.slider("Minimum Acceptable R:R Ratio", min_value=1.5, max_value=5.0, value=2.5, step=0.5)

# Fetch live data & load 171 rules
rules_df = load_rules()
snap = fetch_stock_snapshot(ticker_input)

if "scored_df" not in st.session_state or st.session_state.get("last_ticker") != ticker_input or st.session_state.get("last_preset") != preset_mode:
    st.session_state["scored_df"] = auto_score_rules(rules_df, snap, preset_mode)
    st.session_state["last_ticker"] = ticker_input
    st.session_state["last_preset"] = preset_mode

scored_df = st.session_state["scored_df"]

# ------------------------------------------------------------------------------
# HEADER & SNAPSHOT BAR (SHEET 1: STOCK)
# ------------------------------------------------------------------------------
st.title("📈 19-Sheet Automated Stock Strategy Router & Screener")
st.caption("Evaluates all 171 indicators across Fundamental, Forensic, Macro, Policy, Technical, F&O, Crowd Psychology & Risk Management tabs.")

if snap.get("error"):
    st.info(snap["error"])

default_cmp = snap["price"] if snap["price"] > 0 else 310.0
default_atr = snap["technicals"].get("ATR_14", round(default_cmp * 0.03, 2))
default_sl = round(max(1.0, default_cmp - 2 * default_atr), 2)
default_tgt = round(default_cmp + 5 * default_atr, 2)

c1, c2, c3, c4, c5, c6 = st.columns(6)
cmp_price = c1.number_input("Current Price (₹)", min_value=1.0, value=float(default_cmp), step=1.0)
stop_loss = c2.number_input("Stop-Loss Price (₹)", min_value=0.5, value=float(default_sl), step=1.0)
target_price = c3.number_input("Target Price (₹)", min_value=1.0, value=float(default_tgt), step=1.0)
c4.metric("52W High / Low", f"₹{snap['high_52w']} / ₹{snap['low_52w']}" if snap["fetched"] else "Manual Mode")
c5.metric("RSI (14) / Beta", f"{snap['technicals'].get('RSI_14', 'N/A')} / {snap['technicals'].get('Beta', 'N/A')}")
c6.metric("14D ATR", f"₹{default_atr}")

# ------------------------------------------------------------------------------
# COMPUTE KNOCK-OUT GATE & STRATEGY SCORES
# ------------------------------------------------------------------------------
ko_triggered = scored_df[(scored_df["Knock_Out_Rule"].str.startswith("YES")) & (scored_df["Signal_Score"] == -1)]

def calc_bucket_score(strategy_name: str) -> dict:
    sub = scored_df[scored_df["Primary_Strategy"] == strategy_name]
    active = sub[sub["Signal_Score"] != 0]
    weighted_sum = (sub["Signal_Score"] * sub["Weight"]).sum()
    max_possible = (active["Weight"]).sum() if len(active) > 0 else 1
    pct = (weighted_sum / max_possible) * 100 if len(active) > 0 else 0.0
    bull_cnt = int((sub["Signal_Score"] == 1).sum())
    bear_cnt = int((sub["Signal_Score"] == -1).sum())
    return {
        "strategy": strategy_name,
        "score_pct": round(pct, 1),
        "weighted_net": int(weighted_sum),
        "bullish": bull_cnt,
        "bearish": bear_cnt,
        "total_rules": len(sub),
    }

buckets = [
    calc_bucket_score("Long-Term Compounding"),
    calc_bucket_score("Swing / Positional"),
    calc_bucket_score("Intraday Trading"),
    calc_bucket_score("Options / Derivatives"),
]
buckets_sorted = sorted(buckets, key=lambda x: x["score_pct"], reverse=True)
best_bucket = buckets_sorted[0]
second_bucket = buckets_sorted[1]

# Risk & Position Sizing Math (Sheet 19)
risk_per_share = max(0.01, cmp_price - stop_loss)
reward_per_share = max(0.0, target_price - cmp_price)
rr_ratio = round(reward_per_share / risk_per_share, 2)
max_risk_rupees = total_capital * (risk_per_trade_pct / 100.0)
qty_by_risk = int(max_risk_rupees // risk_per_share)
qty_by_cap = int((total_capital * (max_stock_alloc_pct / 100.0)) // cmp_price)
final_qty = 0 if len(ko_triggered) > 0 else min(qty_by_risk, qty_by_cap)
capital_deployed = round(final_qty * cmp_price, 2)

# ------------------------------------------------------------------------------
# FINAL DECISION BANNER & STRATEGY SCORECARDS
# ------------------------------------------------------------------------------
st.divider()
st.subheader("🎯 Strategy Routing Verdict & Risk-Sized Execution Plan")

if len(ko_triggered) > 0:
    ko_names = ", ".join(ko_triggered["Indicator"].tolist())
    st.markdown(
        f"""
        <div class="verdict-avoid">
            <h3>🚨 NEGATIVE STOCK — HARD AVOID / EXIT (Forensic & Governance Knock-Out Triggered)</h3>
            <p><strong>Triggered Red Flags ({len(ko_triggered)}):</strong> {ko_names}</p>
            <p>Per your Stage 2 Forensic & Promoter Integrity Gate, all bullish technicals are overridden. Recommended Allocation: <strong>0 Shares (₹0)</strong>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif best_bucket["score_pct"] >= 20.0 and rr_ratio >= min_rr_ratio:
    sec_text = f"{second_bucket['strategy']} ({second_bucket['score_pct']}%)" if second_bucket["score_pct"] >= 15.0 else "None (Single-Edge Setup)"
    st.markdown(
        f"""
        <div class="verdict-buy">
            <h3>✅ POSITIVE STOCK — RECOMMENDED ROUTE: {best_bucket['strategy'].upper()} ({best_bucket['score_pct']}% Net Score)</h3>
            <p><strong>Secondary Fit:</strong> {sec_text} &nbsp;|&nbsp; <strong>Forensic Gate:</strong> CLEAN (0/11 Red Flags) &nbsp;|&nbsp; <strong>R:R Ratio:</strong> {rr_ratio}x (Meets >= {min_rr_ratio}x)</p>
            <p><strong>Position Sizing (1% Risk Rule):</strong> Buy <strong>{final_qty:,} shares</strong> @ ₹{cmp_price:,.2f} = <strong>₹{capital_deployed:,.2f}</strong> ({round((capital_deployed/total_capital)*100, 1)}% of capital) with Stop-Loss at ₹{stop_loss:,.2f}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    reason = f"R:R Ratio ({rr_ratio}x) is below minimum {min_rr_ratio}x" if rr_ratio < min_rr_ratio else f"Top strategy edge ({best_bucket['score_pct']}%) is below +20% conviction threshold"
    st.markdown(
        f"""
        <div class="verdict-watch">
            <h3>⚠️ NEUTRAL / WATCHLIST — WAIT FOR BETTER ENTRY OR STRONGER CONFLUENCE</h3>
            <p><strong>Reason:</strong> {reason}. &nbsp;|&nbsp; <strong>Leading Strategy:</strong> {best_bucket['strategy']} ({best_bucket['score_pct']}%) &nbsp;|&nbsp; <strong>Forensic Gate:</strong> CLEAN</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
b_cols = st.columns(4)
for col, b in zip(b_cols, buckets):
    col.metric(
        label=b["strategy"],
        value=f"{b['score_pct']}%",
        delta=f"+{b['bullish']} Bull / -{b['bearish']} Bear ({b['total_rules']} rules)",
    )

# ------------------------------------------------------------------------------
# TABS: INTERACTIVE 171-RULE EDITOR, SHEET BREAKDOWN & CHART
# ------------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📋 All 171 Indicators (Interactive Editor)", "📊 Sheet-by-Sheet Score Breakdown", "📈 Price & Moving Average Chart"])

with tab1:
    st.markdown("Filter by **Original Sheet** or **Strategy Bucket**, edit any `Signal_Score` (`+1` = Buy, `0` = Neutral, `-1` = Sell/Red Flag), and click **Recalculate Verdict**.")
    f_col1, f_col2, f_col3 = st.columns(3)
    sheet_filter = f_col1.selectbox("Filter by Original Sheet (19 Tabs)", ["All Sheets"] + sorted(scored_df["Source_Sheet"].unique().tolist()))
    strat_filter = f_col2.selectbox("Filter by Strategy Bucket", ["All Strategies"] + sorted(scored_df["Primary_Strategy"].unique().tolist()))
    ko_only = f_col3.checkbox("Show Knock-Out Red-Flag Rules Only (11 Rules)", value=False)

    view_df = scored_df.copy()
    if sheet_filter != "All Sheets":
        view_df = view_df[view_df["Source_Sheet"] == sheet_filter]
    if strat_filter != "All Strategies":
        view_df = view_df[view_df["Primary_Strategy"] == strat_filter]
    if ko_only:
        view_df = view_df[view_df["Knock_Out_Rule"].str.startswith("YES")]

    edited_view = st.data_editor(
        view_df[["Rule_ID", "Source_Sheet", "Indicator", "Primary_Strategy", "Knock_Out_Rule", "Weight", "Signal_Score", "Auto_Eval_Note", "BUY_Trigger", "SELL_AVOID_Trigger"]],
        column_config={
            "Signal_Score": st.column_config.SelectboxColumn(
                "Signal (+1/0/-1)",
                options=[1, 0, -1],
                required=True,
            ),
            "Rule_ID": st.column_config.TextColumn("ID", disabled=True),
            "Source_Sheet": st.column_config.TextColumn("Original Tab", disabled=True),
            "Indicator": st.column_config.TextColumn("Indicator", disabled=True),
            "Primary_Strategy": st.column_config.TextColumn("Strategy", disabled=True),
            "Knock_Out_Rule": st.column_config.TextColumn("Knock-Out?", disabled=True),
            "Weight": st.column_config.NumberColumn("Wt", disabled=True),
            "Auto_Eval_Note": st.column_config.TextColumn("Auto-Evaluation", disabled=True),
        },
        hide_index=True,
        use_container_width=True,
        height=480,
    )

    if st.button("🔄 Apply Edited Scores & Recalculate Strategy Route", type="primary"):
        for _, er in edited_view.iterrows():
            st.session_state["scored_df"].loc[st.session_state["scored_df"]["Rule_ID"] == er["Rule_ID"], "Signal_Score"] = er["Signal_Score"]
        st.rerun()

with tab2:
    summary_sheet = (
        scored_df.groupby(["Source_Sheet", "Primary_Strategy"])
        .agg(
            Total_Indicators=("Rule_ID", "count"),
            Bullish_Signals=("Signal_Score", lambda s: int((s == 1).sum())),
            Bearish_Signals=("Signal_Score", lambda s: int((s == -1).sum())),
            Net_Weighted_Score=("Signal_Score", lambda s: int((s * scored_df.loc[s.index, "Weight"]).sum())),
        )
        .reset_index()
    )
    st.dataframe(summary_sheet, use_container_width=True, hide_index=True)

with tab3:
    if snap["fetched"] and not snap["history"].empty:
        chart_df = snap["history"][["Close"]].copy()
        chart_df["SMA_50"] = chart_df["Close"].rolling(50).mean()
        chart_df["SMA_200"] = chart_df["Close"].rolling(200).mean()
        st.line_chart(chart_df, use_container_width=True)
    else:
        st.info("Enter a valid NSE/BSE ticker (e.g., NSE:RELIANCE, NSE:BEL, NSE:IRFC) with internet access to render the 1-year price and moving average chart.")
