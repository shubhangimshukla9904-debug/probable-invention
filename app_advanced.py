
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

st.set_page_config(layout="wide")
st.title("Silicon Supply Chain Intelligence Dashboard")

REQUIRED_FILES = [
    "silicon_supply_chain.csv",
    "macro_commodities.csv"
]

for file in REQUIRED_FILES:
    if not os.path.exists(file):
        st.error(f"Missing file: {file}")
        st.stop()

supply = pd.read_csv("silicon_supply_chain.csv", parse_dates=["date"])
macro = pd.read_csv("macro_commodities.csv", parse_dates=["date"])

silicon_cost = (
    supply.groupby("date", as_index=False)["production_cost"]
    .mean()
    .sort_values("date")
)

data = silicon_cost.merge(macro, on="date", how="inner")

st.header("Ratio Analysis")
data["Silicon_Crude_Ratio"] = data["production_cost"] / data["crude_oil"]
data["Silicon_Copper_Ratio"] = data["production_cost"] / data["copper"]

st.line_chart(
    data.set_index("date")[["Silicon_Crude_Ratio", "Silicon_Copper_Ratio"]]
)

st.header("Candlestick – Silicon Cost Index")
ohlc = data.copy()
ohlc["open"] = ohlc["production_cost"].shift(1)
ohlc["high"] = ohlc["production_cost"].rolling(3).max()
ohlc["low"] = ohlc["production_cost"].rolling(3).min()
ohlc["close"] = ohlc["production_cost"]
ohlc = ohlc.dropna()

fig = go.Figure(
    data=[
        go.Candlestick(
            x=ohlc["date"],
            open=ohlc["open"],
            high=ohlc["high"],
            low=ohlc["low"],
            close=ohlc["close"]
        )
    ]
)
fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

st.header("Lag Correlation (Copper → Silicon)")
lags = range(0, 7)
lag_corr = [
    data["production_cost"].corr(data["copper"].shift(l))
    for l in lags
]

lag_df = pd.DataFrame({
    "Lag (Months)": lags,
    "Correlation": lag_corr
})

st.bar_chart(lag_df.set_index("Lag (Months)"))
