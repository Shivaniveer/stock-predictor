import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

st.title("Stock Price Predictor")

# ── Train & cache model ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv("stock_price_prediction.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Feature engineering
    df["year"]        = df["date"].dt.year
    df["month"]       = df["date"].dt.month
    df["day"]         = df["date"].dt.day
    df["price_range"] = df["high"] - df["low"]
    df["pct_change"]  = (df["close"] - df["open"]) / df["open"] * 100
    df = df.sort_values("date")
    df["ma_5"]  = df["close"].rolling(5,  min_periods=1).mean()
    df["ma_10"] = df["close"].rolling(10, min_periods=1).mean()
    df["lag_1"] = df["close"].shift(1).fillna(df["close"].mean())

    # Encode stock symbol
    encoder = LabelEncoder()
    df["stock_encoded"] = encoder.fit_transform(df["stock_symbol"])

    FEATURES = ["stock_encoded","open","high","low","year","month","day",
                "price_range","pct_change","ma_5","ma_10","lag_1"]
    X, y = df[FEATURES], df["close"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    mae = mean_absolute_error(y_test, model.predict(X_test))
    r2  = r2_score(y_test, model.predict(X_test))

    return model, encoder, mae, r2

model, encoder, mae, r2 = load_model()

# Show metrics
st.write(f"Model MAE: **{mae:.2f}** | R² Score: **{r2:.4f}**")
st.divider()

# ── Input fields ───────────────────────────────────────────────────────────────
stocks = encoder.classes_.tolist()
symbol = st.selectbox("Stock Symbol", stocks)
open_p = st.number_input("Open Price",  value=150.0)
high_p = st.number_input("High Price",  value=155.0)
low_p  = st.number_input("Low Price",   value=148.0)
year   = st.number_input("Year",  value=2024, step=1)
month  = st.number_input("Month", value=6,    step=1, min_value=1, max_value=12)
day    = st.number_input("Day",   value=15,   step=1, min_value=1, max_value=31)

# ── Predict ────────────────────────────────────────────────────────────────────
if st.button("Predict Close Price"):
    sym_enc     = encoder.transform([symbol])[0]
    price_range = high_p - low_p
    pct_change  = (open_p - low_p) / open_p * 100 if open_p else 0
    ma_5 = ma_10 = lag_1 = open_p  # approximation

    features   = [[sym_enc, open_p, high_p, low_p, year, month, day,
                   price_range, pct_change, ma_5, ma_10, lag_1]]
    prediction = round(model.predict(features)[0], 2)

    st.success(f"Predicted Close Price for {symbol}: ₹ {prediction}")