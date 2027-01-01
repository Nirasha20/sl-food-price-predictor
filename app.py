import sys
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

sys.path.append("src")
from features import FEATURES, add_features

st.set_page_config(page_title="Sri Lanka Food Price Predictor")

@st.cache_resource
def load():
    model = CatBoostRegressor()
    model.load_model("models/price_model.cbm")
    return model, pd.read_csv("models/latest.csv", parse_dates=["month"])

model, latest = load()
st.title("Next month's food price")
item = st.selectbox("Food item", sorted(latest["commodity"].unique()))
rows = latest[latest["commodity"] == item]
market = st.selectbox("Market", sorted(rows["market"].unique()))
rows = rows[rows["market"] == market]
unit = st.selectbox("Unit", sorted(rows["unit"].unique()))
row = rows[rows["unit"] == unit].iloc[0]

month = st.date_input("Month of the latest price", row["month"].date())
st.caption(f"Dataset values end at {row['month']:%B %Y}. Edit them if you have newer prices.")
names = ["price", "lag1", "lag2", "lag3", "lag4", "lag5"]
labels = ["Latest month"] + [f"{i} month(s) earlier" for i in range(1, 6)]
values = {}
cols = st.columns(2)
for i, (name, label) in enumerate(zip(names, labels)):
    start = row[name] if pd.notna(row[name]) else row["lag3"]
    values[name] = cols[i % 2].number_input(
        f"{label} (LKR)", min_value=0.01, value=float(start),
        key=f"{name}-{item}-{market}-{unit}")

if st.button("Predict", type="primary"):
    X = pd.DataFrame([dict(values, market=market, commodity=item,
                           unit=unit, month=str(month))])
    change = model.predict(add_features(X)[FEATURES])[0]
    price = values["price"] * np.exp(change)
    next_month = pd.Timestamp(month) + pd.DateOffset(months=1)
    st.metric(f"Predicted price for {next_month:%B %Y}", f"Rs. {price:,.2f}",
              f"{(price / values['price'] - 1):+.1%}", delta_color="inverse")
    history = [values[n] for n in reversed(names)] + [price]
    st.line_chart(pd.DataFrame({"LKR": history}))
    st.caption("Student project, not an official forecast. Data: WFP via HDX.")