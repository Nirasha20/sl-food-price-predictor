import pandas as pd

KEYS = ["market", "commodity", "unit"]
df = pd.read_csv("data/raw/wfp_food_prices_lka.csv", low_memory=False)
print(df.columns.tolist())
df = df[~df["date"].astype(str).str.startswith("#")]  # drop tag row if present
df["date"] = pd.to_datetime(df["date"])
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df[(df["pricetype"].str.lower() == "retail")
        & (df["category"].str.lower() != "non-food")
        & (df["price"] > 0)]
df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
monthly = df.groupby(KEYS + ["month"], as_index=False)["price"].mean()
monthly.to_csv("data/sri_lanka_monthly_food_prices.csv", index=False)

print("Rows:", len(monthly))
print("Range:", monthly["month"].min(), "to", monthly["month"].max())
print("Items:", monthly["commodity"].nunique(), "Markets:", monthly["market"].nunique())
print(monthly.groupby(monthly["month"].dt.year).size())