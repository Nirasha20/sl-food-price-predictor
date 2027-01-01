import numpy as np
import pandas as pd

KEYS = ["market", "commodity", "unit"]
FEATURES = KEYS + ["price", "lag1", "lag2", "lag3", "chg1", "chg3",
                   "vs_mean6", "month_sin", "month_cos"]

def add_features(df):
    df = df.copy()
    # Calculate the log of the price relative to the lagged prices
    six = df[["price", "lag1", "lag2", "lag3", "lag4", "lag5"]]
    df["chg1"] = np.log(df["price"] / df["lag1"])
    df["chg3"] = np.log(df["price"] / df["lag3"])
    df["vs_mean6"] = np.log(df["price"] / six.mean(axis=1))
    m = pd.to_datetime(df["month"]).dt.month
    df["month_sin"] = np.sin(2 * np.pi * m / 12)
    df["month_cos"] = np.cos(2 * np.pi * m / 12)
    return df