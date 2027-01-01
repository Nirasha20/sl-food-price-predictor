import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from features import FEATURES, KEYS, add_features

monthly = pd.read_csv("data/sri_lanka_monthly_food_prices.csv",
                      parse_dates=["month"])
parts = []
for key, g in monthly.groupby(KEYS):
    g = g.set_index("month").sort_index().asfreq("MS")  # show missing months
    for col, value in zip(KEYS, key):
        g[col] = value
    for i in range(1, 6):
        g[f"lag{i}"] = g["price"].shift(i)
    g["next_price"] = g["price"].shift(-1)
    parts.append(g.reset_index())
table = pd.concat(parts, ignore_index=True)
ready = table.dropna(subset=["price", "lag1", "lag2", "lag3"])

data = add_features(ready.dropna(subset=["next_price"]))
data["target"] = np.log(data["next_price"] / data["price"])
target_month = data["month"] + pd.DateOffset(months=1)
test_start = target_month.max() - pd.DateOffset(months=23)
val_start = test_start - pd.DateOffset(months=12)
train = data[target_month < val_start]
val = data[(target_month >= val_start) & (target_month < test_start)]
fit_df = data[target_month < test_start]
test = data[target_month >= test_start]
print(len(train), len(val), len(test))

def to_price(df, change):
    return df["price"] * np.exp(change)

def scores(df, change):
    err = to_price(df, change) - df["next_price"]
    return {"MAE": float(err.abs().mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "MAPE_%": float((err.abs() / df["next_price"]).mean() * 100)}

# Baseline 1: next month equals this month
results = {"same_as_this_month": scores(test, np.zeros(len(test)))}

# Baseline 2: linear regression
nums = [c for c in FEATURES if c not in KEYS]
linear = make_pipeline(
    ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), KEYS)]),
    LinearRegression())
linear.fit(fit_df[FEATURES], fit_df["target"])
results["linear_regression"] = scores(test, linear.predict(test[FEATURES]))

# Main model: CatBoost
def objective(trial):
    params = {
        "depth": trial.suggest_int("depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
    }
    m = CatBoostRegressor(iterations=1500, cat_features=KEYS,
                          random_seed=42, verbose=0, **params)
    m.fit(train[FEATURES], train["target"],
          eval_set=(val[FEATURES], val["target"]), early_stopping_rounds=50)
    trial.set_user_attr("iterations", m.get_best_iteration() + 1)
    return scores(val, m.predict(val[FEATURES]))["MAE"]

study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)
best = dict(study.best_params,
            iterations=study.best_trial.user_attrs["iterations"])

final = CatBoostRegressor(cat_features=KEYS, random_seed=42, verbose=0, **best)
final.fit(fit_df[FEATURES], fit_df["target"])
change = final.predict(test[FEATURES])
results["catboost"] = scores(test, change)

Path("models").mkdir(exist_ok=True)
final.save_model("models/price_model.cbm")
with open("models/metrics.json", "w") as f:
    json.dump({"best_params": best, "results": results}, f, indent=2)
print(pd.DataFrame(results).T.round(2))

plt.scatter(test["next_price"], to_price(test, change), s=5)
plt.xlabel("Actual price (LKR)")
plt.ylabel("Predicted price (LKR)")
plt.savefig("models/actual_vs_predicted.png", bbox_inches="tight")
plt.close()
pd.Series(final.get_feature_importance(), index=FEATURES).sort_values().plot.barh()
plt.savefig("models/feature_importance.png", bbox_inches="tight")

# Latest values of each series, used to pre-fill the app
(ready.sort_values("month").groupby(KEYS).tail(1)
 .to_csv("models/latest.csv", index=False))