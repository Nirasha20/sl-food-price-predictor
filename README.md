# Sri Lanka Food Price Predictor

Predicts next month's average retail price of a food item in a Sri Lankan market, using CatBoost and Streamlit.

CM4371 Machine Learning & Pattern Recognition

## Links

- Dataset: https://www.kaggle.com/datasets/nirashademel/sri-lanka-monthly-food-prices
- Live app: (https://nirasha20-sl-food-price-predictor-app-rjaiku.streamlit.app/)

## Data

Source: [World Food Programme food prices for Sri Lanka, via HDX](https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka), licence CC BY 3.0 IGO.
Modified: filtered to retail food prices and averaged by month.

## Setup

Requires Python 3.11 or 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Run

The trained model is in `models/`, so you can start the app directly:

```bash
streamlit run app.py
```

To rebuild the dataset and retrain:

```bash
python src/prepare.py
python src/train.py
```

## Project structure

| Path | Purpose |
|---|---|
| `src/prepare.py` | Cleans the raw data |
| `src/features.py` | Features shared by training and the app |
| `src/train.py` | Trains, tunes and evaluates |
| `app.py` | Streamlit app |
| `models/` | Saved model, metrics and plots |

## Results

Tested on the last 24 months of data.

| Model | MAE (LKR) | RMSE (LKR) | MAPE (%) |
|---|---|---|---|
| Same as this month | | | |
| Linear Regression | | | |
| CatBoost | | | |

## Limitations

Missing months, uneven market coverage, and no fuel, weather or exchange rate inputs.
