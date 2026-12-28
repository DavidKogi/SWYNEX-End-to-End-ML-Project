from pathlib import Path
import sys
import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import features  # noqa: F401  # Registers HousingFeatureEngineer for joblib unpickling

MODEL_PATH = Path("models/housing_price_pipeline.joblib")


def predict_sample() -> float:
    pipeline = joblib.load(MODEL_PATH)

    sample_listing = pd.DataFrame([{
        "date": "2014-06-15 00:00:00",
        "bedrooms": 3.0,
        "bathrooms": 2.25,
        "sqft_living": 2150,
        "sqft_lot": 6500,
        "floors": 2.0,
        "waterfront": 0,
        "view": 0,
        "condition": 3,
        "sqft_above": 1750,
        "sqft_basement": 400,
        "yr_built": 1998,
        "yr_renovated": 0,
        "street": "1234 Maple Ave",
        "city": "Seattle",
        "statezip": "WA 98115",
        "country": "USA",
    }])

    predicted_price = float(pipeline.predict(sample_listing)[0])
    print(f"Predicted Listing Price: ${predicted_price:,.2f}")
    return predicted_price


if __name__ == "__main__":
    predict_sample()