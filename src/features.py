import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-specific real estate features without data leakage."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        if "date" in df.columns:
            parsed_date = pd.to_datetime(df["date"], errors="coerce")
            df["sale_year"] = parsed_date.dt.year.fillna(2014).astype(int)
            df["sale_month"] = parsed_date.dt.month.fillna(1).astype(int)
            df = df.drop(columns=["date"])
        else:
            df["sale_year"] = 2014
            df["sale_month"] = 1

        yr_renovated = df.get("yr_renovated", pd.Series(0, index=df.index)).fillna(0)
        yr_built = df.get("yr_built", pd.Series(1970, index=df.index)).fillna(1970)

        df["was_renovated"] = (yr_renovated > 0).astype(int)
        effective_yr = np.where(yr_renovated > 0, yr_renovated, yr_built)

        df["house_age"] = np.clip(df["sale_year"] - yr_built, 0, None)
        df["years_since_renovation"] = np.clip(df["sale_year"] - effective_yr, 0, None)

        bedrooms = df["bedrooms"].replace(0, np.nan)
        sqft_living = df["sqft_living"].replace(0, np.nan)
        sqft_lot = df["sqft_lot"].replace(0, np.nan)

        df["bath_per_bed"] = (df["bathrooms"] / bedrooms).fillna(df["bathrooms"])
        df["basement_ratio"] = (df["sqft_basement"] / sqft_living).fillna(0.0)
        df["sqft_per_lot"] = (df["sqft_living"] / sqft_lot).fillna(0.0)

        drop_cols = [c for c in ["street", "country"] if c in df.columns]
        return df.drop(columns=drop_cols)
