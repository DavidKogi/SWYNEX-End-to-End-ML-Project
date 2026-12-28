import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import HousingFeatureEngineer

DATA_PATH = Path("data/USA Housing Dataset.xls")
MODEL_PATH = Path("models/housing_price_pipeline.joblib")
METRICS_PATH = Path("models/metrics.json")


def load_data(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception:
        engine = "openpyxl" if path.suffix.lower() == ".xlsx" else "xlrd"
        df = pd.read_excel(path, engine=engine)

    df = df[df["price"] > 0].drop_duplicates().reset_index(drop=True)
    return df


def build_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ])

    gbr = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        min_samples_leaf=5,
        random_state=42,
    )

    regressor = TransformedTargetRegressor(
        regressor=gbr,
        func=np.log1p,
        inverse_func=np.expm1,
    )

    return Pipeline([
        ("features", HousingFeatureEngineer()),
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])


def main():
    df = load_data(DATA_PATH)
    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    sample_transformed = HousingFeatureEngineer().fit_transform(X_train)
    categorical_cols = sample_transformed.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = [c for c in sample_transformed.columns if c not in categorical_cols]

    pipeline = build_pipeline(numeric_cols, categorical_cols)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_rmse = -cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_rmse_mean": round(float(cv_rmse.mean()), 2),
        "cv_rmse_std": round(float(cv_rmse.std()), 2),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        "test_mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "test_r2": round(float(r2_score(y_test, preds)), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("Training complete. Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()