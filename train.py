"""Train travel cost models from the local 2025 Korean outbound survey SAV file."""
from pathlib import Path
import json
import os

import joblib
import pandas as pd
import pyreadstat
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parent
DATA_FILENAME = "2025년 국민여행조사 원자료(해외여행).SAV"
DATA_CANDIDATES = [
    ROOT / "data" / "raw" / DATA_FILENAME,
    Path.home() / "Downloads" / "2025년_국민여행조사_원자료(해외여행)" / DATA_FILENAME,
]
DATA_PATH = Path(os.environ["TRAVEL_SAV_PATH"]) if os.environ.get("TRAVEL_SAV_PATH") else next(
    (path for path in DATA_CANDIDATES if path.exists()), DATA_CANDIDATES[0]
)
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "travel_cost_pipeline.joblib"
METRICS_PATH = ROOT / "model_metrics.json"
TARGET = "1인당 경비(원)"
NUMERIC_FEATURES = ["숙박 박수", "경비 포함 인원수"]
CATEGORICAL_FEATURES = ["방문 국가", "연령 구간", "가구 월소득 구간", "거주 지역"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def read_trip_data(path):
    """Convert the survey's three repeated trip blocks into trip-level rows."""
    columns = ["ID", "BAGE", "BINC1", "BARA"]
    for i in range(1, 4):
        columns.extend([f"O_TRA{i}_{name}" for name in ("S_Day", "NUM", "ONE_COST")])
        columns.append(f"O_TRA{i}_1_Code")
    raw, meta = pyreadstat.read_sav(path, usecols=columns, apply_value_formats=True)
    labels = meta.variable_value_labels
    name_map = {"BAGE": "연령 구간", "BINC1": "가구 월소득 구간", "BARA": "거주 지역"}
    result = []
    for idx in range(1, 4):
        cost_col = f"O_TRA{idx}_ONE_COST"
        day_col = f"O_TRA{idx}_S_Day"
        num_col = f"O_TRA{idx}_NUM"
        cost = pd.to_numeric(raw[cost_col], errors="coerce")
        nights = pd.to_numeric(raw[day_col], errors="coerce")
        persons = pd.to_numeric(raw[num_col], errors="coerce")
        mask = cost.notna() & (cost > 0) & nights.notna() & (nights > 0) & persons.notna() & (persons > 0)
        block = raw.loc[mask, ["ID", "BAGE", "BINC1", "BARA"]].copy()
        block["ID"] = block["ID"].astype(str)
        block["숙박 박수"] = nights.loc[mask].values
        block["경비 포함 인원수"] = persons.loc[mask].values
        block[TARGET] = cost.loc[mask].values
        # Use the country attached to this specific trip block, not the respondent-wide country list.
        country_col = f"O_TRA{idx}_1_Code"
        country = raw.loc[mask, country_col].astype("object").values
        block["방문 국가"] = country
        for source, output in name_map.items():
            mapping = labels.get(source, {})
            block[output] = block[source].map(mapping).fillna(block[source].astype(str)).str.strip()
        result.append(block[["ID"] + FEATURES + [TARGET]])
    trips = pd.concat(result, ignore_index=True)
    trips = trips.dropna(subset=["방문 국가"])
    trips = trips[trips["방문 국가"].astype(str).str.strip().ne("")]
    return trips


def make_pipeline(estimator):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC_FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)])
    return Pipeline([("preprocess", prep), ("model", estimator)])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"원자료 SAV 파일을 찾지 못했습니다: {DATA_PATH}\n"
            "SAV 파일을 data/raw 폴더에 넣거나 TRAVEL_SAV_PATH 환경 변수로 경로를 지정하세요."
        )
    df = read_trip_data(str(DATA_PATH))
    if len(df) < 20:
        raise ValueError("학습할 유효 여행 사례가 너무 적습니다.")
    X, y, groups = df[FEATURES], df[TARGET], df["ID"]
    options = {feature: sorted(X[feature].dropna().astype(str).unique().tolist()) for feature in CATEGORICAL_FEATURES}
    (ROOT / "model_options.json").write_text(json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    candidates = {
        "평균 기준 예측기": DummyRegressor(strategy="mean"),
        "선형 회귀": LinearRegression(),
        "의사결정나무": DecisionTreeRegressor(max_depth=8, random_state=42),
    }
    cv = GroupKFold(n_splits=4)
    cv_results = []
    fitted = {}
    for name, estimator in candidates.items():
        model = make_pipeline(estimator)
        scores = cross_val_score(model, X_train, y_train, groups=groups.iloc[train_idx], cv=cv,
                                 scoring="neg_mean_absolute_error", n_jobs=-1)
        cv_results.append({"model": name, "cv_mae_won": float(-scores.mean()),
                           "cv_mae_std_won": float(scores.std())})
        model.fit(X_train, y_train)
        fitted[name] = model

    forest = make_pipeline(RandomForestRegressor(random_state=42, n_jobs=1))
    search = RandomizedSearchCV(
        forest,
        param_distributions={
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [None, 8, 12, 16, 24],
            "model__min_samples_leaf": [1, 2, 3, 5, 8],
            "model__min_samples_split": [2, 5, 10],
            "model__max_features": [0.6, 0.8, 1.0],
        },
        n_iter=12,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups.iloc[train_idx])
    fitted["튜닝 랜덤 포레스트"] = search.best_estimator_
    cv_results.append({"model": "튜닝 랜덤 포레스트", "cv_mae_won": float(-search.best_score_),
                       "cv_mae_std_won": float(search.cv_results_["std_test_score"][search.best_index_])})

    results = []
    for name, model in fitted.items():
        pred = model.predict(X_test)
        results.append({"model": name, "mae_won": float(mean_absolute_error(y_test, pred)),
                        "rmse_won": float(mean_squared_error(y_test, pred) ** 0.5), "r2": float(r2_score(y_test, pred))})
    # Select on grouped cross-validation within the training data; reserve the test set for final evaluation.
    best = min(cv_results, key=lambda row: row["cv_mae_won"])
    best_name = best["model"]
    estimator = search.best_estimator_.named_steps["model"] if best_name == "튜닝 랜덤 포레스트" else candidates[best_name]
    final_model = make_pipeline(estimator)
    final_model.fit(X, y)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    report = {"dataset": "2025 국민여행조사 원자료(해외여행)", "valid_trip_rows": int(len(df)),
              "unique_survey_respondents": int(df["ID"].nunique()), "features": FEATURES,
              "excluded_from_features": ["응답자 ID", "성별", "개별 응답 내용"], "target": TARGET,
              "split": {"method": "GroupShuffleSplit by respondent", "test_size": 0.2, "random_state": 42,
                        "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx))},
              "model_selection": {"method": "lowest grouped 4-fold CV MAE on training split", "results": cv_results},
              "selected_model": best_name, "best_random_forest_params": search.best_params_, "metrics": results,
              "saved_pipeline": str(MODEL_PATH.relative_to(ROOT)),
              "note": "Held-out respondents are used once for final evaluation; survey weights are not applied. Results are estimates, not causal effects."}
    METRICS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
