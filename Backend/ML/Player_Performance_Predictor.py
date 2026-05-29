import pandas as pd
import numpy as np
from sqlalchemy import text
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine

MODEL_PATH = os.path.join(os.path.dirname(__file__), "player_model.pkl")

# ── STEP 1: BUILD TRAINING DATA ──────────────────────────────────────
def build_training_data():
    print("Building training data from database...")

    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT player_name, team_abbr, season, pts, reb, ast,
                   gp, usg_pct, ts_pct, net_rating, age,
                   ast_pct, oreb_pct, dreb_pct
            FROM player_seasons
            WHERE pts IS NOT NULL AND gp > 10
        """), conn)

    # Gracefully handle columns that may not exist in older data
    for col in ["ast_pct", "oreb_pct", "dreb_pct"]:
        if col not in df.columns:
            df[col] = np.nan

    print(f"  Loaded {len(df)} player season records")

    df = df.sort_values(["player_name", "season"])

    # Lag features (previous season)
    for stat in ["pts", "reb", "ast", "usg_pct", "ts_pct", "net_rating"]:
        df[f"prev_{stat}"] = df.groupby("player_name")[stat].shift(1)

    for stat in ["ast_pct", "oreb_pct", "dreb_pct"]:
        df[f"prev_{stat}"] = df.groupby("player_name")[stat].shift(1)

    # Rolling 3-season averages
    for stat in ["pts", "reb", "ast", "ts_pct"]:
        df[f"roll3_{stat}"] = (
            df.groupby("player_name")[stat]
            .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
        )

    # Career averages (all prior seasons)
    for stat in ["pts", "reb", "ast"]:
        df[f"career_{stat}"] = (
            df.groupby("player_name")[stat]
            .transform(lambda x: x.shift(1).expanding().mean())
        )

    # Age curve feature — NBA players peak ~27-28
    df["age_from_peak"] = abs(df["age"] - 27.5)

    # Encode team
    le = LabelEncoder()
    df["team_encoded"] = le.fit_transform(df["team_abbr"].fillna("UNK"))

    # Only keep rows where we have prior-season data
    df = df.dropna(subset=["prev_pts"])

    print(f"  Training rows after feature engineering: {len(df)}")
    return df, le


# ── STEP 2: TRAIN MODELS ─────────────────────────────────────────────
GB_PARAMS = dict(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    min_samples_leaf=10,
    subsample=0.8,
    random_state=42,
)

TARGETS = {
    "pts": ["prev_pts", "roll3_pts", "career_pts",
            "prev_usg_pct", "prev_ts_pct", "prev_net_rating",
            "prev_reb", "prev_ast", "age", "age_from_peak", "team_encoded"],
    "reb": ["prev_reb", "roll3_reb", "career_reb",
            "prev_oreb_pct", "prev_dreb_pct",
            "prev_usg_pct", "age", "age_from_peak"],
    "ast": ["prev_ast", "roll3_ast", "career_ast",
            "prev_ast_pct", "prev_usg_pct",
            "prev_pts", "age", "age_from_peak"],
    "ts_pct": ["prev_ts_pct", "roll3_ts_pct",
               "prev_usg_pct", "prev_net_rating",
               "age", "age_from_peak"],
}


def train_models():
    df, le = build_training_data()

    saved_models = {"le": le}
    print("\nTraining and evaluating models...")
    print("-" * 55)

    for target, feature_list in TARGETS.items():
        available = [f for f in feature_list if f in df.columns]
        X = df[available].fillna(0)
        y = df[target]

        valid = y.notna()
        X, y = X[valid], y[valid]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = GradientBoostingRegressor(**GB_PARAMS)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        print(f"{target:8s}  RMSE: {rmse:.3f}  R²: {r2:.3f}")

        saved_models[target] = {
            "model":    model,
            "features": available,
            "rmse":     rmse,
            "r2":       r2,
        }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(saved_models, f)

    print(f"\n✅ Models saved to {MODEL_PATH}")
    return saved_models


# ── STEP 3: PREDICT ──────────────────────────────────────────────────
def predict_player(player_name: str, team_abbr: str = None, age: float = None):
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not trained yet. Run train_models() first."}

    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    le = saved["le"]

    with engine.connect() as conn:
        history = pd.read_sql(text("""
            SELECT * FROM player_seasons
            WHERE LOWER(player_name) LIKE :name
            ORDER BY season DESC LIMIT 5
        """), conn, params={"name": f"%{player_name.lower()}%"})

    if history.empty:
        return {"error": f"No data found for player: {player_name}"}

    # Gracefully handle columns that may not exist in older data
    for col in ["ast_pct", "oreb_pct", "dreb_pct"]:
        if col not in history.columns:
            history[col] = np.nan

    latest = history.iloc[0]

    # Rolling 3-season averages for pts, reb, ast, ts_pct
    roll3 = history.head(3).mean(numeric_only=True)

    # Career averages (all available history)
    career = history.mean(numeric_only=True)

    # Encode team
    team = team_abbr or latest["team_abbr"]
    try:
        team_enc = le.transform([team])[0]
    except Exception:
        team_enc = 0

    pred_age = age or (latest["age"] + 1 if pd.notna(latest["age"]) else 27)
    age_from_peak = abs(pred_age - 27.5)

    def make_row(feature_list):
        mapping = {
            "prev_pts":       latest.get("pts", 0),
            "prev_reb":       latest.get("reb", 0),
            "prev_ast":       latest.get("ast", 0),
            "prev_usg_pct":   latest.get("usg_pct", 0),
            "prev_ts_pct":    latest.get("ts_pct", 0),
            "prev_net_rating":latest.get("net_rating", 0),
            "prev_ast_pct":   latest.get("ast_pct", 0) or 0,
            "prev_oreb_pct":  latest.get("oreb_pct", 0) or 0,
            "prev_dreb_pct":  latest.get("dreb_pct", 0) or 0,
            "roll3_pts":      roll3.get("pts", latest.get("pts", 0)),
            "roll3_reb":      roll3.get("reb", latest.get("reb", 0)),
            "roll3_ast":      roll3.get("ast", latest.get("ast", 0)),
            "roll3_ts_pct":   roll3.get("ts_pct", latest.get("ts_pct", 0)),
            "career_pts":     career.get("pts", latest.get("pts", 0)),
            "career_reb":     career.get("reb", latest.get("reb", 0)),
            "career_ast":     career.get("ast", latest.get("ast", 0)),
            "age":            pred_age,
            "age_from_peak":  age_from_peak,
            "team_encoded":   team_enc,
        }
        row = {f: (mapping.get(f) or 0) for f in feature_list}
        return pd.DataFrame([row])

    results = {}
    for target, info in saved.items():
        if target == "le":
            continue
        model     = info["model"]
        features  = info["features"]
        rmse      = info["rmse"]
        row       = make_row(features)
        pred_val  = float(model.predict(row)[0])
        margin    = 1.5 * rmse
        results[target] = {
            "value":  round(pred_val, 3),
            "low":    round(pred_val - margin, 1),
            "high":   round(pred_val + margin, 1),
            "rmse":   round(rmse, 3),
            "r2":     round(info["r2"], 3),
        }

    # Overall confidence based on pts model R²
    pts_r2 = results["pts"]["r2"] if "pts" in results else 0.5
    confidence = round(max(0.0, min(1.0, pts_r2)), 2)

    return {
        "player":          player_name,
        "season_used":     str(latest.get("season", "unknown")),
        "pts":             results.get("pts",    {}).get("value"),
        "reb":             results.get("reb",    {}).get("value"),
        "ast":             results.get("ast",    {}).get("value"),
        "fg_pct":          results.get("ts_pct", {}).get("value"),
        "confidence":      confidence,
        "intervals":       {t: {"low": v["low"], "high": v["high"]} for t, v in results.items()},
        "note": (
            f"Based on {latest.get('season', 'recent')} data · "
            f"Gradient Boosting · pts R²={results.get('pts', {}).get('r2', '?')}"
        ),
    }


# ── RUN ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_models()

    print("\n── Test Predictions ──────────────────────────")
    for player in ["LeBron James", "Stephen Curry", "Nikola Jokic"]:
        result = predict_player(player)
        print(f"\n{player}:")
        for k in ["pts", "reb", "ast", "fg_pct", "confidence"]:
            print(f"  {k}: {result.get(k)}")
