import pandas as pd
import numpy as np
from sqlalchemy import text
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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
                              SELECT
                                  ps.player_name,
                                  ps.team_abbr,
                                  ps.season,
                                  ps.pts,
                                  ps.reb,
                                  ps.ast,
                                  ps.gp,
                                  ps.usg_pct,
                                  ps.ts_pct,
                                  ps.net_rating,
                                  ps.age
                              FROM player_seasons ps
                              WHERE ps.pts IS NOT NULL
                                AND ps.gp > 10
                              """), conn)

    print(f"  Loaded {len(df)} player season records")

    # ── Feature Engineering ──────────────────────────────────────────
    # Sort by player and season so we can compute lag features
    df = df.sort_values(["player_name", "season"])

    # Previous season stats (lag features)
    df["prev_pts"]     = df.groupby("player_name")["pts"].shift(1)
    df["prev_reb"]     = df.groupby("player_name")["reb"].shift(1)
    df["prev_ast"]     = df.groupby("player_name")["ast"].shift(1)
    df["prev_usg"]     = df.groupby("player_name")["usg_pct"].shift(1)
    df["prev_ts"]      = df.groupby("player_name")["ts_pct"].shift(1)
    df["prev_net"]     = df.groupby("player_name")["net_rating"].shift(1)

    # Rolling 3-season average
    df["roll3_pts"] = (
        df.groupby("player_name")["pts"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    )

    # Encode team
    le = LabelEncoder()
    df["team_encoded"] = le.fit_transform(df["team_abbr"].fillna("UNK"))

    # Drop rows with no previous season data
    df = df.dropna(subset=["prev_pts"])

    print(f"  Training data size after feature engineering: {len(df)} rows")
    return df, le

# ── STEP 2: TRAIN MODELS ─────────────────────────────────────────────
def train_models():
    df, le = build_training_data()

    features = [
        "prev_pts", "prev_reb", "prev_ast",
        "prev_usg", "prev_ts", "prev_net",
        "roll3_pts", "team_encoded", "age"
    ]
    target = "pts"

    X = df[features].fillna(0)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression":        LinearRegression(),
        "Random Forest":            RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting (XGB)":  GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    best_model = None
    best_r2 = -999

    print("\nTraining and evaluating models...")
    print("-" * 55)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae  = mean_absolute_error(y_test, preds)
        r2   = r2_score(y_test, preds)

        results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}
        print(f"{name}")
        print(f"  RMSE: {rmse:.3f} | MAE: {mae:.3f} | R²: {r2:.3f}")
        print()

        if r2 > best_r2:
            best_r2 = r2
            best_model = (name, model)

    print(f"✅ Best model: {best_model[0]} (R²: {best_r2:.3f})")

    # Save best model + label encoder
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model":    best_model[1],
            "name":     best_model[0],
            "features": features,
            "le":       le,
        }, f)

    print(f"✅ Model saved to {MODEL_PATH}")
    return results

# ── STEP 3: PREDICT ──────────────────────────────────────────────────
def predict_player(
        player_name: str,
        team_abbr: str = None,
        age: float = None,
):
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not trained yet. Run train_models() first."}

    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    model = saved["model"]
    le    = saved["le"]

    # Get player's most recent season from DB
    with engine.connect() as conn:
        row = pd.read_sql(text("""
                               SELECT * FROM player_seasons
                               WHERE LOWER(player_name) LIKE :name
                               ORDER BY season DESC
                                   LIMIT 1
                               """), conn, params={"name": f"%{player_name.lower()}%"})

    if row.empty:
        return {"error": f"No data found for player: {player_name}"}

    latest = row.iloc[0]

    # Get rolling 3-season average
    with engine.connect() as conn:
        history = pd.read_sql(text("""
                                   SELECT pts FROM player_seasons
                                   WHERE LOWER(player_name) LIKE :name
                                   ORDER BY season DESC
                                       LIMIT 3
                                   """), conn, params={"name": f"%{player_name.lower()}%"})

    roll3 = history["pts"].mean() if not history.empty else latest["pts"]

    # Encode team
    team = team_abbr or latest["team_abbr"]
    try:
        team_enc = le.transform([team])[0]
    except:
        team_enc = 0

    features = pd.DataFrame([{
        "prev_pts":     latest["pts"],
        "prev_reb":     latest["reb"],
        "prev_ast":     latest["ast"],
        "prev_usg":     latest["usg_pct"],
        "prev_ts":      latest["ts_pct"],
        "prev_net":     latest["net_rating"],
        "roll3_pts":    roll3,
        "team_encoded": team_enc,
        "age":          age or (latest["age"] + 1),
    }])

    prediction = model.predict(features)[0]

    # Confidence interval (±1.5 * RMSE approx)
    margin = 1.5 * 3.2
    return {
        "player":            player_name,
        "predicted_pts":     round(float(prediction), 1),
        "confidence_low":    round(float(prediction - margin), 1),
        "confidence_high":   round(float(prediction + margin), 1),
        "based_on_season":   latest["season"],
        "model_used":        saved["name"],
    }

# ── RUN ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_models()

    # Test predictions
    print("\n── Test Predictions ──────────────────────────")
    for player in ["LeBron James", "Stephen Curry", "Nikola Jokic"]:
        result = predict_player(player)
        print(f"{player}: {result}")
