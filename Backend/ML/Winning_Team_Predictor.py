import pandas as pd
import numpy as np
from sqlalchemy import text
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine

MODEL_PATH = os.path.join(os.path.dirname(__file__), "team_model.pkl")

# ── STEP 1: BUILD TRAINING DATA ──────────────────────────────────────
def build_training_data():
    print("Building team training data...")

    with engine.connect() as conn:
        df = pd.read_sql(text("""
                              SELECT
                                  g.game_id,
                                  g.game_date,
                                  g.season,
                                  g.home_team_id,
                                  g.away_team_id,
                                  g.home_team_score,
                                  g.away_team_score,
                                  g.winner_team_id,
                                  ht.abbreviation as home_abbr,
                                  at.abbreviation as away_abbr
                              FROM games g
                                       JOIN teams ht ON g.home_team_id = ht.team_id
                                       JOIN teams at ON g.away_team_id = at.team_id
                              WHERE g.home_team_score IS NOT NULL
                                AND g.away_team_score IS NOT NULL
                              ORDER BY g.game_date ASC
                              """), conn)

    print(f"  Loaded {len(df)} games")

    # ── Feature Engineering ──────────────────────────────────────────
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["home_win"]  = (df["winner_team_id"] == df["home_team_id"]).astype(int)

    # Compute rolling win rate per team (last 10 games)
    team_stats = {}

    home_win_rates  = []
    away_win_rates  = []
    home_avg_scores = []
    away_avg_scores = []

    for _, row in df.iterrows():
        h = row["home_team_id"]
        a = row["away_team_id"]

        # Get rolling stats for each team
        h_wins  = team_stats.get(h, {"wins": [], "scores": []})
        a_wins  = team_stats.get(a, {"wins": [], "scores": []})

        h_wr = np.mean(h_wins["wins"][-10:])  if h_wins["wins"]  else 0.5
        a_wr = np.mean(a_wins["wins"][-10:])  if a_wins["wins"]  else 0.5
        h_sc = np.mean(h_wins["scores"][-10:]) if h_wins["scores"] else 105.0
        a_sc = np.mean(a_wins["scores"][-10:]) if a_wins["scores"] else 105.0

        home_win_rates.append(h_wr)
        away_win_rates.append(a_wr)
        home_avg_scores.append(h_sc)
        away_avg_scores.append(a_sc)

        # Update team stats after this game
        h_won = 1 if row["winner_team_id"] == h else 0
        a_won = 1 - h_won

        if h not in team_stats:
            team_stats[h] = {"wins": [], "scores": []}
        if a not in team_stats:
            team_stats[a] = {"wins": [], "scores": []}

        team_stats[h]["wins"].append(h_won)
        team_stats[h]["scores"].append(row["home_team_score"])
        team_stats[a]["wins"].append(a_won)
        team_stats[a]["scores"].append(row["away_team_score"])

    df["home_win_rate"]  = home_win_rates
    df["away_win_rate"]  = away_win_rates
    df["home_avg_score"] = home_avg_scores
    df["away_avg_score"] = away_avg_scores

    # Score differential feature
    df["win_rate_diff"]  = df["home_win_rate"]  - df["away_win_rate"]
    df["score_diff"]     = df["home_avg_score"] - df["away_avg_score"]

    print(f"  Training data ready: {len(df)} rows")
    return df

# ── STEP 2: TRAIN MODELS ─────────────────────────────────────────────
def train_models():
    df = build_training_data()

    features = [
        "home_win_rate",
        "away_win_rate",
        "home_avg_score",
        "away_avg_score",
        "win_rate_diff",
        "score_diff",
    ]
    target = "home_win"

    X = df[features].fillna(0)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression":      LogisticRegression(max_iter=1000),
        "Random Forest":            RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting (XGB)":  GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    best_model = None
    best_acc = 0

    print("\nTraining and evaluating models...")
    print("-" * 55)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc   = accuracy_score(y_test, preds)

        results[name] = {"Accuracy": acc}
        print(f"{name}")
        print(f"  Accuracy: {acc:.3f} ({acc*100:.1f}%)")
        print()

        if acc > best_acc:
            best_acc = acc
            best_model = (name, model)

    print(f"✅ Best model: {best_model[0]} (Accuracy: {best_acc:.3f})")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model":    best_model[1],
            "name":     best_model[0],
            "features": features,
        }, f)

    print(f"✅ Model saved to {MODEL_PATH}")
    return results

# ── STEP 3: PREDICT ──────────────────────────────────────────────────
def predict_winner(home_team_id: int, away_team_id: int):
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not trained yet. Run train_models() first."}

    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    model = saved["model"]

    # Get recent form for both teams from DB
    with engine.connect() as conn:
        def get_team_form(team_id):
            result = pd.read_sql(text("""
                                      SELECT
                                          home_team_score, away_team_score,
                                          home_team_id, winner_team_id
                                      FROM games
                                      WHERE home_team_id = :tid OR away_team_id = :tid
                                      ORDER BY game_date DESC
                                          LIMIT 10
                                      """), conn, params={"tid": team_id})
            return result

        home_games = get_team_form(home_team_id)
        away_games = get_team_form(away_team_id)

        teams = pd.read_sql(text(
            "SELECT team_id, nickname, abbreviation FROM teams"
        ), conn)

    # Calculate features for both teams
    def calc_features(games, team_id):
        if games.empty:
            return 0.5, 105.0

        wins = 0
        scores = []
        for _, g in games.iterrows():
            if g["home_team_id"] == team_id:
                scores.append(g["home_team_score"])
                if g["winner_team_id"] == team_id:
                    wins += 1
            else:
                scores.append(g["away_team_score"])
                if g["winner_team_id"] == team_id:
                    wins += 1

        win_rate = wins / len(games) if len(games) > 0 else 0.5
        avg_score = np.mean(scores) if scores else 105.0
        return win_rate, avg_score

    h_wr, h_sc = calc_features(home_games, home_team_id)
    a_wr, a_sc = calc_features(away_games, away_team_id)

    features = pd.DataFrame([{
        "home_win_rate":  h_wr,
        "away_win_rate":  a_wr,
        "home_avg_score": h_sc,
        "away_avg_score": a_sc,
        "win_rate_diff":  h_wr - a_wr,
        "score_diff":     h_sc - a_sc,
    }])

    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None

    home_team = teams[teams["team_id"] == home_team_id].iloc[0] if not teams[teams["team_id"] == home_team_id].empty else None
    away_team = teams[teams["team_id"] == away_team_id].iloc[0] if not teams[teams["team_id"] == away_team_id].empty else None

    return {
        "home_team":      home_team["nickname"] if home_team is not None else f"Team {home_team_id}",
        "away_team":      away_team["nickname"] if away_team is not None else f"Team {away_team_id}",
        "predicted_winner": home_team["nickname"] if (home_team is not None and prediction == 1) else (away_team["nickname"] if away_team is not None else "Unknown"),
        "home_win_prob":  round(float(prob[1] * 100), 1) if prob is not None else None,
        "away_win_prob":  round(float(prob[0] * 100), 1) if prob is not None else None,
        "model_used":     saved["name"],
    }

# ── RUN ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_models()

    # Test prediction
    print("\n── Test Prediction ──────────────────────────")
    result = predict_winner(1610612747, 1610612738)  # Lakers vs Celtics example
    print(result)
