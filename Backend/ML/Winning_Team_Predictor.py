import pandas as pd
import numpy as np
from sqlalchemy import text
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import pickle
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "team_model.pkl")
ROLL_WINDOW = 15   # rolling form window (games)
MAX_REST    = 10   # cap rest days (10+ days treated equally)


# ── STEP 1: BUILD TRAINING DATA ──────────────────────────────────────
def build_training_data():
    print("Building team training data...")

    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT game_id, game_date,
                   home_team_id, away_team_id,
                   home_team_score, away_team_score,
                   winner_team_id
            FROM games
            WHERE home_team_score IS NOT NULL
              AND away_team_score IS NOT NULL
            ORDER BY game_date ASC
        """), conn)

    print(f"  Loaded {len(df)} games")

    df["game_date"] = pd.to_datetime(df["game_date"])
    df["home_win"]  = (df["winner_team_id"] == df["home_team_id"]).astype(int)
    df["margin"]    = df["home_team_score"] - df["away_team_score"]

    # ── 1. Build team-game records ────────────────────────────────────
    home_tg = df[["game_id", "game_date", "home_team_id",
                   "home_team_score", "home_win", "margin"]].copy()
    home_tg.columns = ["game_id", "game_date", "team_id", "score", "win", "margin"]
    home_tg["is_home"] = 1
    home_tg["allowed"] = df["away_team_score"].values

    away_tg = df[["game_id", "game_date", "away_team_id",
                   "away_team_score"]].copy()
    away_tg.columns = ["game_id", "game_date", "team_id", "score"]
    away_tg["win"]     = (1 - df["home_win"]).values
    away_tg["margin"]  = (-df["margin"]).values
    away_tg["is_home"] = 0
    away_tg["allowed"] = df["home_team_score"].values

    tg = (pd.concat([home_tg, away_tg], ignore_index=True)
            .sort_values(["team_id", "game_date", "game_id"])
            .reset_index(drop=True))

    def roll(series, window=ROLL_WINDOW, min_p=3):
        return series.shift(1).rolling(window, min_periods=min_p).mean()

    # ── 2. Overall rolling stats ──────────────────────────────────────
    for col, src in [("roll_wr", "win"), ("roll_score", "score"),
                     ("roll_allowed", "allowed"), ("roll_margin", "margin")]:
        tg[col] = tg.groupby("team_id")[src].transform(roll)

    tg["form5_wr"]    = tg.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    tg["season_wr"]   = tg.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).expanding(min_periods=1).mean())

    # ── 3. Home-specific / away-specific win rates ────────────────────
    home_only = (tg[tg["is_home"] == 1][["game_id", "team_id", "game_date", "win"]]
                 .copy().sort_values(["team_id", "game_date"]))
    home_only["specific_wr"] = home_only.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).rolling(ROLL_WINDOW, min_periods=3).mean())

    away_only = (tg[tg["is_home"] == 0][["game_id", "team_id", "game_date", "win"]]
                 .copy().sort_values(["team_id", "game_date"]))
    away_only["specific_wr"] = away_only.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).rolling(ROLL_WINDOW, min_periods=3).mean())

    split_wr = pd.concat([home_only[["game_id", "team_id", "specific_wr"]],
                          away_only[["game_id", "team_id", "specific_wr"]]])
    tg = tg.merge(split_wr, on=["game_id", "team_id"], how="left")

    # ── 4. Rest days & back-to-back flag ─────────────────────────────
    tg["prev_date"]  = tg.groupby("team_id")["game_date"].shift(1)
    tg["rest_days"]  = ((tg["game_date"] - tg["prev_date"])
                        .dt.days.clip(0, MAX_REST)
                        .fillna(MAX_REST))
    tg["is_b2b"]     = (tg["rest_days"] == 1).astype(int)

    # ── 5. Join all tg features back to games ────────────────────────
    def side_features(side, team_col):
        sub = tg[tg["is_home"] == (1 if side == "home" else 0)].copy()
        rename = {
            "team_id":     team_col,
            "roll_wr":     f"{side}_roll_wr",
            "roll_score":  f"{side}_roll_score",
            "roll_allowed":f"{side}_roll_allowed",
            "roll_margin": f"{side}_roll_margin",
            "form5_wr":    f"{side}_form5",
            "season_wr":   f"{side}_season_wr",
            "specific_wr": f"{side}_specific_wr",  # home-specific or away-specific
            "rest_days":   f"{side}_rest_days",
            "is_b2b":      f"{side}_is_b2b",
        }
        return sub[["game_id"] + list(rename)].rename(columns=rename)

    df = df.merge(side_features("home", "home_team_id"),
                  on=["game_id", "home_team_id"], how="left")
    df = df.merge(side_features("away", "away_team_id"),
                  on=["game_id", "away_team_id"], how="left")

    # ── 6. Head-to-head win rate (home team's h2h record vs away team) ─
    df["team_a"]    = df[["home_team_id", "away_team_id"]].min(axis=1)
    df["team_b"]    = df[["home_team_id", "away_team_id"]].max(axis=1)
    df["team_a_win"]= (df["winner_team_id"] == df["team_a"]).astype(int)

    df_h2h = df.sort_values(["team_a", "team_b", "game_date"])
    df["h2h_a_wr"]   = df_h2h.groupby(["team_a", "team_b"])["team_a_win"].transform(
        lambda x: x.shift(1).expanding(min_periods=1).mean())
    df["h2h_home_wr"] = np.where(
        df["home_team_id"] == df["team_a"],
        df["h2h_a_wr"], 1 - df["h2h_a_wr"])
    df["h2h_home_wr"] = pd.to_numeric(df["h2h_home_wr"], errors="coerce").fillna(0.5)

    # ── 7. Offensive vs defensive matchup ─────────────────────────────
    # positive = home offense outpaces away defense (and vice versa)
    df["home_off_vs_away_def"] = df["home_roll_score"]  - df["away_roll_allowed"]
    df["away_off_vs_home_def"] = df["away_roll_score"]  - df["home_roll_allowed"]
    df["net_matchup_edge"]     = df["home_off_vs_away_def"] - df["away_off_vs_home_def"]

    # ── 8. Differential features ──────────────────────────────────────
    df["wr_diff"]         = df["home_roll_wr"]      - df["away_roll_wr"]
    df["score_diff"]      = df["home_roll_score"]   - df["away_roll_score"]
    df["margin_diff"]     = df["home_roll_margin"]  - df["away_roll_margin"]
    df["form5_diff"]      = df["home_form5"]        - df["away_form5"]
    df["season_wr_diff"]  = df["home_season_wr"]    - df["away_season_wr"]
    df["specific_wr_diff"]= df["home_specific_wr"]  - df["away_specific_wr"]
    df["rest_diff"]       = df["home_rest_days"]    - df["away_rest_days"]

    # ── 9. Season phase ───────────────────────────────────────────────
    df["game_month"] = df["game_date"].dt.month

    df = df.dropna(subset=["home_roll_wr", "away_roll_wr"])
    print(f"  Training data ready: {len(df)} rows")
    return df


# ── FEATURE LIST ─────────────────────────────────────────────────────
FEATURES = [
    # Overall form
    "home_roll_wr",    "away_roll_wr",    "wr_diff",
    "home_roll_score", "away_roll_score", "score_diff",
    "home_roll_margin","away_roll_margin","margin_diff",
    "home_form5",      "away_form5",      "form5_diff",
    "home_season_wr",  "away_season_wr",  "season_wr_diff",
    # Home / away split win rates
    "home_specific_wr", "away_specific_wr", "specific_wr_diff",
    # Defensive matchup
    "home_roll_allowed",    "away_roll_allowed",
    "home_off_vs_away_def", "away_off_vs_home_def", "net_matchup_edge",
    # Rest / fatigue
    "home_rest_days", "away_rest_days", "rest_diff",
    "home_is_b2b",    "away_is_b2b",
    # Head-to-head
    "h2h_home_wr",
    # Season phase
    "game_month",
]


# ── STEP 2: TRAIN MODELS ─────────────────────────────────────────────
def train_models():
    df = build_training_data()

    X = df[FEATURES].fillna(0)
    y = df["home_win"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, C=0.5),
            X_train_sc, X_test_sc,
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, max_depth=8,
                                   min_samples_leaf=10, random_state=42),
            X_train, X_test,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                       max_depth=4, subsample=0.8, random_state=42),
            X_train, X_test,
        ),
    }

    best_model, best_acc, best_name, best_scaler = None, 0, "", None
    print("\nTraining and evaluating models...")
    print("-" * 55)

    for name, (model, Xtr, Xte) in candidates.items():
        model.fit(Xtr, y_train)
        acc = accuracy_score(y_test, model.predict(Xte))
        print(f"  {name}: {acc*100:.1f}%")
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name
            best_scaler = scaler if "Logistic" in name else None

    print(f"\n✅ Best: {best_name} ({best_acc*100:.1f}%)")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": best_model, "name": best_name,
                     "features": FEATURES, "scaler": best_scaler,
                     "accuracy": best_acc}, f)
    print(f"✅ Saved to {MODEL_PATH}")
    return best_acc


# ── HELPERS FOR PREDICTION ────────────────────────────────────────────
def _team_stats(conn, team_id: int, is_home_game: bool) -> dict:
    games = pd.read_sql(text("""
        SELECT game_date, home_team_id, away_team_id,
               home_team_score, away_team_score, winner_team_id
        FROM games
        WHERE (home_team_id = :tid OR away_team_id = :tid)
          AND home_team_score IS NOT NULL
        ORDER BY game_date DESC LIMIT 30
    """), conn, params={"tid": team_id})

    if games.empty:
        return dict(roll_wr=0.5, roll_score=105.0, roll_allowed=105.0,
                    roll_margin=0.0, form5_wr=0.5, season_wr=0.5,
                    specific_wr=0.5, rest_days=3, is_b2b=0)

    games["game_date"] = pd.to_datetime(games["game_date"])
    last_game          = games["game_date"].max()
    rest_days          = int(min((pd.Timestamp.today() - last_game).days, MAX_REST))

    scores, allowed, wins, margins = [], [], [], []
    home_wins, away_wins = [], []

    for _, g in games.iterrows():
        is_h   = int(g["home_team_id"]) == team_id
        score  = g["home_team_score"] if is_h else g["away_team_score"]
        opp    = g["away_team_score"]  if is_h else g["home_team_score"]
        won    = int(g["winner_team_id"] == team_id)
        scores.append(score); allowed.append(opp)
        wins.append(won);    margins.append(score - opp)
        (home_wins if is_h else away_wins).append(won)

    n    = min(len(wins), ROLL_WINDOW)
    sp   = home_wins[:ROLL_WINDOW] if is_home_game else away_wins[:ROLL_WINDOW]

    return dict(
        roll_wr      = float(np.mean(wins[:n])),
        roll_score   = float(np.mean(scores[:n])),
        roll_allowed = float(np.mean(allowed[:n])),
        roll_margin  = float(np.mean(margins[:n])),
        form5_wr     = float(np.mean(wins[:5])) if wins else 0.5,
        season_wr    = float(np.mean(wins)),
        specific_wr  = float(np.mean(sp)) if sp else 0.5,
        rest_days    = rest_days,
        is_b2b       = int(rest_days == 1),
    )


def _h2h_win_rate(conn, home_team_id: int, away_team_id: int) -> float:
    rows = pd.read_sql(text("""
        SELECT winner_team_id FROM games
        WHERE ((home_team_id = :h AND away_team_id = :a)
            OR (home_team_id = :a AND away_team_id = :h))
          AND home_team_score IS NOT NULL
        ORDER BY game_date DESC LIMIT 20
    """), conn, params={"h": home_team_id, "a": away_team_id})

    if rows.empty:
        return 0.5
    return float((rows["winner_team_id"] == home_team_id).mean())


# ── STEP 3: PREDICT ──────────────────────────────────────────────────
def predict_winner(home_team_id: int, away_team_id: int):
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not trained yet. Run train_models() first."}

    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    model, scaler = saved["model"], saved.get("scaler")

    with engine.connect() as conn:
        h     = _team_stats(conn, home_team_id, is_home_game=True)
        a     = _team_stats(conn, away_team_id, is_home_game=False)
        h2h   = _h2h_win_rate(conn, home_team_id, away_team_id)
        teams = pd.read_sql(
            text("SELECT team_id, nickname FROM teams"), conn)

    row = pd.DataFrame([{
        "home_roll_wr":       h["roll_wr"],
        "away_roll_wr":       a["roll_wr"],
        "wr_diff":            h["roll_wr"]      - a["roll_wr"],
        "home_roll_score":    h["roll_score"],
        "away_roll_score":    a["roll_score"],
        "score_diff":         h["roll_score"]   - a["roll_score"],
        "home_roll_margin":   h["roll_margin"],
        "away_roll_margin":   a["roll_margin"],
        "margin_diff":        h["roll_margin"]  - a["roll_margin"],
        "home_form5":         h["form5_wr"],
        "away_form5":         a["form5_wr"],
        "form5_diff":         h["form5_wr"]     - a["form5_wr"],
        "home_season_wr":     h["season_wr"],
        "away_season_wr":     a["season_wr"],
        "season_wr_diff":     h["season_wr"]    - a["season_wr"],
        "home_specific_wr":   h["specific_wr"],
        "away_specific_wr":   a["specific_wr"],
        "specific_wr_diff":   h["specific_wr"]  - a["specific_wr"],
        "home_roll_allowed":  h["roll_allowed"],
        "away_roll_allowed":  a["roll_allowed"],
        "home_off_vs_away_def": h["roll_score"] - a["roll_allowed"],
        "away_off_vs_home_def": a["roll_score"] - h["roll_allowed"],
        "net_matchup_edge":   (h["roll_score"]  - a["roll_allowed"]) -
                              (a["roll_score"]  - h["roll_allowed"]),
        "home_rest_days":     h["rest_days"],
        "away_rest_days":     a["rest_days"],
        "rest_diff":          h["rest_days"]    - a["rest_days"],
        "home_is_b2b":        h["is_b2b"],
        "away_is_b2b":        a["is_b2b"],
        "h2h_home_wr":        h2h,
        "game_month":         pd.Timestamp.today().month,
    }])

    X          = scaler.transform(row) if scaler is not None else row
    prediction = model.predict(X)[0]
    prob       = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None

    def name(tid):
        r = teams[teams["team_id"] == tid]
        return r.iloc[0]["nickname"] if not r.empty else f"Team {tid}"

    home_name = name(home_team_id)
    away_name = name(away_team_id)

    return {
        "home_team":        home_name,
        "away_team":        away_name,
        "predicted_winner": home_name if prediction == 1 else away_name,
        "home_win_prob":    round(float(prob[1]), 3) if prob is not None else None,
        "away_win_prob":    round(float(prob[0]), 3) if prob is not None else None,
        "h2h_home_win_rate":round(h2h, 3),
        "home_rest_days":   h["rest_days"],
        "away_rest_days":   a["rest_days"],
        "model_used":       saved["name"],
        "model_accuracy":   round(float(saved.get("accuracy", 0)), 3),
    }


# ── RUN ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_models()
    print("\n── Test ──────────────────────────────────────")
    print(predict_winner(1610612747, 1610612738))  # Lakers vs Celtics
