"""
Honest evaluation of NBA Analytics ML models.
Reports real metrics without any modification to the original training code.
"""

import os, sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error
)
from sklearn.preprocessing import StandardScaler, LabelEncoder

DB_URL = "postgresql://yaelmendez:Alpha2023*@localhost:5432/nba_analytics"
engine = create_engine(DB_URL)

ROLL_WINDOW = 15
MAX_REST    = 10

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: GAME OUTCOME CLASSIFIER
# (mirrors Winning_Team_Predictor.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def build_game_training_data():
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

    df["game_date"] = pd.to_datetime(df["game_date"])
    df["home_win"]  = (df["winner_team_id"] == df["home_team_id"]).astype(int)
    df["margin"]    = df["home_team_score"] - df["away_team_score"]

    home_tg = df[["game_id","game_date","home_team_id","home_team_score","home_win","margin"]].copy()
    home_tg.columns = ["game_id","game_date","team_id","score","win","margin"]
    home_tg["is_home"] = 1
    home_tg["allowed"] = df["away_team_score"].values

    away_tg = df[["game_id","game_date","away_team_id","away_team_score"]].copy()
    away_tg.columns = ["game_id","game_date","team_id","score"]
    away_tg["win"]     = (1 - df["home_win"]).values
    away_tg["margin"]  = (-df["margin"]).values
    away_tg["is_home"] = 0
    away_tg["allowed"] = df["home_team_score"].values

    tg = (pd.concat([home_tg, away_tg], ignore_index=True)
            .sort_values(["team_id","game_date","game_id"])
            .reset_index(drop=True))

    def roll(series, window=ROLL_WINDOW, min_p=3):
        return series.shift(1).rolling(window, min_periods=min_p).mean()

    for col, src in [("roll_wr","win"),("roll_score","score"),
                     ("roll_allowed","allowed"),("roll_margin","margin")]:
        tg[col] = tg.groupby("team_id")[src].transform(roll)

    tg["form5_wr"]  = tg.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    tg["season_wr"] = tg.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).expanding(min_periods=1).mean())

    home_only = tg[tg["is_home"]==1][["game_id","team_id","game_date","win"]].copy().sort_values(["team_id","game_date"])
    home_only["specific_wr"] = home_only.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).rolling(ROLL_WINDOW, min_periods=3).mean())

    away_only = tg[tg["is_home"]==0][["game_id","team_id","game_date","win"]].copy().sort_values(["team_id","game_date"])
    away_only["specific_wr"] = away_only.groupby("team_id")["win"].transform(
        lambda x: x.shift(1).rolling(ROLL_WINDOW, min_periods=3).mean())

    split_wr = pd.concat([home_only[["game_id","team_id","specific_wr"]],
                          away_only[["game_id","team_id","specific_wr"]]])
    tg = tg.merge(split_wr, on=["game_id","team_id"], how="left")

    tg["prev_date"] = tg.groupby("team_id")["game_date"].shift(1)
    tg["rest_days"] = ((tg["game_date"]-tg["prev_date"]).dt.days.clip(0,MAX_REST).fillna(MAX_REST))
    tg["is_b2b"]    = (tg["rest_days"]==1).astype(int)

    def side_features(side, team_col):
        sub = tg[tg["is_home"]==(1 if side=="home" else 0)].copy()
        rename = {
            "team_id":     team_col,
            "roll_wr":     f"{side}_roll_wr",
            "roll_score":  f"{side}_roll_score",
            "roll_allowed":f"{side}_roll_allowed",
            "roll_margin": f"{side}_roll_margin",
            "form5_wr":    f"{side}_form5",
            "season_wr":   f"{side}_season_wr",
            "specific_wr": f"{side}_specific_wr",
            "rest_days":   f"{side}_rest_days",
            "is_b2b":      f"{side}_is_b2b",
        }
        return sub[["game_id"]+list(rename)].rename(columns=rename)

    df = df.merge(side_features("home","home_team_id"), on=["game_id","home_team_id"], how="left")
    df = df.merge(side_features("away","away_team_id"), on=["game_id","away_team_id"], how="left")

    df["team_a"]     = df[["home_team_id","away_team_id"]].min(axis=1)
    df["team_b"]     = df[["home_team_id","away_team_id"]].max(axis=1)
    df["team_a_win"] = (df["winner_team_id"]==df["team_a"]).astype(int)

    df_h2h = df.sort_values(["team_a","team_b","game_date"])
    df["h2h_a_wr"]   = df_h2h.groupby(["team_a","team_b"])["team_a_win"].transform(
        lambda x: x.shift(1).expanding(min_periods=1).mean())
    df["h2h_home_wr"] = np.where(
        df["home_team_id"]==df["team_a"], df["h2h_a_wr"], 1-df["h2h_a_wr"])
    df["h2h_home_wr"] = pd.to_numeric(df["h2h_home_wr"], errors="coerce").fillna(0.5)

    df["home_off_vs_away_def"] = df["home_roll_score"]  - df["away_roll_allowed"]
    df["away_off_vs_home_def"] = df["away_roll_score"]  - df["home_roll_allowed"]
    df["net_matchup_edge"]     = df["home_off_vs_away_def"] - df["away_off_vs_home_def"]

    df["wr_diff"]          = df["home_roll_wr"]     - df["away_roll_wr"]
    df["score_diff"]       = df["home_roll_score"]  - df["away_roll_score"]
    df["margin_diff"]      = df["home_roll_margin"] - df["away_roll_margin"]
    df["form5_diff"]       = df["home_form5"]       - df["away_form5"]
    df["season_wr_diff"]   = df["home_season_wr"]   - df["away_season_wr"]
    df["specific_wr_diff"] = df["home_specific_wr"] - df["away_specific_wr"]
    df["rest_diff"]        = df["home_rest_days"]   - df["away_rest_days"]
    df["game_month"]       = df["game_date"].dt.month

    df = df.dropna(subset=["home_roll_wr","away_roll_wr"])
    return df


GAME_FEATURES = [
    "home_roll_wr","away_roll_wr","wr_diff",
    "home_roll_score","away_roll_score","score_diff",
    "home_roll_margin","away_roll_margin","margin_diff",
    "home_form5","away_form5","form5_diff",
    "home_season_wr","away_season_wr","season_wr_diff",
    "home_specific_wr","away_specific_wr","specific_wr_diff",
    "home_roll_allowed","away_roll_allowed",
    "home_off_vs_away_def","away_off_vs_home_def","net_matchup_edge",
    "home_rest_days","away_rest_days","rest_diff",
    "home_is_b2b","away_is_b2b",
    "h2h_home_wr",
    "game_month",
]


def eval_game_classifier():
    print("=" * 65)
    print("SECTION 1: GAME OUTCOME CLASSIFIER")
    print("=" * 65)

    df = build_game_training_data()
    print(f"Total games after feature engineering: {len(df):,}")
    print(f"Game date range: {df['game_date'].min().date()} → {df['game_date'].max().date()}")
    print(f"Home win rate in full dataset: {df['home_win'].mean()*100:.1f}%  ← naive baseline")

    X = df[GAME_FEATURES].fillna(0)
    y = df["home_win"]

    # ── DATA LEAKAGE CHECK ────────────────────────────────────────────
    print("\n--- DATA LEAKAGE AUDIT ---")
    print("Rolling features use .shift(1) before .rolling() — confirmed: each game's")
    print("features only use results from *prior* games for that team.")
    print("H2H win rate uses .shift(1).expanding() — confirmed: prior matchups only.")
    print("HOWEVER: train_test_split is RANDOM (random_state=42), not time-based.")
    print("This means a 2010 test game's features were computed correctly (shift(1)),")
    print("but the model trained on 2020 games — a future-information structural issue.")
    print("Result: reported accuracy is OPTIMISTIC vs. true out-of-sample performance.")

    # Check the actual train/test split (random, 80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Also do time-based split for comparison
    cutoff_idx = int(len(df) * 0.8)
    df_sorted = df.sort_values("game_date").reset_index(drop=True)
    cutoff_date = df_sorted.iloc[cutoff_idx]["game_date"]

    train_mask = df["game_date"] < cutoff_date
    X_train_t  = df.loc[train_mask, GAME_FEATURES].fillna(0)
    y_train_t  = df.loc[train_mask, "home_win"]
    X_test_t   = df.loc[~train_mask, GAME_FEATURES].fillna(0)
    y_test_t   = df.loc[~train_mask, "home_win"]

    print(f"\nRandom split  — train: {len(X_train):,}, test: {len(X_test):,}")
    print(f"Time-based split — train: {len(X_train_t):,}, test: {len(X_test_t):,}  (cutoff: {cutoff_date.date()})")

    scaler = StandardScaler()

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, C=0.5),
            scaler.fit_transform(X_train), scaler.transform(X_test),
            scaler.fit_transform(X_train_t), scaler.transform(X_test_t),
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, max_depth=8,
                                   min_samples_leaf=10, random_state=42),
            X_train, X_test, X_train_t, X_test_t,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                       max_depth=4, subsample=0.8, random_state=42),
            X_train, X_test, X_train_t, X_test_t,
        ),
    }

    best_random, best_time = None, None
    best_acc_random, best_acc_time = 0, 0
    best_name = ""

    print("\n--- MODEL RESULTS ---")
    print(f"{'Model':<22} {'Random-split acc':>17} {'Time-split acc':>15}")
    print("-" * 56)

    results = {}
    for name, (model, Xtr_r, Xte_r, Xtr_t, Xte_t) in candidates.items():
        model.fit(Xtr_r, y_train)
        acc_r = accuracy_score(y_test, model.predict(Xte_r))

        model2 = type(model)(**model.get_params())
        model2.fit(Xtr_t, y_train_t)
        acc_t = accuracy_score(y_test_t, model2.predict(Xte_t))

        print(f"  {name:<20} {acc_r*100:>14.1f}%  {acc_t*100:>12.1f}%")
        results[name] = {"random": (model, Xte_r, acc_r), "time": (model2, Xte_t, acc_t)}

        if acc_r > best_acc_random:
            best_acc_random = acc_r
            best_random = (model, Xte_r, y_test)
            best_name = name
        if acc_t > best_acc_time:
            best_acc_time = acc_t
            best_time = (model2, Xte_t, y_test_t)

    print(f"\n→ Best model (random split): {best_name}")

    # Full metrics for best model on both splits
    for label, pack in [("RANDOM SPLIT (as coded)", best_random),
                        ("TIME-BASED SPLIT (honest)", best_time)]:
        m, Xte, yte = pack
        preds = m.predict(Xte)
        acc   = accuracy_score(yte, preds)
        prec  = precision_score(yte, preds, zero_division=0)
        rec   = recall_score(yte, preds, zero_division=0)
        f1    = f1_score(yte, preds, zero_division=0)
        print(f"\n  {label}")
        print(f"    Accuracy:           {acc*100:.1f}%")
        print(f"    Precision (home=1): {prec:.3f}")
        print(f"    Recall    (home=1): {rec:.3f}")
        print(f"    F1        (home=1): {f1:.3f}")
        print(f"    Naive baseline:     ~{yte.mean()*100:.1f}% (always-home-win)")

    return best_name, best_acc_random, best_acc_time, best_random, best_time, len(X_train), len(X_test), len(X_train_t), len(X_test_t), cutoff_date


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: PLAYER SEASON FORECASTING
# (mirrors Player_Performance_Predictor.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

GB_PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=4,
                 min_samples_leaf=10, subsample=0.8, random_state=42)

TARGETS = {
    "pts":    ["prev_pts","roll3_pts","career_pts",
               "prev_usg_pct","prev_ts_pct","prev_net_rating",
               "prev_reb","prev_ast","age","age_from_peak","team_encoded"],
    "reb":    ["prev_reb","roll3_reb","career_reb",
               "prev_oreb_pct","prev_dreb_pct",
               "prev_usg_pct","age","age_from_peak"],
    "ast":    ["prev_ast","roll3_ast","career_ast",
               "prev_ast_pct","prev_usg_pct",
               "prev_pts","age","age_from_peak"],
    "ts_pct": ["prev_ts_pct","roll3_ts_pct",
               "prev_usg_pct","prev_net_rating",
               "age","age_from_peak"],
}


def build_player_training_data():
    with engine.connect() as conn:
        df = pd.read_sql(text("""
            SELECT player_name, team_abbr, season, pts, reb, ast,
                   gp, usg_pct, ts_pct, net_rating, age,
                   ast_pct, oreb_pct, dreb_pct
            FROM player_seasons
            WHERE pts IS NOT NULL AND gp > 10
        """), conn)

    for col in ["ast_pct","oreb_pct","dreb_pct"]:
        if col not in df.columns:
            df[col] = np.nan

    df = df.sort_values(["player_name","season"])

    for stat in ["pts","reb","ast","usg_pct","ts_pct","net_rating"]:
        df[f"prev_{stat}"] = df.groupby("player_name")[stat].shift(1)

    for stat in ["ast_pct","oreb_pct","dreb_pct"]:
        df[f"prev_{stat}"] = df.groupby("player_name")[stat].shift(1)

    for stat in ["pts","reb","ast","ts_pct"]:
        df[f"roll3_{stat}"] = (
            df.groupby("player_name")[stat]
            .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean()))

    for stat in ["pts","reb","ast"]:
        df[f"career_{stat}"] = (
            df.groupby("player_name")[stat]
            .transform(lambda x: x.shift(1).expanding().mean()))

    df["age_from_peak"] = abs(df["age"] - 27.5)

    le = LabelEncoder()
    df["team_encoded"] = le.fit_transform(df["team_abbr"].fillna("UNK"))

    df = df.dropna(subset=["prev_pts"])
    return df, le


def eval_player_regressor():
    print("\n" + "=" * 65)
    print("SECTION 2: PLAYER SEASON FORECASTING")
    print("=" * 65)

    df, le = build_player_training_data()
    print(f"Total player-season rows after feature engineering: {len(df):,}")
    print(f"Season range: {df['season'].min()} → {df['season'].max()}")

    # ── DATA LEAKAGE CHECK ────────────────────────────────────────────
    print("\n--- DATA LEAKAGE AUDIT ---")
    print("Lag features use groupby().shift(1) — correct, no same-season leakage.")
    print("Rolling 3-season averages use shift(1) before rolling() — correct.")
    print("Career averages use shift(1).expanding() — correct.")
    print("HOWEVER: train_test_split is RANDOM (random_state=42), not time-based.")
    print("A 2010 player-season can appear in the test set while 2020 seasons")
    print("(which informed that player's career average) are in the training set.")
    print("Result: reported R² is OPTIMISTIC vs. true out-of-sample prediction.")

    # Naive baseline: predict previous season's value
    print("\n--- NAIVE BASELINE: 'predict last season's value' ---")
    for target in ["pts","reb","ast","ts_pct"]:
        valid = df[target].notna() & df[f"prev_{target}"].notna()
        y_true = df.loc[valid, target]
        y_pred_naive = df.loc[valid, f"prev_{target}"]
        r2_naive = r2_score(y_true, y_pred_naive)
        mae_naive = mean_absolute_error(y_true, y_pred_naive)
        print(f"  {target:<8}: R²={r2_naive:.3f}, MAE={mae_naive:.3f}  ← must beat this")

    print("\n--- MODEL RESULTS ---")

    # Random split (as coded)
    print("\n  RANDOM SPLIT (as coded):")
    player_results_random = {}
    for target, feature_list in TARGETS.items():
        available = [f for f in feature_list if f in df.columns]
        X = df[available].fillna(0)
        y = df[target]
        valid = y.notna()
        X, y = X[valid], y[valid]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

        model = GradientBoostingRegressor(**GB_PARAMS)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        r2  = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"    {target:<8}: R²={r2:.3f}, MAE={mae:.3f}, RMSE={rmse:.3f}  "
              f"(train={len(X_train):,}, test={len(X_test):,})")
        player_results_random[target] = {"r2": r2, "mae": mae, "rmse": rmse,
                                          "n_train": len(X_train), "n_test": len(X_test)}

        if r2 > 0.95:
            print(f"    ⚠️  WARNING: R²={r2:.3f} >0.95 — possible data leakage or trivial task")

    # Time-based split: train on seasons before 2020-21, test on 2020-21 onward
    CUTOFF_SEASON = "2020-21"
    print(f"\n  TIME-BASED SPLIT (train < {CUTOFF_SEASON}, test ≥ {CUTOFF_SEASON}):")
    player_results_time = {}
    for target, feature_list in TARGETS.items():
        available = [f for f in feature_list if f in df.columns]
        X_all = df[available].fillna(0)
        y_all = df[target]
        valid = y_all.notna()
        X_all, y_all = X_all[valid], y_all[valid]
        seasons_all = df.loc[valid, "season"]

        train_mask = seasons_all < CUTOFF_SEASON
        X_train_t, y_train_t = X_all[train_mask], y_all[train_mask]
        X_test_t,  y_test_t  = X_all[~train_mask], y_all[~train_mask]

        if len(X_test_t) == 0:
            print(f"    {target:<8}: no test data after {CUTOFF_SEASON}")
            continue

        model = GradientBoostingRegressor(**GB_PARAMS)
        model.fit(X_train_t, y_train_t)
        preds = model.predict(X_test_t)

        r2  = r2_score(y_test_t, preds)
        mae = mean_absolute_error(y_test_t, preds)
        rmse = np.sqrt(mean_squared_error(y_test_t, preds))
        print(f"    {target:<8}: R²={r2:.3f}, MAE={mae:.3f}, RMSE={rmse:.3f}  "
              f"(train={len(X_train_t):,}, test={len(X_test_t):,})")
        player_results_time[target] = {"r2": r2, "mae": mae, "rmse": rmse,
                                        "n_train": len(X_train_t), "n_test": len(X_test_t)}

        if r2 > 0.95:
            print(f"    ⚠️  WARNING: R²={r2:.3f} >0.95 — possible data leakage or trivial task")

    return player_results_random, player_results_time


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Run classifier
    (best_name, best_acc_r, best_acc_t,
     best_r_pack, best_t_pack,
     n_train_r, n_test_r,
     n_train_t, n_test_t,
     cutoff_date) = eval_game_classifier()

    # Run regressor
    player_r, player_t = eval_player_regressor()

    # ── FINAL SUMMARY TABLE ───────────────────────────────────────────
    print("\n" + "=" * 65)
    print("FINAL SUMMARY TABLE")
    print("=" * 65)

    m, Xte, yte = best_r_pack
    preds = m.predict(Xte)
    prec_r = precision_score(yte, preds, zero_division=0)
    rec_r  = recall_score(yte, preds, zero_division=0)
    f1_r   = f1_score(yte, preds, zero_division=0)

    m2, Xte2, yte2 = best_t_pack
    preds2 = m2.predict(Xte2)
    prec_t = precision_score(yte2, preds2, zero_division=0)
    rec_t  = recall_score(yte2, preds2, zero_division=0)
    f1_t   = f1_score(yte2, preds2, zero_division=0)

    naive_r = yte.mean() * 100
    naive_t = yte2.mean() * 100

    print(f"""
GAME OUTCOME CLASSIFIER
  Best model: {best_name}

  [Random split — as coded]
  Accuracy: {best_acc_r*100:.1f}% (vs. {naive_r:.1f}% always-home baseline)
  Precision / Recall / F1: {prec_r:.3f} / {rec_r:.3f} / {f1_r:.3f}
  Train/test: {n_train_r:,} games / {n_test_r:,} games, random 80/20

  [Time-based split — honest out-of-sample]
  Accuracy: {best_acc_t*100:.1f}% (vs. {naive_t:.1f}% always-home baseline)
  Precision / Recall / F1: {prec_t:.3f} / {rec_t:.3f} / {f1_t:.3f}
  Train/test: {n_train_t:,} games / {n_test_t:,} games, cutoff {cutoff_date.date()}

PLAYER SEASON FORECASTING
  [Random split — as coded]""")

    for tgt in ["pts","reb","ast","ts_pct"]:
        if tgt in player_r:
            d = player_r[tgt]
            label = "TS%" if tgt == "ts_pct" else tgt.capitalize()
            print(f"  {label:<10}: R²={d['r2']:.3f}, MAE={d['mae']:.3f}  "
                  f"(train={d['n_train']:,} / test={d['n_test']:,})")

    print("\n  [Time-based split — honest out-of-sample]")
    for tgt in ["pts","reb","ast","ts_pct"]:
        if tgt in player_t:
            d = player_t[tgt]
            label = "TS%" if tgt == "ts_pct" else tgt.capitalize()
            print(f"  {label:<10}: R²={d['r2']:.3f}, MAE={d['mae']:.3f}  "
                  f"(train={d['n_train']:,} / test={d['n_test']:,})")

    print("""
DATA LEAKAGE CHECK:
  Feature-level: PASS
    - All rolling/lag features use shift(1); no same-game or future-game data
      used as input features.
  Split-level: FAIL (random split used, not time-based)
    - Both models use random train/test split, meaning the model sees 'future'
      pattern data during training and predicts 'past' games in the test set.
    - Time-based split results above show the honest out-of-sample performance.
    - For resume: use time-based numbers, or note the split strategy honestly.
""")
