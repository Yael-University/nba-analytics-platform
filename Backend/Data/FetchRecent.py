"""
Fetch 2023-24 and 2024-25 NBA data from nba_api and load into the database.
Run: python3 -m Backend.Data.FetchRecent  (from project root, with venv2 active)
"""
import time
import sys
import os
import pandas as pd
from sqlalchemy import text

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine

from nba_api.stats.endpoints import leaguedashplayerstats, leaguegamelog

SEASONS = ["2023-24", "2024-25", "2025-26"]


def fetch_player_seasons(season):
    print(f"  Fetching basic stats for {season}...")
    basic = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        per_mode_detailed="PerGame",
    ).get_data_frames()[0]
    time.sleep(1)

    print(f"  Fetching advanced stats for {season}...")
    adv = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        per_mode_detailed="PerGame",
        measure_type_detailed_defense="Advanced",
    ).get_data_frames()[0]
    time.sleep(1)

    merged = basic[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "GP",
                     "PTS", "REB", "AST"]].merge(
        adv[["PLAYER_ID", "NET_RATING", "USG_PCT", "TS_PCT", "AST_PCT",
             "OREB_PCT", "DREB_PCT"]],
        on="PLAYER_ID"
    )

    df = pd.DataFrame({
        "player_name": merged["PLAYER_NAME"],
        "team_abbr":   merged["TEAM_ABBREVIATION"],
        "age":         merged["AGE"],
        "season":      season,
        "gp":          merged["GP"],
        "pts":         merged["PTS"],
        "reb":         merged["REB"],
        "ast":         merged["AST"],
        "net_rating":  merged["NET_RATING"],
        "usg_pct":     merged["USG_PCT"],
        "ts_pct":      merged["TS_PCT"],
        "ast_pct":     merged["AST_PCT"],
        "oreb_pct":    merged["OREB_PCT"],
        "dreb_pct":    merged["DREB_PCT"],
    })

    # Skip rows already in DB for this season
    with engine.connect() as conn:
        existing = pd.read_sql(
            text("SELECT player_name FROM player_seasons WHERE season = :s"),
            conn, params={"s": season}
        )["player_name"].tolist()

    df = df[~df["player_name"].isin(existing)]
    if df.empty:
        print(f"  No new player season rows to insert for {season}.")
        return 0

    df.to_sql("player_seasons", engine, if_exists="append", index=False)
    print(f"  Inserted {len(df)} player season rows for {season}.")
    return len(df)


def fetch_games(season):
    # season year key used in games table: "2023" for 2023-24, etc.
    year_key = season.split("-")[0]

    # Check already loaded
    with engine.connect() as conn:
        count = conn.execute(
            text("SELECT COUNT(*) FROM games WHERE season = :s"),
            {"s": year_key}
        ).scalar()
    if count and count > 0:
        print(f"  Games for season {year_key} already in DB ({count} rows). Skipping.")
        return 0

    print(f"  Fetching game log for {season}...")
    gl = leaguegamelog.LeagueGameLog(season=season).get_data_frames()[0]
    time.sleep(1)

    # "vs." in MATCHUP = home game
    home = gl[gl["MATCHUP"].str.contains("vs\\.")].copy()

    with engine.connect() as conn:
        team_ids = pd.read_sql("SELECT team_id FROM teams", conn)["team_id"].tolist()

    rows = []
    for _, row in home.iterrows():
        game_id = int(row["GAME_ID"])
        home_id = int(row["TEAM_ID"])
        home_pts = row["PTS"]

        # Find away row
        away_rows = gl[gl["GAME_ID"] == row["GAME_ID"]]
        away_rows = away_rows[away_rows["TEAM_ID"] != home_id]
        if away_rows.empty:
            continue
        away_row = away_rows.iloc[0]
        away_id = int(away_row["TEAM_ID"])
        away_pts = away_row["PTS"]

        if home_id not in team_ids or away_id not in team_ids:
            continue

        winner = home_id if (home_pts or 0) > (away_pts or 0) else away_id

        rows.append({
            "game_id":         game_id,
            "game_date":       pd.to_datetime(row["GAME_DATE"]),
            "season":          year_key,
            "game_type":       "Regular Season",
            "home_team_id":    home_id,
            "away_team_id":    away_id,
            "home_team_score": home_pts,
            "away_team_score": away_pts,
            "winner_team_id":  winner,
            "arena":           None,
            "attendance":      None,
        })

    if not rows:
        print(f"  No new game rows for {season}.")
        return 0

    df = pd.DataFrame(rows).drop_duplicates(subset=["game_id"])
    df.to_sql("games", engine, if_exists="append", index=False)
    print(f"  Inserted {len(df)} games for {season} (year key: {year_key}).")
    return len(df)


if __name__ == "__main__":
    total_players = 0
    total_games = 0

    for season in SEASONS:
        print(f"\n=== {season} ===")
        try:
            total_players += fetch_player_seasons(season)
        except Exception as e:
            print(f"  ERROR fetching player seasons for {season}: {e}")
        try:
            total_games += fetch_games(season)
        except Exception as e:
            print(f"  ERROR fetching games for {season}: {e}")

    print(f"\nDone. Added {total_players} player season rows and {total_games} game rows.")
