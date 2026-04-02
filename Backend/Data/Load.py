import pandas as pd
import os
import glob
from sqlalchemy import text
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine

RAW = "Backend/Data/Raw"

# ── 1. LOAD TEAMS ────────────────────────────────────────────────────
def load_teams():
    print("Loading teams...")
    df = pd.read_csv(f"{RAW}/archive 2/teams.csv")
    mapped = pd.DataFrame({
        "team_id":      df["TEAM_ID"],
        "abbreviation": df["ABBREVIATION"],
        "nickname":     df["NICKNAME"],
        "city":         df["CITY"],
        "arena":        df["ARENA"],
        "year_founded": df["YEARFOUNDED"],
        "head_coach":   df["HEADCOACH"],
    })
    mapped = mapped.drop_duplicates(subset=["team_id"])
    mapped.to_sql("teams", engine, if_exists="append", index=False)
    print(f"Inserted {len(mapped)} teams")

# ── 2. LOAD PLAYERS ──────────────────────────────────────────────────
def load_players():
    print("Loading players...")
    df = pd.read_csv(f"{RAW}/archive (3)/Players.csv")
    mapped = pd.DataFrame({
        "player_id":     df["personId"],
        "first_name":    df["firstName"],
        "last_name":     df["lastName"],
        "full_name":     df["firstName"].fillna("") + " " + df["lastName"].fillna(""),
        "height_inches": df["heightInches"],
        "weight_lbs":    df["bodyWeightLbs"],
        "country":       df["country"],
        "college":       df["school"],
        "draft_year":    df["draftYear"],
        "draft_round":   df["draftRound"],
        "draft_number":  df["draftNumber"],
        "position":      df.apply(
            lambda r: "G" if r.get("guard") == 1
            else ("F" if r.get("forward") == 1
                  else ("C" if r.get("center") == 1 else None)), axis=1
        ),
    })
    mapped = mapped.drop_duplicates(subset=["player_id"])
    mapped.to_sql("players", engine, if_exists="append", index=False)
    print(f"Inserted {len(mapped)} players")

# ── 3. LOAD PLAYER SEASONS ───────────────────────────────────────────
def load_player_seasons():
    print("Loading player seasons...")
    df = pd.read_csv(f"{RAW}/all_seasons.csv")
    mapped = pd.DataFrame({
        "player_name": df["player_name"],
        "team_abbr":   df["team_abbreviation"],
        "age":         df["age"],
        "season":      df["season"],
        "gp":          df["gp"],
        "pts":         df["pts"],
        "reb":         df["reb"],
        "ast":         df["ast"],
        "net_rating":  df["net_rating"],
        "usg_pct":     df["usg_pct"],
        "ts_pct":      df["ts_pct"],
        "ast_pct":     df["ast_pct"],
        "oreb_pct":    df["oreb_pct"],
        "dreb_pct":    df["dreb_pct"],
    })
    mapped.to_sql("player_seasons", engine, if_exists="append", index=False)
    print(f"Inserted {len(mapped)} player seasons")

# ── 4. LOAD GAMES ────────────────────────────────────────────────────
def load_games():
    print("Loading games...")

    # Load from archive 2 (historical)
    df = pd.read_csv(f"{RAW}/archive 2/games.csv")
    mapped = pd.DataFrame({
        "game_id":          df["GAME_ID"],
        "game_date":        pd.to_datetime(df["GAME_DATE_EST"]),
        "season":           df["SEASON"].astype(str),
        "game_type":        "Regular Season",
        "home_team_id":     df["HOME_TEAM_ID"],
        "away_team_id":     df["VISITOR_TEAM_ID"],
        "home_team_score":  df["PTS_home"],
        "away_team_score":  df["PTS_away"],
        "winner_team_id":   df.apply(
            lambda r: r["HOME_TEAM_ID"] if r["HOME_TEAM_WINS"] == 1
            else r["VISITOR_TEAM_ID"], axis=1
        ),
        "arena":            None,
        "attendance":       None,
    })
    mapped = mapped.drop_duplicates(subset=["game_id"])

    # Only keep games where both teams exist in our teams table
    with engine.connect() as conn:
        team_ids = pd.read_sql("SELECT team_id FROM teams", conn)["team_id"].tolist()
    mapped = mapped[
        mapped["home_team_id"].isin(team_ids) &
        mapped["away_team_id"].isin(team_ids)
        ]

    mapped.to_sql("games", engine, if_exists="append", index=False)
    print(f"Inserted {len(mapped)} games")

# ── 5. LOAD SHOT CHARTS ──────────────────────────────────────────────
def load_shot_charts(limit_files=None):
    print("Loading shot charts...")
    files = sorted(glob.glob(f"{RAW}/nba/*.csv"))

    if limit_files:
        files = files[:limit_files]
        print(f"  Loading {limit_files} files (test mode)...")

    total = 0
    for i, fpath in enumerate(files):
        try:
            df = pd.read_csv(fpath)
            if df.empty or "shotX" not in df.columns:
                continue

            date_str = os.path.basename(fpath).replace(".csv", "")
            game_date = pd.to_datetime(date_str, format="%Y%m%d")

            mapped = pd.DataFrame({
                "match_id":   df["match_id"],
                "game_date":  game_date,
                "player_name": df["player"],
                "team":       df["team"],
                "shot_x":     df["shotX"],
                "shot_y":     df["shotY"],
                "shot_made":  df["made"].astype(str).str.lower() == "true",
                "shot_type":  df["shot_type"],
                "distance":   df["distance"],
                "quarter":    df["quarter"],
                "opponent":   df["opp"],
            })

            mapped.to_sql("shot_charts", engine, if_exists="append", index=False)
            total += len(mapped)

            if i % 100 == 0:
                print(f"  Processed {i}/{len(files)} files ({total} shots)...")

        except Exception as e:
            print(f"Skipped {fpath}: {e}")
            continue

    print(f"Inserted {total} total shots")

if __name__ == "__main__":
    load_teams()
    load_players()
    load_player_seasons()
    load_games()
    load_shot_charts(limit_files=None)

    print("Done! Your database is loaded.")
