from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine

app = FastAPI(title="NBA Analytics API")

# Allow React frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── TEAMS ────────────────────────────────────────────────────────────
@app.get("/teams")
def get_teams():
    with engine.connect() as conn:
        result = conn.execute(text("SELECT * FROM teams ORDER BY nickname"))
        return [dict(row._mapping) for row in result]

# ── PLAYERS ──────────────────────────────────────────────────────────
@app.get("/players")
def get_players(search: str = Query(None)):
    with engine.connect() as conn:
        if search:
            result = conn.execute(text(
                "SELECT * FROM players WHERE LOWER(full_name) LIKE :search ORDER BY full_name LIMIT 50"
            ), {"search": f"%{search.lower()}%"})
        else:
            result = conn.execute(text(
                "SELECT * FROM players ORDER BY full_name LIMIT 100"
            ))
        return [dict(row._mapping) for row in result]

@app.get("/players/{player_id}")
def get_player(player_id: int):
    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT * FROM players WHERE player_id = :id"
        ), {"id": player_id})
        row = result.fetchone()
        if not row:
            return {"error": "Player not found"}
        player = dict(row._mapping)

        # Get their season stats
        seasons = conn.execute(text(
            "SELECT * FROM player_seasons WHERE LOWER(player_name) LIKE :name ORDER BY season"
        ), {"name": f"%{player['full_name'].lower()}%"})
        player["seasons"] = [dict(s._mapping) for s in seasons]

        # Add headshot URL
        player["headshot_url"] = f"https://cdn.nba.com/headshots/nba/latest/1040x760/{player_id}.png"

        return player

# ── PLAYER SEASON STATS ──────────────────────────────────────────────
@app.get("/players/{player_id}/stats")
def get_player_stats(player_id: int, season: str = Query(None)):
    with engine.connect() as conn:
        player = conn.execute(text(
            "SELECT full_name FROM players WHERE player_id = :id"
        ), {"id": player_id}).fetchone()

        if not player:
            return {"error": "Player not found"}

        query = """
                SELECT * FROM player_seasons
                WHERE LOWER(player_name) LIKE :name \
                """
        params = {"name": f"%{player.full_name.lower()}%"}

        if season:
            query += " AND season = :season"
            params["season"] = season

        query += " ORDER BY season"
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

# ── SHOT CHARTS ──────────────────────────────────────────────────────
@app.get("/players/{player_id}/shots")
def get_shot_chart(
        player_id: int,
        season: str = Query(None),
        opponent: str = Query(None),
        shot_type: str = Query(None),
):
    with engine.connect() as conn:
        player = conn.execute(text(
            "SELECT full_name FROM players WHERE player_id = :id"
        ), {"id": player_id}).fetchone()

        if not player:
            return {"error": "Player not found"}

        query = """
                SELECT shot_x, shot_y, shot_made, shot_type, distance, quarter, opponent
                FROM shot_charts
                WHERE LOWER(player_name) LIKE :name \
                """
        params = {"name": f"%{player.full_name.lower()}%"}

        if season:
            query += " AND EXTRACT(YEAR FROM game_date) = :year"
            params["year"] = int(season[:4])
        if opponent:
            query += " AND opponent = :opponent"
            params["opponent"] = opponent
        if shot_type:
            query += " AND shot_type = :shot_type"
            params["shot_type"] = shot_type

        query += " LIMIT 5000"
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

# ── GAMES ────────────────────────────────────────────────────────────
@app.get("/games")
def get_games(
        team_id: int = Query(None),
        season: str = Query(None),
        limit: int = 50
):
    with engine.connect() as conn:
        query = """
                SELECT g.*,
                       ht.nickname as home_team_name, ht.abbreviation as home_abbr,
                       at.nickname as away_team_name, at.abbreviation as away_abbr
                FROM games g
                         JOIN teams ht ON g.home_team_id = ht.team_id
                         JOIN teams at ON g.away_team_id = at.team_id
                WHERE 1=1 \
                """
        params = {}

        if team_id:
            query += " AND (g.home_team_id = :team_id OR g.away_team_id = :team_id)"
            params["team_id"] = team_id
        if season:
            query += " AND g.season = :season"
            params["season"] = season

        query += f" ORDER BY g.game_date DESC LIMIT {limit}"
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

# ── HEAD TO HEAD ─────────────────────────────────────────────────────
@app.get("/head-to-head")
def head_to_head(team1_id: int, team2_id: int):
    with engine.connect() as conn:
        result = conn.execute(text("""
                                   SELECT g.*,
                                          ht.nickname as home_team_name,
                                          at.nickname as away_team_name
                                   FROM games g
                                            JOIN teams ht ON g.home_team_id = ht.team_id
                                            JOIN teams at ON g.away_team_id = at.team_id
                                   WHERE (g.home_team_id = :t1 AND g.away_team_id = :t2)
                                      OR (g.home_team_id = :t2 AND g.away_team_id = :t1)
                                   ORDER BY g.game_date DESC
                                       LIMIT 20
                                   """), {"t1": team1_id, "t2": team2_id})
        games = [dict(row._mapping) for row in result]

        # Win counts
        t1_wins = sum(1 for g in games if g["winner_team_id"] == team1_id)
        t2_wins = sum(1 for g in games if g["winner_team_id"] == team2_id)

        return {
            "team1_wins": t1_wins,
            "team2_wins": t2_wins,
            "games": games
        }

# ── LEADERBOARD ──────────────────────────────────────────────────────
@app.get("/leaderboard")
def get_leaderboard(
        stat: str = Query("pts"),
        season: str = Query(None),
        limit: int = 10
):
    valid_stats = ["pts", "reb", "ast", "usg_pct", "ts_pct", "net_rating"]
    if stat not in valid_stats:
        return {"error": f"Invalid stat. Choose from {valid_stats}"}

    with engine.connect() as conn:
        query = f"""
            SELECT player_name, team_abbr, season, {stat}
            FROM player_seasons
            WHERE {stat} IS NOT NULL
        """
        params = {}
        if season:
            query += " AND season = :season"
            params["season"] = season

        query += f" ORDER BY {stat} DESC LIMIT {limit}"
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]