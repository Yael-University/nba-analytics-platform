from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from Backend.Database import engine
from Backend.ML.Player_Performance_Predictor import predict_player
from Backend.ML.Winning_Team_Predictor import predict_winner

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

@app.get("/teams/{team_id}")
def get_team(team_id: int):
    with engine.connect() as conn:
        # Get team info
        team_result = conn.execute(text(
            "SELECT * FROM teams WHERE team_id = :id"
        ), {"id": team_id})
        team_row = team_result.fetchone()
        
        if not team_row:
            return {"error": "Team not found"}
        
        team = dict(team_row._mapping)
        
        # Get roster - players who played for this team (use most recent season)
        roster_result = conn.execute(text("""
            SELECT DISTINCT ON (ps.player_name) 
                ps.player_name, ps.season, ps.pts, ps.reb, ps.ast, ps.gp,
                p.player_id, p.position, p.height_inches, p.weight_lbs
            FROM player_seasons ps
            LEFT JOIN players p ON LOWER(p.full_name) = LOWER(ps.player_name)
            WHERE ps.team_abbr = :abbr
            ORDER BY ps.player_name, ps.season DESC
        """), {"abbr": team["abbreviation"]})
        
        team["roster"] = [dict(row._mapping) for row in roster_result]
        
        # Add team logo URL
        team["logo_url"] = f"https://cdn.nba.com/logos/nba/{team_id}/global/L/logo.svg"
        
        return team

@app.get("/teams/{team_id}/stats")
def get_team_stats(team_id: int, season: str = Query(None)):
    with engine.connect() as conn:
        # Get team info first
        team = conn.execute(text(
            "SELECT abbreviation, nickname FROM teams WHERE team_id = :id"
        ), {"id": team_id}).fetchone()
        
        if not team:
            return {"error": "Team not found"}
        
        # Build query for team games
        query = """
            SELECT 
                COUNT(*) as games_played,
                SUM(CASE WHEN winner_team_id = :tid THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN winner_team_id != :tid THEN 1 ELSE 0 END) as losses,
                AVG(CASE WHEN home_team_id = :tid THEN home_team_score ELSE away_team_score END) as avg_points_scored,
                AVG(CASE WHEN home_team_id = :tid THEN away_team_score ELSE home_team_score END) as avg_points_allowed
            FROM games
            WHERE (home_team_id = :tid OR away_team_id = :tid)
            AND home_team_score IS NOT NULL
        """
        params = {"tid": team_id}
        
        if season:
            query += " AND season = :season"
            params["season"] = season
        
        result = conn.execute(text(query), params)
        stats = dict(result.fetchone()._mapping)
        
        # Calculate win percentage
        if stats["games_played"] > 0:
            stats["win_pct"] = round(stats["wins"] / stats["games_played"], 3)
        else:
            stats["win_pct"] = 0.0
        
        stats["team_name"] = team.nickname
        stats["team_abbr"] = team.abbreviation
        
        return stats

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

# ── PLAYER COMPARISON ────────────────────────────────────────────────
@app.get("/players/compare")
def compare_players(player1_id: int = Query(...), player2_id: int = Query(...), season: str = Query(None)):
    with engine.connect() as conn:
        # Get both players' info
        players_data = []
        
        for pid in [player1_id, player2_id]:
            player = conn.execute(text(
                "SELECT * FROM players WHERE player_id = :id"
            ), {"id": pid}).fetchone()
            
            if not player:
                return {"error": f"Player with ID {pid} not found"}
            
            player_dict = dict(player._mapping)
            
            # Get their most recent or specified season stats
            stats_query = """
                SELECT * FROM player_seasons
                WHERE LOWER(player_name) LIKE :name
            """
            params = {"name": f"%{player_dict['full_name'].lower()}%"}
            
            if season:
                stats_query += " AND season = :season"
                params["season"] = season
            else:
                stats_query += " ORDER BY season DESC LIMIT 1"
            
            stats = conn.execute(text(stats_query), params).fetchone()
            
            if stats:
                player_dict["stats"] = dict(stats._mapping)
            else:
                player_dict["stats"] = None
            
            player_dict["headshot_url"] = f"https://cdn.nba.com/headshots/nba/latest/1040x760/{pid}.png"
            players_data.append(player_dict)
        
        return {
            "player1": players_data[0],
            "player2": players_data[1],
            "season": season if season else "Most Recent"
        }

# ── PLAYER STREAK (HOT/COLD TRACKER) ─────────────────────────────────
@app.get("/players/{player_id}/streak")
def get_player_streak(player_id: int):
    with engine.connect() as conn:
        player = conn.execute(text(
            "SELECT full_name FROM players WHERE player_id = :id"
        ), {"id": player_id}).fetchone()
        
        if not player:
            return {"error": "Player not found"}
        
        # Get the player's most recent season stats
        recent_season = conn.execute(text("""
            SELECT * FROM player_seasons
            WHERE LOWER(player_name) LIKE :name
            ORDER BY season DESC
            LIMIT 1
        """), {"name": f"%{player.full_name.lower()}%"}).fetchone()
        
        if not recent_season:
            return {"error": "No season data found for player"}
        
        season_stats = dict(recent_season._mapping)
        season_avg_pts = season_stats.get("pts", 0)
        
        # For "last 5 games" we'll simulate by looking at multiple seasons
        # and taking a weighted recent average (this is a simplification)
        recent_seasons = conn.execute(text("""
            SELECT pts, season FROM player_seasons
            WHERE LOWER(player_name) LIKE :name
            ORDER BY season DESC
            LIMIT 3
        """), {"name": f"%{player.full_name.lower()}%"}).fetchall()
        
        if len(recent_seasons) >= 2:
            # Use most recent season as "hot" indicator
            recent_avg = recent_seasons[0].pts
            previous_avg = sum(s.pts for s in recent_seasons[1:]) / len(recent_seasons[1:])
            
            # Calculate percentage difference
            diff_pct = ((recent_avg - previous_avg) / previous_avg * 100) if previous_avg > 0 else 0
            
            # Determine if hot or cold
            if diff_pct > 10:
                status = "🔥 HOT"
                description = f"Scoring {abs(diff_pct):.1f}% above previous average"
            elif diff_pct < -10:
                status = "🥶 COLD"
                description = f"Scoring {abs(diff_pct):.1f}% below previous average"
            else:
                status = "😐 STEADY"
                description = "Maintaining consistent performance"
            
            return {
                "player_name": player.full_name,
                "status": status,
                "description": description,
                "recent_avg_pts": round(recent_avg, 1),
                "season_avg_pts": round(season_avg_pts, 1),
                "previous_avg_pts": round(previous_avg, 1),
                "diff_percentage": round(diff_pct, 1)
            }
        else:
            return {
                "player_name": player.full_name,
                "status": "📊 INSUFFICIENT DATA",
                "description": "Need more season data to determine streak",
                "season_avg_pts": round(season_avg_pts, 1)
            }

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

# ── UPCOMING GAMES ───────────────────────────────────────────────────
@app.get("/games/upcoming")
def get_upcoming_games(limit: int = 20):
    with engine.connect() as conn:
        # Get games without scores (upcoming) or games with future dates
        query = """
            SELECT g.*,
                   ht.nickname as home_team_name, ht.abbreviation as home_abbr,
                   ht.team_id as home_id,
                   at.nickname as away_team_name, at.abbreviation as away_abbr,
                   at.team_id as away_id
            FROM games g
            JOIN teams ht ON g.home_team_id = ht.team_id
            JOIN teams at ON g.away_team_id = at.team_id
            WHERE g.home_team_score IS NULL 
               OR g.away_team_score IS NULL
               OR g.game_date > CURRENT_TIMESTAMP
            ORDER BY g.game_date ASC
            LIMIT :limit
        """
        result = conn.execute(text(query), {"limit": limit})
        upcoming = [dict(row._mapping) for row in result]
        
        # Add ML predictions for each game
        for game in upcoming:
            try:
                prediction = predict_winner(game["home_id"], game["away_id"])
                game["prediction"] = prediction
            except Exception as e:
                game["prediction"] = {"error": str(e)}
        
        return upcoming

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

# ── PLAYER PREDICTION ────────────────────────────────────────────────
@app.get("/predict/player")
def predict_player_endpoint(
    player_name: str = Query(...),
    team_abbr:   str = Query(None),
    age:         float = Query(None),
):
    return predict_player(player_name, team_abbr, age)

# ── TEAM WIN PREDICTION ──────────────────────────────────────────────
@app.get("/predict/winner")
def predict_winner_endpoint(
    home_team_id: int = Query(...),
    away_team_id: int = Query(...),
):
    return predict_winner(home_team_id, away_team_id)
