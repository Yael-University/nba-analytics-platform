import logging
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from fastapi import APIRouter, Query, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from Backend.Database import engine
from Backend.ML.Winning_Team_Predictor import predict_winner

log = logging.getLogger("nba_api")
router = APIRouter(tags=["games"])


@router.get("/games")
def get_games(
    team_id: int = Query(None),
    season: str = Query(None),
    limit: int = 50,
):
    try:
        with engine.connect() as conn:
            query = """
                SELECT g.*,
                       ht.nickname as home_team_name, ht.abbreviation as home_abbr,
                       at.nickname as away_team_name, at.abbreviation as away_abbr
                FROM games g
                JOIN teams ht ON g.home_team_id = ht.team_id
                JOIN teams at ON g.away_team_id = at.team_id
                WHERE 1=1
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
    except SQLAlchemyError as e:
        log.error("GET /games DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/games/upcoming")
def get_upcoming_games(limit: int = 20):
    try:
        with engine.connect() as conn:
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

        for game in upcoming:
            try:
                game["prediction"] = predict_winner(game["home_id"], game["away_id"])
            except Exception as e:
                log.warning("predict_winner failed for game %s: %s", game.get("game_id"), e)
                game["prediction"] = {"error": str(e)}

        return upcoming
    except SQLAlchemyError as e:
        log.error("GET /games/upcoming DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/head-to-head")
def head_to_head(team1_id: int, team2_id: int):
    try:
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

        t1_wins = sum(1 for g in games if g["winner_team_id"] == team1_id)
        t2_wins = sum(1 for g in games if g["winner_team_id"] == team2_id)
        return {"team1_wins": t1_wins, "team2_wins": t2_wins, "games": games}
    except SQLAlchemyError as e:
        log.error("GET /head-to-head DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
