import logging
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from fastapi import APIRouter, Query, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from Backend.Database import engine

log = logging.getLogger("nba_api")
router = APIRouter(prefix="/teams", tags=["teams"])


@router.get("")
def get_teams():
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT * FROM teams ORDER BY nickname"))
            teams = [dict(row._mapping) for row in result]
            for t in teams:
                t['full_name'] = f"{t['city']} {t['nickname']}"
                t['logo_url'] = f"https://cdn.nba.com/logos/nba/{t['team_id']}/global/L/logo.svg"
            return teams
    except SQLAlchemyError as e:
        log.error("GET /teams DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/{team_id}")
def get_team(team_id: int):
    try:
        with engine.connect() as conn:
            team_result = conn.execute(
                text("SELECT * FROM teams WHERE team_id = :id"), {"id": team_id}
            )
            team_row = team_result.fetchone()
            if not team_row:
                raise HTTPException(status_code=404, detail=f"Team {team_id} not found")
            team = dict(team_row._mapping)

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
            team["logo_url"] = f"https://cdn.nba.com/logos/nba/{team_id}/global/L/logo.svg"
            return team
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /teams/%s DB error: %s", team_id, e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/{team_id}/stats")
def get_team_stats(team_id: int, season: str = Query(None)):
    try:
        with engine.connect() as conn:
            team = conn.execute(
                text("SELECT abbreviation, nickname FROM teams WHERE team_id = :id"),
                {"id": team_id}
            ).fetchone()
            if not team:
                raise HTTPException(status_code=404, detail=f"Team {team_id} not found")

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
            if stats["games_played"] > 0:
                stats["win_pct"] = round(stats["wins"] / stats["games_played"], 3)
            else:
                stats["win_pct"] = 0.0
            stats["team_name"] = team.nickname
            stats["team_abbr"] = team.abbreviation
            return stats
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /teams/%s/stats DB error: %s", team_id, e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
