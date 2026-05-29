import logging
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from fastapi import APIRouter, Query, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from Backend.Database import engine

log = logging.getLogger("nba_api")
router = APIRouter(prefix="/leaderboard", tags=["leaderboard"])

_VALID_STATS = ["pts", "reb", "ast", "usg_pct", "ts_pct", "net_rating"]


@router.get("")
def get_leaderboard(
    stat: str = Query("pts"),
    season: str = Query(None),
    limit: int = 10,
):
    if stat not in _VALID_STATS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid stat '{stat}'. Valid options: {_VALID_STATS}",
        )
    try:
        with engine.connect() as conn:
            query = f"""
                SELECT ps.player_name, ps.team_abbr, ps.season, ps.{stat},
                       p.player_id
                FROM player_seasons ps
                LEFT JOIN players p ON LOWER(p.full_name) = LOWER(ps.player_name)
                WHERE ps.{stat} IS NOT NULL
                  AND ps.gp >= 20
            """
            params = {}
            if season:
                query += " AND ps.season = :season"
                params["season"] = season
            query += f" ORDER BY ps.{stat} DESC LIMIT {limit}"

            result = conn.execute(text(query), params)
            return [dict(row._mapping) for row in result]
    except SQLAlchemyError as e:
        log.error("GET /leaderboard DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
