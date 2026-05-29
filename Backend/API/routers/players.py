import logging
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from fastapi import APIRouter, Query, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from Backend.Database import engine

log = logging.getLogger("nba_api")
router = APIRouter(prefix="/players", tags=["players"])


@router.get("")
def get_players(search: str = Query(None)):
    try:
        with engine.connect() as conn:
            if search:
                s = search.lower()
                result = conn.execute(text("""
                    SELECT p.*
                    FROM players p
                    WHERE LOWER(p.full_name) LIKE :contains
                      AND p.player_id IN (
                          SELECT DISTINCT player_id FROM players
                          WHERE LOWER(full_name) LIKE :contains
                      )
                    ORDER BY
                        CASE WHEN LOWER(p.full_name) LIKE :starts THEN 0 ELSE 1 END,
                        CASE WHEN EXISTS(
                            SELECT 1 FROM player_seasons ps
                            WHERE LOWER(ps.player_name) = LOWER(p.full_name)
                        ) THEN 0 ELSE 1 END,
                        p.full_name
                    LIMIT 50
                """), {"contains": f"%{s}%", "starts": f"{s}%"})
            else:
                result = conn.execute(text(
                    "SELECT * FROM players ORDER BY full_name LIMIT 100"
                ))
            return [dict(row._mapping) for row in result]
    except SQLAlchemyError as e:
        log.error("GET /players DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/compare")
def compare_players(
    player1_id: int = Query(...),
    player2_id: int = Query(...),
    season: str = Query(None),
):
    try:
        with engine.connect() as conn:
            players_data = []
            for pid in [player1_id, player2_id]:
                player = conn.execute(
                    text("SELECT * FROM players WHERE player_id = :id"), {"id": pid}
                ).fetchone()
                if not player:
                    raise HTTPException(status_code=404, detail=f"Player {pid} not found")
                player_dict = dict(player._mapping)

                stats_query = "SELECT * FROM player_seasons WHERE LOWER(player_name) LIKE :name"
                params = {"name": f"%{player_dict['full_name'].lower()}%"}
                if season:
                    stats_query += " AND season = :season"
                    params["season"] = season
                else:
                    stats_query += " ORDER BY season DESC LIMIT 1"

                stats = conn.execute(text(stats_query), params).fetchone()
                player_dict["stats"] = dict(stats._mapping) if stats else None
                player_dict["headshot_url"] = f"https://cdn.nba.com/headshots/nba/latest/1040x760/{pid}.png"
                players_data.append(player_dict)

            return {
                "player1": players_data[0],
                "player2": players_data[1],
                "season": season if season else "Most Recent",
            }
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /players/compare DB error: %s", e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/{player_id}")
def get_player(player_id: int):
    try:
        with engine.connect() as conn:
            result = conn.execute(
                text("SELECT * FROM players WHERE player_id = :id"), {"id": player_id}
            )
            row = result.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Player {player_id} not found")
            player = dict(row._mapping)

            seasons = conn.execute(text(
                "SELECT * FROM player_seasons WHERE LOWER(player_name) LIKE :name ORDER BY season"
            ), {"name": f"%{player['full_name'].lower()}%"})
            player["seasons"] = [dict(s._mapping) for s in seasons]
            player["headshot_url"] = f"https://cdn.nba.com/headshots/nba/latest/1040x760/{player_id}.png"
            return player
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /players/%s DB error: %s", player_id, e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/{player_id}/stats")
def get_player_stats(player_id: int, season: str = Query(None)):
    try:
        with engine.connect() as conn:
            player = conn.execute(
                text("SELECT full_name FROM players WHERE player_id = :id"), {"id": player_id}
            ).fetchone()
            if not player:
                raise HTTPException(status_code=404, detail=f"Player {player_id} not found")

            query = "SELECT * FROM player_seasons WHERE LOWER(player_name) LIKE :name"
            params = {"name": f"%{player.full_name.lower()}%"}
            if season:
                query += " AND season = :season"
                params["season"] = season
            query += " ORDER BY season"

            result = conn.execute(text(query), params)
            return [dict(row._mapping) for row in result]
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /players/%s/stats DB error: %s", player_id, e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/{player_id}/streak")
def get_player_streak(player_id: int):
    try:
        with engine.connect() as conn:
            player = conn.execute(
                text("SELECT full_name FROM players WHERE player_id = :id"), {"id": player_id}
            ).fetchone()
            if not player:
                raise HTTPException(status_code=404, detail=f"Player {player_id} not found")

            recent_season = conn.execute(text("""
                SELECT * FROM player_seasons
                WHERE LOWER(player_name) LIKE :name
                ORDER BY season DESC LIMIT 1
            """), {"name": f"%{player.full_name.lower()}%"}).fetchone()

            if not recent_season:
                raise HTTPException(status_code=404, detail=f"No season data for player {player_id}")

            season_stats = dict(recent_season._mapping)
            season_avg_pts = season_stats.get("pts", 0)

            recent_seasons = conn.execute(text("""
                SELECT pts, season FROM player_seasons
                WHERE LOWER(player_name) LIKE :name
                ORDER BY season DESC LIMIT 3
            """), {"name": f"%{player.full_name.lower()}%"}).fetchall()

            if len(recent_seasons) >= 2:
                recent_avg = recent_seasons[0].pts
                previous_avg = sum(s.pts for s in recent_seasons[1:]) / len(recent_seasons[1:])
                diff_pct = ((recent_avg - previous_avg) / previous_avg * 100) if previous_avg > 0 else 0

                if diff_pct > 10:
                    status = "HOT"
                    description = f"Scoring {abs(diff_pct):.1f}% above previous average"
                elif diff_pct < -10:
                    status = "COLD"
                    description = f"Scoring {abs(diff_pct):.1f}% below previous average"
                else:
                    status = "STEADY"
                    description = "Maintaining consistent performance"

                return {
                    "player_name": player.full_name,
                    "status": status,
                    "description": description,
                    "recent_avg_pts": round(recent_avg, 1),
                    "season_avg_pts": round(season_avg_pts, 1),
                    "previous_avg_pts": round(previous_avg, 1),
                    "diff_percentage": round(diff_pct, 1),
                }
            else:
                return {
                    "player_name": player.full_name,
                    "status": "INSUFFICIENT DATA",
                    "description": "Need more season data to determine streak",
                    "season_avg_pts": round(season_avg_pts, 1),
                }
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /players/%s/streak DB error: %s", player_id, e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@router.get("/{player_id}/shots")
def get_shot_chart(
    player_id: int,
    season: str = Query(None),
    opponent: str = Query(None),
    shot_type: str = Query(None),
):
    try:
        with engine.connect() as conn:
            player = conn.execute(
                text("SELECT full_name FROM players WHERE player_id = :id"), {"id": player_id}
            ).fetchone()
            if not player:
                raise HTTPException(status_code=404, detail=f"Player {player_id} not found")

            query = """
                SELECT shot_x, shot_y, shot_made, shot_type, distance, quarter, opponent
                FROM shot_charts
                WHERE LOWER(player_name) LIKE :name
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
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        log.error("GET /players/%s/shots DB error: %s", player_id, e)
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
