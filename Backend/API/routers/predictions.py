import logging
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from fastapi import APIRouter, Query, HTTPException
from Backend.ML.Player_Performance_Predictor import predict_player
from Backend.ML.Winning_Team_Predictor import predict_winner

log = logging.getLogger("nba_api")
router = APIRouter(prefix="/predict", tags=["predictions"])


@router.get("/player")
def predict_player_endpoint(
    player_name: str = Query(...),
    team_abbr: str = Query(None),
    age: float = Query(None),
):
    try:
        result = predict_player(player_name, team_abbr, age)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        log.error("GET /predict/player error for '%s': %s", player_name, e)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@router.get("/winner")
def predict_winner_endpoint(
    home_team_id: int = Query(...),
    away_team_id: int = Query(...),
):
    try:
        result = predict_winner(home_team_id, away_team_id)
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result
    except HTTPException:
        raise
    except Exception as e:
        log.error("GET /predict/winner error (%s vs %s): %s", home_team_id, away_team_id, e)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
