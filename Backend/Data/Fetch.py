from nba_api.stats.endpoints import playergamelogs, shotchartdetail
from nba_api.stats.static import players
import pandas as pd
import time

# ── Get all active players ──────────────────────────────────────────
def get_all_players():
    all_players = players.get_active_players()
    df = pd.DataFrame(all_players)
    df = df.rename(columns={"id": "player_id"})
    return df[["player_id", "full_name"]]

# ── Get game logs for a player + season ────────────────────────────
def get_game_logs(player_id, season="2024-25"):
    try:
        logs = playergamelogs.PlayerGameLogs(
            player_id_nullable=player_id,
            season_nullable=season
        )
        df = logs.get_data_frames()[0]
        time.sleep(0.6)  # respect rate limit
        return df
    except Exception as e:
        print(f"Error fetching game logs for player {player_id}: {e}")
        return None

# ── Get shot chart for a player + season ───────────────────────────
def get_shot_chart(player_id, season="2024-25"):
    try:
        shots = shotchartdetail.ShotChartDetail(
            player_id=player_id,
            team_id=0,
            season_nullable=season,
            context_measure_simple="FGA"
        )
        df = shots.get_data_frames()[0]
        time.sleep(0.6)
        return df
    except Exception as e:
        print(f"Error fetching shot chart for player {player_id}: {e}")
        return None

# ── Test it ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Fetching active players...")
    players_df = get_all_players()
    print(f"Found {len(players_df)} players")
    print(players_df.head())

    # Test with LeBron James (player_id: 2544)
    print("\nFetching LeBron game logs...")
    logs = get_game_logs(2544)
    if logs is not None:
        print(f"Got {len(logs)} games")
        print(logs.head())