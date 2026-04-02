NBA Analytics Platform

Project Structure

NBA_Analytics/
├── Backend/
│   ├── Database.py          # Database connection configuration
│   ├── API/
│   │   └── main.py          # FastAPI REST API endpoints
│   ├── Data/
│   │   ├── Load.py          # Data loading scripts
│   │   ├── Fetch.py         # NBA API data fetching
│   │   ├── Schema.sql       # Database schema
│   │   └── Raw/             # Raw CSV data files
│   └── ML/
│       └── model1.py        # Machine learning models
├── Frontend/                 # Frontend application
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables
└── .gitignore              # Git ignore file


Setup Instructions

1. Prerequisites
- Python 3.11+
- PostgreSQL database
- Git

2. Clone the Repository
bash
git clone <your-repo-url>
cd NBA_Analytics


3. Create Virtual Environment
bash
python3 -m venv .venv
source .venv/bin/activate  # On macOS/Linux

4. Install Dependencies
bash
pip install -r requirements.txt


5. Set Up Environment Variables
Create a `.env` file in the project root:
DB_HOST=localhost
DB_PORT=5432
DB_NAME=nba_analytics
DB_USER=your_username
DB_PASSWORD=your_password


6. Create Database
bash
# Connect to PostgreSQL
psql -U postgres

# Create database
CREATE DATABASE nba_analytics;
\q


7. Set Up Database Schema
bash
psql -U your_username -d nba_analytics -f Backend/Data/Schema.sql

8. Download Raw Data Files

**⚠️ IMPORTANT:** The raw data files are NOT included in this repository due to GitHub's file size limits (some files exceed 100MB).

You need to download the data files separately and place them in `Backend/Data/Raw/`:

- `Backend/Data/Raw/all_seasons.csv`
- `Backend/Data/Raw/archive (3)/` - Contains player and team statistics
- `Backend/Data/Raw/archive 2/` - Contains historical game data  
- `Backend/Data/Raw/nba/` - Contains shot chart data (20001031.csv through 20220321.csv)

9. Load Data into Database
```bash
cd Backend/Data
python Load.py
```

**Note:** Loading shot chart data can take time. The script is set to load all files by default. Adjust `limit_files` parameter in `Load.py` for testing.

Running the Application

Start the API Server
bash

Make sure you're in the project root and .venv is activated
source .venv/bin/activate

Run the API server
python -m uvicorn Backend.API.main:app --reload --port 8001


The API will be available at:
- **Base URL:** http://127.0.0.1:8001
- **Interactive Docs:** http://127.0.0.1:8001/docs
- **ReDoc:** http://127.0.0.1:8001/redoc

API Endpoints

Teams
`GET /teams` - Get all NBA teams

Players
`GET /players` - Get players (supports search query parameter)
`GET /players/{player_id}` - Get player details with seasons
`GET /players/{player_id}/stats` - Get player statistics
`GET /players/{player_id}/shots` - Get shot chart data

Games
`GET /games` - Get games (filter by team_id, season)
`GET /head-to-head?team1_id={id}&team2_id={id}` - Head-to-head matchups

Statistics
`GET /leaderboard?stat={stat}&season={season}&limit={n}` - Get leaderboards
Valid stats: `pts`, `reb`, `ast`, `usg_pct`, `ts_pct`, `net_rating`

Example API Calls
bash
Get all teams
curl http://127.0.0.1:8001/teams

Search for a player
curl "http://127.0.0.1:8001/players?search=lebron"

Get player details
curl http://127.0.0.1:8001/players/2544

Get points leaderboard
curl "http://127.0.0.1:8001/leaderboard?stat=pts&limit=10"

Data Sources

The project uses multiple NBA datasets:
Teams: Team information, arenas, coaches
Players: Player profiles, physical attributes, draft info
Player Seasons: Season-by-season statistics
Games: Historical game results
Shot Charts: Detailed shot location data

Development

Adding New Data
To fetch fresh data from NBA API:
bash
cd Backend/Data
python Fetch.py


Database Queries
Connect to your database:
bash
psql -U your_username -d nba_analytics


Troubleshooting

Import Errors:
Make sure you're using capital letters: `Backend.API.main` not `backend.api.main`
Ensure you're running from the project root directory

Port Already in Use:
Change the port number: `--port 8002`
Or kill the process: `lsof -ti:8001 | xargs kill`

Database Connection Issues:
Verify your `.env` file has correct credentials
Ensure PostgreSQL is running: `brew services start postgresql` (macOS)

Tech Stack:
Backend: Python, FastAPI, SQLAlchemy
Database: PostgreSQL
Data Processing: Pandas, NumPy
API Integration: nba_api
Server: Uvicorn