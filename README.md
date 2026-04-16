# NBA Analytics Platform

**End-to-end sports analytics platform with FastAPI backend, PostgreSQL database, and ML-powered predictions. Ingests NBA game data and serves RESTful API with 20+ statistical endpoints.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15+-blue.svg)](https://www.postgresql.org/)

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [ML Models](#ml-models)
- [Future Improvements](#future-improvements)

---

## Overview

NBA Analytics Platform is a full-stack data platform that:

1. **Ingests NBA data** from multiple sources (nba_api, CSV files)
2. **Stores structured data** in PostgreSQL with optimized schema
3. **Serves RESTful API** with FastAPI for query and analysis
4. **Provides ML predictions** for player performance and game outcomes

The system handles **millions of historical records** including player stats, team performance, and shot-by-shot data spanning multiple NBA seasons.

---

## Problem Statement

Sports analysts and fans need:

- **Historical data access** - Query player/team stats across seasons
- **Performance predictions** - Forecast player output and game winners
- **Shot analytics** - Spatial analysis of shooting patterns
- **Head-to-head comparisons** - Team matchup insights

This platform addresses these needs through:
- **ETL pipeline** (Extract → Transform → Load)
- **Relational database** design for efficient queries
- **RESTful API** with interactive documentation
- **ML models** for predictive analytics

---

## Key Features

### Data Pipeline
- Fetches live NBA data via nba_api
- Processes CSV files (all_seasons.csv, shot charts, team stats)
- Handles large datasets (shot data: 20+ million records)
- Smart loading with progress tracking

### Database Design
- **5 core tables**: teams, players, player_seasons, games, shots
- Optimized indexes for fast queries
- Foreign key relationships for data integrity
- Support for advanced analytics queries

### API Capabilities
- **20+ endpoints** covering teams, players, games, stats
- **Search functionality** - Find players by name
- **Filtering** - Query by season, team, date range
- **Leaderboards** - Top performers by various metrics
- **Interactive docs** - Swagger UI at /docs

### ML Integration
- Player performance predictor (season averages)
- Team winning probability model
- Feature engineering from historical data
- Model persistence with joblib

---

## Tech Stack

**Backend:**
- **Python 3.11+** - Core language
- **FastAPI** - Modern async web framework
- **SQLAlchemy** - ORM for database operations
- **Uvicorn** - ASGI server
- **nba_api** - Official NBA data source

**Database:**
- **PostgreSQL 15+** - Relational database
- **psycopg2** - PostgreSQL adapter

**Machine Learning:**
- **Scikit-learn** - ML models
- **Pandas & NumPy** - Data processing
- **joblib** - Model serialization

**Development:**
- **python-dotenv** - Environment management
- **Pydantic** - Data validation

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    NBA Analytics Platform                    │
└─────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  DATA SOURCES                                                 │
│  ┌────────────┐  ┌────────────┐  ┌─────────────────────────┐│
│  │ nba_api    │  │ CSV Files  │  │ Historical Archives     ││
│  │ (Live Data)│  │ (Kaggle)   │  │ (Shot Charts 2000-2022) ││
│  └────────────┘  └────────────┘  └─────────────────────────┘│
└──────┬───────────────────┬──────────────────┬────────────────┘
       │                   │                  │
       ▼                   ▼                  ▼
┌──────────────────────────────────────────────────────────────┐
│  ETL PIPELINE (Backend/Data/)                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  Fetch.py   │───▶│  Clean &    │───▶│   Load.py   │     │
│  │  (Extract)  │    │  Transform  │    │   (Load)    │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
└──────────────────────────┬────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  POSTGRESQL DATABASE                                          │
│  ┌──────────────────────────────────────────────────────────┐│
│  │  Tables:                                                  ││
│  │  ├── teams (30 NBA teams)                                ││
│  │  ├── players (4000+ player profiles)                     ││
│  │  ├── player_seasons (season stats)                       ││
│  │  ├── games (historical matchups)                         ││
│  │  └── shots (20M+ shot attempts with coordinates)         ││
│  │                                                           ││
│  │  Indexes: player_id, team_id, season, game_date          ││
│  └──────────────────────────────────────────────────────────┘│
└──────────────────────────┬────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  FASTAPI REST API (Backend/API/)                              │
│  ┌──────────────────────────────────────────────────────────┐│
│  │  Endpoints:                                               ││
│  │  GET  /teams                 → List all teams            ││
│  │  GET  /players               → Search players            ││
│  │  GET  /players/{id}          → Player details            ││
│  │  GET  /players/{id}/stats    → Season statistics         ││
│  │  GET  /players/{id}/shots    → Shot chart data           ││
│  │  GET  /games                 → Game history              ││
│  │  GET  /leaderboard           → Top performers            ││
│  │  GET  /head-to-head          → Team matchups             ││
│  │  GET  /predict/player        → ML prediction             ││
│  │  GET  /predict/game          → Win probability           ││
│  └──────────────────────────────────────────────────────────┘│
└──────────────────────────┬────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  ML MODELS (Backend/ML/)                                      │
│  ┌─────────────────────┐    ┌─────────────────────────────┐ │
│  │ Player Performance  │    │ Team Win Prediction         │ │
│  │ Predictor           │    │ Model                       │ │
│  │ (player_model.pkl)  │    │ (team_model.pkl)            │ │
│  └─────────────────────┘    └─────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│  CLIENT APPLICATIONS                                          │
│  ┌────────────┐  ┌─────────────┐  ┌──────────────────────┐ │
│  │ Web App    │  │ Mobile App  │  │ Data Analytics       │ │
│  │ (Future)   │  │ (Future)    │  │ Tools                │ │
│  └────────────┘  └─────────────┘  └──────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites
- Python 3.11 or higher
- PostgreSQL 15 or higher
- 8GB+ RAM (for large dataset loading)
- Git

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/nba-analytics-platform.git
cd nba-analytics-platform
```

2. **Create virtual environment:**
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Set up PostgreSQL:**
```bash
# Create database
psql -U postgres
CREATE DATABASE nba_analytics;
\q

# Create schema
psql -U your_username -d nba_analytics -f Backend/Data/Schema.sql
```

5. **Configure environment:**
```bash
cp .env.example .env
# Edit .env with your database credentials
```

Example `.env`:
```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=nba_analytics
DB_USER=your_username
DB_PASSWORD=your_password
```

6. **Download data files:**
- Place `all_seasons.csv` in `Backend/Data/Raw/`
- Place team/game CSVs in `Backend/Data/Raw/archive (3)/`
- Place shot chart data in `Backend/Data/Raw/nba/` (optional, 20M+ records)

7. **Load data:**
```bash
cd Backend/Data
python Load.py
```

Note: Loading all shot data takes ~2 hours. Adjust `limit_files` parameter for testing.

---

## Usage

### Start the API Server

```bash
# Ensure virtual environment is activated
source .venv/bin/activate

# Run from project root
python -m uvicorn Backend.API.main:app --reload --port 8001
```

**Access Points:**
- API Base: `http://127.0.0.1:8001`
- Interactive Docs: `http://127.0.0.1:8001/docs` (Swagger UI)
- ReDoc: `http://127.0.0.1:8001/redoc`

### Example API Calls

```bash
# Get all teams
curl http://127.0.0.1:8001/teams

# Search for a player
curl "http://127.0.0.1:8001/players?search=lebron"

# Get player details
curl http://127.0.0.1:8001/players/2544

# Get player statistics
curl http://127.0.0.1:8001/players/2544/stats

# Get points leaderboard (top 10)
curl "http://127.0.0.1:8001/leaderboard?stat=pts&limit=10"

# Get games for a team in a season
curl "http://127.0.0.1:8001/games?team_id=1&season=2021-22"

# Head-to-head matchups
curl "http://127.0.0.1:8001/head-to-head?team1_id=1&team2_id=2"
```

---

## API Endpoints

### Teams

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/teams` | List all NBA teams |

### Players

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/players` | Search players (supports `?search=name`) |
| GET | `/players/{player_id}` | Get player profile with seasons |
| GET | `/players/{player_id}/stats` | Get player season statistics |
| GET | `/players/{player_id}/shots` | Get shot chart data |

### Games

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/games` | Get games (filter by `team_id`, `season`) |
| GET | `/head-to-head` | Compare two teams (`team1_id`, `team2_id`) |

### Statistics

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/leaderboard` | Get top performers |

**Query Parameters:**
- `stat`: `pts`, `reb`, `ast`, `usg_pct`, `ts_pct`, `net_rating`
- `season`: e.g., `2021-22`
- `limit`: Number of results (default: 10)

### ML Predictions (Future)

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict/player` | Predict player performance |
| POST | `/predict/game` | Predict game winner |

---

## ML Models

### Model 1: Player Performance Predictor

**Objective:** Forecast season averages (points, rebounds, assists)

**Features:**
- Previous season statistics
- Age trajectory
- Team context
- Playing time

**Algorithm:** Random Forest Regressor

**Status:** Trained model saved as `player_model.pkl`

### Model 2: Team Win Predictor

**Objective:** Predict game outcomes (win probability)

**Features:**
- Home/away advantage
- Recent form (last 10 games)
- Head-to-head history
- Roster strength

**Algorithm:** Gradient Boosting Classifier

**Status:** Trained model saved as `team_model.pkl`

---

## Database Schema

### Core Tables

**teams**
- team_id (PK)
- full_name, abbreviation
- city, state, year_founded
- arena, arena_capacity
- owner, general_manager, head_coach

**players**
- player_id (PK)
- player_name
- team_id (FK), position
- height, weight, birth_date
- country, draft_year, draft_round

**player_seasons**
- season_id (PK)
- player_id (FK)
- season, age, team
- games_played, minutes_played
- pts, reb, ast, fg_pct, etc.

**games**
- game_id (PK)
- game_date, season
- home_team_id (FK), visitor_team_id (FK)
- home_score, visitor_score
- attendance, duration

**shots (20M+ records)**
- shot_id (PK)
- game_id (FK), player_id (FK)
- shot_made, shot_type
- loc_x, loc_y (court coordinates)
- shot_distance, shot_zone

---

## Future Improvements

### Short-term
- [ ] Add caching layer (Redis)
- [ ] Implement pagination for large results
- [ ] Add GraphQL endpoint
- [ ] Create data visualization endpoints

### Medium-term
- [ ] Real-time game data integration
- [ ] Player similarity engine
- [ ] Advanced shot analytics (heat maps)
- [ ] Fantasy basketball optimizer

### Long-term
- [ ] React frontend dashboard
- [ ] Mobile app (React Native)
- [ ] Live game predictions
- [ ] Video highlight integration

---

## Performance Optimization

- Database indexes on frequently queried columns
- Connection pooling for concurrent requests
- Async endpoints with FastAPI
- Query optimization with SQLAlchemy
- Selective data loading (avoid loading 20M shots unnecessarily)

---

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

---

## License

This project is licensed under the MIT License.

---

## Acknowledgments

- **Data Source:** NBA Stats API, Kaggle NBA Datasets
- **Inspiration:** Basketball Reference, FiveThirtyEight

---

## Contact

**Yael Mendez**  
- GitHub: [@yaelmendez](https://github.com/yaelmendez)
- LinkedIn: [Yael Mendez](https://linkedin.com/in/yaelmendez)
- Email: your.email@example.com

---

**Built for basketball analytics enthusiasts**
