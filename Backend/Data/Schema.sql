-- ── NBA Analytics Database Schema ──────────────────────────────────

-- 1. TEAMS TABLE
CREATE TABLE teams (
    team_id         INT PRIMARY KEY,
    abbreviation    VARCHAR(10),
    nickname        VARCHAR(50),
    city            VARCHAR(50),
    arena           VARCHAR(100),
    year_founded    INT,
    head_coach      VARCHAR(100)
);

-- 2. PLAYERS TABLE
CREATE TABLE players (
    player_id       INT PRIMARY KEY,
    first_name      VARCHAR(50),
    last_name       VARCHAR(50),
    full_name       VARCHAR(100),
    height_inches   FLOAT,
    weight_lbs      FLOAT,
    country         VARCHAR(50),
    college         VARCHAR(100),
    draft_year      FLOAT,
    draft_round     FLOAT,
    draft_number    FLOAT,
    position        VARCHAR(10)
);

-- 3. PLAYER SEASONS TABLE
CREATE TABLE player_seasons (
    id              SERIAL PRIMARY KEY,
    player_name     VARCHAR(100),
    team_abbr       VARCHAR(10),
    age             FLOAT,
    season          VARCHAR(10),
    gp              FLOAT,
    pts             FLOAT,
    reb             FLOAT,
    ast             FLOAT,
    net_rating      FLOAT,
    usg_pct         FLOAT,
    ts_pct          FLOAT,
    ast_pct         FLOAT,
    oreb_pct        FLOAT,
    dreb_pct        FLOAT
);

-- 4. GAMES TABLE
CREATE TABLE games (
    game_id         BIGINT PRIMARY KEY,
    game_date       TIMESTAMP,
    season          VARCHAR(10),
    game_type       VARCHAR(30),
    home_team_id    INT REFERENCES teams(team_id),
    away_team_id    INT REFERENCES teams(team_id),
    home_team_score INT,
    away_team_score INT,
    winner_team_id  INT REFERENCES teams(team_id),
    arena           VARCHAR(100),
    attendance      INT
);

-- 5. SHOT CHARTS TABLE
CREATE TABLE shot_charts (
    id              SERIAL PRIMARY KEY,
    match_id        VARCHAR(20),
    game_date       TIMESTAMP,
    player_name     VARCHAR(100),
    team            VARCHAR(10),
    shot_x          FLOAT,
    shot_y          FLOAT,
    shot_made       BOOLEAN,
    shot_type       VARCHAR(50),
    distance        FLOAT,
    quarter         INT,
    opponent        VARCHAR(10)
);

-- ── INDEXES FOR PERFORMANCE ─────────────────────────────────────────
CREATE INDEX idx_players_name ON players(full_name);
CREATE INDEX idx_games_date ON games(game_date);
CREATE INDEX idx_games_teams ON games(home_team_id, away_team_id);
CREATE INDEX idx_shot_charts_player ON shot_charts(player_name);
CREATE INDEX idx_shot_charts_date ON shot_charts(game_date);
CREATE INDEX idx_player_seasons_name ON player_seasons(player_name);
CREATE INDEX idx_player_seasons_season ON player_seasons(season);
