# Hooplytics

An NBA assistant you can chat with. Ask about today's scores, standings, rosters, career stats, or how good a player really is, and Hooplytics answers using live NBA data, Google Gemini, and a neural network that sorts players into performance tiers.

**Live app:** <https://hooplytics.amplify.app>

![Python](https://img.shields.io/badge/Python-3.13-blue) ![React](https://img.shields.io/badge/React-19-61DAFB) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![Gemini](https://img.shields.io/badge/Gemini-3.1_Flash--Lite-4285F4)

---

## What it can do

| Ask something like | What happens |
|---|---|
| "What were tonight's scores?" | Fetches today's games from the live scoreboard |
| "Who's the #1 seed in the West?" | Fetches current standings |
| "Show me LeBron's career stats" | Looks up career averages, for current or retired players |
| "Who's on the Celtics?" | Fetches the current roster |
| "Is Jokić an elite player?" | Runs the tier classifier on the player's season stats |
| "How many All-Stars do the Thunder have?" | Classifies the whole roster in one step and counts tiers |
| "Who won the 1998 Finals?" | Answers from Gemini's own basketball knowledge |

Questions that aren't about basketball get a polite refusal.

---

## How it works

```text
Browser (React chat UI, hosted on AWS Amplify)
   │  POST /api/chat
   ▼
Backend (FastAPI on AWS Lambda)
   │  Gemini decides which tools to call, in a loop of up to 20 steps
   ├──► Google Gemini 3.1 Flash-Lite
   └──► MCP server (runs inside the backend)
          ├── ESPN public NBA data: scores, standings, rosters, stats
          └── PyTorch tier classifier
```

1. The **frontend** sends the conversation to `/api/chat`.
2. The **backend** gives Gemini the conversation and a list of tools. Gemini can call several tools in a row, for example looking up standings to find the #1 seed and then classifying that team's roster.
3. The tools live in an **MCP server** ([`mcp-server/nba_server.py`](mcp-server/nba_server.py)) that the backend starts as a child process.
4. Every tool result passes through [`backend/json_sanitizer.py`](backend/json_sanitizer.py), which turns JSON into plain sentences. Gemini sometimes blocks raw JSON tool output, so this step is required.

### The tools

| Tool | What it returns |
|---|---|
| `get_live_games` | Today's games, scores and status |
| `get_current_games_with_rosters` | Today's games plus both teams' rosters |
| `get_standings` | Both conferences with seeds and records |
| `get_player_stats` | Career averages for any NBA player |
| `get_team_roster` | A team's current roster |
| `classify_player_tier` | One player's tier, with confidence |
| `aggregate_roster_classifications` | Tier counts and names for a whole roster |

### Where the data comes from

NBA data comes from **ESPN's public JSON endpoints** ([`mcp-server/espn_client.py`](mcp-server/espn_client.py)). The official stats.nba.com API blocks requests from cloud providers such as AWS, so it can't be used from the deployed backend. ESPN's endpoints are unofficial and undocumented, so they can change without notice. The client parses responses defensively and caches them briefly.

For training data, `nba_api` (stats.nba.com) is still used, because it works from a personal computer. ESPN's and `nba_api`'s season averages were compared for a sample of players and match apart from rounding.

---

## The player tier classifier

A small neural network ([`classification/player_classifier_model.py`](classification/player_classifier_model.py)) that takes 13 season stats and predicts one of five tiers.

**Inputs (per game, regular season):** games played, minutes, points, FG%, 3P%, FT%, rebounds, assists, steals, blocks, turnovers, fouls, plus-minus.

**Network:** 13 → 64 → 32 → 16 → 5, with batch normalization and dropout. CPU only.

### How tiers are defined

Training labels come from a composite score computed **within each season**, so players are compared against the league of their own year:

| Stat | Weight |
|---|---|
| Points | 35% |
| Assists | 20% |
| Rebounds | 15% |
| FG% | 15% |
| Plus-minus | 10% |
| Steals + blocks | 5% |

Each stat is standardized within the season (z-score) before weighting. Players are then ranked by percentile:

| Tier | Percentile among qualified players | Roughly |
|---|---|---|
| Elite | Top 5% | ~20 players a season, MVP and All-NBA level |
| All-Star | 80–95% | All-Star caliber |
| Starter | 45–80% | Solid starters |
| Rotation | 20–45% | Regular rotation players |
| Bench | Bottom 20% | Limited role |

"Qualified" means at least 15 games and 10 minutes per game. Players below that are labeled Bench.

### Training data and accuracy

- **Data:** the last 5 complete seasons, 2021-22 through 2025-26 (2,867 player-seasons).
- **Accuracy on held-out data** (20% of rows the model never trained on): **92.3%**.

| Tier | Precision | Recall |
|---|---|---|
| Bench | 0.96 | 0.99 |
| Rotation | 0.91 | 0.84 |
| Starter | 0.89 | 0.95 |
| All-Star | 0.89 | 0.89 |
| Elite | 1.00 | 0.65 |

The model is cautious about Elite: when it says Elite it is right, but it calls some borderline stars All-Star instead.

**At prediction time** the app classifies players on their **2025-26** stats, the last complete season. Games played is one of the inputs, so a season in progress would make every player look worse. Change this with `NBA_STATS_SEASON` (ESPN numbers seasons by the year they end: `2026` means 2025-26). Players who didn't play in that season, such as rookies, can't be classified.

---

## Run it locally

**You need:** Python 3.13, Node.js 20+, and a [Google Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/sudhamanc/hooplytics.git
cd hooplytics

# Python environment (backend, MCP server and training share it)
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt

# Gemini key for local development
cp backend/.env.example backend/.env
# then edit backend/.env and set GOOGLE_API_KEY
```

Start the backend (it starts the MCP server for you):

```bash
cd backend
uvicorn main:app --reload --port 8000
```

In a second terminal, start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. In development the frontend sends requests to `./api/chat`, and the backend only accepts requests from `http://localhost:5173`.

### Retrain the classifier

The trained weights are checked in ([`data/models/player_classifier.pth`](data/models/player_classifier.pth)), so you only need this after changing the labels or the model.

```bash
source venv/bin/activate
cd classification
python download_nba_data.py      # downloads any season not already cached in data/raw/
python data_preprocessing.py     # builds tier labels and the feature scaler
python train_classifier.py       # trains, evaluates on held-out data, saves the weights
```

`download_nba_data.py` skips seasons already in `data/raw/`. Delete a season's CSV to download it again. Only cache complete seasons.

---

## Configuration

### Backend

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | none | Gemini API key, for local development (read from `backend/.env`) |
| `GOOGLE_API_KEY_SECRET_ID` | none | When deployed: the AWS Secrets Manager secret that holds the Gemini key. Used when `GOOGLE_API_KEY` isn't set. |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Which Gemini model to use |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated list of sites allowed to call the API from a browser |
| `NBA_STATS_SEASON` | `2026` | Season used for classification (ESPN year, so `2026` = 2025-26) |

### Frontend

| Variable | Purpose |
|---|---|
| `VITE_API_URL` | Base URL of the backend. Leave unset to call `./api/chat` on the same site. Vite builds it into the JavaScript, so never put a secret in a `VITE_` variable. |

Never commit `backend/.env` or any real API key.

---

## Deployment (AWS)

| Part | Service | Notes |
|---|---|---|
| Frontend | AWS Amplify Hosting | Builds `frontend/` on every push to `main`. Root directory: `frontend`, output: `dist`. `VITE_API_URL` is set in the Amplify environment's variables. |
| Backend | AWS Lambda, container image | FastAPI runs unchanged under the [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter), reached through a Lambda function URL. |
| Image build | AWS CodeBuild → Amazon ECR | [`deploy/backend/buildspec.yml`](deploy/backend/buildspec.yml) builds [`deploy/backend/Dockerfile`](deploy/backend/Dockerfile) for arm64 and pushes it. |
| Gemini key | AWS Secrets Manager | The Lambda reads it at startup. Only the Lambda's role can read it. |

### Update the backend

Pushing to GitHub does **not** update the backend yet. To ship backend changes:

1. Zip the files the image needs, from the repo root:
   ```bash
   zip backend.zip deploy/backend/* backend/main.py backend/json_sanitizer.py \
     mcp-server/nba_server.py mcp-server/espn_client.py \
     classification/__init__.py classification/player_classifier_model.py \
     data/scaler_params.json data/models/player_classifier.pth
   ```
2. Upload it as the CodeBuild project's source and start a build:
   ```bash
   aws s3 cp backend.zip s3://<deploy-bucket>/source/backend.zip
   aws codebuild start-build --project-name hooplytics-backend-build
   ```
3. When the build succeeds, point the function at the new image:
   ```bash
   aws lambda update-function-code --function-name hooplytics-backend \
     --image-uri <account>.dkr.ecr.<region>.amazonaws.com/hooplytics-backend:latest
   ```

### Change the Gemini key

In the AWS console, open **Secrets Manager**, choose the backend's secret, then **Retrieve secret value → Edit**, and paste the key on its own. The backend reads the key when it starts, so it picks up a new key the next time it starts fresh. To apply it immediately, change any setting on the Lambda function, for example its description, which forces a restart.

---

## Known limitations

- **ESPN's API is unofficial.** If ESPN changes a response format, the matching tool returns an error until `espn_client.py` is updated.
- **Slow first response.** After the backend has been idle, the first request takes about 30 seconds while PyTorch loads.
- **The backend has no sign-in.** Only the Amplify site can call it from a browser, but anyone who finds the URL can call it directly and use up the Gemini quota. Set a quota on your Gemini key.
- **Classification uses last season.** See above.

---

## Repository layout

```text
backend/                 FastAPI app, Gemini tool-calling loop, tool-output sanitizer
mcp-server/              MCP tools and the ESPN data client
classification/          Data download, labeling, model definition, training
data/
  raw/                   Cached season stats (CSV)
  models/                Trained weights and training charts
  scaler_params.json     Feature normalization used at prediction time
frontend/                React + TypeScript + Tailwind chat UI (Vite)
deploy/backend/          Lambda container image and CodeBuild spec
agents.md                Guide for AI coding agents working on this repo
```

---

## Built with

Python, FastAPI, Google Gemini (`google-genai`), Model Context Protocol, PyTorch, scikit-learn, pandas, React 19, TypeScript, Vite, Tailwind CSS 4, AWS Amplify, AWS Lambda, Amazon ECR, AWS CodeBuild, AWS Secrets Manager.
