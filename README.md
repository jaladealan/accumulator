# Accumulator Builder

FastAPI backend + React/TypeScript frontend.

## Quick start

### Backend
```bash
cd backend
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env — add your keys:
#   ANTHROPIC_API_KEY=sk-ant-...
#   ODDS_API_KEY=...            # free at https://the-odds-api.com

uvicorn main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
cp .env.example .env           # edit if backend is not on :8000
npm install
npm run dev                    # opens http://localhost:5173
```

## Architecture

```
backend/
  main.py          FastAPI app — routes, CORS, AI calls
  models.py        Pydantic request/response models
  poisson.py       Dixon-Coles Poisson goal model
  odds.py          Odds API fetching + market construction

frontend/src/
  App.tsx          Main page, fixture loading, auto-fill
  store.ts         Zustand state — picks, filters, confidence
  api.ts           Axios API client
  types.ts         Shared TypeScript types
  components/
    MatchCard.tsx  Match display, pills, AI confidence
    Accumulator.tsx Accu panel, stake breakdown, Kelly
  index.css        Dark theme design system
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | /api/health | Backend status + config check |
| GET | /api/fixtures | Fetch fixtures from odds API (parallel) |
| GET | /api/markets/{id} | Markets for one match (live + model) |
| POST | /api/odds/refresh | Re-fetch odds for all leagues |
| POST | /api/analyze/match | AI confidence for exact selection |
| POST | /api/analyze/accumulator | AI analysis of full accumulator |
| POST | /api/kelly | Kelly criterion stake calculator |

## Probability model

Probabilities use a simplified Dixon-Coles Poisson model.
- When live h2h odds are available, they back-calculate expected goals
- When not, team strength proxies (60/60 default, tunable) are used
- Model probabilities are clearly labelled — not calibrated predictions
- Edge % = model probability − bookmaker implied probability

## Live odds

Powered by [The Odds API](https://the-odds-api.com) (free tier: 500 req/month).
Markets fetched: h2h, btts, totals (goals), spreads (handicap).
Corners and offsides are model-only (not in free tier).
