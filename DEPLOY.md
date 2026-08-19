# Deploy to Vercel (frontend + backend, one project)

Everything — React frontend and FastAPI backend — deploys to a single
Vercel project. The frontend is served as static files; the backend runs
as a Python serverless function at `/api/*`.

---

## Structure Vercel sees

```
accumulator/
  vercel.json          ← routing config (already set up; backend root = backend/)
  backend/
    main.py             ← FastAPI app entrypoint
    models.py
    odds.py
    poisson.py
    history.py           ← football-data.org ingestion + Dixon-Coles fit persistence
    requirements.txt
  frontend/
    dist/              ← built by Vercel automatically
    src/
    package.json
    vite.config.ts
```

> Note: an older `api/` directory exists in this repo from a previous
> layout and is unused — `vercel.json` routes to `backend/`. Safe to
> delete `api/` once you've confirmed deploys are working, to avoid
> confusion about which copy is live.

---

## Deploy in 3 steps

### 1. Push to GitHub
```bash
cd accumulator
git init
git add .
git commit -m "initial"
git remote add origin https://github.com/YOUR_USERNAME/accumulator.git
git push -u origin main
```

### 2. Import on Vercel
1. Go to **vercel.com** → New Project
2. Import your GitHub repo
3. **Root directory**: leave blank (use repo root)
4. **Framework preset**: Other
5. Vercel picks up `vercel.json` automatically — don't change build settings

### 3. Set environment variables
In Vercel → Project → Settings → Environment Variables, add:

| Name | Value |
|------|-------|
| `ANTHROPIC_API_KEY` | `sk-ant-...` |
| `ODDS_API_KEY` | from the-odds-api.com |
| `FOOTBALL_DATA_ORG_KEY` | free key from football-data.org — powers historical fitting |
| `SUPABASE_URL` | `https://zunjavamxwwkwncuhnvl.supabase.co` |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase → Project Settings → API → `service_role` secret. **Never expose this client-side** — server env var only. |

Click **Deploy**.

Once deployed, hit `POST /api/history/fit` once to populate Supabase
(`dc_fits` + `historical_matches` tables) — after that, every cold start
loads the fit from Supabase instead of needing to refetch.

---

## Local dev (unchanged)

```bash
# Backend
cd backend
source venv/bin/activate
uvicorn main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm run dev
```

Local frontend reads `VITE_API_URL=http://localhost:8000` from `.env.local`.
Production frontend uses same-origin `/api/...` — no URL needed.

---

## Caveats

| Thing | Detail |
|-------|--------|
| Cold starts | Serverless functions sleep — first request ~1–2s |
| Execution limit | 30s max per function call (set in vercel.json) |
| scipy/numpy size | Large packages — Vercel bundles them, may take ~60s to build |
| Free tier | 100GB bandwidth, 100k function invocations/month — plenty |
| Secrets | Never commit `.env` — use Vercel dashboard only |

---

## Updates

Just `git push` — Vercel auto-deploys every push to `main`.
