# SHL Assessment Recommender

Conversational agent that recommends SHL Individual Test Solutions based on hiring context.

## Quick Start

```bash
git clone <your-repo>
cd shl-recommender
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --host 0.0.0.0 --port 8000
```

## API

### GET /health
```json
{"status": "ok", "catalog_size": 130}
```

### POST /chat
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer"},
    {"role": "assistant", "content": "Sure. What level?"},
    {"role": "user", "content": "Mid-level, 4 years"}
  ]
}
```
Response:
```json
{
  "reply": "Here are 5 assessments for a mid-level Java developer...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

## Deployment on Render (Free Tier)

1. Push code to GitHub
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your GitHub repo
4. Set environment variable: `ANTHROPIC_API_KEY=sk-ant-...`
5. Build command: `pip install -r requirements.txt`
6. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
7. Deploy → get your URL

## Run Evaluations

```bash
python evaluate.py https://your-app.onrender.com
```

## Catalog Refresh

The catalog auto-refreshes from SHL website in background at startup.
To manually refresh:
```bash
python scraper.py
```

## Architecture

```
POST /chat
  └─ validate schema + turn cap
  └─ prompt injection check
  └─ build system prompt with catalog (loaded at startup)
  └─ call Claude claude-sonnet-4-20250514 with conversation history
  └─ parse JSON block from response
  └─ validate recommendations against catalog
  └─ return ChatResponse
```

## Design Decisions

- **Stateless**: Full conversation history passed on every call
- **Anthropic claude-sonnet-4-20250514**: Fast, capable, within 30s timeout
- **Catalog in context**: Full catalog embedded in system prompt (compact format ~8k tokens)
- **JSON extraction**: Agent outputs structured JSON at end of reply; we parse and validate
- **URL validation**: All recommendation URLs verified against scraped catalog
- **Background refresh**: Catalog scraped from SHL at startup (non-blocking)
- **Seed fallback**: Pre-seeded catalog used if scraping fails

## Test Type Codes

| Code | Meaning |
|------|---------|
| A | Ability & Aptitude |
| B | Biodata & Situational Judgement |
| C | Competencies |
| D | Development & 360 |
| E | Assessment Exercises |
| K | Knowledge & Skills |
| P | Personality & Behavior |
| S | Simulations |
