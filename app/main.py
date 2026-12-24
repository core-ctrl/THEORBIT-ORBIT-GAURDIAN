from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv

load_dotenv()

from app.routers import health, analyze, heal, anomaly, chat, security, models_router, code_ide, neural_stream

app = FastAPI(
    title="Orbit Guardian AI — CyberSec & SRE Sentinel",
    description="""
## Orbit Guardian v3.0 — Autonomous AI Security & Site Reliability Engine

The Orbit Guardian is a multi-model AI sidecar service that provides:

- **Root Cause Analysis** — Deep stack trace diagnostics powered by Claude, GPT-4o, Gemini, or local Ollama
- **Repair Review** — Experimental code classification; the service does not create validated repository patches or pull requests
- **CyberSec Watchdog** — Real-time detection of SQL injection, DDoS flooding, localhost spoofing, and path traversal attacks
- **Z-Score Anomaly Detection** — Statistical telemetry spike detection using NumPy-powered Z-Score engine
- **SRE Copilot Chat** — Conversational AI assistant for on-call engineers to diagnose incidents
- **Multi-Model Gateway** — Intelligent LLM fallback chain (Gemini → Claude → GPT-4o → Ollama → Native) with zero-downtime offline mode
- **Instant Alert Dispatch** — Real-time in-app banners and optional SMTP email notification on threat detection
- **In-Memory Alert Log** — Ring buffer storing last 50 security incidents for audit and SSE broadcast

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure API keys (optional)
cp .env.example .env

# Start the service
uvicorn app.main:app --host 0.0.0.0 --port 8020 --reload
```

## Model Priority Chain

`Guardian Native` → `Google Gemini` → `Anthropic Claude` → `OpenAI GPT-4o` → `Ollama Local`

If no API keys are configured, the built-in **Guardian Native** heuristic engine handles all requests fully offline at zero cost.
""",
    version="3.0.0-cybersec-sentinel",
    contact={
        "name": "Orbit Platform Team",
        "url": "https://github.com/orbit-platform",
        "email": "platform@orbit.internal",
    },
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=[
        {
            "name": "health",
            "description": "Service health checks and capability status endpoints.",
        },
        {
            "name": "models",
            "description": "Query available AI models and their configuration status.",
        },
        {
            "name": "analysis",
            "description": "Provider-based analysis of supplied stack traces and error events; results are suggestions, not verified diagnoses.",
        },
        {
            "name": "healing",
            "description": "Experimental repair review. No repository is modified and no validated patch or pull request is produced.",
        },
        {
            "name": "anomaly",
            "description": "Z-Score statistical anomaly detection on telemetry time-series data.",
        },
        {
            "name": "chat",
            "description": "Interactive SRE Copilot AI chat for on-call incident diagnosis.",
        },
        {
            "name": "security",
            "description": "CyberSec Watchdog: real-time threat inspection, alert log, and notification dispatch.",
        },
    ],
)

# CORS configuration
origins = [
    origin.strip()
    for origin in os.getenv("ORBIT_CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")
    if origin.strip() and origin.strip() != "*"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Routers
app.include_router(health.router)
app.include_router(models_router.router)
app.include_router(security.router)
app.include_router(analyze.router)
app.include_router(heal.router)
app.include_router(anomaly.router)
app.include_router(chat.router)
app.include_router(code_ide.router)
app.include_router(neural_stream.router)

from fastapi.staticfiles import StaticFiles
import os
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "guardian", "visualizer")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8020"))
    uvicorn.run("app.main:app", host=os.getenv("HOST", "127.0.0.1"), port=port, reload=True)
