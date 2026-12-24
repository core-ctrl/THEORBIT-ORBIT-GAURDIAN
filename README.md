# Orbit Guardian

A lightweight security inspection and error-analysis sidecar service with both a **Python (FastAPI)** implementation (`app/`) and a **Rust (Axum)** runtime (`rust/`).

> **Honesty notice:** Earlier evaluation reports, benchmark tables, and simulated scripts in this repository contained fabricated/hardcoded numbers (for example, `random.random()` predictions and hardcoded `PASS` checks) and have been removed. No unverified accuracy, latency, or benchmark scores are claimed here.

---

## What It Does

Orbit Guardian exposes REST endpoints for:

- **HTTP request security inspection** (`POST /api/v1/guardian/security/inspect`) — rule-based checks for patterns such as SQL injection strings, path traversal sequences, high request rates, and suspicious `X-Forwarded-For` headers.
- **Static code pattern scanning** (`POST /api/v1/guardian/code/scan`) — regex and Shannon-entropy heuristics for common security issues and hardcoded credentials.
- **Dependency manifest scanning** (`POST /api/v1/guardian/security/scan-manifest`) — checks `package.json` and `requirements.txt` against a local rule list.
- **Anomaly detection** (`POST /api/v1/guardian/anomalies`) — NumPy/pure-Rust Z-score outlier detection on numeric time series.
- **Stack trace analysis** (`POST /api/v1/guardian/analyze`) — sends exception context to a configured LLM provider when available, or falls back to deterministic heuristic templates.
- **Repair classification** (`POST /api/v1/guardian/heal`) — experimental endpoint that returns an analysis-only response (`status: "analysis_only"`) with no automated patching or pull-request creation.
- **SRE chat** (`POST /api/v1/guardian/chat`) — forwards questions to a configured LLM provider, or returns an offline fallback notice.

---

## Rule-Based vs. LLM-Backed Features

| Feature | Backing | Status |
| :--- | :--- | :--- |
| Input sanitization (`sanitizer.py`) | Deterministic regex / escaping | Working (unit-tested) |
| Patch safety validator (`validator.py`) | Deterministic checks + `git apply --check` | Working (unit-tested) |
| Rate-limited memory store (`memory_store.py`) | Local JSON store with rollback | Working (unit-tested) |
| Security inspection (`/security/inspect`) | Rule-based heuristics | Working |
| Code scan (`/code/scan`) | Regex + entropy heuristics | Working (heuristic only; clean scan does not guarantee safety) |
| Z-score anomaly detection (`/anomalies`) | Statistical (Z-score) | Working |
| Alert log (`/security/alerts`) | In-memory ring buffer; SMTP optional | Working (simulated mode if SMTP is not configured) |
| Stack trace analysis (`/analyze`) | **LLM-backed** (optional) with heuristic fallback | Works; live LLM requires API key or Ollama |
| SRE chat (`/chat`) | **LLM-backed** (optional) with offline fallback | Works; live LLM requires API key or Ollama |
| Repair / patch endpoint (`/heal`) | Experimental classifier / LLM | **Experimental** — built-in fallback returns `analysis_only` and may misclassify exceptions (e.g., `ZeroDivisionError` labeled `XSS`) |
| DSN audit header checks (`/security/audit-dsn`) | Checklist only | **Partial** — CSP, HSTS, and CORS are marked `NOT_CHECKED` (live HTTP headers are not fetched) |
| Neural stream WebSocket (`/neural-stream`) | Optional PyTorch runner or demo simulator | **Experimental** — falls back to demo mode when `torch` is not installed (`is_demo: true`) |

---

## Known Limitations

- **No bundled model weights:** Large model weights and training datasets are excluded via `.gitignore`.
- **Unauthenticated Python server:** The Python FastAPI app has no built-in authentication and should only be bound to `127.0.0.1` or a private network. The Rust runtime (`rust/`) enforces JWT (`ORBIT_SECRET`) or service-token (`X-Orbit-Service-Token`) authentication by default.

---

## How to Run

### Python (FastAPI)

```powershell
# Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Copy environment template (optional; required for live LLM providers)
Copy-Item .env.example .env

# Run the API (starts cleanly without PyTorch; neural stream uses demo mode unless torch + weights are installed)
py -m uvicorn app.main:app --host 127.0.0.1 --port 8020
```

On Linux/macOS, activate with `source .venv/bin/activate` and run `uvicorn app.main:app --host 127.0.0.1 --port 8020`.

### Rust (Axum)

```powershell
cd rust
cargo test
cargo run --release
```

See [rust/README.md](rust/README.md) for Rust configuration details.

### Unit Tests

```powershell
# Python guardian runtime tests
py -m unittest guardian/tests/test_memory_store.py guardian/tests/test_sanitizer.py guardian/tests/test_validator.py -v

# Rust tests
cargo test --manifest-path rust/Cargo.toml
```

---

## Real Example (Verified Output)

Request to `POST /api/v1/guardian/analyze` with no `.env` API keys and no local Ollama instance (deterministic `guardian-native` fallback):

```json
{
  "type": "ZeroDivisionError",
  "title": "division by zero",
  "culprit": "app/calc.py:divide",
  "stack_trace": [
    { "file": "app/calc.py", "line": 42, "function": "divide", "code": "return a / b" }
  ],
  "environment": "production"
}
```

Actual response (`200 OK`):

```json
{
  "root_cause": "Division by zero evaluated inside `app/calc.py:divide`.",
  "detailed_explanation": "A mathematical division operation (`/` or `//`) was executed where the denominator evaluated to 0. In most runtime engines (Python, Java, Node.js), this triggers an unhandled arithmetic exception.",
  "suggested_fix": "```python\n# Safe Division Check:\ndef calculate_ratio(numerator, denominator, default=0.0):\n    if not denominator or denominator == 0:\n        return default\n    return numerator / denominator\n```",
  "confidence": 0.0,
  "provider": "guardian-native",
  "latency_ms": 77.04,
  "highlighted_code": {
    "culprit": "app/calc.py:divide",
    "model_used": "guardian-native"
  }
}
```

---

## Environment Variables

Copy `.env.example` to `.env`. Never commit `.env` (it is listed in `.gitignore`).

- `PORT` (default `8020`)
- `ORBIT_CORS_ORIGINS` (comma-separated allowed browser origins)
- `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` (optional LLM providers)
- `OLLAMA_BASE_URL` / `OLLAMA_MODEL` (optional local Ollama server)
- `ALERT_SMTP_HOST`, `ALERT_SMTP_PORT`, `ALERT_SMTP_USER`, `ALERT_SMTP_PASS`, `ALERT_EMAIL_TO` (optional email alerts)

---

## Repository Structure

```text
.
├── .env.example          # Environment variable template
├── .gitignore            # Excludes .env, model weights, datasets, build artifacts
├── Dockerfile            # Python container image
├── LICENSE               # MIT License
├── README.md             # Project overview and usage
├── requirements.txt      # Python dependencies
├── app/                  # FastAPI service (routers, core engines, schemas, tests)
├── docs/                 # API reference
├── guardian/             # Runtime sanitizer, validator, scanner, memory store, training scripts
└── rust/                 # Pure-Rust Axum runtime and tests
```

---

## License

Released under the [MIT License](LICENSE).
