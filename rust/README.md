# Orbit Guardian (Rust Runtime)

Pure-Rust replacement for the Orbit Guardian Python FastAPI sidecar (`app/`).
The finished runtime requires **zero Python dependencies or subprocesses** at runtime.

## 1. Prerequisites & Toolchain

- Stable Rust toolchain (`1.80+` / `stable-x86_64-pc-windows-gnu` on Windows without MSVC, or `stable` on Linux/macOS):
  ```powershell
  rustup toolchain install stable --profile minimal -c clippy,rustfmt
  ```
- Optional: `cargo fmt`, `cargo clippy`

## 2. Build, Test, Lint, and Run

From `rust/`:

```powershell
# Format & lint
cargo fmt --check
cargo clippy --all-targets -- -D warnings

# Run unit, contract, parity, inference, and integration tests
cargo test

# Build release binary
cargo build --release

# Configure environment (never commit .env!)
Copy-Item .env.example .env

# Run release binary (listens on HOST:PORT, default 127.0.0.1:8020)
cargo run --release
```

### Docker Build & Run

From the repository root (`THEORBIT-ORBIT-GAURDIAN-main`):

```bash
docker build -f rust/Dockerfile -t orbit-guardian-rust:latest .
docker run -d \
  --name orbit-guardian \
  -p 127.0.0.1:8020:8020 \
  --env-file rust/.env \
  --restart unless-stopped \
  orbit-guardian-rust:latest
```

## 3. Configuration & Security Boundaries

- **Deny-by-default authentication:** Every `/api/v1/guardian/*` HTTP route and WebSocket (`/api/v1/guardian/ws/visualize`, `/ws/neural-stream`) requires either:
  - `Authorization: Bearer <Orbit JWT>` signed with `ORBIT_SECRET` (compatible with Java `JwtService`), or
  - `X-Orbit-Service-Token: <ORBIT_GUARDIAN_SERVICE_TOKEN>` paired with `X-Orbit-User-Id` (and `X-Orbit-Authorized-Project-Id` for project-scoped routes) from Orbit Java Core.
- **Project ownership checks:** Requests supplying `project_id` validate membership via `X-Orbit-Authorized-Project-Id` (Java proxy), `project_ids` JWT claim, or `ORBIT_CORE_API_URL` (`/organizations` + `/projects`). Unverified `project_id` requests return `403 Forbidden`.
- **Admin-only routes:** `POST /api/v1/guardian/security/clear`, `/alerts/clear`, and `/alerts/test` require an `ADMIN`/`OWNER` role or valid service token.
- **Hardening:**
  - `GUARDIAN_MAX_BODY_BYTES` (default 2 MiB) + 500 KB cap on `/code/scan` (`413`).
  - Per-principal token-bucket rate limiter (`GUARDIAN_RATE_LIMIT_RPM`, default `300`).
  - Bounded LLM provider concurrency (`GUARDIAN_LLM_MAX_CONCURRENCY`, default `16`) and explicit timeouts.
  - Gemini API key sent via `x-goog-api-key` header (never in URL query parameters).
  - Untrusted logs, code, and payloads wrapped in `<untrusted_data>` delimiters.
  - Secrets wrapped in `secrecy::SecretString` and redacted from logs/DSN previews.

## 4. Model Weights & Inference

- **Tokenizer:** Pure-Rust Byte-Level BPE loader reads `guardian/tokenizer/tokenizer.json` directly with `encode_untrusted()` delimiter neutralization.
- **Weights format:** Pure-Rust `safetensors` loaders for:
  - `OrbitGuardianNeuralSLM` (`GUARDIAN_SLM_WEIGHTS_PATH`, default `../weights/guardian_slm_weights.safetensors`)
  - `GuardianNativeForCausalLM` (`GUARDIAN_NATIVE_WEIGHTS_PATH`, default `../guardian/weights/native_model.safetensors`)
- **Preprocessing change:** `/heal` replaces Python's randomized `abs(hash(token))` with deterministic 64-bit FNV-1a hashing (`fnv1a_token_id`).
- **Missing-weights behavior:** No model binaries are bundled in this repository. When weights are absent:
  - `POST /api/v1/guardian/heal` returns `status: "unavailable"` with empty `patch_diff`.
  - `GET /api/v1/guardian/neural/status` and WebSocket streams report `is_loaded: false, status: "demo", is_demo: true`.

## 5. Health, Readiness, Logs & Shutdown

- `GET /health` (and `/api/v1/guardian/status`, `/api/v1/guardian/health`) returns `200 OK` JSON without requiring auth.
- Structured logs are emitted via `tracing` (`RUST_LOG=info`, `warn`, `error`). Secrets and auth headers are never logged.
- Graceful shutdown drains active HTTP/WebSocket connections on `Ctrl+C` / `SIGTERM`.

## 6. Rollback to Python Reference

Until explicit cutover approval, the Python FastAPI service (`app/main.py`) remains intact:
1. Stop the Rust `orbit-guardian` binary or container.
2. Start Python Guardian from repo root: `.\run.ps1` or `uvicorn app.main:app --host 127.0.0.1 --port 8020`.
3. Java Core (`ORBIT_GUARDIAN_SERVICE_TOKEN` optional) and the frontend continue operating against `http://localhost:8020` with zero schema changes.
