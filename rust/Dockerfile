FROM rust:1.83-slim AS builder
WORKDIR /app/rust
COPY rust/Cargo.toml rust/Cargo.lock* ./
COPY rust/src ./src
RUN cargo build --release --locked 2>/dev/null || cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /usr/sbin/nologin guardian
WORKDIR /app
COPY --from=builder /app/rust/target/release/orbit-guardian /usr/local/bin/orbit-guardian
COPY guardian/visualizer /app/guardian/visualizer
COPY guardian/tokenizer/tokenizer.json /app/guardian/tokenizer/tokenizer.json
RUN chown -R guardian:guardian /app
USER guardian
EXPOSE 8020
ENV HOST=0.0.0.0 PORT=8020
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8020/health || exit 1
CMD ["orbit-guardian"]
