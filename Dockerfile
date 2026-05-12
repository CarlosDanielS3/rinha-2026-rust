# --- Stage 1: Build Rust binary targeting Haswell (AVX2) ---
FROM rust:1.95-bookworm AS builder

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src/ ./src/

ENV RUSTFLAGS="-C target-cpu=haswell"
RUN cargo build --release

# --- Stage 2: Minimal runtime ---
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /build/target/release/rinha-fraud /app/rinha-fraud
COPY index.bin /data/index.bin
COPY resources/mcc_risk.json /app/resources/mcc_risk.json

ENV INDEX_PATH=/data/index.bin
ENV MCC_RISK_PATH=/app/resources/mcc_risk.json
ENV API_PORT=9999

CMD ["/app/rinha-fraud"]
