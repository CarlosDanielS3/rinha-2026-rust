use std::sync::Arc;
use std::env;
use std::path::Path;

mod search;
mod vectorize;

use search::IvfIndex;
use vectorize::{vectorize, TransactionPayload, load_mcc_risk};

use hyper::{body::Incoming, Request, Response, Method};
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use http_body_util::Full;
use bytes::Bytes;
use tokio::net::UnixListener;

const FRAUD_BODIES: [&str; 6] = [
    r#"{"approved":true,"fraud_score":0.0}"#,
    r#"{"approved":true,"fraud_score":0.2}"#,
    r#"{"approved":true,"fraud_score":0.4}"#,
    r#"{"approved":false,"fraud_score":0.6}"#,
    r#"{"approved":false,"fraud_score":0.8}"#,
    r#"{"approved":false,"fraud_score":1.0}"#,
];

struct AppState {
    index: IvfIndex,
    mcc_risk: std::collections::HashMap<String, f32>,
}

async fn handle(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<Full<Bytes>>, hyper::Error> {
    let path = req.uri().path();

    if path == "/ready" {
        return Ok(Response::builder()
            .header("Content-Type", "text/plain")
            .body(Full::new(Bytes::from("OK")))
            .unwrap());
    }

    if path == "/fraud-score" && req.method() == Method::POST {
        let body = http_body_util::BodyExt::collect(req.into_body())
            .await?
            .to_bytes();

        let mut body_vec = body.to_vec();
        let payload: TransactionPayload = match simd_json::from_slice(&mut body_vec) {
            Ok(p) => p,
            Err(_) => {
                return Ok(Response::builder()
                    .status(400)
                    .body(Full::new(Bytes::from("Bad Request")))
                    .unwrap());
            }
        };

        let vector = vectorize(&payload, &state.mcc_risk);
        let fraud_count = state.index.search(&vector);
        let idx = fraud_count.min(5) as usize;

        return Ok(Response::builder()
            .header("Content-Type", "application/json")
            .body(Full::new(Bytes::from(FRAUD_BODIES[idx])))
            .unwrap());
    }

    Ok(Response::builder()
        .status(404)
        .body(Full::new(Bytes::from("Not Found")))
        .unwrap())
}

#[tokio::main]
async fn main() {
    let index_path = env::var("INDEX_PATH").unwrap_or_else(|_| "/data/index.bin".to_string());
    let socket_path = env::var("SOCKET_PATH").unwrap_or_else(|_| "".to_string());
    let port: u16 = env::var("API_PORT").unwrap_or_else(|_| "9999".to_string()).parse().unwrap_or(9999);
    let mcc_risk_path = env::var("MCC_RISK_PATH").unwrap_or_else(|_| "./resources/mcc_risk.json".to_string());

    eprintln!("Loading index from {}...", index_path);
    let start = std::time::Instant::now();
    let index = IvfIndex::from_file(&index_path).expect("Failed to load index");
    eprintln!("  Index loaded in {:?}", start.elapsed());

    let mcc_risk = load_mcc_risk(&mcc_risk_path);
    eprintln!("  MCC risk loaded ({} entries)", mcc_risk.len());

    // Warmup
    let dummy = [0.5f32; 14];
    for _ in 0..200 {
        index.search(&dummy);
    }
    eprintln!("  Warmup: 200 queries done");

    let state = Arc::new(AppState { index, mcc_risk });

    if !socket_path.is_empty() {
        // Unix socket mode
        let sock_path = Path::new(&socket_path);
        let _ = std::fs::remove_file(sock_path);
        let listener = UnixListener::bind(sock_path).expect("Failed to bind unix socket");

        // Make socket writable by nginx
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(sock_path, std::fs::Permissions::from_mode(0o777)).ok();
        }

        eprintln!("API server listening on unix:{}", socket_path);

        loop {
            let (stream, _) = match listener.accept().await {
                Ok(s) => s,
                Err(_) => continue,
            };
            let state = state.clone();
            tokio::task::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req| {
                    let state = state.clone();
                    async move { handle(req, state).await }
                });
                if let Err(e) = hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new())
                    .http1()
                    .serve_connection(io, svc)
                    .await
                {
                    eprintln!("conn error: {}", e);
                }
            });
        }
    } else {
        // TCP mode
        let addr: std::net::SocketAddr = ([0, 0, 0, 0], port).into();
        let listener = tokio::net::TcpListener::bind(addr).await.expect("Failed to bind TCP");
        eprintln!("API server listening on port {}", port);

        loop {
            let (stream, _) = match listener.accept().await {
                Ok(s) => s,
                Err(_) => continue,
            };
            let state = state.clone();
            tokio::task::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req| {
                    let state = state.clone();
                    async move { handle(req, state).await }
                });
                if let Err(e) = hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new())
                    .http1()
                    .serve_connection(io, svc)
                    .await
                {
                    eprintln!("conn error: {}", e);
                }
            });
        }
    }
}
