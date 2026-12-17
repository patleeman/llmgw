use crate::config::{load_config, resolve_api_key};
use crate::state::{compute_sticky_key, AppState, BackendRuntime};
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::TryStreamExt;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(proxy_chat_completions))
        .route("/v1/messages", post(proxy_messages))
        .route("/v1/embeddings", post(proxy_embeddings))
        .route("/v1/systemone", post(proxy_systemone))
        .route("/admin/status", get(admin_status))
        .route("/admin/drain/{node}", post(admin_drain))
        .route("/admin/undrain/{node}", post(admin_undrain))
        .route("/admin/reload", post(admin_reload))
        .with_state(state)
}

async fn healthz() -> impl IntoResponse {
    Json(json!({ "ok": true }))
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let models: Vec<Value> = state
        .routable_models()
        .into_iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "llmgw"
            })
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": models
    }))
}

async fn admin_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let backends = state.status_snapshots();
    let models = state.routable_models();
    let sticky_entries = state.sticky.read().unwrap().len();
    Json(json!({
        "backends": backends,
        "routable_models": models,
        "sticky_entries": sticky_entries,
    }))
}

async fn admin_drain(
    State(state): State<Arc<AppState>>,
    Path(node): Path<String>,
) -> impl IntoResponse {
    if state.set_drained(&node, true) {
        info!(backend = %node, "backend drained");
        (StatusCode::OK, Json(json!({ "ok": true, "backend": node, "drained": true })))
    } else {
        (StatusCode::NOT_FOUND, Json(json!({ "ok": false, "error": format!("unknown backend `{node}`") })))
    }
}

async fn admin_undrain(
    State(state): State<Arc<AppState>>,
    Path(node): Path<String>,
) -> impl IntoResponse {
    if state.set_drained(&node, false) {
        info!(backend = %node, "backend undrained");
        (StatusCode::OK, Json(json!({ "ok": true, "backend": node, "drained": false })))
    } else {
        (StatusCode::NOT_FOUND, Json(json!({ "ok": false, "error": format!("unknown backend `{node}`") })))
    }
}

async fn admin_reload(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match load_config(&state.config_path) {
        Ok(new_cfg) => {
            state.reload_config(new_cfg);
            crate::health::probe_all_once(state.clone()).await;
            info!("reloaded config");
            (StatusCode::OK, Json(json!({ "ok": true })))
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": format!("{err:#}") })),
        ),
    }
}

async fn proxy_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/chat/completions", headers, body).await
}

async fn proxy_messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/messages", headers, body).await
}

async fn proxy_embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/embeddings", headers, body).await
}

async fn proxy_systemone(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/systemone", headers, body).await
}

struct InFlightGuard {
    rt: Arc<BackendRuntime>,
}

impl InFlightGuard {
    fn acquire(rt: Arc<BackendRuntime>) -> Self {
        rt.in_flight.fetch_add(1, Ordering::Relaxed);
        rt.total_requests.fetch_add(1, Ordering::Relaxed);
        Self { rt }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.rt.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn proxy_post(
    state: Arc<AppState>,
    subpath: &str,
    incoming_headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let Ok(parsed) = serde_json::from_slice::<Value>(&raw_body) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "Request body must be valid JSON" } })),
        )
            .into_response();
    };

    let Some(requested_model) = parsed.get("model").and_then(|m| m.as_str()).map(String::from)
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "Missing required `model` field" } })),
        )
            .into_response();
    };

    let sticky_key = compute_sticky_key(&parsed);
    let candidates = state.select_candidates(&requested_model, sticky_key.as_deref());

    if candidates.is_empty() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": {
                    "message": format!("No healthy backend available for model `{requested_model}`"),
                    "type": "llmgw_no_backend"
                }
            })),
        )
            .into_response();
    }

    let mut last_err = String::from("all backends failed");

    for cand in candidates {
        let bcfg_opt = state.config.read().unwrap().backends.get(&cand.backend).cloned();
        let rt_opt = state.runtimes.read().unwrap().get(&cand.backend).cloned();
        let (Some(bcfg), Some(rt)) = (bcfg_opt, rt_opt) else {
            continue;
        };

        let guard = InFlightGuard::acquire(rt);
        let url = format!("{}{}", bcfg.base_url.trim_end_matches('/'), subpath);

        // Patch `model` and merge `default_extra_body` (only when caller didn't specify a key)
        let outbound_body = prepare_outbound_body(
            &parsed,
            &cand.upstream_model,
            cand.default_extra_body.as_ref(),
        );

        // Do NOT set reqwest's `.timeout(...)` here because reqwest applies it to the
        // entire response body, which would kill long-running SSE streams mid-generation.
        // Instead, wrap `req.send()` in `tokio::time::timeout` below so
        // `first_byte_timeout_secs` applies strictly to headers / time-to-first-byte.
        let mut req = state
            .http_client
            .post(&url)
            .header("content-type", "application/json")
            .body(outbound_body);

        // Pass through Anthropic & session headers if present from client (Pi / Claude Code / Codex)
        for passthrough in [
            "anthropic-version",
            "anthropic-beta",
            "x-opencode-session",
            "x-session-id",
        ] {
            if let Some(val) = incoming_headers.get(passthrough) {
                req = req.header(passthrough, val);
            }
        }

        // If backend expects a stable session header (e.g. OpenCode Go `x-opencode-session`)
        // and the caller didn't supply one, forward our stable conversation sticky key.
        if let Some(ref sh) = bcfg.session_header {
            if incoming_headers.get(sh.as_str()).is_none() {
                let sid = sticky_key
                    .as_deref()
                    .map(|k| format!("llmgw-{k}"))
                    .unwrap_or_else(|| "llmgw-default".to_string());
                req = req.header(sh, sid);
            }
        }

        if let Some(key) = resolve_api_key(&bcfg) {
            req = req.header(&bcfg.auth_header, format!("{}{}", bcfg.auth_prefix, key));
        }
        for (k, v) in &bcfg.extra_headers {
            req = req.header(k, v);
        }

        let send_res = tokio::time::timeout(
            Duration::from_secs(bcfg.first_byte_timeout_secs),
            req.send(),
        )
        .await;

        match send_res {
            Ok(Ok(resp)) => {
                let status = resp.status();
                if matches!(
                    status,
                    reqwest::StatusCode::BAD_GATEWAY
                        | reqwest::StatusCode::SERVICE_UNAVAILABLE
                        | reqwest::StatusCode::GATEWAY_TIMEOUT
                ) {
                    last_err = format!("{} returned HTTP {}", cand.backend, status);
                    warn!(backend = %cand.backend, %status, "pre-stream failover triggered");
                    state.trip_circuit_breaker(&cand.backend, last_err.clone());
                    continue;
                }

                if let Some(ref sk) = sticky_key {
                    state.record_sticky(sk.clone(), cand.backend.clone());
                }

                info!(
                    model = %requested_model,
                    upstream_model = %cand.upstream_model,
                    backend = %cand.backend,
                    status = %status.as_u16(),
                    "routed request"
                );

                return build_streaming_response(resp, &cand.backend, &cand.upstream_model, guard);
            }
            Ok(Err(err)) => {
                last_err = format!("{} error: {}", cand.backend, err);
                warn!(backend = %cand.backend, %err, "backend request failed, failing over");
                state.trip_circuit_breaker(&cand.backend, last_err.clone());
            }
            Err(_) => {
                last_err = format!(
                    "{} timed out after {}s waiting for response headers",
                    cand.backend, bcfg.first_byte_timeout_secs
                );
                warn!(backend = %cand.backend, timeout_secs = bcfg.first_byte_timeout_secs, "first-byte timeout, failing over");
                state.trip_circuit_breaker(&cand.backend, last_err.clone());
            }
        }
    }

    (
        StatusCode::BAD_GATEWAY,
        Json(json!({
            "error": {
                "message": format!("All backends failed for `{requested_model}`: {last_err}"),
                "type": "llmgw_upstream_failed"
            }
        })),
    )
        .into_response()
}

fn prepare_outbound_body(
    parsed: &Value,
    upstream_model: &str,
    default_extra_body: Option<&serde_json::Map<String, Value>>,
) -> Vec<u8> {
    let mut next = parsed.clone();
    if let Some(obj) = next.as_object_mut() {
        obj.insert("model".to_string(), Value::String(upstream_model.to_string()));
        if let Some(defaults) = default_extra_body {
            merge_defaults(obj, defaults);
        }
    }
    serde_json::to_vec(&next).unwrap_or_default()
}

/// Deep-merge defaults into `target` without overwriting caller-supplied fields.
fn merge_defaults(
    target: &mut serde_json::Map<String, Value>,
    defaults: &serde_json::Map<String, Value>,
) {
    for (k, v) in defaults {
        match (target.get_mut(k), v) {
            (Some(Value::Object(t_obj)), Value::Object(d_obj)) => {
                merge_defaults(t_obj, d_obj);
            }
            (None, _) => {
                target.insert(k.clone(), v.clone());
            }
            _ => {}
        }
    }
}

fn build_streaming_response(
    resp: reqwest::Response,
    backend_name: &str,
    upstream_model: &str,
    guard: InFlightGuard,
) -> Response {
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);

    for (k, v) in resp.headers() {
        let name_str = k.as_str();
        // Skip hop-by-hop headers
        if matches!(
            name_str,
            "transfer-encoding" | "connection" | "keep-alive" | "content-length"
        ) {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name_str.as_bytes()),
            HeaderValue::from_bytes(v.as_bytes()),
        ) {
            builder = builder.header(hn, hv);
        }
    }

    if let Ok(hv) = HeaderValue::from_str(backend_name) {
        builder = builder.header("x-llmgw-backend", hv);
    }
    if let Ok(hv) = HeaderValue::from_str(upstream_model) {
        builder = builder.header("x-llmgw-upstream-model", hv);
    }

    // Keep `guard` alive for the entire duration of the streamed response body!
    let byte_stream = resp.bytes_stream().map_err(std::io::Error::other);
    let guarded_stream = futures_util::stream::unfold(
        (Box::pin(byte_stream), guard),
        |(mut s, g)| async move {
            use futures_util::StreamExt;
            s.next().await.map(|item| (item, (s, g)))
        },
    );

    builder
        .body(Body::from_stream(guarded_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
