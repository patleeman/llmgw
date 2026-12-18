use crate::config::load_config;
use crate::state::{compute_sticky_key, AppState, BackendRuntime};
use crate::stats::{extract_usage_from_tail, now_unix_secs, RequestEvent, StatsStore};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::TryStreamExt;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::OwnedSemaphorePermit;
use tracing::{info, warn};

pub fn build_router(state: Arc<AppState>) -> Router {
    let max_body_bytes = state.current_snapshot().config.max_body_bytes;

    let v1_routes = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(proxy_chat_completions))
        .route("/v1/messages", post(proxy_messages))
        .route("/v1/embeddings", post(proxy_embeddings))
        .route("/v1/systemone", post(proxy_systemone))
        .route("/v1/audio/transcriptions", post(proxy_audio_transcriptions))
        .layer(DefaultBodyLimit::max(max_body_bytes));

    let admin_routes = Router::new()
        .route("/healthz", get(healthz))
        .route("/admin/status", get(admin_status))
        .route("/admin/stats", get(admin_stats))
        .route("/admin/drain/{node}", post(admin_drain))
        .route("/admin/undrain/{node}", post(admin_undrain))
        .route("/admin/reload", post(admin_reload))
        .layer(DefaultBodyLimit::max(64 * 1024));

    Router::new()
        .merge(v1_routes)
        .merge(admin_routes)
        .with_state(state)
}

fn reject_browser_csrf(headers: &HeaderMap, is_anthropic: bool) -> Option<Response> {
    if headers.contains_key("origin") {
        return Some(protocol_error(
            StatusCode::FORBIDDEN,
            "invalid_request_error",
            "Cross-origin browser requests are not permitted",
            is_anthropic,
        ));
    }
    None
}

fn protocol_error(
    status: StatusCode,
    err_type: &str,
    message: &str,
    is_anthropic: bool,
) -> Response {
    let body = if is_anthropic {
        json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message
            }
        })
    } else {
        json!({
            "error": {
                "type": err_type,
                "message": message
            }
        })
    };
    (status, Json(body)).into_response()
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

async fn admin_status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(resp) = reject_browser_csrf(&headers, false) {
        return resp;
    }
    let backends = state.status_snapshots();
    let models = state.routable_models();
    let sticky_entries = state.sticky.lock().unwrap_or_else(|e| e.into_inner()).len();
    Json(json!({
        "backends": backends,
        "routable_models": models,
        "sticky_entries": sticky_entries,
    }))
    .into_response()
}

#[derive(serde::Deserialize)]
struct StatsQuery {
    window: Option<String>,
}

async fn admin_stats(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<StatsQuery>,
) -> Response {
    if let Some(resp) = reject_browser_csrf(&headers, false) {
        return resp;
    }
    let window = query.window.unwrap_or_else(|| "24h".to_string());
    Json(state.stats.aggregate(&window)).into_response()
}

async fn admin_drain(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(node): Path<String>,
) -> Response {
    if let Some(resp) = reject_browser_csrf(&headers, false) {
        return resp;
    }
    if let Some(in_flight) = state.set_drained(&node, true) {
        info!(backend = %node, in_flight, "backend drained");
        (
            StatusCode::OK,
            Json(json!({ "ok": true, "backend": node, "drained": true, "in_flight": in_flight })),
        )
            .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": format!("unknown backend `{node}`") })),
        )
            .into_response()
    }
}

async fn admin_undrain(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(node): Path<String>,
) -> Response {
    if let Some(resp) = reject_browser_csrf(&headers, false) {
        return resp;
    }
    if let Some(in_flight) = state.set_drained(&node, false) {
        info!(backend = %node, in_flight, "backend undrained");
        (
            StatusCode::OK,
            Json(json!({ "ok": true, "backend": node, "drained": false, "in_flight": in_flight })),
        )
            .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": format!("unknown backend `{node}`") })),
        )
            .into_response()
    }
}

async fn admin_reload(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(resp) = reject_browser_csrf(&headers, false) {
        return resp;
    }
    match load_config(&state.config_path) {
        Ok(new_cfg) => {
            state.reload_config(new_cfg);
            crate::health::probe_all_once(state.clone()).await;
            info!("reloaded config");
            (StatusCode::OK, Json(json!({ "ok": true }))).into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": format!("{err:#}") })),
        )
            .into_response(),
    }
}

async fn proxy_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/chat/completions", "openai", headers, body).await
}

async fn proxy_messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/messages", "anthropic", headers, body).await
}

async fn proxy_embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/embeddings", "embeddings", headers, body).await
}

async fn proxy_systemone(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_post(state, "/systemone", "systemone", headers, body).await
}

async fn proxy_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(resp) = reject_browser_csrf(&headers, false) {
        return resp;
    }

    let Some(content_type) = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(String::from)
    else {
        return protocol_error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "Content-Type must be multipart/form-data",
            false,
        );
    };

    let Some(boundary) = extract_multipart_boundary(&content_type) else {
        return protocol_error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "Content-Type must be multipart/form-data with a boundary parameter",
            false,
        );
    };

    let model_span = find_multipart_field_span(&body, &boundary, "model");
    let requested_model = model_span
        .as_ref()
        .and_then(|(s, e)| std::str::from_utf8(&body[*s..*e]).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "transcribe".to_string());

    let snap = state.current_snapshot();
    let stream_idle_timeout = Duration::from_secs(snap.config.stream_idle_timeout_secs.max(5));
    let candidates = state.select_candidates(&requested_model, "audio", None);

    if candidates.is_empty() {
        let model_known = snap.config.models.contains_key(&requested_model);
        let (status, err_type, msg) = if model_known {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "llmgw_no_backend",
                format!(
                    "No healthy backend supporting `audio` is available for model `{requested_model}`"
                ),
            )
        } else {
            (
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("Unknown or unavailable audio model `{requested_model}`"),
            )
        };
        return protocol_error(status, err_type, &msg, false);
    }

    let mut last_err = String::from("all audio backends failed");
    let mut last_status = StatusCode::BAD_GATEWAY;
    let mut attempted = HashSet::new();

    for pass in 0..2 {
        for cand in &candidates {
            if attempted.contains(&cand.backend) {
                continue;
            }
            let rt = cand.runtime.clone();
            if !rt.is_available() {
                continue;
            }

            let permit = if pass == 0 {
                match rt.semaphore.clone().try_acquire_owned() {
                    Ok(p) => p,
                    Err(_) => continue,
                }
            } else {
                match tokio::time::timeout(
                    Duration::from_secs(rt.config.first_byte_timeout_secs),
                    rt.semaphore.clone().acquire_owned(),
                )
                .await
                {
                    Ok(Ok(p)) => p,
                    _ => continue,
                }
            };

            if !rt.is_available() {
                drop(permit);
                continue;
            }

            attempted.insert(cand.backend.clone());
            let guard = InFlightGuard::acquire_with_permit(rt.clone(), permit);
            let url = format!("{}/audio/transcriptions", rt.config.base_url.trim_end_matches('/'));

            let outbound_body: Bytes = match (&model_span, cand.upstream_model == requested_model) {
                (_, true) => body.clone(),
                (Some((s, e)), false) => {
                    let mut rebuilt = Vec::with_capacity(
                        body.len() - (e - s) + cand.upstream_model.len(),
                    );
                    rebuilt.extend_from_slice(&body[..*s]);
                    rebuilt.extend_from_slice(cand.upstream_model.as_bytes());
                    rebuilt.extend_from_slice(&body[*e..]);
                    Bytes::from(rebuilt)
                }
                (None, false) => body.clone(),
            };

            let mut req = state
                .http_client
                .post(&url)
                .header("content-type", &content_type)
                .body(outbound_body);

            if let Some(ref key) = rt.resolved_api_key {
                req = req.header(
                    &rt.config.auth_header,
                    format!("{}{}", rt.config.auth_prefix, key),
                );
            }
            for (k, v) in &rt.config.extra_headers {
                req = req.header(k, v);
            }

            let started = Instant::now();
            let send_res = tokio::time::timeout(
                Duration::from_secs(rt.config.first_byte_timeout_secs),
                req.send(),
            )
            .await;

            match send_res {
                Ok(Ok(resp)) => {
                    let status = resp.status();
                    let code = status.as_u16();
                    let is_retryable = matches!(code, 429 | 500 | 502 | 503 | 504 | 529);
                    if is_retryable {
                        last_err = format!("{} returned HTTP {}", cand.backend, code);
                        last_status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
                        warn!(backend = %cand.backend, status = code, "audio pre-stream failover triggered");
                        if matches!(code, 502 | 503 | 504) {
                            state.trip_circuit_breaker(&rt, last_err.clone());
                        }
                        continue;
                    }
                    let ttfb_ms = started.elapsed().as_millis() as u64;
                    info!(
                        model = %requested_model,
                        upstream_model = %cand.upstream_model,
                        backend = %cand.backend,
                        status = code,
                        ttfb_ms,
                        "routed audio transcription"
                    );
                    let telemetry = StreamTelemetry::new(
                        state.stats.clone(),
                        "audio".to_string(),
                        requested_model.clone(),
                        cand.upstream_model.clone(),
                        cand.backend.clone(),
                        rt.config.health_check,
                        code,
                        ttfb_ms,
                        started,
                        attempted.len() > 1,
                    );
                    return build_streaming_response(
                        resp,
                        cand.backend.clone(),
                        cand.upstream_model.clone(),
                        guard,
                        telemetry,
                        stream_idle_timeout,
                    );
                }
                Ok(Err(err)) => {
                    last_err = format!("{} transport error", cand.backend);
                    last_status = StatusCode::BAD_GATEWAY;
                    warn!(backend = %cand.backend, %err, "audio backend failed, failing over");
                    if err.is_connect() || err.is_timeout() {
                        state.trip_circuit_breaker(&rt, format!("{err}"));
                    }
                }
                Err(_) => {
                    last_err = format!(
                        "{} timed out after {}s waiting for transcription",
                        cand.backend, rt.config.first_byte_timeout_secs
                    );
                    last_status = StatusCode::GATEWAY_TIMEOUT;
                    warn!(backend = %cand.backend, "audio timeout, failing over");
                }
            }
        }
    }

    protocol_error(
        last_status,
        "llmgw_upstream_failed",
        &format!("All audio backends failed for `{requested_model}`: {last_err}"),
        false,
    )
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    if !content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        return None;
    }
    for part in content_type.split(';').skip(1) {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let b = v.trim().trim_matches('"').trim();
                if !b.is_empty() {
                    return Some(b.to_string());
                }
            }
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Locate the byte span `(start, end)` of a form-data field's value inside a raw multipart body.
fn find_multipart_field_span(body: &[u8], boundary: &str, field_name: &str) -> Option<(usize, usize)> {
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let needle_name = format!("name=\"{field_name}\"");

    let mut pos = 0usize;
    while let Some(rel) = find_bytes(&body[pos..], delim_bytes) {
        let part_start = pos + rel + delim_bytes.len();
        if part_start + 2 <= body.len() && &body[part_start..part_start + 2] == b"--" {
            break;
        }
        let headers_start = if body.get(part_start..part_start + 2) == Some(b"\r\n") {
            part_start + 2
        } else if body.get(part_start..part_start + 1) == Some(b"\n") {
            part_start + 1
        } else {
            pos = part_start;
            continue;
        };

        let (hdr_end_rel, sep_len) =
            if let Some(i) = find_bytes(&body[headers_start..], b"\r\n\r\n") {
                (i, 4)
            } else if let Some(i) = find_bytes(&body[headers_start..], b"\n\n") {
                (i, 2)
            } else {
                break;
            };

        let hdr_bytes = &body[headers_start..headers_start + hdr_end_rel];
        let val_start = headers_start + hdr_end_rel + sep_len;
        let next_delim_rel = find_bytes(&body[val_start..], delim_bytes)?;
        let mut val_end = val_start + next_delim_rel;
        if val_end >= val_start + 2 && &body[val_end - 2..val_end] == b"\r\n" {
            val_end -= 2;
        } else if val_end >= val_start + 1 && &body[val_end - 1..val_end] == b"\n" {
            val_end -= 1;
        }

        if let Ok(hdr_str) = std::str::from_utf8(hdr_bytes) {
            if hdr_str.to_ascii_lowercase().contains(&needle_name.to_ascii_lowercase()) {
                return Some((val_start, val_end));
            }
        }
        pos = val_start + next_delim_rel;
    }
    None
}

struct InFlightGuard {
    rt: Arc<BackendRuntime>,
    _permit: OwnedSemaphorePermit,
}

impl InFlightGuard {
    fn acquire_with_permit(rt: Arc<BackendRuntime>, permit: OwnedSemaphorePermit) -> Self {
        rt.in_flight.fetch_add(1, Ordering::Relaxed);
        rt.total_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            rt,
            _permit: permit,
        }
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
    protocol: &str,
    incoming_headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let is_anthropic = protocol == "anthropic";

    if let Some(resp) = reject_browser_csrf(&incoming_headers, is_anthropic) {
        return resp;
    }

    // Require JSON content-type when supplied (blocks browser `text/plain` simple-POST CSRF).
    if let Some(ct) = incoming_headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
    {
        if !ct.to_ascii_lowercase().starts_with("application/json") {
            return protocol_error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                "Content-Type must be application/json",
                is_anthropic,
            );
        }
    }

    let Ok(parsed) = serde_json::from_slice::<Value>(&raw_body) else {
        return protocol_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Request body must be valid JSON",
            is_anthropic,
        );
    };

    let Some(requested_model) = parsed.get("model").and_then(|m| m.as_str()).map(String::from)
    else {
        return protocol_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Missing required `model` field",
            is_anthropic,
        );
    };

    let client_session = incoming_headers
        .get("x-opencode-session")
        .or_else(|| incoming_headers.get("x-session-id"))
        .and_then(|v| v.to_str().ok());

    let sticky_key = compute_sticky_key(&parsed, client_session);
    let snap = state.current_snapshot();
    let sticky_ttl_secs = snap.config.sticky_ttl_secs;
    let stream_idle_timeout = Duration::from_secs(snap.config.stream_idle_timeout_secs.max(5));

    let candidates = state.select_candidates(&requested_model, protocol, sticky_key.as_deref());

    if candidates.is_empty() {
        let model_known = snap.config.models.contains_key(&requested_model);
        let (status, err_type, msg) = if model_known {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "llmgw_no_backend",
                format!(
                    "No healthy backend supporting `{protocol}` is available for model `{requested_model}`"
                ),
            )
        } else {
            (
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("Unknown or unavailable model `{requested_model}`"),
            )
        };
        return protocol_error(status, err_type, &msg, is_anthropic);
    }

    let mut last_err = String::from("all backends failed");
    let mut last_status = StatusCode::BAD_GATEWAY;

    // Two-pass dispatch:
    // Pass 0: atomically try to claim a free semaphore permit without waiting (true overflow!).
    // Pass 1: if all candidates were saturated on Pass 0, queue on the best available candidate.
    let mut attempted = HashSet::new();

    for pass in 0..2 {
        for cand in &candidates {
            if attempted.contains(&cand.backend) {
                continue;
            }
            let rt = cand.runtime.clone();
            // Re-validate drain/availability right before dispatch (prevents stale failover to drained node).
            if !rt.is_available() {
                continue;
            }

            let permit = if pass == 0 {
                match rt.semaphore.clone().try_acquire_owned() {
                    Ok(p) => p,
                    Err(_) => continue,
                }
            } else {
                match tokio::time::timeout(
                    Duration::from_secs(rt.config.first_byte_timeout_secs),
                    rt.semaphore.clone().acquire_owned(),
                )
                .await
                {
                    Ok(Ok(p)) => p,
                    _ => continue,
                }
            };

            // Re-check after waiting for permit on Pass 1
            if !rt.is_available() {
                drop(permit);
                continue;
            }

            attempted.insert(cand.backend.clone());
            let guard = InFlightGuard::acquire_with_permit(rt.clone(), permit);
            let url = format!("{}{}", rt.config.base_url.trim_end_matches('/'), subpath);

            // Fast-path zero-copy forwarding when no model rewrite or default merging is needed.
            let outbound_body: Bytes = if cand.upstream_model == requested_model
                && cand.default_extra_body.is_none()
            {
                raw_body.clone()
            } else {
                Bytes::from(prepare_outbound_body(
                    &parsed,
                    &cand.upstream_model,
                    cand.default_extra_body.as_ref(),
                ))
            };

            // Do NOT set reqwest's `.timeout(...)` here because reqwest applies it to the
            // entire response body, which would kill long-running SSE streams mid-generation.
            let mut req = state
                .http_client
                .post(&url)
                .header("content-type", "application/json")
                .body(outbound_body);

            // Pass through Anthropic headers only when calling Anthropic endpoints
            if is_anthropic {
                for passthrough in ["anthropic-version", "anthropic-beta"] {
                    if let Some(val) = incoming_headers.get(passthrough) {
                        req = req.header(passthrough, val);
                    }
                }
            }

            // Forward or generate session header ONLY for backends configured to receive one.
            if let Some(ref sh) = rt.config.session_header {
                if let Some(val) = incoming_headers.get(sh.as_str()) {
                    req = req.header(sh, val);
                } else if let Some(ref sk) = sticky_key {
                    req = req.header(sh, format!("llmgw-{sk}"));
                }
            }

            if let Some(ref key) = rt.resolved_api_key {
                req = req.header(
                    &rt.config.auth_header,
                    format!("{}{}", rt.config.auth_prefix, key),
                );
            }
            for (k, v) in &rt.config.extra_headers {
                req = req.header(k, v);
            }

            let started = Instant::now();
            let send_res = tokio::time::timeout(
                Duration::from_secs(rt.config.first_byte_timeout_secs),
                req.send(),
            )
            .await;

            match send_res {
                Ok(Ok(resp)) => {
                    let status = resp.status();
                    let code = status.as_u16();
                    let is_retryable = matches!(code, 429 | 500 | 502 | 503 | 504 | 529);

                    if is_retryable {
                        last_err = format!("{} returned HTTP {}", cand.backend, code);
                        last_status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
                        warn!(backend = %cand.backend, status = code, "pre-stream failover triggered");
                        // Only trip backend-wide breaker on 502/503/504 (not per-model 429 rate limits).
                        if matches!(code, 502 | 503 | 504) {
                            state.trip_circuit_breaker(&rt, last_err.clone());
                        }
                        continue;
                    }

                    // Only record sticky affinity on 2xx success for sticky-eligible (local) backends!
                    if status.is_success() && rt.config.allow_sticky() {
                        if let Some(ref sk) = sticky_key {
                            state.record_sticky(sk.clone(), cand.backend.clone(), sticky_ttl_secs);
                        }
                    }

                    let ttfb_ms = started.elapsed().as_millis() as u64;
                    info!(
                        model = %requested_model,
                        upstream_model = %cand.upstream_model,
                        backend = %cand.backend,
                        status = code,
                        ttfb_ms,
                        "routed request"
                    );

                    let telemetry = StreamTelemetry::new(
                        state.stats.clone(),
                        protocol.to_string(),
                        requested_model.clone(),
                        cand.upstream_model.clone(),
                        cand.backend.clone(),
                        rt.config.health_check,
                        code,
                        ttfb_ms,
                        started,
                        attempted.len() > 1,
                    );

                    return build_streaming_response(
                        resp,
                        cand.backend.clone(),
                        cand.upstream_model.clone(),
                        guard,
                        telemetry,
                        stream_idle_timeout,
                    );
                }
                Ok(Err(err)) => {
                    last_err = format!("{} transport error", cand.backend);
                    last_status = StatusCode::BAD_GATEWAY;
                    warn!(backend = %cand.backend, %err, "backend request failed, failing over");
                    if err.is_connect() || err.is_timeout() {
                        state.trip_circuit_breaker(&rt, format!("{err}"));
                    }
                }
                Err(_) => {
                    last_err = format!(
                        "{} timed out after {}s waiting for response headers",
                        cand.backend, rt.config.first_byte_timeout_secs
                    );
                    last_status = StatusCode::GATEWAY_TIMEOUT;
                    warn!(
                        backend = %cand.backend,
                        timeout_secs = rt.config.first_byte_timeout_secs,
                        "first-byte timeout, failing over"
                    );
                    // Only trip breaker on timeout for non-health-checked (cloud) backends;
                    // local backends may simply be prefilling a huge prompt.
                    if !rt.config.health_check {
                        state.trip_circuit_breaker(&rt, last_err.clone());
                    }
                }
            }
        }
    }

    protocol_error(
        last_status,
        "llmgw_upstream_failed",
        &format!("All backends failed for `{requested_model}`: {last_err}"),
        is_anthropic,
    )
}

fn prepare_outbound_body(
    parsed: &Value,
    upstream_model: &str,
    default_extra_body: Option<&serde_json::Map<String, Value>>,
) -> Vec<u8> {
    let mut next = parsed.clone();
    if let Some(obj) = next.as_object_mut() {
        obj.insert(
            "model".to_string(),
            Value::String(upstream_model.to_string()),
        );
        if let Some(defaults) = default_extra_body {
            merge_defaults(obj, defaults);
        }
    }
    serde_json::to_vec(&next).unwrap_or_default()
}

/// Deep-merge defaults into `target` without overwriting caller-supplied non-null fields.
fn merge_defaults(
    target: &mut serde_json::Map<String, Value>,
    defaults: &serde_json::Map<String, Value>,
) {
    for (k, v) in defaults {
        match (target.get_mut(k), v) {
            (Some(Value::Object(t_obj)), Value::Object(d_obj)) => {
                merge_defaults(t_obj, d_obj);
            }
            (Some(Value::Null), _) | (None, _) => {
                target.insert(k.clone(), v.clone());
            }
            _ => {}
        }
    }
}

fn collect_hop_by_hop(headers: &reqwest::header::HeaderMap) -> HashSet<String> {
    let mut drop_set: HashSet<String> = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "set-cookie",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    for val in headers.get_all("connection") {
        if let Ok(s) = val.to_str() {
            for token in s.split(',') {
                let t = token.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    drop_set.insert(t);
                }
            }
        }
    }
    drop_set
}

const USAGE_TAIL_LIMIT: usize = 8192;

struct StreamTelemetry {
    stats: Arc<StatsStore>,
    protocol: String,
    requested_model: String,
    upstream_model: String,
    backend: String,
    is_local: bool,
    status: u16,
    ttfb_ms: u64,
    started: Instant,
    failover: bool,
    bytes_out: u64,
    tail: Vec<u8>,
}

impl StreamTelemetry {
    #[allow(clippy::too_many_arguments)]
    fn new(
        stats: Arc<StatsStore>,
        protocol: String,
        requested_model: String,
        upstream_model: String,
        backend: String,
        is_local: bool,
        status: u16,
        ttfb_ms: u64,
        started: Instant,
        failover: bool,
    ) -> Self {
        Self {
            stats,
            protocol,
            requested_model,
            upstream_model,
            backend,
            is_local,
            status,
            ttfb_ms,
            started,
            failover,
            bytes_out: 0,
            tail: Vec::new(),
        }
    }

    fn observe_chunk(&mut self, chunk: &[u8]) {
        self.bytes_out += chunk.len() as u64;
        if chunk.len() >= USAGE_TAIL_LIMIT {
            self.tail.clear();
            self.tail
                .extend_from_slice(&chunk[chunk.len() - USAGE_TAIL_LIMIT..]);
        } else {
            let overflow = (self.tail.len() + chunk.len()).saturating_sub(USAGE_TAIL_LIMIT);
            if overflow > 0 {
                self.tail.drain(..overflow);
            }
            self.tail.extend_from_slice(chunk);
        }
    }
}

impl Drop for StreamTelemetry {
    fn drop(&mut self) {
        let (prompt_tokens, cached_tokens, completion_tokens) = extract_usage_from_tail(&self.tail);
        self.stats.record(RequestEvent {
            ts: now_unix_secs(),
            protocol: std::mem::take(&mut self.protocol),
            requested_model: std::mem::take(&mut self.requested_model),
            upstream_model: std::mem::take(&mut self.upstream_model),
            backend: std::mem::take(&mut self.backend),
            is_local: self.is_local,
            status: self.status,
            ttfb_ms: self.ttfb_ms,
            duration_ms: self.started.elapsed().as_millis() as u64,
            bytes_out: self.bytes_out,
            failover: self.failover,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
        });
    }
}

fn build_streaming_response(
    resp: reqwest::Response,
    backend_name: String,
    upstream_model: String,
    guard: InFlightGuard,
    telemetry: StreamTelemetry,
    idle_timeout: Duration,
) -> Response {
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);
    let hop_by_hop = collect_hop_by_hop(resp.headers());

    for (k, v) in resp.headers() {
        let name_lower = k.as_str().to_ascii_lowercase();
        if hop_by_hop.contains(&name_lower) || name_lower.starts_with("x-llmgw-") {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_str().as_bytes()),
            HeaderValue::from_bytes(v.as_bytes()),
        ) {
            builder = builder.header(hn, hv);
        }
    }

    if let Ok(hv) = HeaderValue::from_str(&backend_name) {
        builder = builder.header("x-llmgw-backend", hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&upstream_model) {
        builder = builder.header("x-llmgw-upstream-model", hv);
    }

    // Keep `guard` (in_flight + semaphore permit) and `telemetry` alive for the full streamed body,
    // and enforce a per-chunk idle timeout so wedged/sleeping upstreams never leak slots.
    let byte_stream = resp.bytes_stream().map_err(std::io::Error::other);
    let guarded_stream = futures_util::stream::unfold(
        (Box::pin(byte_stream), guard, telemetry, backend_name, idle_timeout),
        |(mut s, g, mut tel, bname, idle)| async move {
            use futures_util::StreamExt;
            match tokio::time::timeout(idle, s.next()).await {
                Ok(Some(Ok(chunk))) => {
                    tel.observe_chunk(&chunk);
                    Some((Ok(chunk), (s, g, tel, bname, idle)))
                }
                Ok(Some(Err(err))) => {
                    warn!(backend = %bname, %err, "upstream stream error mid-response");
                    Some((Err(err), (s, g, tel, bname, idle)))
                }
                Ok(None) => None,
                Err(_) => {
                    warn!(
                        backend = %bname,
                        idle_secs = idle.as_secs(),
                        "upstream stream idle timeout; releasing slot"
                    );
                    Some((
                        Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "upstream stream idle timeout",
                        )),
                        (s, g, tel, bname, idle),
                    ))
                }
            }
        },
    );

    builder
        .body(Body::from_stream(guarded_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use axum::http::Request;
    use std::path::PathBuf;
    use tower::ServiceExt;

    #[test]
    fn multipart_model_extraction_and_rewrite_preserves_binary_payload() {
        let ct = r#"multipart/form-data; boundary="----test123""#;
        let boundary = extract_multipart_boundary(ct).unwrap();
        assert_eq!(boundary, "----test123");

        let mut body = Vec::new();
        body.extend_from_slice(
            b"------test123\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntranscribe\r\n",
        );
        body.extend_from_slice(
            b"------test123\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n\x00\xFF\x01RAWWAV\r\n------test123--\r\n",
        );

        let (s, e) = find_multipart_field_span(&body, &boundary, "model").unwrap();
        assert_eq!(&body[s..e], b"transcribe");

        let mut rewritten = Vec::new();
        rewritten.extend_from_slice(&body[..s]);
        rewritten.extend_from_slice(b"Qwen3-ASR-0.6B-Q8_0");
        rewritten.extend_from_slice(&body[e..]);
        let (s2, e2) = find_multipart_field_span(&rewritten, &boundary, "model").unwrap();
        assert_eq!(&rewritten[s2..e2], b"Qwen3-ASR-0.6B-Q8_0");
        assert!(find_bytes(&rewritten, b"\x00\xFF\x01RAWWAV").is_some());
    }

    #[test]
    fn preserve_order_keeps_json_schema_key_order_intact() {
        let raw = r#"{"model":"decision","response_format":{"schema":{"properties":{"reasoning":{"type":"string"},"answer":{"type":"string"}}}}}"#;
        let parsed: Value = serde_json::from_str(raw).unwrap();
        let out = String::from_utf8(prepare_outbound_body(&parsed, "qwen4-35b-a3b", None)).unwrap();
        let r_pos = out.find("\"reasoning\"").unwrap();
        let a_pos = out.find("\"answer\"").unwrap();
        assert!(r_pos < a_pos, "expected reasoning before answer in: {out}");
    }

    #[tokio::test]
    async fn accepts_bodies_larger_than_2mib_and_blocks_browser_csrf() {
        let cfg: Config = toml::from_str(
            r#"
listen = "127.0.0.1:4000"
max_body_bytes = 8388608
[backends.local]
base_url = "http://127.0.0.1:59999/v1"
health_check = false
"#,
        )
        .unwrap();
        let state = Arc::new(AppState::new(PathBuf::from("/tmp/test.toml"), cfg));
        let app = build_router(state);

        // 3 MiB JSON body (would have failed Axum's 2 MiB default with 413) -> reaches model lookup (404, not 413)
        let big_pad = "a".repeat(3 * 1024 * 1024);
        let big_json = format!(r#"{{"model":"nonexistent","pad":"{big_pad}"}}"#);
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(big_json))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        // Cross-origin browser request rejected with 403
        let csrf = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/admin/drain/local")
                    .header("origin", "https://evil.example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(csrf.status(), StatusCode::FORBIDDEN);

        // Non-JSON Content-Type rejected with 415
        let ct = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "text/plain")
                    .body(Body::from(r#"{"model":"x"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
}
