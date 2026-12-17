use crate::state::{AppState, BackendRuntime};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

pub async fn probe_all_once(state: Arc<AppState>) {
    let snap = state.current_snapshot();
    let backends: Vec<(String, Arc<BackendRuntime>)> = snap
        .runtimes
        .iter()
        .filter(|(_, rt)| rt.config.health_check && !rt.missing_credentials)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    let mut handles = Vec::new();
    for (name, rt) in backends {
        let client = state.http_client.clone();
        handles.push(tokio::spawn(async move {
            probe_one(client, name, rt).await;
        }));
    }
    for h in handles {
        let _ = h.await;
    }
}

async fn probe_one(client: reqwest::Client, name: String, rt: Arc<BackendRuntime>) {
    let url = format!("{}/models", rt.config.base_url.trim_end_matches('/'));
    let mut req = client.get(&url).timeout(Duration::from_secs(5));

    if let Some(ref key) = rt.resolved_api_key {
        req = req.header(
            &rt.config.auth_header,
            format!("{}{}", rt.config.auth_prefix, key),
        );
    }
    for (k, v) in &rt.config.extra_headers {
        req = req.header(k, v);
    }

    let start = Instant::now();
    let res = req.send().await;
    let rtt_ms = start.elapsed().as_millis() as u64;

    match res {
        Ok(resp) if resp.status().is_success() => match parse_model_ids(resp).await {
            Ok(models) => {
                let mut m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
                m.healthy = true;
                m.rtt_ms = Some(rtt_ms);
                m.last_error = None;
                // Replace inventory even when empty so unloaded models don't linger as phantoms.
                m.advertised_models = models;
                debug!(backend = %name, rtt_ms, "health probe ok");
            }
            Err(err) => {
                let mut m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
                m.healthy = false;
                m.rtt_ms = Some(rtt_ms);
                m.last_error = Some(format!("invalid /models response: {err}"));
                warn!(backend = %name, %err, "health probe returned malformed JSON");
            }
        },
        Ok(resp) => {
            let code = resp.status();
            let mut m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
            m.healthy = false;
            m.rtt_ms = Some(rtt_ms);
            m.last_error = Some(format!("HTTP {code}"));
            warn!(backend = %name, %code, rtt_ms, "health probe failed");
        }
        Err(err) => {
            let mut m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
            m.healthy = false;
            m.rtt_ms = None;
            m.last_error = Some(err.to_string());
            debug!(backend = %name, %err, "health probe unreachable");
        }
    }
}

async fn parse_model_ids(resp: reqwest::Response) -> anyhow::Result<Vec<String>> {
    let val = resp.json::<serde_json::Value>().await?;
    let arr = val
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| anyhow::anyhow!("missing `data` array"))?;
    Ok(arr
        .iter()
        .filter_map(|item| item.get("id").and_then(|id| id.as_str()).map(String::from))
        .collect())
}

pub fn spawn_health_loop(state: Arc<AppState>) {
    tokio::spawn(async move {
        loop {
            probe_all_once(state.clone()).await;
            let secs = state.current_snapshot().config.health_interval_secs.max(2);
            tokio::time::sleep(Duration::from_secs(secs)).await;
        }
    });
}
