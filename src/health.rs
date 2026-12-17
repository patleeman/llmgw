use crate::config::resolve_api_key;
use crate::state::AppState;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

pub async fn probe_all_once(state: Arc<AppState>) {
    let backends: Vec<(String, crate::config::BackendConfig)> = {
        let cfg = state.config.read().unwrap();
        cfg.backends
            .iter()
            .filter(|(_, b)| b.health_check)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    };

    let mut handles = Vec::new();
    for (name, bcfg) in backends {
        let st = state.clone();
        handles.push(tokio::spawn(async move {
            probe_one(st, name, bcfg).await;
        }));
    }
    for h in handles {
        let _ = h.await;
    }
}

async fn probe_one(state: Arc<AppState>, name: String, bcfg: crate::config::BackendConfig) {
    let url = format!("{}/models", bcfg.base_url.trim_end_matches('/'));
    let timeout = Duration::from_secs(5);
    let mut req = state.http_client.get(&url).timeout(timeout);

    if let Some(key) = resolve_api_key(&bcfg) {
        req = req.header(&bcfg.auth_header, format!("{}{}", bcfg.auth_prefix, key));
    }
    for (k, v) in &bcfg.extra_headers {
        req = req.header(k, v);
    }

    let start = Instant::now();
    let res = req.send().await;
    let rtt_ms = start.elapsed().as_millis() as u64;

    let rt_opt = state.runtimes.read().unwrap().get(&name).cloned();
    let Some(rt) = rt_opt else {
        return;
    };

    match res {
        Ok(resp) if resp.status().is_success() => {
            let models = parse_model_ids(resp).await;
            let mut m = rt.inner.write().unwrap();
            m.healthy = true;
            m.rtt_ms = Some(rtt_ms);
            m.last_error = None;
            if !models.is_empty() {
                m.advertised_models = models;
            }
            debug!(backend = %name, rtt_ms, "health probe ok");
        }
        Ok(resp) => {
            let code = resp.status();
            let mut m = rt.inner.write().unwrap();
            m.healthy = false;
            m.rtt_ms = Some(rtt_ms);
            m.last_error = Some(format!("HTTP {code}"));
            warn!(backend = %name, %code, rtt_ms, "health probe failed");
        }
        Err(err) => {
            let mut m = rt.inner.write().unwrap();
            m.healthy = false;
            m.rtt_ms = None;
            m.last_error = Some(err.to_string());
            debug!(backend = %name, %err, "health probe unreachable");
        }
    }
}

async fn parse_model_ids(resp: reqwest::Response) -> Vec<String> {
    let Ok(val) = resp.json::<serde_json::Value>().await else {
        return Vec::new();
    };
    val.get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.get("id").and_then(|id| id.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

pub fn spawn_health_loop(state: Arc<AppState>) {
    tokio::spawn(async move {
        loop {
            probe_all_once(state.clone()).await;
            let secs = state.config.read().unwrap().health_interval_secs.max(2);
            tokio::time::sleep(Duration::from_secs(secs)).await;
        }
    });
}
