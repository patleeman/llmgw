use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tracing::warn;

const MAX_IN_MEMORY_EVENTS: usize = 50_000;
const RETENTION_SECS: u64 = 30 * 24 * 3600;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestEvent {
    pub ts: u64,
    pub protocol: String,
    pub requested_model: String,
    pub upstream_model: String,
    pub backend: String,
    pub is_local: bool,
    pub status: u16,
    pub ttfb_ms: u64,
    pub duration_ms: u64,
    pub bytes_out: u64,
    pub failover: bool,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GroupStats {
    pub name: String,
    pub requests: u64,
    pub successes: u64,
    pub errors: u64,
    pub failovers: u64,
    pub local_requests: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub cache_hit_pct: f64,
    pub completion_tokens: u64,
    pub bytes_out: u64,
    pub p50_ttfb_ms: u64,
    pub p95_ttfb_ms: u64,
    pub avg_duration_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AggregateStats {
    pub window: String,
    pub window_secs: Option<u64>,
    pub total_requests: u64,
    pub successes: u64,
    pub errors: u64,
    pub failovers: u64,
    pub local_requests: u64,
    pub cloud_requests: u64,
    pub local_pct: f64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub cache_hit_pct: f64,
    pub completion_tokens: u64,
    pub bytes_out: u64,
    pub p50_ttfb_ms: u64,
    pub p95_ttfb_ms: u64,
    pub p50_duration_ms: u64,
    pub p95_duration_ms: u64,
    pub by_backend: Vec<GroupStats>,
    pub by_model: Vec<GroupStats>,
    pub by_protocol: Vec<GroupStats>,
}

pub struct StatsStore {
    events: Mutex<VecDeque<RequestEvent>>,
    tx: Option<mpsc::UnboundedSender<RequestEvent>>,
}

pub fn default_stats_path() -> PathBuf {
    let base = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join(".local")
        .join("state")
        .join("llmgw")
        .join("events.jsonl")
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn parse_window_secs(window: &str) -> Option<u64> {
    let w = window.trim().to_ascii_lowercase();
    if w.is_empty() || w == "all" {
        return None;
    }
    if let Some(n) = w.strip_suffix('m').and_then(|s| s.parse::<u64>().ok()) {
        return Some(n.saturating_mul(60));
    }
    if let Some(n) = w.strip_suffix('h').and_then(|s| s.parse::<u64>().ok()) {
        return Some(n.saturating_mul(3600));
    }
    if let Some(n) = w.strip_suffix('d').and_then(|s| s.parse::<u64>().ok()) {
        return Some(n.saturating_mul(86400));
    }
    if let Ok(secs) = w.parse::<u64>() {
        return Some(secs);
    }
    Some(86400)
}

impl StatsStore {
    pub fn open(path: Option<PathBuf>) -> Arc<Self> {
        let mut initial = VecDeque::new();
        let tx = if let Some(p) = path {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            initial = load_recent_events(&p);
            let (sender, mut rx) = mpsc::unbounded_channel::<RequestEvent>();
            let write_path = p.clone();
            tokio::spawn(async move {
                while let Some(ev) = rx.recv().await {
                    let line = match serde_json::to_string(&ev) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };
                    let wp = write_path.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&wp)
                        {
                            let _ = writeln!(file, "{line}");
                        }
                    })
                    .await;
                }
            });
            Some(sender)
        } else {
            None
        };

        Arc::new(Self {
            events: Mutex::new(initial),
            tx,
        })
    }

    pub fn record(&self, ev: RequestEvent) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(ev.clone());
        }
        let mut guard = self.events.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_IN_MEMORY_EVENTS {
            guard.pop_front();
        }
        guard.push_back(ev);
    }

    pub fn aggregate(&self, window_label: &str) -> AggregateStats {
        let window_secs = parse_window_secs(window_label);
        let cutoff = window_secs.map(|s| now_unix_secs().saturating_sub(s));

        let guard = self.events.lock().unwrap_or_else(|e| e.into_inner());
        let filtered: Vec<&RequestEvent> = guard
            .iter()
            .filter(|ev| cutoff.map(|c| ev.ts >= c).unwrap_or(true))
            .collect();

        let total = filtered.len() as u64;
        let mut successes = 0u64;
        let mut failovers = 0u64;
        let mut local_requests = 0u64;
        let mut prompt_tokens = 0u64;
        let mut cached_tokens = 0u64;
        let mut completion_tokens = 0u64;
        let mut bytes_out = 0u64;
        let mut ttfbs = Vec::with_capacity(filtered.len());
        let mut durs = Vec::with_capacity(filtered.len());

        let mut by_backend_map: BTreeMap<String, Vec<&RequestEvent>> = BTreeMap::new();
        let mut by_model_map: BTreeMap<String, Vec<&RequestEvent>> = BTreeMap::new();
        let mut by_proto_map: BTreeMap<String, Vec<&RequestEvent>> = BTreeMap::new();

        for ev in &filtered {
            if (200..300).contains(&ev.status) {
                successes += 1;
            }
            if ev.failover {
                failovers += 1;
            }
            if ev.is_local {
                local_requests += 1;
            }
            prompt_tokens += ev.prompt_tokens;
            cached_tokens += ev.cached_tokens;
            completion_tokens += ev.completion_tokens;
            bytes_out += ev.bytes_out;
            ttfbs.push(ev.ttfb_ms);
            durs.push(ev.duration_ms);

            by_backend_map
                .entry(ev.backend.clone())
                .or_default()
                .push(*ev);
            by_model_map
                .entry(ev.requested_model.clone())
                .or_default()
                .push(*ev);
            by_proto_map
                .entry(ev.protocol.clone())
                .or_default()
                .push(*ev);
        }

        let errors = total.saturating_sub(successes);
        let cloud_requests = total.saturating_sub(local_requests);
        let local_pct = if total > 0 {
            (local_requests as f64 * 1000.0 / total as f64).round() / 10.0
        } else {
            0.0
        };
        let cache_hit_pct = if prompt_tokens > 0 {
            (cached_tokens as f64 * 1000.0 / prompt_tokens as f64).round() / 10.0
        } else {
            0.0
        };

        let mut by_backend: Vec<GroupStats> = by_backend_map
            .into_iter()
            .map(|(k, v)| summarize_group(k, &v))
            .collect();
        by_backend.sort_by(|a, b| b.requests.cmp(&a.requests).then_with(|| a.name.cmp(&b.name)));

        let mut by_model: Vec<GroupStats> = by_model_map
            .into_iter()
            .map(|(k, v)| summarize_group(k, &v))
            .collect();
        by_model.sort_by(|a, b| b.requests.cmp(&a.requests).then_with(|| a.name.cmp(&b.name)));

        let mut by_protocol: Vec<GroupStats> = by_proto_map
            .into_iter()
            .map(|(k, v)| summarize_group(k, &v))
            .collect();
        by_protocol.sort_by(|a, b| b.requests.cmp(&a.requests).then_with(|| a.name.cmp(&b.name)));

        AggregateStats {
            window: window_label.to_string(),
            window_secs,
            total_requests: total,
            successes,
            errors,
            failovers,
            local_requests,
            cloud_requests,
            local_pct,
            prompt_tokens,
            cached_tokens,
            cache_hit_pct,
            completion_tokens,
            bytes_out,
            p50_ttfb_ms: percentile(&mut ttfbs, 50),
            p95_ttfb_ms: percentile(&mut ttfbs, 95),
            p50_duration_ms: percentile(&mut durs, 50),
            p95_duration_ms: percentile(&mut durs, 95),
            by_backend,
            by_model,
            by_protocol,
        }
    }
}

fn summarize_group(name: String, events: &[&RequestEvent]) -> GroupStats {
    let requests = events.len() as u64;
    let mut successes = 0u64;
    let mut failovers = 0u64;
    let mut local_requests = 0u64;
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut bytes_out = 0u64;
    let mut dur_sum = 0u64;
    let mut ttfbs = Vec::with_capacity(events.len());

    for ev in events {
        if (200..300).contains(&ev.status) {
            successes += 1;
        }
        if ev.failover {
            failovers += 1;
        }
        if ev.is_local {
            local_requests += 1;
        }
        prompt_tokens += ev.prompt_tokens;
        cached_tokens += ev.cached_tokens;
        completion_tokens += ev.completion_tokens;
        bytes_out += ev.bytes_out;
        dur_sum += ev.duration_ms;
        ttfbs.push(ev.ttfb_ms);
    }

    let cache_hit_pct = if prompt_tokens > 0 {
        (cached_tokens as f64 * 1000.0 / prompt_tokens as f64).round() / 10.0
    } else {
        0.0
    };

    GroupStats {
        name,
        requests,
        successes,
        errors: requests.saturating_sub(successes),
        failovers,
        local_requests,
        prompt_tokens,
        cached_tokens,
        cache_hit_pct,
        completion_tokens,
        bytes_out,
        p50_ttfb_ms: percentile(&mut ttfbs, 50),
        p95_ttfb_ms: percentile(&mut ttfbs, 95),
        avg_duration_ms: if requests > 0 { dur_sum / requests } else { 0 },
    }
}

fn percentile(vals: &mut [u64], pct: usize) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    vals.sort_unstable();
    let idx = ((vals.len() - 1) * pct) / 100;
    vals[idx]
}

fn load_recent_events(path: &Path) -> VecDeque<RequestEvent> {
    let Ok(file) = fs::File::open(path) else {
        return VecDeque::new();
    };
    let cutoff = now_unix_secs().saturating_sub(RETENTION_SECS);
    let mut out = VecDeque::new();
    let reader = BufReader::new(file);
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<RequestEvent>(trimmed) {
            Ok(ev) if ev.ts >= cutoff => {
                if out.len() >= MAX_IN_MEMORY_EVENTS {
                    out.pop_front();
                }
                out.push_back(ev);
            }
            Ok(_) => {}
            Err(err) => {
                warn!(%err, "skipping malformed stats line");
            }
        }
    }
    out
}

/// Best-effort extraction of `(prompt_tokens, cached_tokens, completion_tokens)` from a
/// non-streaming JSON response or the tail of an SSE stream (OpenAI, llama.cpp, oMLX,
/// Anthropic, or OpenCode SystemOne formats).
pub fn extract_usage_from_tail(tail: &[u8]) -> (u64, u64, u64) {
    let Ok(text) = std::str::from_utf8(tail) else {
        // Tail slice may start mid-UTF-8 char; decode lossily
        let lossy = String::from_utf8_lossy(tail);
        return extract_usage_from_str(&lossy);
    };
    extract_usage_from_str(text)
}

fn extract_usage_from_str(text: &str) -> (u64, u64, u64) {
    // Try whole text as JSON first (non-streaming responses)
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(text.trim()) {
        if let Some(triple) = usage_triple_from_json(&v) {
            return triple;
        }
    }
    // Otherwise scan SSE `data: {...}` lines in reverse to find the final usage chunk
    for line in text.lines().rev() {
        let trimmed = line.trim();
        let json_str = trimmed.strip_prefix("data:").map(str::trim).unwrap_or(trimmed);
        if json_str.is_empty() || json_str == "[DONE]" || !json_str.starts_with('{') {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
            if let Some(triple) = usage_triple_from_json(&v) {
                return triple;
            }
        }
    }
    (0, 0, 0)
}

fn usage_triple_from_json(v: &serde_json::Value) -> Option<(u64, u64, u64)> {
    let u = v.get("usage").or_else(|| v.get("message").and_then(|m| m.get("usage")))?;
    let prompt = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let completion = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let cached = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|x| x.as_u64())
        .or_else(|| u.get("cache_read_input_tokens").and_then(|x| x.as_u64()))
        .or_else(|| {
            u.get("opencode")
                .and_then(|o| o.get("tokens"))
                .and_then(|t| t.get("cache_read"))
                .and_then(|x| x.as_u64())
        })
        .or_else(|| {
            v.get("timings")
                .and_then(|t| t.get("cache_n"))
                .and_then(|x| x.as_u64())
        })
        .unwrap_or(0);

    if prompt > 0 || completion > 0 || cached > 0 {
        Some((prompt, cached, completion))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_local_vs_cloud_percentiles_and_groups() {
        let store = StatsStore::open(None);
        let now = now_unix_secs();
        store.record(RequestEvent {
            ts: now,
            protocol: "openai".into(),
            requested_model: "qwen4-35b-a3b".into(),
            upstream_model: "qwen4-35b-a3b".into(),
            backend: "red5".into(),
            is_local: true,
            status: 200,
            ttfb_ms: 100,
            duration_ms: 500,
            bytes_out: 1024,
            failover: false,
            prompt_tokens: 500,
            cached_tokens: 350,
            completion_tokens: 120,
        });
        store.record(RequestEvent {
            ts: now,
            protocol: "systemone".into(),
            requested_model: "jev-1.14".into(),
            upstream_model: "jev-1.14".into(),
            backend: "opencode-go-systemone".into(),
            is_local: false,
            status: 200,
            ttfb_ms: 140,
            duration_ms: 150,
            bytes_out: 256,
            failover: false,
            prompt_tokens: 200,
            cached_tokens: 0,
            completion_tokens: 20,
        });
        // Old event outside 1h window
        store.record(RequestEvent {
            ts: now.saturating_sub(7200),
            protocol: "openai".into(),
            requested_model: "qwen4-35b-a3b".into(),
            upstream_model: "qwen4-35b-a3b".into(),
            backend: "megamac".into(),
            is_local: true,
            status: 502,
            ttfb_ms: 900,
            duration_ms: 900,
            bytes_out: 0,
            failover: true,
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
        });

        let s1h = store.aggregate("1h");
        assert_eq!(s1h.total_requests, 2);
        assert_eq!(s1h.local_requests, 1);
        assert_eq!(s1h.cloud_requests, 1);
        assert_eq!(s1h.local_pct, 50.0);
        assert_eq!(s1h.prompt_tokens, 700);
        assert_eq!(s1h.cached_tokens, 350);
        assert_eq!(s1h.cache_hit_pct, 50.0);
        assert_eq!(s1h.completion_tokens, 140);

        let sall = store.aggregate("all");
        assert_eq!(sall.total_requests, 3);
        assert_eq!(sall.errors, 1);
        assert_eq!(sall.failovers, 1);
    }

    #[test]
    fn extracts_usage_from_sse_tail_and_json() {
        let sse = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":412,\"completion_tokens\":88,\"prompt_tokens_details\":{\"cached_tokens\":300}}}\n\ndata: [DONE]\n\n";
        assert_eq!(extract_usage_from_tail(sse), (412, 300, 88));

        let anthropic = br#"{"type":"message","usage":{"input_tokens":100,"cache_read_input_tokens":75,"output_tokens":25}}"#;
        assert_eq!(extract_usage_from_tail(anthropic), (100, 75, 25));
    }
}
