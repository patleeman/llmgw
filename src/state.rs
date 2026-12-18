use crate::config::{resolve_api_key, BackendConfig, Config, RouteTarget};
use crate::stats::{default_stats_path, StatsStore};
use arc_swap::ArcSwap;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const MAX_STICKY_ENTRIES: usize = 4096;

#[derive(Debug, Clone, Serialize)]
pub struct BackendHealthSnapshot {
    pub name: String,
    pub base_url: String,
    pub priority: u32,
    pub max_concurrent: usize,
    pub in_flight: usize,
    pub status: String,
    pub healthy: bool,
    pub drained: bool,
    pub rtt_ms: Option<u64>,
    pub max_rtt_ms: Option<u64>,
    pub health_check: bool,
    pub advertised_models: Vec<String>,
    pub last_error: Option<String>,
    pub total_requests: usize,
}

#[derive(Debug)]
pub struct BackendRuntime {
    pub config: BackendConfig,
    /// Pre-resolved API key loaded once at startup / reload (never disk I/O per request).
    pub resolved_api_key: Option<String>,
    /// True if `api_key_env` was configured but could not be resolved.
    pub missing_credentials: bool,
    /// Atomic slot semaphore enforcing `max_concurrent` without TOCTOU races.
    pub semaphore: Arc<Semaphore>,
    pub in_flight: AtomicUsize,
    pub total_requests: AtomicUsize,
    pub inner: Mutex<BackendMutable>,
}

#[derive(Debug, Clone)]
pub struct BackendMutable {
    pub healthy: bool,
    pub drained: bool,
    pub rtt_ms: Option<u64>,
    pub advertised_models: Vec<String>,
    pub last_error: Option<String>,
    pub cooldown_until: Option<Instant>,
}

impl BackendMutable {
    pub fn is_available(&self, max_rtt_ms: Option<u64>, missing_credentials: bool) -> bool {
        if missing_credentials || self.drained || !self.healthy {
            return false;
        }
        if let Some(until) = self.cooldown_until {
            if Instant::now() < until {
                return false;
            }
        }
        if let (Some(limit), Some(rtt)) = (max_rtt_ms, self.rtt_ms) {
            if rtt > limit {
                return false;
            }
        }
        true
    }

    pub fn status_label(&self, max_rtt_ms: Option<u64>, missing_credentials: bool) -> String {
        if missing_credentials {
            return "MISSING_KEY".to_string();
        }
        if self.drained {
            return "DRAINED".to_string();
        }
        if let Some(until) = self.cooldown_until {
            if Instant::now() < until {
                return "COOLDOWN".to_string();
            }
        }
        if !self.healthy {
            return "DOWN".to_string();
        }
        if let (Some(limit), Some(rtt)) = (max_rtt_ms, self.rtt_ms) {
            if rtt > limit {
                return format!("AWAY ({rtt}ms > {limit}ms)");
            }
        }
        "UP".to_string()
    }
}

impl BackendRuntime {
    pub fn new(bcfg: BackendConfig) -> Self {
        let resolved_api_key = resolve_api_key(&bcfg);
        let missing_credentials = bcfg.requires_api_key() && resolved_api_key.is_none();
        let initial_healthy = !bcfg.health_check && !missing_credentials;
        let permits = bcfg.max_concurrent.max(1);
        Self {
            config: bcfg,
            resolved_api_key,
            missing_credentials,
            semaphore: Arc::new(Semaphore::new(permits)),
            in_flight: AtomicUsize::new(0),
            total_requests: AtomicUsize::new(0),
            inner: Mutex::new(BackendMutable {
                healthy: initial_healthy,
                drained: false,
                rtt_ms: None,
                advertised_models: Vec::new(),
                last_error: if missing_credentials {
                    Some("configured api_key_env could not be resolved".to_string())
                } else {
                    None
                },
                cooldown_until: None,
            }),
        }
    }

    pub fn is_available(&self) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_available(self.config.max_rtt_ms, self.missing_credentials)
    }
}

/// Immutable routing snapshot swapped atomically via `ArcSwap` on reload.
/// Eliminates all lock-order deadlocks and prevents stale probes or reloads
/// from mixing old routes with new destinations.
pub struct RoutingSnapshot {
    pub config: Config,
    pub runtimes: BTreeMap<String, Arc<BackendRuntime>>,
}

#[derive(Debug, Clone)]
pub struct StickyEntry {
    pub backend: String,
    pub updated_at: Instant,
}

pub struct AppState {
    pub config_path: PathBuf,
    pub snapshot: ArcSwap<RoutingSnapshot>,
    pub sticky: Mutex<HashMap<String, StickyEntry>>,
    pub stats: Arc<StatsStore>,
    pub http_client: reqwest::Client,
}

#[derive(Clone)]
pub struct ResolvedCandidate {
    pub backend: String,
    pub runtime: Arc<BackendRuntime>,
    pub upstream_model: String,
    pub default_extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub priority: u32,
    pub max_concurrent: usize,
    pub in_flight: usize,
    pub rtt_ms: u64,
}

impl AppState {
    pub fn new(config_path: PathBuf, cfg: Config) -> Self {
        Self::new_with_persistence(config_path, cfg, false)
    }

    pub fn new_persistent(config_path: PathBuf, cfg: Config) -> Self {
        Self::new_with_persistence(config_path, cfg, true)
    }

    fn new_with_persistence(config_path: PathBuf, cfg: Config, persist_stats: bool) -> Self {
        let mut runtimes = BTreeMap::new();
        for (name, bcfg) in &cfg.backends {
            runtimes.insert(name.clone(), Arc::new(BackendRuntime::new(bcfg.clone())));
        }

        let stats_path = if persist_stats {
            Some(cfg.stats_path.clone().unwrap_or_else(default_stats_path))
        } else {
            None
        };
        let stats = StatsStore::open(stats_path);

        // Disable automatic redirects so custom auth headers (e.g. `x-api-key`) and prompts
        // can never be replayed cross-origin on 307/308.
        let http_client = reqwest::Client::builder()
            .user_agent(concat!("llmgw/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(5))
            .tcp_keepalive(Duration::from_secs(30))
            .pool_idle_timeout(Duration::from_secs(90))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("failed to build reqwest client");

        Self {
            config_path,
            snapshot: ArcSwap::from_pointee(RoutingSnapshot {
                config: cfg,
                runtimes,
            }),
            sticky: Mutex::new(HashMap::new()),
            stats,
            http_client,
        }
    }

    pub fn current_snapshot(&self) -> Arc<RoutingSnapshot> {
        self.snapshot.load_full()
    }

    /// Hot-reload config atomically. Preserves runtime state ONLY when `base_url`,
    /// `health_check`, `max_concurrent`, and credentials match; otherwise allocates a
    /// fresh runtime generation so old health probes cannot mutate the replacement.
    pub fn reload_config(&self, new_cfg: Config) {
        let old = self.current_snapshot();
        let mut next_rts = BTreeMap::new();
        for (name, bcfg) in &new_cfg.backends {
            let new_key = resolve_api_key(bcfg);
            let can_reuse = old.runtimes.get(name).is_some_and(|existing| {
                existing.config.base_url == bcfg.base_url
                    && existing.config.health_check == bcfg.health_check
                    && existing.config.max_concurrent == bcfg.max_concurrent
                    && existing.resolved_api_key == new_key
            });
            if can_reuse {
                let existing = old.runtimes[name].clone();
                // Copy mutable state into a fresh runtime carrying updated config knobs (priority, max_rtt_ms, etc.)
                let fresh = BackendRuntime::new(bcfg.clone());
                let old_mut = existing.inner.lock().unwrap_or_else(|e| e.into_inner()).clone();
                *fresh.inner.lock().unwrap_or_else(|e| e.into_inner()) = old_mut;
                fresh.total_requests.store(
                    existing.total_requests.load(Ordering::Relaxed),
                    Ordering::Relaxed,
                );
                next_rts.insert(name.clone(), Arc::new(fresh));
            } else {
                next_rts.insert(name.clone(), Arc::new(BackendRuntime::new(bcfg.clone())));
            }
        }

        self.snapshot.store(Arc::new(RoutingSnapshot {
            config: new_cfg,
            runtimes: next_rts,
        }));
    }

    pub fn set_drained(&self, node: &str, drained: bool) -> Option<usize> {
        let snap = self.current_snapshot();
        let rt = snap.runtimes.get(node)?;
        rt.inner.lock().unwrap_or_else(|e| e.into_inner()).drained = drained;
        Some(rt.in_flight.load(Ordering::Relaxed))
    }

    pub fn trip_circuit_breaker(&self, rt: &BackendRuntime, err: String) {
        let cooldown_secs = self.current_snapshot().config.circuit_breaker_secs;
        let mut m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
        m.last_error = Some(err);
        m.cooldown_until = Some(Instant::now() + Duration::from_secs(cooldown_secs));
    }

    /// Build ordered candidate list for a requested model ID, protocol, and optional sticky affinity key.
    ///
    /// Order:
    /// 1. Sticky backend (ONLY if `allow_sticky()`, available, has spare concurrency, AND `priority <= best_free_priority`)
    /// 2. Available backends with `in_flight < max_concurrent`, sorted by `(priority, in_flight, rtt_ms)`
    /// 3. Available saturated backends (`in_flight >= max_concurrent`), sorted by `(in_flight, priority, rtt_ms)`
    pub fn select_candidates(
        &self,
        requested_model: &str,
        protocol: &str,
        sticky_key: Option<&str>,
    ) -> Vec<ResolvedCandidate> {
        let snap = self.current_snapshot();

        let routes: Vec<RouteTarget> = if let Some(mcfg) = snap.config.models.get(requested_model) {
            mcfg.resolved_routes()
        } else {
            // Dynamic passthrough: any backend advertising `requested_model` via `/v1/models`
            snap.runtimes
                .iter()
                .filter(|(_, rt)| {
                    rt.inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .advertised_models
                        .iter()
                        .any(|m| m == requested_model)
                })
                .map(|(name, _)| RouteTarget {
                    backend: name.clone(),
                    upstream_model: None,
                    default_extra_body: None,
                })
                .collect()
        };

        let mut available = Vec::new();
        for route in routes {
            let Some(rt) = snap.runtimes.get(&route.backend) else {
                continue;
            };
            if !rt.config.supports_protocol(protocol) {
                continue;
            }
            let (is_avail, rtt_ms) = {
                let m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
                (
                    m.is_available(rt.config.max_rtt_ms, rt.missing_credentials),
                    m.rtt_ms.unwrap_or(0),
                )
            };
            if !is_avail {
                continue;
            }
            let in_flight = rt.in_flight.load(Ordering::Relaxed);
            available.push(ResolvedCandidate {
                backend: route.backend,
                runtime: rt.clone(),
                upstream_model: route
                    .upstream_model
                    .unwrap_or_else(|| requested_model.to_string()),
                default_extra_body: route.default_extra_body,
                priority: rt.config.priority,
                max_concurrent: rt.config.max_concurrent.max(1),
                in_flight,
                rtt_ms,
            });
        }

        // Look up sticky preference if within TTL (lock-free config read -> single sticky lock)
        let sticky_ttl = Duration::from_secs(snap.config.sticky_ttl_secs);
        let sticky_backend: Option<String> = sticky_key.and_then(|key| {
            let guard = self.sticky.lock().unwrap_or_else(|e| e.into_inner());
            guard.get(key).and_then(|entry| {
                if entry.updated_at.elapsed() <= sticky_ttl {
                    Some(entry.backend.clone())
                } else {
                    None
                }
            })
        });

        let mut free: Vec<ResolvedCandidate> = Vec::new();
        let mut busy: Vec<ResolvedCandidate> = Vec::new();
        for c in available {
            if c.in_flight < c.max_concurrent {
                free.push(c);
            } else {
                busy.push(c);
            }
        }

        free.sort_by_key(|c| (c.priority, c.in_flight, c.rtt_ms));
        busy.sort_by_key(|c| (c.in_flight, c.priority, c.rtt_ms));

        let mut ordered = Vec::with_capacity(free.len() + busy.len());
        if let (Some(pref), Some(best_free)) = (&sticky_backend, free.first()) {
            let best_prio = best_free.priority;
            if let Some(idx) = free.iter().position(|c| {
                &c.backend == pref && c.runtime.config.allow_sticky() && c.priority <= best_prio
            }) {
                ordered.push(free.remove(idx));
            }
        }
        ordered.extend(free);
        ordered.extend(busy);
        ordered
    }

    pub fn record_sticky(&self, key: String, backend: String, sticky_ttl_secs: u64) {
        let ttl = Duration::from_secs(sticky_ttl_secs);
        let mut guard = self.sticky.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_STICKY_ENTRIES {
            guard.retain(|_, v| v.updated_at.elapsed() <= ttl);
            // Hard cap: if still full, drop oldest half so pruning stays amortized O(1)
            if guard.len() >= MAX_STICKY_ENTRIES {
                let mut entries: Vec<(String, Instant)> = guard
                    .iter()
                    .map(|(k, v)| (k.clone(), v.updated_at))
                    .collect();
                entries.sort_by_key(|(_, ts)| *ts);
                for (k, _) in entries.into_iter().take(MAX_STICKY_ENTRIES / 2) {
                    guard.remove(&k);
                }
            }
        }
        guard.insert(
            key,
            StickyEntry {
                backend,
                updated_at: Instant::now(),
            },
        );
    }

    pub fn status_snapshots(&self) -> Vec<BackendHealthSnapshot> {
        let snap = self.current_snapshot();
        let mut out = Vec::new();
        for (name, rt) in &snap.runtimes {
            let m = rt.inner.lock().unwrap_or_else(|e| e.into_inner());
            let status = m.status_label(rt.config.max_rtt_ms, rt.missing_credentials);
            out.push(BackendHealthSnapshot {
                name: name.clone(),
                base_url: rt.config.base_url.clone(),
                priority: rt.config.priority,
                max_concurrent: rt.config.max_concurrent,
                in_flight: rt.in_flight.load(Ordering::Relaxed),
                status,
                healthy: m.healthy,
                drained: m.drained,
                rtt_ms: m.rtt_ms,
                max_rtt_ms: rt.config.max_rtt_ms,
                health_check: rt.config.health_check,
                advertised_models: m.advertised_models.clone(),
                last_error: m.last_error.clone(),
                total_requests: rt.total_requests.load(Ordering::Relaxed),
            });
        }
        out.sort_by_key(|s| (s.priority, s.name.clone()));
        out
    }

    /// Return merged list of currently routable model IDs consistent with `select_candidates`.
    pub fn routable_models(&self) -> Vec<String> {
        let snap = self.current_snapshot();
        let mut set = HashSet::new();

        for (model_id, mcfg) in &snap.config.models {
            let has_up = mcfg.resolved_routes().iter().any(|r| {
                snap.runtimes
                    .get(&r.backend)
                    .map(|rt| rt.is_available())
                    .unwrap_or(false)
            });
            if has_up {
                set.insert(model_id.clone());
            }
        }

        for rt in snap.runtimes.values() {
            if rt.is_available() {
                for m in &rt.inner.lock().unwrap_or_else(|e| e.into_inner()).advertised_models {
                    // Do not dynamically re-expose a configured model whose configured routes are all down
                    if !snap.config.models.contains_key(m) {
                        set.insert(m.clone());
                    }
                }
            }
        }

        let mut list: Vec<String> = set.into_iter().collect();
        list.sort();
        list
    }
}

/// Hash textual content without serializing huge base64 image payloads.
fn hash_content_value(hasher: &mut blake3::Hasher, val: &serde_json::Value, budget: &mut usize) {
    if *budget == 0 {
        return;
    }
    match val {
        serde_json::Value::String(s) => {
            if s.starts_with("data:image/") {
                hasher.update(b"<img:");
                let n = s.len().min(64);
                hasher.update(&s.as_bytes()[..n]);
                hasher.update(b">");
                return;
            }
            let take = s.len().min(*budget);
            hasher.update(&s.as_bytes()[..take]);
            *budget -= take;
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                if *budget == 0 {
                    break;
                }
                if let Some(t) = item.get("text") {
                    hash_content_value(hasher, t, budget);
                } else if let Some(s) = item.as_str() {
                    let take = s.len().min(*budget);
                    hasher.update(&s.as_bytes()[..take]);
                    *budget -= take;
                }
            }
        }
        other => {
            let s = other.to_string();
            let take = s.len().min(*budget);
            hasher.update(&s.as_bytes()[..take]);
            *budget -= take;
        }
    }
}

/// Compute a stable KV-cache sticky key from client session header (if present)
/// or `(model, full system prompt up to 64 KiB, full first user message up to 64 KiB)`.
pub fn compute_sticky_key(body: &serde_json::Value, client_session: Option<&str>) -> Option<String> {
    let model = body.get("model")?.as_str()?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(model.as_bytes());
    hasher.update(b"\0");

    if let Some(sid) = client_session.filter(|s| !s.trim().is_empty()) {
        hasher.update(b"SID:");
        hasher.update(sid.trim().as_bytes());
        return Some(hasher.finalize().to_hex()[..24].to_string());
    }

    let mut sys_budget = 65536usize;
    let mut user_budget = 65536usize;
    let mut found_sys = false;
    let mut found_user = false;

    // Anthropic top-level system prompt
    if let Some(sys) = body.get("system") {
        hasher.update(b"S:");
        hash_content_value(&mut hasher, sys, &mut sys_budget);
        found_sys = true;
    }

    if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
        for msg in msgs {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if !found_sys && (role == "system" || role == "developer") {
                if let Some(c) = msg.get("content") {
                    hasher.update(b"S:");
                    hash_content_value(&mut hasher, c, &mut sys_budget);
                    found_sys = true;
                }
            } else if !found_user && role == "user" {
                if let Some(c) = msg.get("content") {
                    hasher.update(b"U:");
                    hash_content_value(&mut hasher, c, &mut user_budget);
                    found_user = true;
                }
            }
            if found_sys && found_user {
                break;
            }
        }
    } else {
        return None;
    }

    if !found_sys && !found_user {
        return None;
    }

    Some(hasher.finalize().to_hex()[..24].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_dotenv_var;

    fn test_config() -> Config {
        let toml_str = r#"
listen = "127.0.0.1:4000"
[backends.red5]
base_url = "http://127.0.0.1:8080/v1"
priority = 1
max_concurrent = 1
protocols = ["openai", "anthropic"]

[backends.megamac]
base_url = "https://megamac.ts.net:8100/v1"
priority = 2
max_concurrent = 1
max_rtt_ms = 80
protocols = ["openai", "anthropic"]

[backends.openrouter]
base_url = "https://openrouter.ai/api/v1"
priority = 100
health_check = false
max_concurrent = 16
protocols = ["openai"]

[models."qwen4-35b-a3b"]
routes = [
  { backend = "red5" },
  { backend = "megamac" },
  { backend = "openrouter", upstream_model = "qwen/qwen3.5-35b-a3b" }
]
"#;
        toml::from_str(toml_str).unwrap()
    }

    #[test]
    fn prefers_primary_then_overflows_when_busy_and_skips_away_node() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        let snap = state.current_snapshot();
        {
            let mut m = snap.runtimes["red5"].inner.lock().unwrap();
            m.healthy = true;
            m.rtt_ms = Some(2);
        }
        {
            let mut m = snap.runtimes["megamac"].inner.lock().unwrap();
            m.healthy = true;
            m.rtt_ms = Some(12);
        }

        // Idle -> primary red5 first
        let c1 = state.select_candidates("qwen4-35b-a3b", "openai", None);
        assert_eq!(c1[0].backend, "red5");
        assert_eq!(c1[1].backend, "megamac");
        assert_eq!(c1[2].backend, "openrouter");
        assert_eq!(c1[2].upstream_model, "qwen/qwen3.5-35b-a3b");

        // red5 busy -> spills to megamac
        snap.runtimes["red5"].in_flight.store(1, Ordering::Relaxed);
        let c2 = state.select_candidates("qwen4-35b-a3b", "openai", None);
        assert_eq!(c2[0].backend, "megamac");

        // megamac away (RTT > 80ms) -> skipped, spills to openrouter
        snap.runtimes["megamac"].inner.lock().unwrap().rtt_ms = Some(140);
        let c3 = state.select_candidates("qwen4-35b-a3b", "openai", None);
        assert_eq!(c3[0].backend, "openrouter");
        assert!(!c3.iter().any(|c| c.backend == "megamac"));
    }

    #[test]
    fn cloud_overflow_does_not_permanently_pin_when_local_recovers() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        let snap = state.current_snapshot();
        snap.runtimes["red5"].inner.lock().unwrap().healthy = true;
        snap.runtimes["megamac"].inner.lock().unwrap().healthy = true;
        snap.runtimes["megamac"].inner.lock().unwrap().rtt_ms = Some(10);

        // Even if sticky points to openrouter or lower-priority megamac,
        // once higher-priority red5 is free, red5 wins!
        state.record_sticky("sess-1".to_string(), "openrouter".to_string(), 900);
        let c = state.select_candidates("qwen4-35b-a3b", "openai", Some("sess-1"));
        assert_eq!(c[0].backend, "red5");

        state.record_sticky("sess-2".to_string(), "megamac".to_string(), 900);
        let c2 = state.select_candidates("qwen4-35b-a3b", "openai", Some("sess-2"));
        assert_eq!(c2[0].backend, "red5");
    }

    #[test]
    fn protocol_filtering_excludes_incompatible_backends() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        let snap = state.current_snapshot();
        snap.runtimes["red5"].inner.lock().unwrap().healthy = true;
        // openrouter only declares ["openai"], so anthropic skips it
        let c = state.select_candidates("qwen4-35b-a3b", "anthropic", None);
        assert!(!c.iter().any(|x| x.backend == "openrouter"));
        assert_eq!(c[0].backend, "red5");
    }

    #[test]
    fn drain_excludes_backend_immediately() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        let snap = state.current_snapshot();
        snap.runtimes["red5"].inner.lock().unwrap().healthy = true;
        snap.runtimes["megamac"].inner.lock().unwrap().healthy = true;
        snap.runtimes["megamac"].inner.lock().unwrap().rtt_ms = Some(5);

        assert!(state.set_drained("red5", true).is_some());
        let c = state.select_candidates("qwen4-35b-a3b", "openai", None);
        assert_eq!(c[0].backend, "megamac");
        assert!(!c.iter().any(|x| x.backend == "red5"));
    }

    #[test]
    fn dotenv_parser_skips_malformed_lines() {
        let content = "# comment\nMALFORMED_LINE_NO_EQUALS\nexport OPENCODE_GO_API_KEY=\"secret-123\"\n";
        assert_eq!(
            parse_dotenv_var(content, "OPENCODE_GO_API_KEY").as_deref(),
            Some("secret-123")
        );
    }

    #[test]
    fn concurrent_reload_status_and_selection_never_deadlock() {
        let state = Arc::new(AppState::new(PathBuf::from("/tmp/test.toml"), test_config()));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let st = state.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..200 {
                    st.reload_config(test_config());
                    let _ = st.status_snapshots();
                    let _ = st.select_candidates("qwen4-35b-a3b", "openai", Some("s1"));
                    st.record_sticky(format!("k-{i}"), "red5".to_string(), 900);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
