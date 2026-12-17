use crate::config::{Config, RouteTarget};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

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
    pub in_flight: AtomicUsize,
    pub total_requests: AtomicUsize,
    pub inner: RwLock<BackendMutable>,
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

impl BackendRuntime {
    pub fn new(initial_healthy: bool) -> Self {
        Self {
            in_flight: AtomicUsize::new(0),
            total_requests: AtomicUsize::new(0),
            inner: RwLock::new(BackendMutable {
                healthy: initial_healthy,
                drained: false,
                rtt_ms: None,
                advertised_models: Vec::new(),
                last_error: None,
                cooldown_until: None,
            }),
        }
    }

    pub fn is_available(&self, max_rtt_ms: Option<u64>) -> bool {
        let guard = self.inner.read().unwrap();
        if guard.drained || !guard.healthy {
            return false;
        }
        if let Some(until) = guard.cooldown_until {
            if Instant::now() < until {
                return false;
            }
        }
        if let (Some(limit), Some(rtt)) = (max_rtt_ms, guard.rtt_ms) {
            if rtt > limit {
                return false;
            }
        }
        true
    }

    pub fn status_label(&self, max_rtt_ms: Option<u64>) -> String {
        let guard = self.inner.read().unwrap();
        if guard.drained {
            return "DRAINED".to_string();
        }
        if let Some(until) = guard.cooldown_until {
            if Instant::now() < until {
                return "COOLDOWN".to_string();
            }
        }
        if !guard.healthy {
            return "DOWN".to_string();
        }
        if let (Some(limit), Some(rtt)) = (max_rtt_ms, guard.rtt_ms) {
            if rtt > limit {
                return format!("AWAY ({rtt}ms > {limit}ms)");
            }
        }
        "UP".to_string()
    }
}

#[derive(Debug, Clone)]
pub struct StickyEntry {
    pub backend: String,
    pub updated_at: Instant,
}

pub struct AppState {
    pub config_path: PathBuf,
    pub config: RwLock<Config>,
    pub runtimes: RwLock<BTreeMap<String, Arc<BackendRuntime>>>,
    pub sticky: RwLock<HashMap<String, StickyEntry>>,
    pub http_client: reqwest::Client,
}

#[derive(Debug, Clone)]
pub struct ResolvedCandidate {
    pub backend: String,
    pub upstream_model: String,
    pub default_extra_body: Option<serde_json::Map<String, serde_json::Value>>,
    pub priority: u32,
    pub max_concurrent: usize,
    pub in_flight: usize,
    pub rtt_ms: u64,
}

impl AppState {
    pub fn new(config_path: PathBuf, cfg: Config) -> Self {
        let mut runtimes = BTreeMap::new();
        for (name, bcfg) in &cfg.backends {
            // Non-health-checked (cloud) backends start healthy; local polled backends start healthy
            // until the initial boot probe finishes (or updates them immediately).
            runtimes.insert(name.clone(), Arc::new(BackendRuntime::new(!bcfg.health_check)));
        }

        let http_client = reqwest::Client::builder()
            .user_agent(concat!("llmgw/", env!("CARGO_PKG_VERSION")))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .expect("failed to build reqwest client");

        Self {
            config_path,
            config: RwLock::new(cfg),
            runtimes: RwLock::new(runtimes),
            sticky: RwLock::new(HashMap::new()),
            http_client,
        }
    }

    /// Hot-reload config from disk, preserving existing backend runtime state where names match.
    pub fn reload_config(&self, new_cfg: Config) {
        let mut rt_guard = self.runtimes.write().unwrap();
        let mut next_rts = BTreeMap::new();
        for (name, bcfg) in &new_cfg.backends {
            if let Some(existing) = rt_guard.get(name) {
                next_rts.insert(name.clone(), existing.clone());
            } else {
                next_rts.insert(name.clone(), Arc::new(BackendRuntime::new(!bcfg.health_check)));
            }
        }
        *rt_guard = next_rts;
        *self.config.write().unwrap() = new_cfg;
    }

    pub fn set_drained(&self, node: &str, drained: bool) -> bool {
        let rt_guard = self.runtimes.read().unwrap();
        if let Some(rt) = rt_guard.get(node) {
            rt.inner.write().unwrap().drained = drained;
            return true;
        }
        false
    }

    pub fn trip_circuit_breaker(&self, node: &str, err: String) {
        let cooldown_secs = self.config.read().unwrap().circuit_breaker_secs;
        let rt_guard = self.runtimes.read().unwrap();
        if let Some(rt) = rt_guard.get(node) {
            let mut m = rt.inner.write().unwrap();
            m.last_error = Some(err);
            m.cooldown_until = Some(Instant::now() + Duration::from_secs(cooldown_secs));
        }
    }

    /// Build ordered candidate list for a requested model ID + optional sticky affinity key.
    ///
    /// Order:
    /// 1. Sticky backend (if available and has spare concurrency capacity)
    /// 2. Available backends with `in_flight < max_concurrent`, sorted by `(priority, in_flight, rtt_ms)`
    /// 3. Available saturated backends (`in_flight >= max_concurrent`), sorted by `(in_flight, priority, rtt_ms)`
    pub fn select_candidates(
        &self,
        requested_model: &str,
        sticky_key: Option<&str>,
    ) -> Vec<ResolvedCandidate> {
        let cfg = self.config.read().unwrap();
        let rts = self.runtimes.read().unwrap();

        let routes: Vec<RouteTarget> = if let Some(mcfg) = cfg.models.get(requested_model) {
            mcfg.resolved_routes()
        } else {
            // Dynamic passthrough: any backend advertising `requested_model` via `/v1/models`
            cfg.backends
                .keys()
                .filter(|name| {
                    rts.get(*name)
                        .map(|rt| {
                            rt.inner
                                .read()
                                .unwrap()
                                .advertised_models
                                .iter()
                                .any(|m| m == requested_model)
                        })
                        .unwrap_or(false)
                })
                .map(|name| RouteTarget {
                    backend: name.clone(),
                    upstream_model: None,
                    default_extra_body: None,
                })
                .collect()
        };

        let mut available = Vec::new();
        for route in routes {
            let Some(bcfg) = cfg.backends.get(&route.backend) else {
                continue;
            };
            let Some(rt) = rts.get(&route.backend) else {
                continue;
            };
            if !rt.is_available(bcfg.max_rtt_ms) {
                continue;
            }
            let rtt_ms = rt.inner.read().unwrap().rtt_ms.unwrap_or(0);
            let in_flight = rt.in_flight.load(Ordering::Relaxed);
            available.push(ResolvedCandidate {
                backend: route.backend,
                upstream_model: route
                    .upstream_model
                    .unwrap_or_else(|| requested_model.to_string()),
                default_extra_body: route.default_extra_body,
                priority: bcfg.priority,
                max_concurrent: bcfg.max_concurrent.max(1),
                in_flight,
                rtt_ms,
            });
        }

        // Look up sticky preference if within TTL
        let sticky_backend: Option<String> = sticky_key.and_then(|key| {
            let ttl = Duration::from_secs(cfg.sticky_ttl_secs);
            let guard = self.sticky.read().unwrap();
            guard.get(key).and_then(|entry| {
                if entry.updated_at.elapsed() <= ttl {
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
        if let Some(ref pref) = sticky_backend {
            if let Some(idx) = free.iter().position(|c| &c.backend == pref) {
                ordered.push(free.remove(idx));
            }
        }
        ordered.extend(free);
        ordered.extend(busy);
        ordered
    }

    pub fn record_sticky(&self, key: String, backend: String) {
        let mut guard = self.sticky.write().unwrap();
        // Opportunistic prune if map grows large
        if guard.len() > 2048 {
            let ttl = Duration::from_secs(self.config.read().unwrap().sticky_ttl_secs);
            guard.retain(|_, v| v.updated_at.elapsed() <= ttl);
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
        let cfg = self.config.read().unwrap();
        let rts = self.runtimes.read().unwrap();
        let mut out = Vec::new();
        for (name, bcfg) in &cfg.backends {
            if let Some(rt) = rts.get(name) {
                let m = rt.inner.read().unwrap();
                out.push(BackendHealthSnapshot {
                    name: name.clone(),
                    base_url: bcfg.base_url.clone(),
                    priority: bcfg.priority,
                    max_concurrent: bcfg.max_concurrent,
                    in_flight: rt.in_flight.load(Ordering::Relaxed),
                    status: rt.status_label(bcfg.max_rtt_ms),
                    healthy: m.healthy,
                    drained: m.drained,
                    rtt_ms: m.rtt_ms,
                    max_rtt_ms: bcfg.max_rtt_ms,
                    health_check: bcfg.health_check,
                    advertised_models: m.advertised_models.clone(),
                    last_error: m.last_error.clone(),
                    total_requests: rt.total_requests.load(Ordering::Relaxed),
                });
            }
        }
        out.sort_by_key(|s| (s.priority, s.name.clone()));
        out
    }

    /// Return merged list of currently routable model IDs (configured + dynamically advertised).
    pub fn routable_models(&self) -> Vec<String> {
        let cfg = self.config.read().unwrap();
        let rts = self.runtimes.read().unwrap();
        let mut set = HashSet::new();

        for (model_id, mcfg) in &cfg.models {
            let has_up = mcfg.resolved_routes().iter().any(|r| {
                cfg.backends
                    .get(&r.backend)
                    .and_then(|bcfg| rts.get(&r.backend).map(|rt| rt.is_available(bcfg.max_rtt_ms)))
                    .unwrap_or(false)
            });
            if has_up {
                set.insert(model_id.clone());
            }
        }

        for (name, bcfg) in &cfg.backends {
            if let Some(rt) = rts.get(name) {
                if rt.is_available(bcfg.max_rtt_ms) {
                    for m in &rt.inner.read().unwrap().advertised_models {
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

/// Compute a stable KV-cache sticky key from `(model, system prompt prefix, first user message)`.
pub fn compute_sticky_key(body: &serde_json::Value) -> Option<String> {
    let model = body.get("model")?.as_str()?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(model.as_bytes());
    hasher.update(b"\0");

    // Anthropic top-level system prompt
    if let Some(sys) = body.get("system") {
        let s = sys.to_string();
        hasher.update(&s.as_bytes()[..s.len().min(2048)]);
    }

    if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
        let mut found_sys = false;
        let mut found_user = false;
        for msg in msgs {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if !found_sys && (role == "system" || role == "developer") {
                let s = msg.get("content").map(|c| c.to_string()).unwrap_or_default();
                hasher.update(b"S:");
                hasher.update(&s.as_bytes()[..s.len().min(2048)]);
                found_sys = true;
            } else if !found_user && role == "user" {
                let s = msg.get("content").map(|c| c.to_string()).unwrap_or_default();
                hasher.update(b"U:");
                hasher.update(&s.as_bytes()[..s.len().min(1024)]);
                found_user = true;
            }
            if found_sys && found_user {
                break;
            }
        }
        if !found_sys && !found_user {
            return None;
        }
    } else {
        return None;
    }

    Some(hasher.finalize().to_hex()[..16].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BackendConfig, ModelConfig};

    fn test_config() -> Config {
        let toml_str = r#"
listen = "127.0.0.1:4000"
[backends.red5]
base_url = "http://127.0.0.1:8080/v1"
priority = 1
max_concurrent = 1

[backends.megamac]
base_url = "https://megamac.ts.net:8100/v1"
priority = 2
max_concurrent = 1
max_rtt_ms = 80

[backends.openrouter]
base_url = "https://openrouter.ai/api/v1"
priority = 100
health_check = false
max_concurrent = 16

[models."qwen4-35b-a3b"]
routes = [
  { backend = "red5" },
  { backend = "megamac" },
  { backend = "openrouter", upstream_model = "qwen/qwen3.5-35b-a3b" }
]
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        let _ = (BackendConfig::clone, ModelConfig::clone);
        cfg
    }

    #[test]
    fn prefers_primary_then_overflows_when_busy_and_skips_away_node() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        {
            let rts = state.runtimes.read().unwrap();
            rts["red5"].inner.write().unwrap().healthy = true;
            rts["red5"].inner.write().unwrap().rtt_ms = Some(2);
            rts["megamac"].inner.write().unwrap().healthy = true;
            rts["megamac"].inner.write().unwrap().rtt_ms = Some(12);
        }

        // Idle -> primary red5 first
        let c1 = state.select_candidates("qwen4-35b-a3b", None);
        assert_eq!(c1[0].backend, "red5");
        assert_eq!(c1[1].backend, "megamac");
        assert_eq!(c1[2].backend, "openrouter");
        assert_eq!(c1[2].upstream_model, "qwen/qwen3.5-35b-a3b");

        // red5 busy -> spills to megamac
        state.runtimes.read().unwrap()["red5"]
            .in_flight
            .store(1, Ordering::Relaxed);
        let c2 = state.select_candidates("qwen4-35b-a3b", None);
        assert_eq!(c2[0].backend, "megamac");

        // megamac away (RTT > 80ms) -> skipped, spills to openrouter
        state.runtimes.read().unwrap()["megamac"]
            .inner
            .write()
            .unwrap()
            .rtt_ms = Some(140);
        let c3 = state.select_candidates("qwen4-35b-a3b", None);
        assert_eq!(c3[0].backend, "openrouter");
        assert!(!c3.iter().any(|c| c.backend == "megamac"));
    }

    #[test]
    fn sticky_affinity_keeps_session_on_warm_backend() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        {
            let rts = state.runtimes.read().unwrap();
            rts["red5"].inner.write().unwrap().healthy = true;
            rts["megamac"].inner.write().unwrap().healthy = true;
            rts["megamac"].inner.write().unwrap().rtt_ms = Some(10);
        }
        state.record_sticky("sess-1".to_string(), "megamac".to_string());
        let c = state.select_candidates("qwen4-35b-a3b", Some("sess-1"));
        assert_eq!(c[0].backend, "megamac");
    }

    #[test]
    fn drain_excludes_backend_immediately() {
        let state = AppState::new(PathBuf::from("/tmp/test.toml"), test_config());
        {
            let rts = state.runtimes.read().unwrap();
            rts["red5"].inner.write().unwrap().healthy = true;
            rts["megamac"].inner.write().unwrap().healthy = true;
            rts["megamac"].inner.write().unwrap().rtt_ms = Some(5);
        }
        assert!(state.set_drained("red5", true));
        let c = state.select_candidates("qwen4-35b-a3b", None);
        assert_eq!(c[0].backend, "megamac");
        assert!(!c.iter().any(|x| x.backend == "red5"));
    }
}
