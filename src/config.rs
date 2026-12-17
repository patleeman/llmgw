use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    #[serde(default = "default_listen")]
    pub listen: String,
    #[serde(default = "default_health_interval_secs")]
    pub health_interval_secs: u64,
    #[serde(default = "default_sticky_ttl_secs")]
    pub sticky_ttl_secs: u64,
    #[serde(default = "default_circuit_breaker_secs")]
    pub circuit_breaker_secs: u64,
    #[serde(default)]
    pub backends: BTreeMap<String, BackendConfig>,
    #[serde(default)]
    pub models: BTreeMap<String, ModelConfig>,
}

fn default_listen() -> String {
    "127.0.0.1:4000".to_string()
}
fn default_health_interval_secs() -> u64 {
    10
}
fn default_sticky_ttl_secs() -> u64 {
    900
}
fn default_circuit_breaker_secs() -> u64 {
    30
}
fn default_priority() -> u32 {
    10
}
fn default_max_concurrent() -> usize {
    1
}
fn default_first_byte_timeout_secs() -> u64 {
    45
}
fn default_health_check() -> bool {
    true
}
fn default_auth_header() -> String {
    "Authorization".to_string()
}
fn default_auth_prefix() -> String {
    "Bearer ".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BackendConfig {
    /// Base URL including `/v1`, e.g. `http://127.0.0.1:8080/v1`
    pub base_url: String,
    /// Lower priority = preferred first (1 = local primary, 2 = LAN overflow, 100 = cloud).
    #[serde(default = "default_priority")]
    pub priority: u32,
    /// Concurrency budget before overflowing to the next priority tier.
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    /// If set, backend is excluded whenever health-probe RTT exceeds this threshold (LAN gate).
    pub max_rtt_ms: Option<u64>,
    /// Timeout waiting for response headers / first byte from upstream.
    #[serde(default = "default_first_byte_timeout_secs")]
    pub first_byte_timeout_secs: u64,
    /// Whether to actively poll `{base_url}/models`. Set false for cloud APIs (uses passive circuit breaker).
    #[serde(default = "default_health_check")]
    pub health_check: bool,
    /// Environment variable name holding the API key (also checked in `~/.config/agent-keys/.env`).
    pub api_key_env: Option<String>,
    /// Optional literal API key (prefer `api_key_env` for secrets).
    pub api_key: Option<String>,
    /// Header name for auth (defaults to `Authorization`; use `x-api-key` for Anthropic).
    #[serde(default = "default_auth_header")]
    pub auth_header: String,
    /// Prefix for auth header value (defaults to `Bearer `; use `""` for `x-api-key`).
    #[serde(default = "default_auth_prefix")]
    pub auth_prefix: String,
    /// Additional HTTP headers (e.g. OpenRouter `HTTP-Referer`, `X-Title`).
    #[serde(default)]
    pub extra_headers: HashMap<String, String>,
    /// Optional header name to receive a stable per-conversation session ID (e.g. `x-opencode-session`).
    pub session_header: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    /// Shorthand list of backend names (all using the gateway model ID verbatim).
    #[serde(default)]
    pub backends: Vec<String>,
    /// Detailed per-backend routes (supports `upstream_model` rewrite and `default_extra_body`).
    #[serde(default)]
    pub routes: Vec<RouteTarget>,
    /// Optional context window metadata exposed in `/v1/models` or status.
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RouteTarget {
    pub backend: String,
    /// Optional upstream model ID override (e.g. `qwen/qwen3.5-35b-a3b` on OpenRouter).
    pub upstream_model: Option<String>,
    /// Optional default fields merged into JSON request body if not already set by caller.
    pub default_extra_body: Option<serde_json::Map<String, serde_json::Value>>,
}

impl ModelConfig {
    pub fn resolved_routes(&self) -> Vec<RouteTarget> {
        if !self.routes.is_empty() {
            return self.routes.clone();
        }
        self.backends
            .iter()
            .map(|b| RouteTarget {
                backend: b.clone(),
                upstream_model: None,
                default_extra_body: None,
            })
            .collect()
    }
}

pub fn default_config_path() -> PathBuf {
    let base = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join(".config").join("llmgw").join("config.toml")
}

pub fn load_config(path: &Path) -> Result<Config> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read config at {}", path.display()))?;
    let cfg: Config = toml::from_str(&raw)
        .with_context(|| format!("failed to parse TOML config at {}", path.display()))?;
    validate_config(&cfg)?;
    Ok(cfg)
}

pub fn validate_config(cfg: &Config) -> Result<()> {
    for (model_id, mcfg) in &cfg.models {
        for route in mcfg.resolved_routes() {
            if !cfg.backends.contains_key(&route.backend) {
                anyhow::bail!(
                    "model `{model_id}` references unknown backend `{}`",
                    route.backend
                );
            }
        }
    }
    Ok(())
}

/// Resolve an API key from process env first, falling back to `~/.config/agent-keys/.env`.
pub fn resolve_api_key(backend: &BackendConfig) -> Option<String> {
    if let Some(ref env_name) = backend.api_key_env {
        if let Ok(val) = std::env::var(env_name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Some(val) = read_agent_keys_dotenv(env_name) {
            return Some(val);
        }
    }
    backend
        .api_key
        .as_ref()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_agent_keys_dotenv(var_name: &str) -> Option<String> {
    let home = dirs::home_dir()?;
    let path = home.join(".config").join("agent-keys").join(".env");
    let content = fs::read_to_string(path).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cleaned = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        let (k, v) = cleaned.split_once('=')?;
        if k.trim() == var_name {
            let unquoted = v
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .trim();
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
    }
    None
}
