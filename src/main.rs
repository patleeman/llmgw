mod config;
mod health;
mod proxy;
mod state;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use config::{default_config_path, load_config};
use serde_json::Value;
use state::AppState;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tracing::info;

#[derive(Parser)]
#[command(
    name = "llmgw",
    version,
    about = "Local-first LLM inference gateway & CLI (LAN-gated failover, KV-cache stickiness, cloud overflow)"
)]
struct Cli {
    /// Path to config.toml
    #[arg(short, long, global = true, env = "LLMGW_CONFIG")]
    config: Option<PathBuf>,

    /// Gateway base URL for CLI management commands
    #[arg(long, global = true, env = "LLMGW_URL", default_value = "http://127.0.0.1:4000")]
    url: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the HTTP gateway daemon
    Serve,
    /// Show live backend health, RTT, in-flight requests, and models
    Status {
        #[arg(long)]
        json: bool,
    },
    /// List currently routable model IDs
    Models,
    /// Drain a backend so traffic shifts cleanly to other healthy nodes
    Drain {
        node: String,
        /// Wait until all in-flight requests on this backend finish
        #[arg(long)]
        wait: bool,
        /// Max seconds to wait when `--wait` is set
        #[arg(long, default_value_t = 120)]
        timeout_secs: u64,
    },
    /// Re-enable a drained backend
    Undrain { node: String },
    /// Hot-reload config.toml on the running daemon
    Reload,
    /// Manage tailnet-only Tailscale Serve exposure (exposes /v1 only; /admin stays loopback-only)
    Tailscale {
        #[command(subcommand)]
        action: TailscaleAction,
    },
}

#[derive(Subcommand)]
enum TailscaleAction {
    /// Expose /v1 on your tailnet via `tailscale serve` (keeps /admin loopback-only)
    On {
        /// HTTPS port to expose on the tailnet (defaults to 4000)
        #[arg(long, default_value_t = 4000)]
        port: u16,
    },
    /// Stop exposing /v1 on the tailnet
    Off {
        /// HTTPS port to turn off (defaults to 4000)
        #[arg(long, default_value_t = 4000)]
        port: u16,
    },
    /// Show current `tailscale serve status`
    Status,
}

fn admin_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("failed to build admin client")
}

async fn check_json_response(resp: reqwest::Response) -> Result<Value> {
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let val: Value = serde_json::from_str(&text).unwrap_or_else(|_| {
        serde_json::json!({ "ok": status.is_success(), "error": text })
    });
    if !status.is_success() || val.get("ok") == Some(&Value::Bool(false)) {
        let msg = val
            .get("error")
            .and_then(|e| e.as_str())
            .unwrap_or(&text);
        anyhow::bail!("llmgw returned HTTP {}: {}", status.as_u16(), msg);
    }
    Ok(val)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received, draining active streams");
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve => {
            tracing_subscriber::fmt()
                .with_env_filter(
                    tracing_subscriber::EnvFilter::try_from_default_env()
                        .unwrap_or_else(|_| "llmgw=info".into()),
                )
                .init();

            let cfg_path = cli.config.unwrap_or_else(default_config_path);
            let cfg = load_config(&cfg_path)?;
            let listen_addr = cfg.listen.clone();

            let state = Arc::new(AppState::new(cfg_path.clone(), cfg));
            // Run an initial probe before serving so `/v1/models` and routing are immediately accurate.
            health::probe_all_once(state.clone()).await;
            health::spawn_health_loop(state.clone());

            let app = proxy::build_router(state);
            let listener = TcpListener::bind(&listen_addr)
                .await
                .with_context(|| format!("failed to bind {listen_addr}"))?;

            info!(%listen_addr, config = %cfg_path.display(), "llmgw listening");
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
        }
        Commands::Status { json } => {
            let client = admin_client();
            let raw = client
                .get(format!("{}/admin/status", cli.url.trim_end_matches('/')))
                .send()
                .await
                .context("failed to reach llmgw daemon (is `llmgw serve` running?)")?;
            let resp = check_json_response(raw).await?;

            if json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
                return Ok(());
            }

            println!(
                "{:<22} {:<18} {:<5} {:<8} {:<7} {:<8} {}",
                "BACKEND", "STATUS", "PRIO", "INFLIGHT", "RTT", "REQS", "URL"
            );
            if let Some(arr) = resp.get("backends").and_then(|b| b.as_array()) {
                for b in arr {
                    let name = b["name"].as_str().unwrap_or("-");
                    let status = b["status"].as_str().unwrap_or("-");
                    let prio = b["priority"].as_u64().unwrap_or(0);
                    let inflight = format!(
                        "{}/{}",
                        b["in_flight"].as_u64().unwrap_or(0),
                        b["max_concurrent"].as_u64().unwrap_or(1)
                    );
                    let rtt = b["rtt_ms"]
                        .as_u64()
                        .map(|ms| format!("{ms}ms"))
                        .unwrap_or_else(|| "-".to_string());
                    let reqs = b["total_requests"].as_u64().unwrap_or(0);
                    let url = b["base_url"].as_str().unwrap_or("-");
                    println!(
                        "{:<22} {:<18} {:<5} {:<8} {:<7} {:<8} {}",
                        name, status, prio, inflight, rtt, reqs, url
                    );
                }
            }
            if let Some(models) = resp.get("routable_models").and_then(|m| m.as_array()) {
                let list: Vec<&str> = models.iter().filter_map(|v| v.as_str()).collect();
                println!(
                    "\nRoutable models ({}): {}",
                    list.len(),
                    if list.is_empty() {
                        "(none)".to_string()
                    } else {
                        list.join(", ")
                    }
                );
            }
        }
        Commands::Models => {
            let client = admin_client();
            let raw = client
                .get(format!("{}/v1/models", cli.url.trim_end_matches('/')))
                .send()
                .await
                .context("failed to reach llmgw daemon")?;
            let resp = check_json_response(raw).await?;
            if let Some(arr) = resp.get("data").and_then(|d| d.as_array()) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        println!("{id}");
                    }
                }
            }
        }
        Commands::Drain {
            node,
            wait,
            timeout_secs,
        } => {
            let client = admin_client();
            let base = cli.url.trim_end_matches('/');
            let raw = client
                .post(format!("{base}/admin/drain/{node}"))
                .send()
                .await
                .context("failed to reach llmgw daemon")?;
            let mut resp = check_json_response(raw).await?;

            if wait {
                let deadline = Instant::now() + Duration::from_secs(timeout_secs);
                loop {
                    let st_raw = client
                        .get(format!("{base}/admin/status"))
                        .send()
                        .await
                        .context("failed to poll llmgw status while draining")?;
                    let st = check_json_response(st_raw).await?;
                    let inflight = st
                        .get("backends")
                        .and_then(|b| b.as_array())
                        .and_then(|arr| arr.iter().find(|x| x["name"].as_str() == Some(&node)))
                        .and_then(|x| x["in_flight"].as_u64())
                        .unwrap_or(0);
                    if inflight == 0 {
                        resp["in_flight"] = Value::from(0);
                        break;
                    }
                    if Instant::now() >= deadline {
                        anyhow::bail!(
                            "timed out after {timeout_secs}s waiting for `{node}` to drain ({inflight} still in flight)"
                        );
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }
        Commands::Undrain { node } => {
            let client = admin_client();
            let raw = client
                .post(format!("{}/admin/undrain/{node}", cli.url.trim_end_matches('/')))
                .send()
                .await
                .context("failed to reach llmgw daemon")?;
            let resp = check_json_response(raw).await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }
        Commands::Reload => {
            let client = admin_client();
            let raw = client
                .post(format!("{}/admin/reload", cli.url.trim_end_matches('/')))
                .send()
                .await
                .context("failed to reach llmgw daemon")?;
            let resp = check_json_response(raw).await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }
        Commands::Tailscale { action } => {
            use std::process::Command;
            let local_base = cli.url.trim_end_matches('/');
            let args: Vec<String> = match action {
                TailscaleAction::On { port } => vec![
                    "serve".into(),
                    "--bg".into(),
                    format!("--https={port}"),
                    "--set-path=/v1".into(),
                    format!("{local_base}/v1"),
                ],
                TailscaleAction::Off { port } => vec![
                    "serve".into(),
                    format!("--https={port}"),
                    "--set-path=/v1".into(),
                    "off".into(),
                ],
                TailscaleAction::Status => vec!["serve".into(), "status".into()],
            };

            let status = Command::new("tailscale")
                .args(&args)
                .status()
                .context("failed to run `tailscale` CLI (is Tailscale installed?)")?;

            if !status.success() {
                anyhow::bail!(
                    "`tailscale {}` exited with {status} (on Linux, retry with `sudo` or run `sudo tailscale set --operator=$USER` once)",
                    args.join(" ")
                );
            }
        }
    }

    Ok(())
}
