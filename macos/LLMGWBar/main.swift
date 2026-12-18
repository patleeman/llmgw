import Cocoa
import Foundation

// MARK: - Data Models

struct MixPayload: Decodable {
    let host: String
    let generated_at: Int
    let elapsed_ms: Int
    let llmgw_status: GatewayStatus?
    let llmgw_stats: [String: GatewayStats?]?
    let agents: [String: [String: AgentBucket]]?
}

struct GatewayStatus: Decodable {
    let backends: [BackendStatus]?
}

struct BackendStatus: Decodable {
    let name: String
    let status: String?
    let state: String?
    let rtt_ms: Int?
    let total_requests: Int?
    let requests: Int?
    let is_local: Bool?
}

struct GatewayStats: Decodable {
    let total_requests: Int
    let successes: Int
    let errors: Int
    let failovers: Int
    let local_requests: Int
    let cloud_requests: Int
    let prompt_tokens: Int
    let cached_tokens: Int
    let completion_tokens: Int
    let by_backend: [BackendStat]?
    let by_model: [ModelStat]?
}

struct BackendStat: Decodable {
    let name: String
    let requests: Int
    let successes: Int
    let local_requests: Int
    let prompt_tokens: Int
    let cached_tokens: Int
    let completion_tokens: Int
}

struct ModelStat: Decodable {
    let name: String
    let requests: Int
    let local_requests: Int
    let prompt_tokens: Int
    let cached_tokens: Int
    let completion_tokens: Int
}

struct AgentBucket: Decodable {
    let input: Int
    let cached: Int
    let output: Int
    let total: Int
    let turns: Int
}

struct AggregatedSnapshot {
    let window: String
    let localTokens: Int
    let gwCloudTokens: Int
    let agentTokens: [String: Int]
    let totalCloudTokens: Int
    let globalTotalTokens: Int
    let globalLocalPct: Double
    let gwTotalReqs: Int
    let gwLocalReqs: Int
    let gwErrors: Int
    let gwFailovers: Int
    let gwLocalReqPct: Double
    let gwPromptTokens: Int
    let gwCachedTokens: Int
    let gwCacheHitPct: Double
    let backends: [(name: String, up: Bool, rttMs: Int?, reqs: Int)]
    let models: [(name: String, reqs: Int, localReqs: Int, totalTok: Int)]
    let red5Reachable: Bool
    let updatedAt: Date
}

// MARK: - Formatting Helpers

func fmtTokens(_ n: Int) -> String {
    if n >= 1_000_000_000 { return String(format: "%.1fB", Double(n) / 1e9) }
    if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1e6) }
    if n >= 1_000 { return String(format: "%.1fk", Double(n) / 1e3) }
    return "\(n)"
}

func fmtPct(_ p: Double) -> String {
    if p >= 99.95 { return "100%" }
    if p < 0.05 { return "0%" }
    if p < 10.0 { return String(format: "%.1f%%", p) }
    return String(format: "%.0f%%", p)
}

func isLocalBackend(_ name: String) -> Bool {
    let lower = name.lowercased()
    return lower == "megamac" || lower == "red5" || lower == "red4-whisper" || lower.hasPrefix("local")
}

// MARK: - Collector

func runProcess(_ launchPath: String, args: [String], timeoutSec: Double = 8.0) -> Data? {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: launchPath)
    proc.arguments = args
    let pipe = Pipe()
    proc.standardOutput = pipe
    proc.standardError = FileHandle.nullDevice

    let sem = DispatchSemaphore(value: 0)
    proc.terminationHandler = { _ in sem.signal() }

    do {
        try proc.run()
    } catch {
        return nil
    }

    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    if sem.wait(timeout: .now() + timeoutSec) == .timedOut {
        proc.terminate()
        return nil
    }
    guard proc.terminationStatus == 0, !data.isEmpty else { return nil }
    return data
}

func fetchPayloadLocal() -> MixPayload? {
    let script = NSHomeDirectory() + "/.local/bin/llmgw-mix"
    guard let data = runProcess("/usr/bin/python3", args: [script], timeoutSec: 8.0) else { return nil }
    return try? JSONDecoder().decode(MixPayload.self, from: data)
}

func fetchPayloadRed5() -> MixPayload? {
    guard let data = runProcess(
        "/usr/bin/ssh",
        args: ["-o", "ConnectTimeout=3", "-o", "BatchMode=yes", "red5", "~/.local/bin/llmgw-mix"],
        timeoutSec: 10.0
    ) else { return nil }
    return try? JSONDecoder().decode(MixPayload.self, from: data)
}

func aggregate(mac: MixPayload?, red5: MixPayload?, window: String) -> AggregatedSnapshot {
    let payloads = [mac, red5].compactMap { $0 }

    var localTokens = 0
    var gwCloudTokens = 0
    var gwTotalReqs = 0
    var gwLocalReqs = 0
    var gwErrors = 0
    var gwFailovers = 0
    var gwPromptTokens = 0
    var gwCachedTokens = 0

    var modelMap: [String: (reqs: Int, localReqs: Int, tok: Int)] = [:]
    var agentTokens: [String: Int] = [
        "antigravity": 0,
        "codex": 0,
        "claude": 0,
        "pi_cloud": 0,
    ]

    for p in payloads {
        if let stats = p.llmgw_stats?[window] ?? nil {
            gwTotalReqs += stats.total_requests
            gwLocalReqs += stats.local_requests
            gwErrors += stats.errors
            gwFailovers += stats.failovers
            gwPromptTokens += stats.prompt_tokens
            gwCachedTokens += stats.cached_tokens

            if let byB = stats.by_backend {
                for b in byB {
                    let tok = b.prompt_tokens + b.completion_tokens
                    if b.local_requests > 0 || isLocalBackend(b.name) {
                        localTokens += tok
                    } else {
                        gwCloudTokens += tok
                    }
                }
            } else {
                localTokens += stats.prompt_tokens + stats.completion_tokens
            }

            if let byM = stats.by_model {
                for m in byM {
                    let prev = modelMap[m.name] ?? (0, 0, 0)
                    modelMap[m.name] = (
                        prev.reqs + m.requests,
                        prev.localReqs + m.local_requests,
                        prev.tok + m.prompt_tokens + m.completion_tokens
                    )
                }
            }
        }

        if let ag = p.agents {
            for (k, buckets) in ag {
                if let b = buckets[window] {
                    agentTokens[k, default: 0] += b.total
                }
            }
        }
    }

    var backendMap: [String: (up: Bool, rttMs: Int?, reqs: Int)] = [:]
    for p in payloads {
        if let bs = p.llmgw_status?.backends {
            for b in bs where isLocalBackend(b.name) {
                let stStr = (b.status ?? b.state ?? "").uppercased()
                let isUp = stStr == "UP" || stStr == "HEALTHY"
                let reqs = b.total_requests ?? b.requests ?? 0
                let prev = backendMap[b.name]
                backendMap[b.name] = (
                    up: (prev?.up ?? false) || isUp,
                    rttMs: isUp ? (b.rtt_ms ?? prev?.rttMs) : prev?.rttMs,
                    reqs: (prev?.reqs ?? 0) + reqs
                )
            }
        }
    }

    let sortedBackends = ["megamac", "red5", "red4-whisper"].compactMap { name -> (String, Bool, Int?, Int)? in
        guard let v = backendMap[name] else { return nil }
        return (name, v.up, v.rttMs, v.reqs)
    }

    let sortedModels = modelMap
        .map { (name: $0.key, reqs: $0.value.reqs, localReqs: $0.value.localReqs, totalTok: $0.value.tok) }
        .sorted { $0.reqs > $1.reqs }

    let totalCloudTokens = gwCloudTokens + agentTokens.values.reduce(0, +)
    let globalTotalTokens = localTokens + totalCloudTokens
    let globalLocalPct = globalTotalTokens > 0 ? (Double(localTokens) / Double(globalTotalTokens) * 100.0) : 0.0
    let gwLocalReqPct = gwTotalReqs > 0 ? (Double(gwLocalReqs) / Double(gwTotalReqs) * 100.0) : 0.0
    let gwCacheHitPct = gwPromptTokens > 0 ? (Double(gwCachedTokens) / Double(gwPromptTokens) * 100.0) : 0.0

    return AggregatedSnapshot(
        window: window,
        localTokens: localTokens,
        gwCloudTokens: gwCloudTokens,
        agentTokens: agentTokens,
        totalCloudTokens: totalCloudTokens,
        globalTotalTokens: globalTotalTokens,
        globalLocalPct: globalLocalPct,
        gwTotalReqs: gwTotalReqs,
        gwLocalReqs: gwLocalReqs,
        gwErrors: gwErrors,
        gwFailovers: gwFailovers,
        gwLocalReqPct: gwLocalReqPct,
        gwPromptTokens: gwPromptTokens,
        gwCachedTokens: gwCachedTokens,
        gwCacheHitPct: gwCacheHitPct,
        backends: sortedBackends,
        models: sortedModels,
        red5Reachable: red5 != nil,
        updatedAt: Date()
    )
}

// MARK: - App Delegate

class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private var timer: Timer?
    private let queue = DispatchQueue(label: "com.patrick.llmgw-bar.poll", qos: .utility)

    private var lastMac: MixPayload?
    private var lastRed5: MixPayload?
    private var isRefreshing = false

    private var window: String {
        get { UserDefaults.standard.string(forKey: "window") ?? "24h" }
        set { UserDefaults.standard.set(newValue, forKey: "window") }
    }

    private var badgeMode: String {
        get { UserDefaults.standard.string(forKey: "badgeMode") ?? "global" }
        set { UserDefaults.standard.set(newValue, forKey: "badgeMode") }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        updateBadge(text: "L --")
        rebuildMenu(snapshot: nil)
        refreshNow()

        timer = Timer.scheduledTimer(withTimeInterval: 60.0, repeats: true) { [weak self] _ in
            self?.refreshNow()
        }
    }

    private func updateBadge(text: String) {
        guard let button = statusItem.button else { return }
        if let img = NSImage(systemSymbolName: "cpu", accessibilityDescription: "llmgw") {
            let cfg = NSImage.SymbolConfiguration(pointSize: 12.5, weight: .medium)
            let styled = img.withSymbolConfiguration(cfg) ?? img
            styled.isTemplate = true
            button.image = styled
            button.imagePosition = .imageLeading
        }
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 12.5, weight: .medium)
        ]
        button.attributedTitle = NSAttributedString(string: " " + text, attributes: attrs)
    }

    @objc private func refreshNow() {
        guard !isRefreshing else { return }
        isRefreshing = true
        queue.async { [weak self] in
            let mac = fetchPayloadLocal()
            let red5 = fetchPayloadRed5()
            DispatchQueue.main.async {
                guard let self else { return }
                self.lastMac = mac
                self.lastRed5 = red5
                self.isRefreshing = false
                self.renderCurrent()
            }
        }
    }

    private func renderCurrent() {
        let snap = aggregate(mac: lastMac, red5: lastRed5, window: window)
        let label: String
        if badgeMode == "global" {
            label = "L \(fmtPct(snap.globalLocalPct))"
        } else {
            label = "G \(fmtPct(snap.gwLocalReqPct))"
        }
        updateBadge(text: label)
        rebuildMenu(snapshot: snap)
    }

    private func addInfoItem(_ menu: NSMenu, _ title: String, bold: Bool = false) {
        let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
        item.isEnabled = false
        let font = bold
            ? NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold)
            : NSFont.monospacedSystemFont(ofSize: 11.5, weight: .regular)
        item.attributedTitle = NSAttributedString(string: title, attributes: [.font: font])
        menu.addItem(item)
    }

    private func rebuildMenu(snapshot: AggregatedSnapshot?) {
        let menu = NSMenu()
        guard let s = snapshot else {
            addInfoItem(menu, "llmgw · Loading…", bold: true)
            menu.addItem(.separator())
            menu.addItem(NSMenuItem(title: "Quit", action: #selector(quit), keyEquivalent: "q"))
            statusItem.menu = menu
            return
        }

        let hostNote = s.red5Reachable ? "MegaMac + red5" : "MegaMac only (red5 offline)"
        addInfoItem(menu, "Global Token Mix (\(s.window)) · \(hostNote)", bold: true)
        addInfoItem(menu, String(format: "  Local (llmgw)   %7s  (%@)", (fmtTokens(s.localTokens) as NSString).utf8String!, fmtPct(s.globalLocalPct)))
        addInfoItem(menu, String(format: "  Cloud (total)   %7s  (%@)", (fmtTokens(s.totalCloudTokens) as NSString).utf8String!, fmtPct(100.0 - s.globalLocalPct)))

        let cloudRows: [(String, Int)] = [
            ("Antigravity", s.agentTokens["antigravity"] ?? 0),
            ("Codex", s.agentTokens["codex"] ?? 0),
            ("Claude", s.agentTokens["claude"] ?? 0),
            ("OpenCode Go", s.gwCloudTokens),
            ("Pi (cloud)", s.agentTokens["pi_cloud"] ?? 0),
        ].filter { $0.1 > 0 }

        for (label, tok) in cloudRows {
            addInfoItem(menu, String(format: "    %-13s %7s", (label as NSString).utf8String!, (fmtTokens(tok) as NSString).utf8String!))
        }

        menu.addItem(.separator())
        addInfoItem(menu, "llmgw Gateway (\(s.window))", bold: true)
        addInfoItem(menu, "  Reqs:  \(s.gwTotalReqs) (\(fmtPct(s.gwLocalReqPct)) local) · \(s.gwErrors) err · \(s.gwFailovers) fo")
        addInfoItem(menu, "  Cache: \(fmtPct(s.gwCacheHitPct)) hit (\(fmtTokens(s.gwCachedTokens)) / \(fmtTokens(s.gwPromptTokens)))")

        if !s.backends.isEmpty {
            menu.addItem(.separator())
            addInfoItem(menu, "Local Backends", bold: true)
            for b in s.backends {
                let dot = b.up ? "●" : "○"
                let st = b.up ? "UP" : "DOWN"
                let rtt = b.rttMs.map { "\($0)ms" } ?? "-"
                addInfoItem(menu, String(format: "  %@ %-13s %-4s %5s  (%d reqs)", dot, (b.name as NSString).utf8String!, (st as NSString).utf8String!, (rtt as NSString).utf8String!, b.reqs))
            }
        }

        if !s.models.isEmpty {
            menu.addItem(.separator())
            addInfoItem(menu, "Top Models (\(s.window))", bold: true)
            for m in s.models.prefix(5) {
                let pct = m.reqs > 0 ? Int(round(Double(m.localReqs) / Double(m.reqs) * 100.0)) : 0
                addInfoItem(menu, String(format: "  %-18s %4d reqs  %3d%% loc  %@", (m.name as NSString).utf8String!, m.reqs, pct, fmtTokens(m.totalTok)))
            }
        }

        menu.addItem(.separator())

        let winToggle = NSMenuItem(
            title: window == "24h" ? "Switch to 7d Window" : "Switch to 24h Window",
            action: #selector(toggleWindow),
            keyEquivalent: "w"
        )
        winToggle.target = self
        menu.addItem(winToggle)

        let badgeToggle = NSMenuItem(
            title: badgeMode == "global" ? "Badge: Show Gateway % (G)" : "Badge: Show Global Local % (L)",
            action: #selector(toggleBadge),
            keyEquivalent: "b"
        )
        badgeToggle.target = self
        menu.addItem(badgeToggle)

        let ref = NSMenuItem(title: "Refresh Now", action: #selector(refreshNow), keyEquivalent: "r")
        ref.target = self
        menu.addItem(ref)

        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        addInfoItem(menu, "Updated \(df.string(from: s.updatedAt))")

        menu.addItem(.separator())
        let quitItem = NSMenuItem(title: "Quit LLMGWBar", action: #selector(quit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    @objc private func toggleWindow() {
        window = (window == "24h") ? "7d" : "24h"
        renderCurrent()
    }

    @objc private func toggleBadge() {
        badgeMode = (badgeMode == "global") ? "gateway" : "global"
        renderCurrent()
    }

    @objc private func quit() {
        NSApp.terminate(nil)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
