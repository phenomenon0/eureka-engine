import AppKit
import SwiftUI

@main
struct EurekaMenuBarApp: App {
    @StateObject private var client = DaemonClient()

    var body: some Scene {
        MenuBarExtra("Eureka", systemImage: "sparkles.rectangle.stack") {
            MenuPopoverView(client: client)
        }
        .menuBarExtraStyle(.window)
    }
}

struct MenuPopoverView: View {
    @ObservedObject var client: DaemonClient

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Header — mirrors llama.app's ultra-clean menu bar header
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Eureka")
                        .font(.headline)
                    if let st = client.status {
                        Text("\(st.hardware.gpu_name) · \(Int(st.hardware.effective_memory_gb)) GB")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer()
                Button(action: copyEndpoint) {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(client.isOnline ? Color.green : Color.secondary)
                            .frame(width: 7, height: 7)
                        Text(client.status.map { "localhost:\($0.port)" } ?? "starting…")
                            .font(.system(.caption, design: .monospaced))
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.primary.opacity(0.06))
                    .clipShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("Copy OpenAI / Anthropic / Decision / Creative base URL")
            }

            // Primary action: Open Chat & Creative Studio
            Button(action: { openBrowser("/") }) {
                HStack {
                    Image(systemName: "bubble.left.and.text.bubble.right")
                    Text("Open Chat & Creative Studio")
                        .fontWeight(.medium)
                    Spacer()
                    Image(systemName: "arrow.up.right")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 6)
                .padding(.horizontal, 10)
                .frame(maxWidth: .infinity)
                .background(Color.accentColor.opacity(0.14))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }
            .buttonStyle(.plain)

            // Active Resident Model & Idle Unload Countdown
            if let llm = client.status?.llm, llm.loaded, let mid = llm.model_id {
                HStack {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Active: \(mid)")
                            .font(.caption)
                            .fontWeight(.medium)
                        if let rem = llm.unload_in_seconds {
                            Text("Auto-unloads in \(rem / 60)m \(rem % 60)s")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button("Unload") { client.unloadAll() }
                        .controlSize(.small)
                }
                .padding(8)
                .background(Color.primary.opacity(0.04))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            } else {
                Text("Nothing loaded when idle · 0 GB memory")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            if let msg = client.busyMessage {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(msg).font(.caption)
                }
            }

            Divider()

            // Installed Models
            let installed = client.models.filter { $0.installed }
            if !installed.isEmpty {
                Text("Installed models")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                ForEach(installed.prefix(4)) { m in
                    modelRow(m, actionLabel: "Load") { client.loadModel(m.id) }
                }
            }

            // Recommended for this Mac
            let recommended = client.models.filter { $0.recommended && !$0.installed }
            if !recommended.isEmpty {
                Text("Recommended for this Mac")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                ForEach(recommended.prefix(4)) { m in
                    modelRow(m, actionLabel: "Pull") { client.pullModel(m.id) }
                }
            }

            Divider()

            // Creative Studio Quick Links
            HStack(spacing: 6) {
                quickPill("Image", hash: "#creative")
                quickPill("Video", hash: "#creative")
                quickPill("3D", hash: "#creative")
                quickPill("Music", hash: "#creative")
            }

            Divider()

            HStack {
                Button("Models") { openBrowser("/#models") }.buttonStyle(.plain).font(.caption)
                Spacer()
                Button("Settings") { openConfig() }.buttonStyle(.plain).font(.caption)
                Spacer()
                Button("Quit") {
                    client.shutdownDaemon()
                    NSApplication.shared.terminate(nil)
                }
                .buttonStyle(.plain)
                .font(.caption)
                .foregroundStyle(.red)
            }
        }
        .padding(14)
        .frame(width: 318)
    }

    @ViewBuilder
    private func modelRow(_ m: CatalogItem, actionLabel: String, action: @escaping () -> Void) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 5) {
                    Text(m.name).font(.callout).fontWeight(.medium)
                    Text(m.params)
                        .font(.system(size: 10, design: .monospaced))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.primary.opacity(0.07))
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                }
                Text(String(format: "%.1f GB · %@", m.size_gb, m.category))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button(actionLabel, action: action)
                .controlSize(.small)
        }
    }

    @ViewBuilder
    private func quickPill(_ label: String, hash: String) -> some View {
        Button(label) { openBrowser("/\(hash)") }
            .buttonStyle(.plain)
            .font(.caption2)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(Color.primary.opacity(0.06))
            .clipShape(Capsule())
    }

    private func openBrowser(_ path: String) {
        if let url = URL(string: "\(client.baseURL.absoluteString)\(path)") {
            NSWorkspace.shared.open(url)
        }
    }

    private func copyEndpoint() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString("\(client.baseURL.absoluteString)/v1", forType: .string)
    }

    private func openConfig() {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let cfg = home.appendingPathComponent("Library/Application Support/Eureka/config.toml")
        NSWorkspace.shared.open(cfg)
    }
}
