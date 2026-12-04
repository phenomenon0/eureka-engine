import Foundation

struct HardwareInfo: Decodable {
    let gpu_name: String
    let effective_memory_gb: Double
    let backend: String
}

struct LlmState: Decodable {
    let loaded: Bool
    let model_id: String?
    let unload_in_seconds: Int?
}

struct EurekaStatus: Decodable {
    let version: String
    let host: String
    let port: Int
    let api_url: String
    let webui_url: String
    let hardware: HardwareInfo
    let llm: LlmState
}

struct AutoSettings: Decodable {
    let fits: Bool
    let context_size: Int
    let kv_cache: String
}

struct CatalogItem: Decodable, Identifiable {
    let id: String
    let alias: String
    let name: String
    let params: String
    let quant: String
    let category: String
    let size_gb: Double
    let installed: Bool
    let recommended: Bool
    let certified_speed: String
    let auto_settings: AutoSettings
}

struct CatalogResponse: Decodable {
    let models: [CatalogItem]
}

@MainActor
final class DaemonClient: ObservableObject {
    @Published var status: EurekaStatus?
    @Published var models: [CatalogItem] = []
    @Published var isOnline: Bool = false
    @Published var busyMessage: String?

    let baseURL: URL
    private var daemonProcess: Process?
    private var timer: Timer?

    init(baseURLString: String = "http://127.0.0.1:9932") {
        self.baseURL = URL(string: baseURLString)!
        startDaemonIfNeeded()
        Task { await refresh() }
        timer = Timer.scheduledTimer(withTimeInterval: 4.0, repeats: true) { [weak self] _ in
            Task { await self?.refresh() }
        }
    }

    func startDaemonIfNeeded() {
        Task {
            if await checkHealth() { return }
            let proc = Process()
            let bundled = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/eureka")
            if FileManager.default.isExecutableFile(atPath: bundled.path) {
                proc.executableURL = bundled
                proc.arguments = ["serve"]
            } else {
                proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
                proc.arguments = ["eureka", "serve"]
            }
            try? proc.run()
            self.daemonProcess = proc
            try? await Task.sleep(nanoseconds: 600_000_000)
            await refresh()
        }
    }

    func shutdownDaemon() {
        daemonProcess?.terminate()
        daemonProcess = nil
    }

    func checkHealth() async -> Bool {
        let url = baseURL.appendingPathComponent("health")
        guard let (_, resp) = try? await URLSession.shared.data(from: url),
              let http = resp as? HTTPURLResponse else { return false }
        return http.statusCode == 200
    }

    func refresh() async {
        do {
            let (sData, sResp) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("v1/eureka/status"))
            guard (sResp as? HTTPURLResponse)?.statusCode == 200 else {
                isOnline = false
                return
            }
            status = try JSONDecoder().decode(EurekaStatus.self, from: sData)
            isOnline = true

            let (cData, _) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("v1/eureka/catalog"))
            let cat = try JSONDecoder().decode(CatalogResponse.self, from: cData)
            models = cat.models
        } catch {
            isOnline = false
        }
    }

    func postJSON(path: String, payload: [String: Any]) async {
        var req = URLRequest(url: baseURL.appendingPathComponent(path))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        _ = try? await URLSession.shared.data(for: req)
        await refresh()
    }

    func loadModel(_ id: String) {
        busyMessage = "Loading \(id)…"
        Task {
            await postJSON(path: "v1/eureka/models/load", payload: ["model": id])
            busyMessage = nil
        }
    }

    func pullModel(_ id: String) {
        busyMessage = "Pulling \(id) into Hugging Face cache…"
        Task {
            await postJSON(path: "v1/eureka/models/pull", payload: ["model": id])
            busyMessage = nil
        }
    }

    func unloadAll() {
        Task { await postJSON(path: "v1/eureka/models/unload", payload: [:]) }
    }
}
