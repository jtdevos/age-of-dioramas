import Darwin
import Foundation

enum EngineError: LocalizedError {
    case cliNotFound
    case executionFailed(String)
    case invalidJSON(String)

    var errorDescription: String? {
        switch self {
        case .cliNotFound:
            return "Could not locate the `aoe2previewz` Python CLI. Run `uv sync` in the repository root."
        case .executionFailed(let detail):
            return "Renderer error: \(detail)"
        case .invalidJSON(let detail):
            return "Unexpected engine output: \(detail)"
        }
    }
}

private enum JSONValue: Encodable, Sendable {
    case string(String)
    case int(Int)
    case double(Double)
    case bool(Bool)

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let v): try container.encode(v)
        case .int(let v): try container.encode(v)
        case .double(let v): try container.encode(v)
        case .bool(let v): try container.encode(v)
        }
    }
}

private struct JSONRPCRequest: Encodable, Sendable {
    let jsonrpc = "2.0"
    let id: Int
    let method: String
    let params: [String: JSONValue]?
}

private struct JSONRPCErrorObject: Decodable {
    let code: Int
    let message: String
}

private struct JSONRPCEnvelope<ResultType: Decodable>: Decodable {
    let jsonrpc: String
    let id: Int?
    let result: ResultType?
    let error: JSONRPCErrorObject?
}

private enum ServeIOError: Error {
    case processDied(String)
}

private final class ServeSession: @unchecked Sendable {
    private static let ignoreSIGPIPE: Void = {
        _ = Darwin.signal(SIGPIPE, SIG_IGN)
    }()

    let repoRoot: URL
    private let ioQueue = DispatchQueue(label: "com.aoe2previewz.engine-io")
    private let stderrLock = NSLock()
    private var stderrTail = Data()
    private let maxStderrBytes = 4096

    private var process: Process?
    private var stdinHandle: FileHandle?
    private var stdoutHandle: FileHandle?
    private var stderrHandle: FileHandle?
    private var stdoutBuffer = Data()
    private var nextRequestID = 1

    init(repoRoot: URL) {
        _ = Self.ignoreSIGPIPE
        self.repoRoot = repoRoot
    }

    func send<T: Decodable & Sendable>(
        method: String,
        params: [String: JSONValue]
    ) async throws -> T {
        try Task.checkCancellation()
        return try await withCheckedThrowingContinuation { continuation in
            ioQueue.async {
                do {
                    let result: T = try self.sendOnIOQueue(method: method, params: params)
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    func shutdown() async {
        await withCheckedContinuation { continuation in
            ioQueue.async {
                self.shutdownLocked()
                continuation.resume()
            }
        }
    }

    func shutdownSync() {
        ioQueue.sync {
            self.shutdownLocked()
        }
    }

    private func sendOnIOQueue<T: Decodable>(
        method: String,
        params: [String: JSONValue]
    ) throws -> T {
        var lastDeathDetail: String?
        for attempt in 0..<2 {
            do {
                try ensureStartedLocked()
                let rawLine = try roundTripLocked(method: method, params: params)
                return try decodeEnvelope(rawLine)
            } catch ServeIOError.processDied(let detail) {
                lastDeathDetail = detail
                teardownLocked()
                if attempt == 0 {
                    continue
                }
            }
        }
        throw EngineError.executionFailed(lastDeathDetail ?? "Engine worker exited unexpectedly.")
    }

    private func resolveExecutableAndArgs() throws -> (URL, [String]) {
        let fm = FileManager.default
        let venvBin = repoRoot.appendingPathComponent(".venv/bin/aoe2previewz")
        if fm.isExecutableFile(atPath: venvBin.path) {
            return (venvBin, ["serve"])
        }
        let uvPaths = ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
        for uv in uvPaths where fm.isExecutableFile(atPath: uv) {
            return (URL(fileURLWithPath: uv), ["run", "aoe2previewz", "serve"])
        }
        throw EngineError.cliNotFound
    }

    private func ensureStartedLocked() throws {
        if let proc = process, proc.isRunning, stdinHandle != nil, stdoutHandle != nil {
            return
        }
        teardownLocked()

        let (executable, args) = try resolveExecutableAndArgs()
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = args
        proc.currentDirectoryURL = repoRoot

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        clearStderrTail()
        let errReader = errPipe.fileHandleForReading
        errReader.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            self?.appendStderrTail(chunk)
        }

        do {
            try proc.run()
        } catch {
            errReader.readabilityHandler = nil
            throw EngineError.executionFailed("Could not launch `aoe2previewz serve`: \(error.localizedDescription)")
        }

        self.process = proc
        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutHandle = outPipe.fileHandleForReading
        self.stderrHandle = errReader
        self.stdoutBuffer.removeAll(keepingCapacity: true)
    }

    private func roundTripLocked(method: String, params: [String: JSONValue]) throws -> Data {
        guard let stdinHandle, let stdoutHandle else {
            throw ServeIOError.processDied(formattedDeathMessage(prefix: "Engine pipes are closed"))
        }

        let reqID = nextRequestID
        nextRequestID += 1

        let request = JSONRPCRequest(
            id: reqID,
            method: method,
            params: params.isEmpty ? nil : params
        )
        var lineData = try JSONEncoder().encode(request)
        lineData.append(0x0A)

        do {
            try stdinHandle.write(contentsOf: lineData)
        } catch {
            throw ServeIOError.processDied(formattedDeathMessage(prefix: "Write failed: \(error.localizedDescription)"))
        }

        while true {
            if let nlIdx = stdoutBuffer.firstIndex(of: 0x0A) {
                let line = stdoutBuffer[stdoutBuffer.startIndex..<nlIdx]
                let nextStart = stdoutBuffer.index(after: nlIdx)
                stdoutBuffer.removeSubrange(stdoutBuffer.startIndex..<nextStart)
                if line.isEmpty {
                    continue
                }
                return Data(line)
            }

            let chunk = stdoutHandle.availableData
            if chunk.isEmpty {
                throw ServeIOError.processDied(formattedDeathMessage(prefix: "Engine worker closed stdout unexpectedly"))
            }
            stdoutBuffer.append(chunk)
        }
    }

    private func decodeEnvelope<T: Decodable>(_ rawLine: Data) throws -> T {
        let decoder = JSONDecoder()
        let envelope: JSONRPCEnvelope<T>
        do {
            envelope = try decoder.decode(JSONRPCEnvelope<T>.self, from: rawLine)
        } catch {
            let rawText = String(data: rawLine, encoding: .utf8) ?? "<binary>"
            throw EngineError.invalidJSON(rawText)
        }
        if let err = envelope.error {
            throw EngineError.executionFailed(err.message)
        }
        guard let result = envelope.result else {
            let rawText = String(data: rawLine, encoding: .utf8) ?? "<binary>"
            throw EngineError.invalidJSON(rawText)
        }
        return result
    }

    private func shutdownLocked() {
        guard let proc = process else {
            teardownLocked()
            return
        }

        if proc.isRunning, let stdinHandle {
            let req = JSONRPCRequest(id: 0, method: "shutdown", params: nil)
            if var data = try? JSONEncoder().encode(req) {
                data.append(0x0A)
                try? stdinHandle.write(contentsOf: data)
            }
            try? stdinHandle.close()
            self.stdinHandle = nil

            let deadline = Date().addingTimeInterval(0.5)
            while proc.isRunning && Date() < deadline {
                usleep(20_000)
            }
        }

        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(0.5)
            while proc.isRunning && Date() < deadline {
                usleep(20_000)
            }
        }

        teardownLocked()
    }

    private func teardownLocked() {
        stderrHandle?.readabilityHandler = nil
        try? stdinHandle?.close()
        try? stdoutHandle?.close()
        try? stderrHandle?.close()

        if let proc = process, proc.isRunning {
            proc.terminate()
        }

        stdinHandle = nil
        stdoutHandle = nil
        stderrHandle = nil
        process = nil
        stdoutBuffer.removeAll(keepingCapacity: false)
    }

    private func appendStderrTail(_ chunk: Data) {
        stderrLock.lock()
        stderrTail.append(chunk)
        if stderrTail.count > maxStderrBytes {
            stderrTail.removeFirst(stderrTail.count - maxStderrBytes)
        }
        stderrLock.unlock()
    }

    private func clearStderrTail() {
        stderrLock.lock()
        stderrTail.removeAll(keepingCapacity: true)
        stderrLock.unlock()
    }

    private func formattedDeathMessage(prefix: String) -> String {
        stderrLock.lock()
        let text = String(data: stderrTail, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        stderrLock.unlock()
        if text.isEmpty {
            return prefix
        }
        return "\(prefix) — \(text)"
    }
}

actor EngineBridge {
    static let shared = EngineBridge()

    let repoRoot: URL
    private let session: ServeSession

    init(repoRoot: URL? = nil) {
        let resolvedRoot = repoRoot ?? Self.locateRepoRoot()
        self.repoRoot = resolvedRoot
        self.session = ServeSession(repoRoot: resolvedRoot)
    }

    private static func locateRepoRoot() -> URL {
        let fm = FileManager.default
        // Walk up from current directory and executable path to find pyproject.toml
        let startCandidates: [URL] = [
            URL(fileURLWithPath: fm.currentDirectoryPath),
            Bundle.main.bundleURL,
            URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        ]
        for start in startCandidates {
            var cursor = start
            for _ in 0..<8 {
                let check = cursor.appendingPathComponent("pyproject.toml")
                if fm.fileExists(atPath: check.path) {
                    return cursor
                }
                let parent = cursor.deletingLastPathComponent()
                if parent.path == cursor.path { break }
                cursor = parent
            }
        }
        return URL(fileURLWithPath: fm.currentDirectoryPath)
    }

    func shutdown() async {
        await session.shutdown()
    }

    nonisolated func shutdownSync() {
        session.shutdownSync()
    }

    func listMaps(steamDir: URL?) async throws -> [DiscoveredMapItem] {
        var params: [String: JSONValue] = [:]
        if let dir = steamDir {
            params["steam_dir"] = .string(dir.path)
        }
        return try await session.send(method: "list", params: params)
    }

    func renderPreview(
        map: DiscoveredMapItem,
        style: RenderStyleOption,
        players: Int,
        size: MapSizeOption,
        seed: Int,
        showTitle: Bool,
        showResources: Bool,
        showBadges: Bool,
        useGameAssets: Bool,
        steamDir: URL?,
        outputURL: URL
    ) async throws -> RenderResultPayload {
        let width = style == .infographic ? 1920 : 1600
        let height = style == .infographic ? 1080 : 1040
        var params: [String: JSONValue] = [
            "map": .string(map.path),
            "style": .string(style.rawValue),
            "players": .int(players),
            "size": .string(size.rawValue),
            "seed": .int(seed),
            "width": .int(width),
            "height": .int(height),
            "output": .string(outputURL.path),
            "show_title": .bool(showTitle),
            "show_resources": .bool(showResources),
            "show_badges": .bool(showBadges),
            "use_game_assets": .bool(useGameAssets),
        ]
        if let dir = steamDir {
            params["steam_dir"] = .string(dir.path)
        }
        return try await session.send(method: "render", params: params)
    }

    func export3D(
        map: DiscoveredMapItem,
        players: Int,
        size: MapSizeOption,
        seed: Int,
        format: String = "usdz",
        showResources: Bool,
        steamDir: URL?,
        outputURL: URL
    ) async throws -> Export3DResultPayload {
        var params: [String: JSONValue] = [
            "map": .string(map.path),
            "format": .string(format),
            "players": .int(players),
            "size": .string(size.rawValue),
            "seed": .int(seed),
            "output": .string(outputURL.path),
            "show_resources": .bool(showResources),
        ]
        if let dir = steamDir {
            params["steam_dir"] = .string(dir.path)
        }
        return try await session.send(method: "export3d", params: params)
    }

    func fetchMapInfo(
        map: DiscoveredMapItem,
        players: Int,
        size: MapSizeOption,
        seed: Int,
        steamDir: URL?
    ) async throws -> MapIntelPayload {
        var params: [String: JSONValue] = [
            "map": .string(map.path),
            "players": .int(players),
            "size": .string(size.rawValue),
            "seed": .int(seed),
        ]
        if let dir = steamDir {
            params["steam_dir"] = .string(dir.path)
        }
        return try await session.send(method: "info", params: params)
    }
}
