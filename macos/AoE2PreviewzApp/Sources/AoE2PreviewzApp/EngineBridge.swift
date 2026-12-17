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
            return "Unexpected CLI output: \(detail)"
        }
    }
}

struct EngineBridge: Sendable {
    let repoRoot: URL

    init(repoRoot: URL? = nil) {
        if let explicit = repoRoot {
            self.repoRoot = explicit
        } else {
            self.repoRoot = Self.locateRepoRoot()
        }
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

    private func resolveExecutableAndArgs(subcommandArgs: [String]) throws -> (URL, [String]) {
        let fm = FileManager.default
        let venvBin = repoRoot.appendingPathComponent(".venv/bin/aoe2previewz")
        if fm.isExecutableFile(atPath: venvBin.path) {
            return (venvBin, subcommandArgs)
        }
        let uvPaths = ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
        for uv in uvPaths where fm.isExecutableFile(atPath: uv) {
            return (URL(fileURLWithPath: uv), ["run", "aoe2previewz"] + subcommandArgs)
        }
        throw EngineError.cliNotFound
    }

    private func runCLI(_ args: [String]) async throws -> Data {
        let (executable, fullArgs) = try resolveExecutableAndArgs(subcommandArgs: args)
        let workingDir = repoRoot

        return try await Task.detached(priority: .userInitiated) {
            let process = Process()
            process.executableURL = executable
            process.arguments = fullArgs
            process.currentDirectoryURL = workingDir

            let outPipe = Pipe()
            let errPipe = Pipe()
            process.standardOutput = outPipe
            process.standardError = errPipe

            try process.run()
            let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()

            if process.terminationStatus != 0 {
                let errText = String(data: errData, encoding: .utf8) ?? "Exit code \(process.terminationStatus)"
                throw EngineError.executionFailed(errText.trimmingCharacters(in: .whitespacesAndNewlines))
            }
            return outData
        }.value
    }

    func listMaps(steamDir: URL?) async throws -> [DiscoveredMapItem] {
        var args = ["list", "--json"]
        if let dir = steamDir {
            args += ["--steam-dir", dir.path]
        }
        let data = try await runCLI(args)
        do {
            return try JSONDecoder().decode([DiscoveredMapItem].self, from: data)
        } catch {
            let raw = String(data: data, encoding: .utf8) ?? ""
            throw EngineError.invalidJSON(raw)
        }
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
        let widthArg = style == .infographic ? "1920" : "1600"
        let heightArg = style == .infographic ? "1080" : "1040"
        var args = [
            "render", map.path,
            "--style", style.rawValue,
            "--players", String(players),
            "--size", size.rawValue,
            "--seed", String(seed),
            "--width", widthArg,
            "--height", heightArg,
            "--output", outputURL.path,
            showTitle ? "--title" : "--no-title",
            showResources ? "--resources" : "--no-resources",
            showBadges ? "--badges" : "--no-badges",
            "--json"
        ]
        if useGameAssets {
            args.append("--use-game-assets")
        }
        if let dir = steamDir {
            args += ["--steam-dir", dir.path]
        }
        let data = try await runCLI(args)
        do {
            return try JSONDecoder().decode(RenderResultPayload.self, from: data)
        } catch {
            let raw = String(data: data, encoding: .utf8) ?? ""
            throw EngineError.invalidJSON(raw)
        }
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
        var args = [
            "export3d", map.path,
            "--format", format,
            "--players", String(players),
            "--size", size.rawValue,
            "--seed", String(seed),
            "--output", outputURL.path,
            showResources ? "--resources" : "--no-resources",
            "--json"
        ]
        if let dir = steamDir {
            args += ["--steam-dir", dir.path]
        }
        let data = try await runCLI(args)
        do {
            return try JSONDecoder().decode(Export3DResultPayload.self, from: data)
        } catch {
            let raw = String(data: data, encoding: .utf8) ?? ""
            throw EngineError.invalidJSON(raw)
        }
    }

    func fetchMapInfo(
        map: DiscoveredMapItem,
        players: Int,
        size: MapSizeOption,
        seed: Int,
        steamDir: URL?
    ) async throws -> MapIntelPayload {
        var args = [
            "info", map.path,
            "--players", String(players),
            "--size", size.rawValue,
            "--seed", String(seed),
            "--json"
        ]
        if let dir = steamDir {
            args += ["--steam-dir", dir.path]
        }
        let data = try await runCLI(args)
        do {
            return try JSONDecoder().decode(MapIntelPayload.self, from: data)
        } catch {
            let raw = String(data: data, encoding: .utf8) ?? ""
            throw EngineError.invalidJSON(raw)
        }
    }
}
