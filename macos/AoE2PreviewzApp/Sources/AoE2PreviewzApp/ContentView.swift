import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
final class PreviewViewModel: ObservableObject {
    @Published var maps: [DiscoveredMapItem] = []
    @Published var selectedMap: DiscoveredMapItem?
    @Published var searchText: String = ""
    @Published var categoryFilter: String = "all"

    @Published var style: RenderStyleOption = .diorama
    @Published var players: Int = 4
    @Published var mapSize: MapSizeOption = .medium
    @Published var seed: Int = 42
    @Published var showTitle: Bool = true
    @Published var showResources: Bool = true
    @Published var showBadges: Bool = true
    @Published var useGameAssets: Bool = false

    @Published var steamDir: URL?
    @Published var previewImage: NSImage?
    @Published var lastResult: RenderResultPayload?
    @Published var scene3DURL: URL?
    @Published var last3DResult: Export3DResultPayload?
    @Published var cameraPreset: CameraPreset3D = .isometric
    @Published var isRendering: Bool = false
    @Published var errorMessage: String?
    @Published var mapIntel: MapIntelPayload?
    @Published var isLoadingIntel: Bool = false
    @Published var showInspector: Bool = true

    let diorama3DController = Diorama3DController()

    private let bridge = EngineBridge.shared
    private var renderTask: Task<Void, Never>?
    private var intelTask: Task<Void, Never>?

    var filteredMaps: [DiscoveredMapItem] {
        maps.filter { item in
            let matchesCat = categoryFilter == "all" || item.category == categoryFilter
            let matchesSearch = searchText.isEmpty || item.name.localizedCaseInsensitiveContains(searchText)
            return matchesCat && matchesSearch
        }
    }

    func loadMaps() async {
        errorMessage = nil
        do {
            let found = try await bridge.listMaps(steamDir: steamDir)
            self.maps = found
            if selectedMap == nil || !found.contains(where: { $0.id == selectedMap?.id }) {
                self.selectedMap = found.first
            }
            triggerRender()
            triggerIntelFetch()
        } catch {
            self.errorMessage = error.localizedDescription
        }
    }

    func rerollSeed() {
        seed = Int.random(in: 1...999_999)
        triggerRender()
        triggerIntelFetch()
    }

    func triggerIntelFetch() {
        guard let map = selectedMap else { return }
        intelTask?.cancel()
        intelTask = Task {
            isLoadingIntel = true
            do {
                let info = try await bridge.fetchMapInfo(
                    map: map,
                    players: players,
                    size: mapSize,
                    seed: seed,
                    steamDir: steamDir
                )
                if !Task.isCancelled {
                    self.mapIntel = info
                }
            } catch is CancellationError {
                // Superseded by a newer request; keep UI quiet.
            } catch {
                // Keep existing render flow non-blocking if optional intel fails
            }
            isLoadingIntel = false
        }
    }

    func triggerRender() {
        guard let map = selectedMap else { return }
        renderTask?.cancel()
        renderTask = Task {
            isRendering = true
            errorMessage = nil
            do {
                if style.is3D {
                    let tmpUSDZ = FileManager.default.temporaryDirectory
                        .appendingPathComponent("aoe2previewz_\(map.id)_\(mapSize.rawValue)_p\(players)_s\(seed)_r\(showResources ? 1 : 0).usdz")
                    let payload = try await bridge.export3D(
                        map: map,
                        players: players,
                        size: mapSize,
                        seed: seed,
                        format: "usdz",
                        showResources: showResources,
                        steamDir: steamDir,
                        outputURL: tmpUSDZ
                    )
                    if Task.isCancelled { return }
                    self.last3DResult = payload
                    self.scene3DURL = URL(fileURLWithPath: payload.output)
                } else {
                    let tmpFile = FileManager.default.temporaryDirectory
                        .appendingPathComponent("aoe2previewz_\(map.id)_\(style.rawValue)_\(seed)_g\(useGameAssets ? 1 : 0).png")
                    let payload = try await bridge.renderPreview(
                        map: map,
                        style: style,
                        players: players,
                        size: mapSize,
                        seed: seed,
                        showTitle: showTitle,
                        showResources: showResources,
                        showBadges: showBadges,
                        useGameAssets: useGameAssets,
                        steamDir: steamDir,
                        outputURL: tmpFile
                    )
                    if Task.isCancelled { return }
                    self.lastResult = payload
                    self.previewImage = NSImage(contentsOfFile: payload.output)
                }
            } catch is CancellationError {
                // Superseded by a newer render request.
            } catch {
                if !Task.isCancelled {
                    self.errorMessage = error.localizedDescription
                }
            }
            isRendering = false
        }
    }

    func chooseSteamFolder() {
        let panel = NSOpenPanel()
        panel.title = "Select AoE2:DE Install or Random Map Scripts Folder"
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            self.steamDir = url
            Task { await loadMaps() }
        }
    }

    func exportPNG() {
        if style.is3D {
            guard let snapshot = diorama3DController.captureSnapshot(),
                  let tiff = snapshot.tiffRepresentation,
                  let bitmap = NSBitmapImageRep(data: tiff),
                  let pngData = bitmap.representation(using: .png, properties: [:]) else {
                errorMessage = "Could not capture 3D viewport snapshot."
                return
            }
            let mapSlug = last3DResult?.mapId ?? selectedMap?.id ?? "diorama"
            let panel = NSSavePanel()
            panel.title = "Save 3D Diorama Snapshot"
            panel.allowedContentTypes = [.png]
            panel.nameFieldStringValue = "\(mapSlug)_3d_seed\(seed).png"
            if panel.runModal() == .OK, let dest = panel.url {
                do {
                    try pngData.write(to: dest)
                } catch {
                    errorMessage = "Snapshot export failed: \(error.localizedDescription)"
                }
            }
            return
        }

        guard let result = lastResult else { return }
        let panel = NSSavePanel()
        panel.title = "Export High-Resolution Map Preview"
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "\(result.mapId)_\(result.style)_seed\(seed).png"
        if panel.runModal() == .OK, let dest = panel.url {
            let src = URL(fileURLWithPath: result.output)
            try? FileManager.default.removeItem(at: dest)
            do {
                try FileManager.default.copyItem(at: src, to: dest)
            } catch {
                errorMessage = "Export failed: \(error.localizedDescription)"
            }
        }
    }

    func export3DModel(format: String) {
        guard let map = selectedMap else { return }
        let panel = NSSavePanel()
        panel.title = "Export 3D Diorama Mesh (\(format.uppercased()))"
        panel.nameFieldStringValue = "\(map.id)_seed\(seed).\(format)"
        if panel.runModal() == .OK, let dest = panel.url {
            Task {
                isRendering = true
                errorMessage = nil
                do {
                    _ = try await bridge.export3D(
                        map: map,
                        players: players,
                        size: mapSize,
                        seed: seed,
                        format: format,
                        showResources: showResources,
                        steamDir: steamDir,
                        outputURL: dest
                    )
                } catch {
                    errorMessage = "3D export failed: \(error.localizedDescription)"
                }
                isRendering = false
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var vm = PreviewViewModel()

    var body: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            detailStage
        }
        .navigationTitle("AoE2Previewz")
        .toolbar {
            ToolbarItemGroup(placement: .principal) {
                Picker("Style", selection: $vm.style) {
                    ForEach(RenderStyleOption.allCases) { opt in
                        Label(opt.label, systemImage: opt.systemImage).tag(opt)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 440)
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    vm.rerollSeed()
                } label: {
                    Label("Reroll Seed", systemImage: "dice")
                }
                .help("Generate a new random map seed")

                if vm.style.is3D {
                    Menu {
                        Button("Export USDZ (Quick Look / AR)…") {
                            vm.export3DModel(format: "usdz")
                        }
                        Button("Export glTF (.glb for Blender)…") {
                            vm.export3DModel(format: "glb")
                        }
                    } label: {
                        Label("Export 3D", systemImage: "cube.transparent")
                    }
                    .disabled(vm.scene3DURL == nil)
                }

                Button {
                    vm.exportPNG()
                } label: {
                    Label(vm.style.is3D ? "Snapshot PNG" : "Export PNG", systemImage: "square.and.arrow.up")
                }
                .disabled(vm.style.is3D ? vm.scene3DURL == nil : vm.lastResult == nil)

                Button {
                    vm.showInspector.toggle()
                } label: {
                    Label("Inspector", systemImage: "sidebar.right")
                }
                .help("Toggle Map Intelligence Inspector")
            }
        }
        .inspector(isPresented: $vm.showInspector) {
            MapInspectorView(intel: vm.mapIntel, isLoading: vm.isLoadingIntel)
                .inspectorColumnWidth(min: 270, ideal: 320, max: 400)
        }
        .task {
            await vm.loadMaps()
        }
        .onChange(of: vm.selectedMap) { _, _ in
            vm.triggerRender()
            vm.triggerIntelFetch()
        }
        .onChange(of: vm.style) { _, _ in vm.triggerRender() }
        .onChange(of: vm.players) { _, _ in
            vm.triggerRender()
            vm.triggerIntelFetch()
        }
        .onChange(of: vm.mapSize) { _, _ in
            vm.triggerRender()
            vm.triggerIntelFetch()
        }
        .onChange(of: vm.showTitle) { _, _ in vm.triggerRender() }
        .onChange(of: vm.showResources) { _, _ in vm.triggerRender() }
        .onChange(of: vm.showBadges) { _, _ in vm.triggerRender() }
        .onChange(of: vm.useGameAssets) { _, _ in vm.triggerRender() }
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            Picker("Category", selection: $vm.categoryFilter) {
                Text("All").tag("all")
                Text("Official").tag("official")
                Text("Real World").tag("real_world")
                Text("Special").tag("special")
            }
            .pickerStyle(.segmented)
            .padding([.horizontal, .top], 10)
            .padding(.bottom, 6)

            List(vm.filteredMaps, selection: $vm.selectedMap) { item in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.name)
                            .font(.headline)
                        Text(item.source)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Text(item.category.replacingOccurrences(of: "_", with: " "))
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(.quaternary, in: Capsule())
                }
                .tag(item)
            }
            .searchable(text: $vm.searchText, placement: .sidebar, prompt: "Filter maps")

            Divider()

            HStack(spacing: 8) {
                Button {
                    vm.chooseSteamFolder()
                } label: {
                    Label("Steam Folder…", systemImage: "folder")
                        .font(.caption)
                }
                .buttonStyle(.bordered)

                Spacer()

                Button {
                    Task { await vm.loadMaps() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .help("Rescan AoE2:DE maps")
            }
            .padding(10)
        }
        .navigationSplitViewColumnWidth(min: 220, ideal: 260, max: 340)
    }

    private var detailStage: some View {
        VStack(spacing: 0) {
            // Quick configuration bar
            HStack(spacing: 14) {
                Picker("Players", selection: $vm.players) {
                    ForEach(2...8, id: \.self) { count in
                        Text("\(count) Players").tag(count)
                    }
                }
                .frame(width: 130)

                Picker("Size", selection: $vm.mapSize) {
                    ForEach(MapSizeOption.allCases) { sz in
                        Text(sz.label).tag(sz)
                    }
                }
                .frame(width: 120)

                HStack(spacing: 4) {
                    Text("Seed:")
                        .foregroundStyle(.secondary)
                    TextField("Seed", value: $vm.seed, format: .number)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 82)
                        .onSubmit {
                            vm.triggerRender()
                            vm.triggerIntelFetch()
                        }
                }

                Divider().frame(height: 18)

                Toggle("Title", isOn: $vm.showTitle)
                Toggle("Resources", isOn: $vm.showResources)
                Toggle("Badges", isOn: $vm.showBadges)
                Toggle("Sprites", isOn: $vm.useGameAssets)
                    .disabled(vm.style != .diorama)
                    .help("Overlay local AoE2:DE sprites when available")

                Spacer()
            }
            .font(.subheadline)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.bar)

            Divider()

            // Preview viewport
            ZStack {
                Color(nsColor: .windowBackgroundColor)

                if vm.style.is3D {
                    if vm.scene3DURL != nil {
                        Diorama3DView(
                            sceneURL: vm.scene3DURL,
                            cameraPreset: vm.cameraPreset,
                            controller: vm.diorama3DController
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                        .shadow(color: .black.opacity(0.35), radius: 14, y: 6)
                        .padding(18)
                        .overlay(alignment: .bottom) {
                            HStack(spacing: 10) {
                                ForEach(CameraPreset3D.allCases) { preset in
                                    Button {
                                        vm.cameraPreset = preset
                                        vm.diorama3DController.applyPreset(preset, animated: true)
                                    } label: {
                                        Label(preset.label, systemImage: preset.systemImage)
                                            .font(.caption.weight(.medium))
                                    }
                                    .buttonStyle(.bordered)
                                    .tint(vm.cameraPreset == preset ? .accentColor : .secondary)
                                }
                                Divider().frame(height: 16)
                                Text("Drag to orbit • Scroll to zoom")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 7)
                            .background(.ultraThinMaterial, in: Capsule())
                            .padding(.bottom, 30)
                        }
                    } else if !vm.isRendering {
                        ContentUnavailableView(
                            "Select a Map",
                            systemImage: "rotate.3d",
                            description: Text("Pick a map from the sidebar to explore it in interactive 3D.")
                        )
                    }
                } else if let img = vm.previewImage {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                        .shadow(color: .black.opacity(0.35), radius: 14, y: 6)
                        .padding(18)
                } else if !vm.isRendering {
                    ContentUnavailableView(
                        "Select a Map",
                        systemImage: "map",
                        description: Text("Pick a map from the sidebar to generate a stylized preview.")
                    )
                }

                if vm.isRendering {
                    ProgressView(vm.style.is3D ? "Building 3D diorama…" : "Sculpting preview…")
                        .padding(16)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let err = vm.errorMessage {
                HStack {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.yellow)
                    Text(err)
                        .font(.caption)
                        .lineLimit(2)
                    Spacer()
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 6)
                .background(.red.opacity(0.14))
            }

            if vm.style.is3D, let res3d = vm.last3DResult {
                Divider()
                HStack(spacing: 18) {
                    Text(res3d.name).fontWeight(.semibold)
                    Text("\(res3d.vertices.formatted()) verts")
                    Text("\(res3d.triangles.formatted()) tris")
                    Text("\(res3d.props.formatted()) 3D props")
                    Text("Water \(String(format: "%.1f", res3d.stats.waterPct))%")
                    Spacer()
                    Text("Built in \(String(format: "%.2f", res3d.elapsedSeconds))s")
                        .foregroundStyle(.secondary)
                    if res3d.cacheHit == true {
                        Text("• cached")
                            .foregroundStyle(.green)
                    }
                    if res3d.sceneCacheHit == true {
                        Text("• 3D cached")
                            .foregroundStyle(.green)
                    }
                }
                .font(.caption)
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .background(.bar)
            } else if let res = vm.lastResult {
                Divider()
                HStack(spacing: 18) {
                    Text(res.name).fontWeight(.semibold)
                    Text("Water \(String(format: "%.1f", res.stats.waterPct))%")
                    Text("Forest \(String(format: "%.1f", res.stats.forestPct))%")
                    Text("Peak Elev \(String(format: "%.1f", res.stats.maxElevation))")
                    Text("\(res.stats.objects) objects")
                    Spacer()
                    Text("Rendered in \(String(format: "%.2f", res.elapsedSeconds))s")
                        .foregroundStyle(.secondary)
                    if res.cacheHit == true {
                        Text("• cached")
                            .foregroundStyle(.green)
                    }
                    if res.sceneCacheHit == true {
                        Text("• 3D cached")
                            .foregroundStyle(.green)
                    }
                }
                .font(.caption)
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .background(.bar)
            }
        }
    }
}
