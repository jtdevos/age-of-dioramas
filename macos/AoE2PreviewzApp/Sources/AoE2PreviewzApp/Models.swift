import Foundation

enum RenderStyleOption: String, CaseIterable, Identifiable, Sendable {
    case diorama
    case parchment
    case tactical
    case infographic
    case interactive3D = "interactive_3d"

    var id: String { rawValue }

    var is3D: Bool {
        self == .interactive3D
    }

    var label: String {
        switch self {
        case .diorama: return "Diorama"
        case .parchment: return "Parchment"
        case .tactical: return "Tactical"
        case .infographic: return "Infographic"
        case .interactive3D: return "3D"
        }
    }

    var systemImage: String {
        switch self {
        case .diorama: return "cube.transparent"
        case .parchment: return "map"
        case .tactical: return "scope"
        case .infographic: return "doc.richtext"
        case .interactive3D: return "rotate.3d"
        }
    }
}

enum CameraPreset3D: String, CaseIterable, Identifiable, Sendable {
    case isometric
    case topDown
    case heroLow

    var id: String { rawValue }

    var label: String {
        switch self {
        case .isometric: return "Isometric"
        case .topDown: return "Top-Down"
        case .heroLow: return "Hero Low"
        }
    }

    var systemImage: String {
        switch self {
        case .isometric: return "cube"
        case .topDown: return "square.grid.2x2"
        case .heroLow: return "camera.viewfinder"
        }
    }
}

enum MapSizeOption: String, CaseIterable, Identifiable, Sendable {
    case tiny
    case small
    case medium
    case normal
    case large
    case giant

    var id: String { rawValue }

    var label: String {
        rawValue.capitalized
    }
}

struct DiscoveredMapItem: Identifiable, Codable, Hashable, Sendable {
    let id: String
    let name: String
    let path: String
    let category: String
    let source: String
    let extensionName: String

    enum CodingKeys: String, CodingKey {
        case id, name, path, category, source
        case extensionName = "extension"
    }
}

struct RenderStats: Codable, Equatable, Sendable {
    let waterPct: Double
    let forestPct: Double
    let maxElevation: Double
    let objects: Int
    let cliffs: Int

    enum CodingKeys: String, CodingKey {
        case waterPct = "water_pct"
        case forestPct = "forest_pct"
        case maxElevation = "max_elevation"
        case objects
        case cliffs
    }
}

struct CivPickItem: Codable, Hashable, Identifiable, Sendable {
    var id: String { civ }
    let civ: String
    let reason: String
}

struct ResourceProfileInfo: Codable, Equatable, Sendable {
    let wood: String
    let food: String
    let gold: String
    let stone: String
    let water: String
    let notes: String
}

struct ResourceCountsInfo: Codable, Equatable, Sendable {
    let gold: Int
    let stone: Int
    let forage: Int
    let relics: Int
    let huntHerd: Int
    let fish: Int

    enum CodingKeys: String, CodingKey {
        case gold, stone, forage, relics, fish
        case huntHerd = "hunt_herd"
    }
}

struct MapIntelPayload: Codable, Equatable, Sendable {
    let mapId: String
    let name: String
    let archetype: String
    let tags: [String]
    let summary: String
    let isFallback: Bool
    let modeLabel: String
    let resourceProfile: ResourceProfileInfo
    let suggestedCivs: [CivPickItem]
    let strategyTips: [String]
    let stats: RenderStats
    let resources: ResourceCountsInfo
    let seed: Int?
    let cacheHit: Bool?

    enum CodingKeys: String, CodingKey {
        case mapId = "map_id"
        case name, archetype, tags, summary, stats, resources, seed
        case isFallback = "is_fallback"
        case modeLabel = "mode_label"
        case resourceProfile = "resource_profile"
        case suggestedCivs = "suggested_civs"
        case strategyTips = "strategy_tips"
        case cacheHit = "cache_hit"
    }
}

struct RenderResultPayload: Codable, Sendable {
    let mapId: String
    let name: String
    let style: String
    let output: String
    let width: Int
    let height: Int
    let elapsedSeconds: Double
    let stats: RenderStats
    let warnings: [String]
    let seed: Int?
    let cacheHit: Bool?
    let sceneCacheHit: Bool?

    enum CodingKeys: String, CodingKey {
        case mapId = "map_id"
        case name, style, output, width, height, stats, warnings, seed
        case elapsedSeconds = "elapsed_seconds"
        case cacheHit = "cache_hit"
        case sceneCacheHit = "scene_cache_hit"
    }
}

struct Export3DResultPayload: Codable, Sendable {
    let mapId: String
    let name: String
    let format: String
    let output: String
    let vertices: Int
    let triangles: Int
    let props: Int
    let parts: [String]
    let elapsedSeconds: Double
    let stats: RenderStats
    let warnings: [String]
    let seed: Int?
    let cacheHit: Bool?
    let sceneCacheHit: Bool?

    enum CodingKeys: String, CodingKey {
        case mapId = "map_id"
        case name, format, output, vertices, triangles, props, parts, stats, warnings, seed
        case elapsedSeconds = "elapsed_seconds"
        case cacheHit = "cache_hit"
        case sceneCacheHit = "scene_cache_hit"
    }
}
