import SwiftUI

struct MapInspectorView: View {
    let intel: MapIntelPayload?
    let isLoading: Bool

    private func archetypeColor(_ archetype: String) -> Color {
        switch archetype {
        case "Open": return .green
        case "Closed": return .orange
        case "Hybrid": return .teal
        case "Water": return .blue
        case "Nomad": return .purple
        case "Wildcard": return .pink
        default: return .secondary
        }
    }

    var body: some View {
        Group {
            if let intel {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        headerSection(intel)
                        Divider()
                        terrainAndResourcesSection(intel)
                        Divider()
                        civsSection(intel)
                        Divider()
                        tipsSection(intel)
                    }
                    .padding(16)
                }
            } else if isLoading {
                VStack(spacing: 10) {
                    ProgressView()
                    Text("Analyzing map intel…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ContentUnavailableView(
                    "Map Inspector",
                    systemImage: "doc.text.magnifyingglass",
                    description: Text("Select a map to inspect terrain stats, civ picks, and strategy tips.")
                )
            }
        }
        .background(.background)
    }

    @ViewBuilder
    private func headerSection(_ intel: MapIntelPayload) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                let color = archetypeColor(intel.archetype)
                Text(intel.archetype.uppercased())
                    .font(.caption2.weight(.bold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .foregroundStyle(color)
                    .background(color.opacity(0.16), in: Capsule())

                Text(intel.isFallback ? "Auto-Analyzed" : "Curated Intel")
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .foregroundStyle(intel.isFallback ? .cyan : .yellow)
                    .background((intel.isFallback ? Color.cyan : Color.yellow).opacity(0.14), in: Capsule())

                Spacer()
            }

            Text(intel.name)
                .font(.title2.bold())

            Text(intel.modeLabel)
                .font(.caption)
                .foregroundStyle(.secondary)

            if !intel.tags.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(intel.tags, id: \.self) { tag in
                            Text(tag)
                                .font(.caption2)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(.quaternary, in: RoundedRectangle(cornerRadius: 5))
                        }
                    }
                }
            }

            Text(intel.summary)
                .font(.callout)
                .foregroundStyle(.primary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private func terrainAndResourcesSection(_ intel: MapIntelPayload) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Terrain & Resources", systemImage: "chart.bar.xaxis")
                .font(.headline)

            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                statCard("Water", "\(String(format: "%.1f", intel.stats.waterPct))%", dot: .blue)
                statCard("Forest", "\(String(format: "%.1f", intel.stats.forestPct))%", dot: .green)
                statCard("Gold Nodes", "\(intel.resources.gold)", dot: .yellow)
                statCard("Stone Nodes", "\(intel.resources.stone)", dot: .gray)
                statCard("Berries / Hunt", "\(intel.resources.forage) / \(intel.resources.huntHerd)", dot: .red)
                statCard("Relics / Elev", "\(intel.resources.relics) / \(String(format: "%.1f", intel.stats.maxElevation))", dot: .orange)
            }

            if !intel.resourceProfile.notes.isEmpty {
                Text(intel.resourceProfile.notes)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func statCard(_ title: String, _ value: String, dot: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                Circle()
                    .fill(dot)
                    .frame(width: 6, height: 6)
                Text(title)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            Text(value)
                .font(.subheadline.weight(.semibold))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8))
    }

    @ViewBuilder
    private func civsSection(_ intel: MapIntelPayload) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Suggested Civilizations", systemImage: "crown")
                .font(.headline)

            ForEach(intel.suggestedCivs) { pick in
                VStack(alignment: .leading, spacing: 4) {
                    Text(pick.civ)
                        .font(.caption.weight(.bold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .foregroundStyle(.yellow)
                        .background(Color.yellow.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                    Text(pick.reason)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
                .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 8))
            }
        }
    }

    @ViewBuilder
    private func tipsSection(_ intel: MapIntelPayload) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Strategy Tips", systemImage: "lightbulb")
                .font(.headline)

            ForEach(Array(intel.strategyTips.enumerated()), id: \.offset) { _, tip in
                HStack(alignment: .top, spacing: 7) {
                    Circle()
                        .fill(Color.yellow.opacity(0.85))
                        .frame(width: 5, height: 5)
                        .padding(.top, 5)
                    Text(tip)
                        .font(.caption)
                        .foregroundStyle(.primary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}
