import AppKit
import ModelIO
import QuartzCore
import SceneKit
import SceneKit.ModelIO
import SwiftUI

@MainActor
final class Diorama3DController: ObservableObject {
    fileprivate weak var scnView: SCNView?
    fileprivate weak var cameraNode: SCNNode?

    func applyPreset(_ preset: CameraPreset3D, animated: Bool = true) {
        guard let cameraNode else { return }

        let targetPos: SCNVector3
        let lookAt: SCNVector3
        let fov: CGFloat

        switch preset {
        case .isometric:
            targetPos = SCNVector3(9.8, 8.8, 9.8)
            lookAt = SCNVector3(0.0, -0.15, 0.0)
            fov = 38.0
        case .topDown:
            targetPos = SCNVector3(0.0, 15.2, 0.02)
            lookAt = SCNVector3(0.0, 0.0, 0.0)
            fov = 42.0
        case .heroLow:
            targetPos = SCNVector3(8.6, 3.2, 8.4)
            lookAt = SCNVector3(0.0, 0.2, 0.0)
            fov = 36.0
        }

        if animated {
            SCNTransaction.begin()
            SCNTransaction.animationDuration = 0.55
            SCNTransaction.animationTimingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        }

        cameraNode.position = targetPos
        cameraNode.look(at: lookAt)
        cameraNode.camera?.fieldOfView = fov

        if let view = scnView {
            view.pointOfView = cameraNode
            view.defaultCameraController.target = lookAt
        }

        if animated {
            SCNTransaction.commit()
        }
    }

    func captureSnapshot() -> NSImage? {
        scnView?.snapshot()
    }
}

struct Diorama3DView: NSViewRepresentable {
    let sceneURL: URL?
    let cameraPreset: CameraPreset3D
    @ObservedObject var controller: Diorama3DController

    final class Coordinator {
        var loadedURL: URL?
        var lastPreset: CameraPreset3D?
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeNSView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = NSColor(red: 0.10, green: 0.12, blue: 0.15, alpha: 1.0)
        view.allowsCameraControl = true
        view.autoenablesDefaultLighting = false
        view.antialiasingMode = .multisampling4X
        view.rendersContinuously = false
        view.preferredFramesPerSecond = 60

        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.inertiaEnabled = true
        view.defaultCameraController.maximumVerticalAngle = 88
        view.defaultCameraController.minimumVerticalAngle = 4

        controller.scnView = view
        return view
    }

    func updateNSView(_ view: SCNView, context: Context) {
        controller.scnView = view

        if context.coordinator.loadedURL != sceneURL {
            context.coordinator.loadedURL = sceneURL
            context.coordinator.lastPreset = cameraPreset
            if let url = sceneURL {
                let (scene, camNode) = Self.buildScene(from: url)
                view.scene = scene
                view.pointOfView = camNode
                controller.cameraNode = camNode
                controller.applyPreset(cameraPreset, animated: false)
            } else {
                view.scene = nil
                controller.cameraNode = nil
            }
        } else if context.coordinator.lastPreset != cameraPreset {
            context.coordinator.lastPreset = cameraPreset
            controller.applyPreset(cameraPreset, animated: true)
        }
    }

    private static func buildScene(from url: URL) -> (SCNScene, SCNNode) {
        let asset = MDLAsset(url: url)
        asset.loadTextures()
        let scene = SCNScene(mdlAsset: asset)
        scene.background.contents = NSColor(red: 0.10, green: 0.12, blue: 0.15, alpha: 1.0)

        // Fix ModelIO USD primvar vertex-color import (ModelIO leaves diffuse.contents = 0)
        // and configure translucent water over the recessed seabed.
        scene.rootNode.enumerateChildNodes { node, _ in
            guard let geom = node.geometry else { return }
            let hasVertexColor = !geom.sources(for: .color).isEmpty
            for mat in geom.materials {
                if hasVertexColor {
                    mat.diffuse.contents = NSColor.white
                }
                if node.name == "Water" {
                    mat.transparency = 0.72
                    mat.isDoubleSided = true
                    mat.writesToDepthBuffer = false
                    mat.roughness.contents = 0.14
                    mat.metalness.contents = 0.08
                } else if node.name == "MetallicProps" {
                    mat.roughness.contents = 0.30
                    mat.metalness.contents = 0.72
                } else {
                    mat.roughness.contents = 0.85
                    mat.metalness.contents = 0.0
                }
            }
            if node.name == "Water" {
                node.renderingOrder = 10
            } else {
                node.castsShadow = true
            }
        }

        // Studio camera
        let camera = SCNCamera()
        camera.fieldOfView = 38
        camera.zNear = 0.1
        camera.zFar = 120.0
        let cameraNode = SCNNode()
        cameraNode.name = "MainCamera"
        cameraNode.camera = camera
        cameraNode.position = SCNVector3(9.8, 8.8, 9.8)
        cameraNode.look(at: SCNVector3(0, -0.15, 0))
        scene.rootNode.addChildNode(cameraNode)

        // 1. Warm NW sunlit directional key light with forward soft shadow map (avoids deferred shadow acne)
        let keyLight = SCNLight()
        keyLight.type = .directional
        keyLight.color = NSColor(red: 1.0, green: 0.96, blue: 0.88, alpha: 1.0)
        keyLight.intensity = 1050
        keyLight.castsShadow = true
        keyLight.shadowMode = .forward
        keyLight.shadowBias = 1.5
        keyLight.shadowColor = NSColor(red: 0.08, green: 0.10, blue: 0.16, alpha: 0.42)
        keyLight.shadowSampleCount = 8
        keyLight.shadowRadius = 2.5
        keyLight.shadowMapSize = CGSize(width: 2048, height: 2048)
        keyLight.orthographicScale = 9.0
        keyLight.zNear = 1.0
        keyLight.zFar = 40.0
        let keyNode = SCNNode()
        keyNode.light = keyLight
        keyNode.position = SCNVector3(-10, 14, -8)
        keyNode.look(at: SCNVector3(0, 0, 0))
        scene.rootNode.addChildNode(keyNode)

        // 2. Cool sky fill light from opposite side
        let fillLight = SCNLight()
        fillLight.type = .directional
        fillLight.color = NSColor(red: 0.72, green: 0.82, blue: 1.0, alpha: 1.0)
        fillLight.intensity = 340
        let fillNode = SCNNode()
        fillNode.light = fillLight
        fillNode.position = SCNVector3(10, 8, 10)
        fillNode.look(at: SCNVector3(0, 0, 0))
        scene.rootNode.addChildNode(fillNode)

        // 3. Soft ambient studio light
        let ambientLight = SCNLight()
        ambientLight.type = .ambient
        ambientLight.color = NSColor(red: 0.82, green: 0.85, blue: 0.90, alpha: 1.0)
        ambientLight.intensity = 320
        let ambientNode = SCNNode()
        ambientNode.light = ambientLight
        scene.rootNode.addChildNode(ambientNode)

        return (scene, cameraNode)
    }
}
