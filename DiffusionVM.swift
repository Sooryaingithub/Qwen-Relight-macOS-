// DiffusionVM.swift — bundle-only load, no folder picker, 512×512 RGBA8 preprocess

import Foundation
import Combine
import StableDiffusion
import CoreML

#if canImport(UIKit)
import UIKit
typealias XImage = UIImage
#else
import AppKit
typealias XImage = NSImage
#endif

@MainActor
final class DiffusionVM: ObservableObject {
    @Published var inputImage: XImage?
    @Published var outputImage: XImage?
    @Published var isRunning = false
    @Published var steps: Int = 12
    @Published var guidance: Float = 1.0
    @Published var strength: Float = 0.55

    private var pipeline: StableDiffusionPipeline?

    // MARK: - Public

    func loadModels() {
        do {
            guard let base = Bundle.main.resourceURL?.appendingPathComponent("Models") else {
                throw NSError(domain: "ModelPath", code: 1, userInfo: [NSLocalizedDescriptionKey:"Models folder not found in bundle"])
            }
            try assertModelsExist(at: base)

            let mlcfg = MLModelConfiguration()
            mlcfg.computeUnits = .cpuAndNeuralEngine   // stable footprint on Macs/iOS

            print("🔧 Loading Core ML models from bundle: \(base.path)")
            pipeline = try StableDiffusionPipeline(resourcesAt: base, controlNet: [], configuration: mlcfg)
            print("✅ Pipeline ready")
        } catch {
            print("❌ \(error.localizedDescription)")
        }
    }

    func generate(prompt: String) {
        guard let pipeline,
              let base = inputImage,
              let src = preprocessToRGBA8Square(img: base, size: 512)    // SD1.5-safe input
        else { return }

        isRunning = true
        defer { isRunning = false }

        print("ℹ️ Using image: \(src.width)x\(src.height) RGBA8 sRGB")

        // Guard rails
        let safeSteps = max(1, min(50, steps))
        let safeGuidance = max(0.5, min(12.0, guidance))
        let safeStrength = max(0.0, min(0.99, strength))

        do {
            // --- FIX 1: Initialized with the prompt variable ---
            var cfg = StableDiffusionPipeline.Configuration(prompt: prompt)
            // cfg.prompt = prompt // This is now redundant
            cfg.stepCount = safeSteps
            cfg.guidanceScale = safeGuidance
            cfg.disableSafety = true
            cfg.seed = UInt32.random(in: 0...UInt32.max)
            cfg.startingImage = src
            cfg.strength = safeStrength

            let images = try pipeline.generateImages(configuration: cfg) // returns [CGImage?]
            
            // --- FIX 2: Correctly unwrap the double optional (CGImage??) ---
            if let firstOptional = images.first, let firstImage = firstOptional {
                #if canImport(UIKit)
                outputImage = UIImage(cgImage: firstImage)
                #else
                outputImage = NSImage(cgImage: firstImage, size: .zero)
                #endif
            }
        } catch {
            print("❌ Generation failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Validation

    private func assertModelsExist(at dir: URL) throws {
        let fm = FileManager.default
        let needDirs = ["TextEncoder.mlmodelc","Unet.mlmodelc","VAEEncoder.mlmodelc","VAEDecoder.mlmodelc"]
        let needFiles = ["merges.txt","vocab.json"]
        let missingDirs = needDirs.filter { !fm.fileExists(atPath: dir.appendingPathComponent($0).path) }
        let missingFiles = needFiles.filter { !fm.fileExists(atPath: dir.appendingPathComponent($0).path) }
        guard missingDirs.isEmpty && missingFiles.isEmpty else {
            throw NSError(domain: "ModelPath", code: 2, userInfo: [NSLocalizedDescriptionKey:
                "Missing in bundle/Models: \((missingDirs + missingFiles).joined(separator: ", "))"])
        }
    }

    // MARK: - Image preprocess: force 512×512 RGBA8 sRGB (encoder-safe)

    private func preprocessToRGBA8Square(img: XImage, size: Int) -> CGImage? {
        let srcCG: CGImage?
        #if canImport(UIKit)
        srcCG = img.cgImage
        #else
        var rect = CGRect(origin: .zero, size: img.size)
        srcCG = img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
        #endif
        guard let src = srcCG else { return nil }

        let targetW = size, targetH = size

        // Aspect-fit into square canvas then output exactly size×size in sRGB RGBA8
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        
        // --- NOTE: Using RGBA8 (byteOrder32Big + premultipliedLast) ---
        // This is generally more compatible than BGRA (byteOrder32Little + premultipliedFirst)
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))
        
        guard let ctx = CGContext(data: nil,
                                  width: targetW,
                                  height: targetH,
                                  bitsPerComponent: 8,
                                  bytesPerRow: 0,
                                  space: cs,
                                  bitmapInfo: bitmapInfo.rawValue) else { return nil }

        let scale = min(CGFloat(targetW)/CGFloat(src.width), CGFloat(targetH)/CGFloat(src.height))
        let drawW = Int(round(CGFloat(src.width) * scale))
        let drawH = Int(round(CGFloat(src.height) * scale))
        let offX = (targetW - drawW) / 2
        let offY = (targetH - drawH) / 2

        ctx.interpolationQuality = .high
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: targetW, height: targetH))
        ctx.draw(src, in: CGRect(x: offX, y: offY, width: drawW, height: drawH))

        return ctx.makeImage()
    }
}
