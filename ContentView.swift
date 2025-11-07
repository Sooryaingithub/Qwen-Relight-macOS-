// ContentView.swift — simple header, bundle-only model loading

import SwiftUI
#if canImport(PhotosUI)
import PhotosUI
#endif
#if os(iOS)
import UIKit
#endif
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var vm = DiffusionVM()
    @State private var prompt = "relight, cinematic studio lighting, warm golden tones, soft shadows"
    #if canImport(PhotosUI)
    @State private var photoItem: PhotosPickerItem?
    #endif
    @State private var showFileImporter = false

    var body: some View {
        VStack(spacing: 16) {
            header
            workspace
            controls
        }
        .padding()
        .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [.image]) { result in
            if case .success(let url) = result {
                #if os(iOS)
                if let data = try? Data(contentsOf: url), let ui = UIImage(data: data) { vm.inputImage = ui }
                #else
                if let img = NSImage(contentsOf: url) { vm.inputImage = img }
                #endif
            }
        }
    }

    private var header: some View {
        HStack {
            Text("Qwen App").font(.title2).bold()
            Spacer()
            Button("Load Model") { vm.loadModels() }
                .buttonStyle(.borderedProminent)
        }
    }

    private var workspace: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack {
                ZStack {
                    Rectangle().strokeBorder(.gray.opacity(0.4)).frame(height: 260)
                    #if os(iOS)
                    if let img = vm.inputImage {
                        Image(uiImage: img).resizable().scaledToFit().frame(height: 260)
                    } else {
                        Text("Input").foregroundColor(.secondary)
                    }
                    #else
                    if let img = vm.inputImage {
                        Image(nsImage: img).resizable().scaledToFit().frame(height: 260)
                    } else {
                        Text("Input").foregroundColor(.secondary)
                    }
                    #endif
                }
                #if canImport(PhotosUI)
                PhotosPicker(selection: $photoItem, matching: .images) { Text("Pick Photo") }
                    .onChange(of: photoItem) { _ in Task { await loadFromPhotosPicker() } }
                #else
                Button("Pick Photo") { showFileImporter = true }
                #endif
            }

            VStack {
                ZStack {
                    Rectangle().strokeBorder(.gray.opacity(0.4)).frame(height: 260)
                    #if os(iOS)
                    if let img = vm.outputImage {
                        Image(uiImage: img).resizable().scaledToFit().frame(height: 260)
                    } else {
                        Text("Output").foregroundColor(.secondary)
                    }
                    #else
                    if let img = vm.outputImage {
                        Image(nsImage: img).resizable().scaledToFit().frame(height: 260)
                    } else {
                        Text("Output").foregroundColor(.secondary)
                    }
                    #endif
                }
                Button(vm.isRunning ? "Processing…" : "Relight") { vm.generate(prompt: prompt) }
                    .disabled(vm.isRunning || vm.inputImage == nil)
                    .buttonStyle(.borderedProminent)
            }
        }
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            TextField("Prompt", text: $prompt)
                .textFieldStyle(.roundedBorder)
            HStack {
                slider("Steps", value: Binding(get: { Double(vm.steps) }, set: { vm.steps = Int($0) }), range: 4...20)
                slider("Guidance", value: Binding(get: { Double(vm.guidance) }, set: { vm.guidance = Float($0) }), range: 0.5...2.0)
                slider("Strength", value: Binding(get: { Double(vm.strength) }, set: { vm.strength = Float($0) }), range: 0.3...0.9)
            }
        }
    }

    @ViewBuilder
    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>) -> some View {
        VStack(alignment: .leading) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: "%.2f", value.wrappedValue)).monospacedDigit()
            }
            Slider(value: value, in: range)
        }
        .frame(maxWidth: 260)
    }

    #if canImport(PhotosUI)
    @MainActor
    private func loadFromPhotosPicker() async {
        guard let item = photoItem,
              let data = try? await item.loadTransferable(type: Data.self) else { return }
        #if os(iOS)
        if let ui = UIImage(data: data) { vm.inputImage = ui }
        #endif
    }
#endif // canImport(PhotosUI)
}
