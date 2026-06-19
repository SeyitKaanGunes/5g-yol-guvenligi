import Foundation
import Vision
import AppKit

struct Candidate: Codable {
    let text: String
    let confidence: Float
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: vision_ocr.swift <image-path>\n", stderr)
    exit(1)
}

let imagePath = args[1]
let imageURL = URL(fileURLWithPath: imagePath)
guard let image = NSImage(contentsOf: imageURL),
      let tiff = image.tiffRepresentation,
      let bitmap = NSBitmapImageRep(data: tiff),
      let cgImage = bitmap.cgImage else {
    fputs("Failed to read image at \(imagePath)\n", stderr)
    exit(2)
}

var results: [Candidate] = []
let request = VNRecognizeTextRequest { request, error in
    if let error {
        fputs("Vision error: \(error.localizedDescription)\n", stderr)
        exit(3)
    }
    guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
    for observation in observations {
        if let candidate = observation.topCandidates(1).first {
            results.append(Candidate(text: candidate.string, confidence: candidate.confidence))
        }
    }
}
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.recognitionLanguages = ["en-US"]
request.minimumTextHeight = 0.05

do {
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try handler.perform([request])
    let data = try JSONEncoder().encode(results)
    if let json = String(data: data, encoding: .utf8) {
        print(json)
    } else {
        print("[]")
    }
} catch {
    fputs("OCR handler failed: \(error.localizedDescription)\n", stderr)
    exit(4)
}
