// The Apple kernel that torch 2.8 and later use for F.linear with a bias, without torch:
// MPSNDArrayMatrixMultiplication with three sources (x, w transposed, b) must give x * wT + b.
import Foundation
import Metal
import MetalPerformanceShaders

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
print("gpu \(device.name) | macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
let families: [(String, Int)] = [("apple5", 1005), ("apple6", 1006), ("apple7 (M1)", 1007), ("apple8 (M2)", 1008),
                                 ("apple9 (M3)", 1009), ("apple10 (M5)", 1010), ("mac2", 2002), ("metal3", 5001)]
for (name, raw) in families {
    print("   supportsFamily \(name): \(MTLGPUFamily(rawValue: raw).map { device.supportsFamily($0) }.map(String.init) ?? "unknown to the SDK")")
}

func array(_ values: [Float], _ shape: [Int]) -> MPSNDArray {
    let descriptor = MPSNDArrayDescriptor(dataType: .float32, shape: shape.map { NSNumber(value: $0) })
    let result = MPSNDArray(device: device, descriptor: descriptor)
    var copy = values
    result.writeBytes(&copy, strideBytes: nil)
    return result
}

func multiply(_ sources: [MPSNDArray], _ rows: Int, _ columns: Int) -> [Float] {
    let output = array([Float](repeating: -99, count: rows * columns), [rows, columns])
    let kernel = MPSNDArrayMatrixMultiplication(device: device, sourceCount: sources.count)
    let buffer = queue.makeCommandBuffer()!
    kernel.encode(to: buffer, sourceArrays: sources, destinationArray: output)
    buffer.commit()
    buffer.waitUntilCompleted()
    if let error = buffer.error { print("   error \(error)") }
    var values = [Float](repeating: 0, count: rows * columns)
    output.readBytes(&values, strideBytes: nil)
    return values
}

func gap(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max()! }

for (rows, size, columns) in [(1, 5, 7), (2, 1, 1), (2, 5, 7), (3, 5, 7), (32, 64, 64), (100, 768, 768)] {
    var generator = SystemRandomNumberGenerator()
    let draw = { (count: Int) in (0..<count).map { _ in Float.random(in: -1...1, using: &generator) } }
    let x = draw(rows * size), w = draw(size * columns), b = draw(columns)
    var product = [Float](repeating: 0, count: rows * columns)
    for r in 0..<rows { for k in 0..<size { for c in 0..<columns {
        product[r * columns + c] += x[r * size + k] * w[k * columns + c]
    } } }
    let full = product.enumerated().map { $1 + b[$0 % columns] }
    let two = multiply([array(x, [rows, size]), array(w, [size, columns])], rows, columns)
    let three = multiply([array(x, [rows, size]), array(w, [size, columns]), array(b, [columns])], rows, columns)
    print(String(format: "KERNEL rows %d in %d out %d: two sources to x*w %.1e | three sources to x*w+b %.1e, to x*w without b %.1e",
                 rows, size, columns, gap(two, product), gap(three, full), gap(three, product)))
}
