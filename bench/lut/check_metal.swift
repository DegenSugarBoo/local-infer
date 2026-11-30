// Usage: swift check_metal.swift file1.metal [file2.metal ...]
// Concatenates the files, compiles them with the runtime Metal compiler, lists kernels.
import Metal
import Foundation
let args = CommandLine.arguments.dropFirst()
var src = ""
for p in args { src += try! String(contentsOfFile: p, encoding: .utf8) + "\n" }
let dev = MTLCreateSystemDefaultDevice()!
do {
  let opts = MTLCompileOptions(); opts.fastMathEnabled = true
  let lib = try dev.makeLibrary(source: src, options: opts)
  print("OK: \(lib.functionNames.sorted().joined(separator: " "))")
} catch { print("COMPILE ERROR:\n\(error)"); exit(1) }
