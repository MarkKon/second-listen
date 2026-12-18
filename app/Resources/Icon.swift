// Render the waveform mark at every native icon size without a graphics dependency.
import AppKit

let directory = URL(fileURLWithPath: CommandLine.arguments[1])
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = size * scale
        let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
                                     samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                                     bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: image)
        let factor = CGFloat(pixels) / 1024
        NSGraphicsContext.current!.cgContext.scaleBy(x: factor, y: factor)
        let base = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 190, yRadius: 190)
        let shadow = NSShadow()
        shadow.shadowBlurRadius = 26 * factor
        shadow.shadowOffset = NSSize(width: 0, height: -19 * factor)
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.28)
        NSGraphicsContext.saveGraphicsState()
        shadow.set()
        NSColor.systemBlue.setFill()
        base.fill()
        NSGraphicsContext.restoreGraphicsState()
        NSGradient(colors: [NSColor(srgbRed: 0.1, green: 0.81, blue: 0.94, alpha: 1),
                            NSColor(srgbRed: 0.02, green: 0.42, blue: 0.97, alpha: 1),
                            NSColor(srgbRed: 0.32, green: 0.19, blue: 0.83, alpha: 1)])!.draw(in: base, angle: -55)
        NSColor.white.withAlphaComponent(0.34).setStroke()
        base.lineWidth = 6
        base.stroke()
        for (i, height) in [122, 316, 530, 236, 426, 250, 102].enumerated() {
            let rect = NSRect(x: 215 + 89 * i, y: 512 - height / 2, width: 60, height: height)
            NSColor.white.withAlphaComponent(i > 4 ? 0.77 : 1).setFill()
            NSBezierPath(roundedRect: rect, xRadius: 30, yRadius: 30).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        let suffix = scale == 1 ? "" : "@2x"
        try image.representation(using: .png, properties: [:])!.write(to:
            directory.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}
