import SwiftUI
import UIKit

@main
struct ScamBridgeBenchApp: App {
    init() {
        setvbuf(stdout, nil, _IOLBF, 0)   // line-buffered, so `devicectl ... launch --console` streams progress
        UIDevice.current.isBatteryMonitoringEnabled = true
    }

    var body: some Scene {
        WindowGroup { ContentView() }
    }
}
