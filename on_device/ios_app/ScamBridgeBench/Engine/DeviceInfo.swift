// Memory, thermal, battery and device identity. UIKit parts are iOS-only so the macOS check can share this file.
import Foundation
#if canImport(UIKit)
import UIKit
#endif
#if os(iOS)
import os
#endif

enum DeviceInfo {
    /// (current phys_footprint, lifetime peak phys_footprint) in MB, from task_info(TASK_VM_INFO).
    static func footprintMB() -> (current: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (-1, -1) }
        return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
    }

    /// os_proc_available_memory(): how much more this app may allocate before iOS kills it (-1 on macOS).
    static func availableMemoryMB() -> Double {
        #if os(iOS)
        return Double(os_proc_available_memory()) / 1_048_576
        #else
        return -1
        #endif
    }

    /// System-wide memory from host_statistics64: (wired MB, reclaimable MB = free + inactive + purgeable + speculative).
    static func systemMemoryMB() -> (wired: Double, reclaimable: Double) {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &stats) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (-1, -1) }
        let page = Double(vm_kernel_page_size) / 1_048_576
        let reclaim = UInt64(stats.free_count) + UInt64(stats.inactive_count) + UInt64(stats.purgeable_count) +
            UInt64(stats.speculative_count)
        return (Double(stats.wire_count) * page, Double(reclaim) * page)
    }

    static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    static func batteryLevel() -> Double {
        #if os(iOS)
        return Double(UIDevice.current.batteryLevel)   // 0...1, -1 if unknown (monitoring is enabled at launch)
        #else
        return -1
        #endif
    }

    static func batteryState() -> String {
        #if os(iOS)
        switch UIDevice.current.batteryState {
        case .unplugged: return "unplugged"
        case .charging: return "charging"
        case .full: return "full"
        default: return "unknown"
        }
        #else
        return "n/a"
        #endif
    }

    static func lowPowerMode() -> Bool { ProcessInfo.processInfo.isLowPowerModeEnabled }

    static func sysctlString(_ name: String) -> String {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return "" }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return "" }
        return String(cString: buf)
    }

    static func sysctlInt(_ name: String) -> Int {
        var v: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &v, &size, nil, 0) == 0 else { return -1 }
        return Int(v)
    }

    /// Hardware id, e.g. "iPhone14,6" (iPhone SE 3rd gen) or "iPhone19,2" (iPhone 18 Pro).
    static func machine() -> String {
        var u = utsname()
        uname(&u)
        return withUnsafeBytes(of: &u.machine) { b in String(cString: b.bindMemory(to: CChar.self).baseAddress!) }
    }

    static func deviceTag() -> String {
        switch machine() {
        case "iPhone14,6": return "iphonese3"
        case "iPhone19,2": return "iphone18pro"
        case let m: return m.lowercased().replacingOccurrences(of: ",", with: "_")
        }
    }

    static func osVersion() -> String { ProcessInfo.processInfo.operatingSystemVersionString }   // includes the build
    static func performanceCores() -> Int { max(1, sysctlInt("hw.perflevel0.physicalcpu")) }
    static func physicalMemoryMB() -> Double { Double(ProcessInfo.processInfo.physicalMemory) / 1_048_576 }
}
