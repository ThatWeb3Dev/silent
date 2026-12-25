import Combine
import SwiftUI

/// Stands in for SwiftUI's `@State`. In recent SDKs `@State` is a macro whose compiler plugin
/// ships only with full Xcode, so apps using it cannot be built with the command line tools.
@propertyWrapper
struct Local<Value>: DynamicProperty {
    final class Box: ObservableObject {
        @Published var value: Value
        init(_ value: Value) { self.value = value }
    }

    @StateObject private var box: Box

    init(wrappedValue: Value) {
        _box = StateObject(wrappedValue: Box(wrappedValue))
    }

    @MainActor var wrappedValue: Value {
        get { box.value }
        nonmutating set { box.value = newValue }
    }

    @MainActor var projectedValue: Binding<Value> { $box.value }
}
