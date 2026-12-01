#if canImport(UIKit) && !os(visionOS)
  import UIKit

  extension UIScreen {
    public var isAllScreen: Bool {
      // Every iPhone with a home button has a 16:9 screen, and no other iPhone does. An iPhone Duo's
      // outer display, which is the main screen even when it is open, is wider than that.
      guard UIDevice.current.userInterfaceIdiom == .phone else { return false }
      let aspectRatio = max(bounds.width, bounds.height) / min(bounds.width, bounds.height)
      return abs(aspectRatio - 16.0 / 9.0) > 0.02
    }
  }
#endif
