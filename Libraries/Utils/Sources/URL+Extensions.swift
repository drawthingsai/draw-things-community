import Foundation

public enum HTTPBaseURLError: Error {
  case invalid
  case insecure
}

extension URL {
  /// Validate a user-specified server root, preserving any reverse proxy path prefix.
  public func normalizedHTTPBaseURL(allowsLocalHTTP: Bool) throws -> URL {
    guard var components = URLComponents(url: self, resolvingAgainstBaseURL: false),
      let scheme = components.scheme?.lowercased(), scheme == "https" || scheme == "http",
      let host = components.host, !host.isEmpty, components.user == nil, components.password == nil,
      components.query == nil, components.fragment == nil
    else { throw HTTPBaseURLError.invalid }
    guard scheme == "https" || (allowsLocalHTTP && Self.isLocalHost(host)) else {
      throw HTTPBaseURLError.insecure
    }
    if let port = components.port, !(1...65_535).contains(port) {
      throw HTTPBaseURLError.invalid
    }
    components.scheme = scheme
    var path = components.percentEncodedPath
    while path.count > 1 && path.hasSuffix("/") {
      path.removeLast()
    }
    components.percentEncodedPath = path == "/" ? "" : path
    guard let normalizedURL = components.url else { throw HTTPBaseURLError.invalid }
    return normalizedURL
  }

  private static func isLocalHost(_ host: String) -> Bool {
    let host = host.lowercased()
    if host == "localhost" || host == "localhost." { return true }
    if host.hasSuffix(".local") || host.hasSuffix(".local.") { return true }
    var ipv4 = in_addr()
    if inet_pton(AF_INET, host, &ipv4) == 1 {
      let address = UInt32(bigEndian: ipv4.s_addr)
      return address >> 24 == 127 || address >> 24 == 10
        || address >> 20 == 0xac1 || address >> 16 == 0xc0a8
    }
    var ipv6 = in6_addr()
    let literal =
      host.hasPrefix("[") && host.hasSuffix("]")
      ? String(host.dropFirst().dropLast()) : host
    guard inet_pton(AF_INET6, literal, &ipv6) == 1 else { return false }
    return withUnsafeBytes(of: ipv6) { bytes in
      // Loopback and unique-local IPv6 only; exclude mapped public IPv4 addresses.
      (bytes.dropLast().allSatisfy { $0 == 0 } && bytes.last == 1)
        || bytes[0] & 0xfe == 0xfc
    }
  }
}
