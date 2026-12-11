import Foundation
import ProxyServer
import XCTest

final class JWTPayloadTests: XCTestCase {
  func testTokenExpiresOnlyPastTheLeeway() throws {
    let payload = try JSONDecoder().decode(
      JWTPayload.self,
      from: Data(#"{"checksum":"","stats":{},"nonce":"n","iss":"test","exp":1000}"#.utf8))

    XCTAssertFalse(payload.isExpired(at: Date(timeIntervalSince1970: 1000), leeway: 600))
    XCTAssertFalse(payload.isExpired(at: Date(timeIntervalSince1970: 1600), leeway: 600))
    XCTAssertTrue(payload.isExpired(at: Date(timeIntervalSince1970: 1601), leeway: 600))
  }
}
