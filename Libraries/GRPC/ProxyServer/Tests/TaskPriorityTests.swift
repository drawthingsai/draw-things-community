import Logging
import XCTest

@testable import ProxyServer

final class TaskPriorityTests: XCTestCase {
  private let logger = Logger(label: "TaskPriorityTests")

  private func priority(
    _ userClass: UserClass?, count: Int?, consumable: ConsumableType? = nil,
    policies: [String: Int] = ProxyCPUServer.defaultThrottlePolicy
  ) -> ProxyTaskPriority {
    let payload = JWTPayload(
      checksum: "", stats: count.map { ["24_hour": $0] } ?? [:], nonce: "n", iss: "test",
      exp: 1000, generationId: nil, amount: nil, consumableType: consumable, fromBridge: false,
      userId: nil, userClass: userClass)
    return ImageGenerationProxyService.taskPriority(
      for: payload, throttlePolicies: policies, logger: logger)
  }

  func testCommunityStartsBackgroundPriorityAt100() {
    XCTAssertEqual(priority(.community, count: 99), .low)
    XCTAssertEqual(priority(.community, count: 100), .background)
    XCTAssertEqual(priority(.community, count: 101), .background)
  }

  func testPlusRetainsBothThresholds() {
    XCTAssertEqual(priority(.plus, count: 100), .high)
    XCTAssertEqual(priority(.plus, count: 499), .high)
    XCTAssertEqual(priority(.plus, count: 500), .low)
    XCTAssertEqual(priority(.plus, count: 749), .low)
    XCTAssertEqual(priority(.plus, count: 750), .background)
  }

  func testThresholdsCanBeUpdatedIndependently() async {
    let configs = ControlConfigs(
      throttlePolicy: ProxyCPUServer.defaultThrottlePolicy, publicKeyPEM: "", logger: logger,
      modelListPath: "", nonceSizeLimit: 1)
    await configs.updateThrottlePolicy(newPolicies: ["daily_soft_limit_community": 75])
    var policies = await configs.throttlePolicy
    XCTAssertEqual(priority(.community, count: 74, policies: policies), .low)
    XCTAssertEqual(priority(.community, count: 75, policies: policies), .background)
    XCTAssertEqual(priority(.plus, count: 499, policies: policies), .high)

    await configs.updateThrottlePolicy(newPolicies: [
      "daily_soft_limit_low": 40, "daily_soft_limit_high": 60,
    ])
    policies = await configs.throttlePolicy
    XCTAssertEqual(priority(.plus, count: 40, policies: policies), .low)
    XCTAssertEqual(priority(.plus, count: 60, policies: policies), .background)
    XCTAssertEqual(priority(.community, count: 74, policies: policies), .low)
    XCTAssertEqual(priority(.community, count: 75, policies: policies), .background)
    XCTAssertEqual(policies["24_hour"], 500)
    XCTAssertEqual(policies["24_hour_plus"], 5000)
  }

  func testDailyHardLimitsIncludeTheLastAllowedRequest() {
    func checkLimit(
      _ limit: Int, for userClass: UserClass, consumable: ConsumableType? = nil,
      fromBridge: Bool = false, file: StaticString = #filePath, line: UInt = #line
    ) {
      for count in [limit, limit + 1] {
        let payload = JWTPayload(
          checksum: "", stats: ["24_hour": count], nonce: "n", iss: "test",
          exp: 1000, generationId: nil, amount: nil, consumableType: consumable,
          fromBridge: fromBridge, userId: nil, userClass: userClass)
        let exceeded = ImageGenerationProxyService.exceededThrottleLimit(
          for: payload, throttlePolicies: ProxyCPUServer.defaultThrottlePolicy)
        XCTAssertEqual(exceeded?.limit, count == limit ? nil : limit, file: file, line: line)
      }
    }

    checkLimit(500, for: .community)
    checkLimit(5000, for: .plus)
    checkLimit(5000, for: .plus, consumable: .boost)
    checkLimit(100, for: .community, fromBridge: true)
    checkLimit(500, for: .plus, fromBridge: true)
    checkLimit(50000, for: .plus, consumable: .payg, fromBridge: true)
    checkLimit(50000, for: .plus, consumable: .paygFree, fromBridge: true)
  }

  func testConsumablesKeepRealPriority() {
    for type in [ConsumableType.boost, .payg, .paygFree] {
      XCTAssertEqual(priority(.community, count: 100, consumable: type), .real)
      XCTAssertEqual(priority(.plus, count: 750, consumable: type), .real)
    }
  }

  func testMissingCountsAndOtherClassesKeepTheirPriorities() {
    XCTAssertEqual(priority(.community, count: nil), .low)
    XCTAssertEqual(priority(.plus, count: nil), .high)
    XCTAssertEqual(priority(nil, count: 100), .low)
    XCTAssertEqual(priority(nil, count: 500), .background)
    for userClass in [UserClass.background, .banned, .throttled] {
      XCTAssertEqual(priority(userClass, count: 1), .background)
    }
  }
}
