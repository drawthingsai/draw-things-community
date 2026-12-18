import Foundation
import Utils

#if canImport(FoundationNetworking)
  import FoundationNetworking
#endif

public enum SearXNGSearchError: LocalizedError, Equatable {
  case invalidBaseURL
  case httpStatus(Int)
  case invalidResponse
  case unresponsiveEngines

  public var errorDescription: String? {
    switch self {
    case .invalidBaseURL:
      return
        "Enter a SearXNG instance URL without credentials, query or fragment. HTTP is allowed only for local servers."
    case .httpStatus(300..<400):
      return "SearXNG redirected the search. Enter the final instance URL."
    case .httpStatus(403):
      return
        "SearXNG denied access (HTTP 403). Check that search.formats includes json and the instance permits API requests."
    case .httpStatus(429):
      return
        "SearXNG limited or blocked the search (HTTP 429). Check the instance's API access policy."
    case .httpStatus(let status):
      return "SearXNG returned HTTP \(status)."
    case .invalidResponse:
      return
        "SearXNG did not return a valid JSON search response. Check the instance URL and JSON access."
    case .unresponsiveEngines:
      return "SearXNG returned no results and reported unresponsive search engines."
    }
  }
}

/// Searches a user-configured SearXNG instance using its JSON API.
public struct SearXNGSearch {
  private struct ResponseBody: Decodable {
    struct Item: Decodable {
      var url: String?
      var title: String?
      var content: String?
    }
    struct UnresponsiveEngines: Decodable {
      let isEmpty: Bool

      init(from decoder: Decoder) throws {
        // Only the presence of errors matters. Their details vary between instances.
        isEmpty = try decoder.unkeyedContainer().isAtEnd
      }
    }
    var results: [Item]
    var unresponsive_engines: UnresponsiveEngines?
  }

  // An external bang can cause /search to redirect to another site before returning JSON.
  private final class SessionDelegate: NSObject, URLSessionTaskDelegate {
    func urlSession(
      _ session: URLSession, task: URLSessionTask,
      willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
      completionHandler: @escaping (URLRequest?) -> Void
    ) {
      completionHandler(nil)
    }
  }

  private static let session = URLSession(
    configuration: URLSessionHttpTransport.configuration, delegate: SessionDelegate(),
    delegateQueue: nil)
  private let baseURL: String
  private let httpTransport: HttpTransport

  public init(baseURL: String, httpTransport: HttpTransport? = nil) {
    self.baseURL = baseURL
    self.httpTransport = httpTransport ?? URLSessionHttpTransport(session: Self.session)
  }

  /// The configured root can include a path prefix when served behind a reverse proxy.
  public static func searchURL(for baseURL: String) throws -> URL {
    guard let url = URL(string: baseURL.trimmingCharacters(in: .whitespacesAndNewlines)),
      let root = try? url.normalizedHTTPBaseURL(allowsLocalHTTP: true)
    else { throw SearXNGSearchError.invalidBaseURL }
    return root.appendingPathComponent("search", isDirectory: false)
  }

  public func search(
    query: String, options: SearXNGSearchOptions = SearXNGSearchOptions(),
    completion: @escaping (Result<[SearchResult], Error>) -> Void
  ) {
    let query = query.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !query.isEmpty, options.pages > 0, options.maxResults > 0 else {
      completion(.success([]))
      return
    }
    do {
      let endpoint = try Self.searchURL(for: baseURL)
      searchPage(
        endpoint: endpoint, query: query, options: options, page: 1, results: [], seenURLs: [],
        completion: completion)
    } catch {
      completion(.failure(error))
    }
  }

  private func searchPage(
    endpoint: URL, query: String, options: SearXNGSearchOptions, page: Int,
    results: [SearchResult], seenURLs: Set<String>,
    completion: @escaping (Result<[SearchResult], Error>) -> Void
  ) {
    var fields = [("q", query), ("format", "json"), ("pageno", String(page))]
    if let timeFilter = options.timeFilter {
      fields.append(("time_range", timeFilter.rawValue))
    }
    var request = URLRequest(url: endpoint)
    request.httpMethod = "POST"
    request.timeoutInterval = options.timeout
    request.setValue(options.userAgent, forHTTPHeaderField: "User-Agent")
    request.setValue("application/json", forHTTPHeaderField: "Accept")
    request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
    request.httpBody = formURLEncodedData(fields)

    httpTransport.data(for: request) { result in
      // Tool errors go back to the model. Keep private URLs, proxy headers and bodies out.
      guard case .success(let (data, response)) = result else {
        if case .failure(let error as URLError) = result {
          completion(.failure(URLError(error.code)))
        } else {
          completion(.failure(SearXNGSearchError.invalidResponse))
        }
        return
      }
      guard (200..<300).contains(response.statusCode) else {
        completion(.failure(SearXNGSearchError.httpStatus(response.statusCode)))
        return
      }
      guard let body = try? JSONDecoder().decode(ResponseBody.self, from: data) else {
        completion(.failure(SearXNGSearchError.invalidResponse))
        return
      }
      var updatedResults = results
      var updatedSeenURLs = seenURLs
      for item in body.results {
        guard let rawURL = item.url, let url = URL(string: rawURL),
          let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http",
          let host = url.host, !host.isEmpty, url.user == nil, url.password == nil,
          let title = item.title.map(normalizeWhitespace), !title.isEmpty,
          updatedSeenURLs.insert(url.absoluteString).inserted
        else { continue }
        updatedResults.append(
          SearchResult(
            rank: updatedResults.count + 1, title: title, url: url, displayURL: host,
            snippet: normalizeWhitespace(item.content ?? ""), source: "searxng"))
        if updatedResults.count >= options.maxResults { break }
      }
      if updatedResults.isEmpty && body.unresponsive_engines?.isEmpty == false {
        completion(.failure(SearXNGSearchError.unresponsiveEngines))
      } else if page < options.pages, updatedResults.count < options.maxResults,
        updatedResults.count > results.count
      {
        self.searchPage(
          endpoint: endpoint, query: query, options: options, page: page + 1,
          results: updatedResults, seenURLs: updatedSeenURLs, completion: completion)
      } else {
        completion(.success(updatedResults))
      }
    }
  }
}
