import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import reviewed from "./reviewed.json" with { type: "json" };
import {
  advisoryAffects, applyPatch, compareTrees, formatReport, parseUpstream, patchedFiles, patchStatus, updatePins, watch,
} from "./vendor.mjs";

const upstreamFile = new URL("../../Vendors/libdatachannel/UPSTREAM.md", import.meta.url);
const markdown = readFileSync(upstreamFile, "utf8");
const upstream = parseUpstream(markdown);
const today = Date.UTC(2026, 11, 22);

// Upstream as it was when reviewed.json was last updated; tests change one thing at a time.
function sources(changes = {}) {
  const state = {
    commits: {},
    advisoriesPage: '<a href="mbedtls-security-advisory-2026-11-aes-rom-tables/">x</a>'
      + '<a href="../mbedtls-security-advisory-2025-10-earlier/">y</a>',
    advisoryPages: {},
    bugs: Object.keys(reviewed.mozillaBugs).map((id) => ({ id: Number(id), summary: "reviewed" })),
    osv: { [upstream.usrsctpBase]: ["OSV-2021-343"] },
    advisories: {},
    ...changes,
  };
  return {
    async github(path) {
      const compare = path.match(/^\/repos\/(.+)\/compare\/[0-9a-f]{40}\.\.\.HEAD\?per_page=100&page=(\d+)$/);
      if (compare) {
        const all = state.commits[compare[1]] ?? [];
        return { total_commits: all.length, commits: all.slice((compare[2] - 1) * 100, compare[2] * 100) };
      }
      const advisories = path.match(/^\/repos\/(.+)\/security-advisories/);
      if (advisories) return state.advisories[advisories[1]] ?? [];
      throw new Error(`unexpected request ${path}`);
    },
    async getJSON(url, body) {
      if (url.includes("osv.dev")) return { vulns: (state.osv[body.commit] ?? []).map((id) => ({ id })) };
      if (state.bugs instanceof Error) throw state.bugs;
      return { bugs: state.bugs };
    },
    async getText(url) {
      return state.advisoryPages[url.split("/").at(-2)] ?? state.advisoriesPage;
    },
  };
}
const commit = (sha, message, parents = 1) => ({ sha, commit: { message }, parents: Array(parents).fill({}) });
const advisory = (affects, notAffected) => `<td><p><strong>Affects</strong></p></td>\n<td><p>${affects}</p></td>`
  + (notAffected ? `<td><p><strong>Not affected</strong></p></td>\n<td><p>${notAffected}</p></td>` : "");
const findings = (changes, now = today) => watch({ upstream, reviewed, sources: sources(changes), now });

test("reads the pins, usrsctp's sctplab base and the patches in order from UPSTREAM.md", () => {
  assert.deepEqual(Object.keys(upstream.pins), ["libdatachannel", "libjuice", "usrsctp", "plog", "mbedtls"]);
  assert.equal(upstream.pins.libdatachannel.version, "v0.25.0");
  assert.equal(upstream.pins.libjuice.version, "1.7.6");
  assert.equal(upstream.pins.mbedtls.version, "3.6.8");
  assert.equal(upstream.pins.usrsctp.url, "https://github.com/paullouisageneau/usrsctp");
  assert.match(upstream.usrsctpBase, /^[0-9a-f]{40}$/);
  assert.deepEqual(upstream.patches, [
    "libdatachannel-verify-certificate.patch", "usrsctp-tsn-gap-check.patch", "usrsctp-flush-before-process-init.patch",
  ]);
});
test("fails closed when UPSTREAM.md loses a pin or its patches", () => {
  assert.throws(() => parseUpstream(markdown.replace(/^\| `plog`.*$/m, "")), /plog/);
  assert.throws(() => parseUpstream(markdown.replaceAll(".patch` |", "` |")), /no patches/);
});
test("every patch names the vendored files it changes", () => {
  for (const name of upstream.patches) {
    const files = patchedFiles(readFileSync(new URL(`../../Vendors/libdatachannel/patches/${name}`, import.meta.url), "utf8"));
    assert.ok(files.length && files.every((path) => /^(libdatachannel|usrsctp)\//.test(path)), name);
  }
});
test("reports nothing when upstream has nothing reviewed.json doesn't cover", async () => {
  assert.deepEqual(await findings(), []);
});
test("reports likely security fixes since the pins, on every page, and not other commits", async () => {
  const report = await findings({
    commits: {
      "paullouisageneau/libdatachannel": [
        commit("a1", "Release 0.26.0"), commit("a2", "Fix use-after-free when WebSocket sends while closing"),
        commit("a3", "Fix out-of-bounds read in DTLS transport\n\nDetails"),
      ],
      "paullouisageneau/usrsctp": [
        ...Array.from({ length: 100 }, (_, index) => commit(`b${index}`, "Tidy up")),
        commit("c1", "Fix socket use-after-free and double free on close"), commit("c2", "Merge fix/overflow", 2),
      ],
    },
  });
  assert.deepEqual(report, [
    "Possible security fix in libdatachannel: Fix out-of-bounds read in DTLS transport "
      + "(https://github.com/paullouisageneau/libdatachannel/commit/a3)",
    "Possible security fix in libdatachannel's usrsctp fork: Fix socket use-after-free and double free on close "
      + "(https://github.com/paullouisageneau/usrsctp/commit/c1)",
  ]);
});
test("tells which Mbed TLS advisories affect a version, and counts unclear ones", () => {
  const upTo7 = advisory("Mbed TLS 3.3.0 through 3.6.7; Mbed TLS 4.2.0", "Mbed TLS 3.6.8 and later 3.6.x versions");
  assert.equal(advisoryAffects(upTo7, "3.6.7"), true);
  assert.equal(advisoryAffects(upTo7, "3.6.8"), false);
  const noFixRow = advisory("Mbed TLS 3.3.0 up to and including 3.6.7; Mbed TLS 4.2.0");
  assert.equal(advisoryAffects(noFixRow, "3.6.7"), true);
  assert.equal(advisoryAffects(noFixRow, "3.6.8"), false);
  assert.equal(advisoryAffects(advisory("Mbed TLS from 4.1.0 to 4.1.1", "Mbed TLS 4.0.0 and earlier versions"), "3.6.8"), false);
  for (const unclear of [advisory("All versions of Mbed TLS"), advisory("Mbed TLS up to 4.2.0"), "<html></html>"]) {
    assert.equal(advisoryAffects(unclear, "3.6.8"), true);
  }
});
test("reports advisories, fixes and bugs that aren't reviewed yet", async () => {
  const report = (await findings({
    advisoriesPage: '<a href="mbedtls-security-advisory-2027-01-dtls-overflow/">new</a>'
      + '<a href="mbedtls-security-advisory-2027-01-only-4/">4</a>',
    advisoryPages: {
      "mbedtls-security-advisory-2027-01-dtls-overflow": advisory("All versions of Mbed TLS up to 3.6.8"),
      "mbedtls-security-advisory-2027-01-only-4": advisory("Mbed TLS 4.2.0", "Mbed TLS 4.1.2 and earlier"),
    },
    bugs: [{ id: 2045773, summary: "reviewed" }, { id: 2099999, summary: "Overflow in sctp_handle_x" }],
    osv: { [upstream.pins.libjuice.commit]: ["OSV-2026-1"] },
    advisories: { "sctplab/usrsctp": [{ ghsa_id: "GHSA-aaaa-bbbb-cccc", summary: "UAF", html_url: "https://x" }] },
  })).join("\n");
  assert.match(report, /mbedtls-security-advisory-2027-01-dtls-overflow/);
  assert.doesNotMatch(report, /only-4/);
  assert.match(report, /bug 2099999: Overflow in sctp_handle_x/);
  assert.doesNotMatch(report, /2045773/);
  assert.match(report, /OSV-2026-1 for libjuice/);
  assert.match(report, /New advisory for sctplab\/usrsctp: UAF/);
});
test("a source that can't be checked is a finding, not silence", async () => {
  const report = (await findings({ bugs: new Error("HTTP 503"), advisoriesPage: "<html></html>" })).join("\n");
  assert.match(report, /Couldn't check Mozilla's SCTP security bugs: HTTP 503/);
  assert.match(report, /Couldn't check Mbed TLS's advisories: no advisories/);
});
test("warns about the end of Mbed TLS 3.6 support from the date in reviewed.json", async () => {
  const remindFrom = Date.parse(reviewed.mbedtls36SupportEnd.remindFrom);
  assert.deepEqual(await findings({}, remindFrom - 1), []);
  assert.match((await findings({}, remindFrom)).join("\n"), /Mbed TLS 3\.6 gets no security fixes/);
});
test("the report says what to do with each finding", () => {
  assert.match(formatReport(["x"]), /reviewed\.json/);
  assert.match(formatReport([]), /No unreviewed/);
});

test("tells a patch that applies from one that's already there", (t) => {
  const work = mkdtempSync(join(tmpdir(), "vendor-test-"));
  t.after(() => rmSync(work, { recursive: true, force: true }));
  mkdirSync(join(work, "tree/lib"), { recursive: true });
  const file = join(work, "tree/lib/a.c");
  writeFileSync(file, "one\ntwo\nthree\nfour\n");
  const patch = join(work, "fix.patch");
  writeFileSync(patch, "--- a/lib/a.c\n+++ b/lib/a.c\n@@ -1,4 +1,5 @@\n one\n two\n+check\n three\n four\n");
  assert.equal(patchStatus(patch, join(work, "tree")), "applies");
  writeFileSync(file, "one\ntwo\ncheck\nthree\nfour\n");
  assert.equal(patchStatus(patch, join(work, "tree")), "present");
  writeFileSync(file, "rewritten\n");
  assert.equal(patchStatus(patch, join(work, "tree")), "neither");
});
test("applies a patch at an offset without leaving a backup file", (t) => {
  const work = mkdtempSync(join(tmpdir(), "vendor-test-"));
  t.after(() => rmSync(work, { recursive: true, force: true }));
  const patch = join(work, "fix.patch");
  writeFileSync(patch, "--- a/a.c\n+++ b/a.c\n@@ -1,4 +1,5 @@\n one\n two\n+check\n three\n four\n");
  mkdirSync(join(work, "tree"));
  writeFileSync(join(work, "tree/a.c"), "new\nnew\none\ntwo\nthree\nfour\n");
  applyPatch(patch, join(work, "tree"));
  assert.equal(readFileSync(join(work, "tree/a.c"), "utf8"), "new\nnew\none\ntwo\ncheck\nthree\nfour\n");
  assert.deepEqual(readdirSync(join(work, "tree")), ["a.c"]);
});
test("compares trees file by file, leaving out local files", (t) => {
  const work = mkdtempSync(join(tmpdir(), "vendor-test-"));
  t.after(() => rmSync(work, { recursive: true, force: true }));
  for (const [path, text] of [
    ["expected/a/same.c", "x"], ["expected/a/changed.c", "x"], ["expected/a/missing.c", "x"],
    ["actual/a/same.c", "x"], ["actual/a/changed.c", "y"], ["actual/a/extra.c", "x"], ["actual/BUILD.bazel", "local"],
  ]) {
    mkdirSync(join(work, path, ".."), { recursive: true });
    writeFileSync(join(work, path), text);
  }
  assert.deepEqual(compareTrees(join(work, "expected"), join(work, "actual"), ["BUILD.bazel"]), [
    "a/changed.c: differs from upstream plus patches/",
    "a/extra.c: not upstream's, and not one of the local files",
    "a/missing.c: missing",
  ]);
});
test("updates a pin's version and commit and keeps the rest of its row", () => {
  const pins = structuredClone(upstream.pins);
  pins.mbedtls.version = "3.6.9";
  pins.mbedtls.commit = "a".repeat(40);
  const updated = updatePins(markdown, upstream.pins, pins);
  assert.match(updated, /^\| `mbedtls` \| https:\/\/github\.com\/Mbed-TLS\/mbedtls \| 3\.6\.9 \(LTS\) \| `a{40}` \| Apache-2\.0 \|$/m);
  assert.equal(updated.replace(/^\| `mbedtls`.*$/m, ""), markdown.replace(/^\| `mbedtls`.*$/m, ""));
});
