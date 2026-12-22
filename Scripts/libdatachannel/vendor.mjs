// Keeps Vendors/libdatachannel in step with upstream; Vendors/libdatachannel/UPSTREAM.md has the pins.
//
//   node Scripts/libdatachannel/vendor.mjs watch [--report FILE]
//     Reports security issues in the pinned versions that reviewed.json doesn't cover yet, and exits
//     1 if there are any. New releases alone aren't reported.
//   node Scripts/libdatachannel/vendor.mjs verify
//     Checks that the vendored code is upstream's at the pinned commits plus patches/.
//   node Scripts/libdatachannel/vendor.mjs update --libdatachannel vX.Y.Z [--mbedtls 3.6.N]
//     Replaces the vendored code with those releases, the libraries libdatachannel pins included,
//     reapplies patches/ and updates the pins.
import { execFileSync } from "node:child_process";
import {
  cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import reviewedItems from "./reviewed.json" with { type: "json" };

const VENDOR = resolve(dirname(fileURLToPath(import.meta.url)), "../../Vendors/libdatachannel");

// What's copied from each upstream, and the repository whose advisories the watch checks.
export const COMPONENTS = {
  libdatachannel: { dirs: ["src", "include"], license: "LICENSE", watch: "paullouisageneau/libdatachannel" },
  libjuice: { dirs: ["src", "include"], license: "LICENSE", watch: "paullouisageneau/libjuice" },
  usrsctp: { dirs: ["usrsctplib"], license: "LICENSE.md", watch: "sctplab/usrsctp" },
  plog: { dirs: ["include"], license: "LICENSE", watch: "SergiusTheBest/plog" },
  mbedtls: { dirs: ["library", "include"], license: "LICENSE", watch: "Mbed-TLS/mbedtls" },
};
// Upstream build files inside the copied directories, left out.
const OMITTED = new Set(["CMakeLists.txt", "Makefile", "Makefile.am", "Makefile.nmake", "meson.build", ".gitignore"]);
// Files in Vendors/libdatachannel that aren't upstream's.
export const LOCAL = [
  "BUILD.bazel", "Config", "UPSTREAM.md", "patches",
  "libdatachannel/include/module.modulemap", "usrsctp/SwiftPM", "mbedtls/SwiftPM",
];
const MBEDTLS_ADVISORIES = "https://mbed-tls.readthedocs.io/en/latest/security-advisories/";
// Commit titles that suggest a memory-safety or security fix. These projects rarely publish advisories.
const SECURITY_FIX = new RegExp("\\bCVE-|security|vulnerab|overflow|over-?read|out[- ]of[- ]bounds|\\bOOB\\b"
  + "|use[- ]after[- ]free|\\bUAF\\b|double[- ]free|uninitiali[sz]ed|bounds check|length check|size check"
  + "|memory corruption|heap corruption|infinite loop|auth\\w* bypass", "i");
// Parts of libdatachannel this build leaves out, or doesn't use (OpenSSL, GnuTLS, libnice, Windows).
const NOT_BUILT = /websocket|\bws\b|rtp|rtcp|rtx|\btracks?\b|h26[45]|\bav1|\bvp[89]|packetiz|openssl|gnutls|libnice|nice|windows|example/i;
const MOZILLA_BUG_QUERIES = [
  // Firefox tags usrsctp security bugs, though not all of them.
  "status_whiteboard=%5Busrsctp-sec%5D&status_whiteboard_type=substring",
  "short_desc=sctp&short_desc_type=substring&keywords=sec-critical%20sec-high%20sec-moderate%20sec-low"
    + "&keywords_type=anywords",
].map((query) => `https://bugzilla.mozilla.org/rest/bug?${query}&include_fields=id,summary&limit=1000`);

/** The pins and the patches, in the order they apply, from UPSTREAM.md. */
export function parseUpstream(markdown) {
  const pins = {};
  for (const [, name, url, version, commit] of markdown.matchAll(
    /^\| `(\w+)` \| (https:\/\/github\.com\/[\w.-]+\/[\w.-]+)[^|]*\| ([^|]*)\| `([0-9a-f]{40})` \|/gm,
  )) {
    pins[name] = { url, version: version.trim().replace(/ \(LTS\)$/, ""), commit };
  }
  for (const name of Object.keys(COMPONENTS)) {
    if (!pins[name]) throw new Error(`UPSTREAM.md has no pin for ${name}.`);
  }
  const usrsctpBase = markdown.match(/sctplab `([0-9a-f]{40})`/)?.[1];
  if (!usrsctpBase) throw new Error("UPSTREAM.md doesn't name usrsctp's sctplab commit.");
  const patches = [...markdown.matchAll(/^\| `([\w.-]+\.patch)` \|/gm)].map((match) => match[1]);
  if (!patches.length) throw new Error("UPSTREAM.md lists no patches.");
  return { pins, usrsctpBase, patches };
}

/** The files a patch changes, as paths in Vendors/libdatachannel. */
export function patchedFiles(patch) {
  return [...patch.matchAll(/^\+\+\+ b\/(\S+)/gm)].map((match) => match[1]);
}

/** Whether a patch "applies" to the files in `directory`, is already there ("present"), or neither. */
export function patchStatus(patchFile, directory) {
  const dryRun = (reverse) => {
    try {
      execFileSync("patch", ["-p1", "-s", "-f", "-F", "0", "--dry-run", ...(reverse ? ["-R"] : []),
        "-d", directory, "-i", patchFile], { stdio: "ignore" });
      return true;
    } catch {
      return false;
    }
  };
  if (dryRun(true)) return "present";
  return dryRun(false) ? "applies" : "neither";
}

/** Applies a patch to `directory`, without the .orig backups macOS's patch leaves for offset hunks. */
export function applyPatch(patchFile, directory) {
  execFileSync("patch", ["-p1", "-s", "-f", "-F", "0", "-d", directory, "-i", patchFile], { stdio: "ignore" });
  for (const path of patchedFiles(readFileSync(patchFile, "utf8"))) {
    rmSync(join(directory, `${path}.orig`), { force: true });
  }
}

/**
 * Whether an Mbed TLS advisory page may affect `version` (3.6.N). Only a page that clearly says it
 * doesn't is ruled out; one that's unclear counts as affecting it.
 */
export function advisoryAffects(page, version) {
  const patch = Number(version.split(".")[2]);
  const row = (label) => (page.match(new RegExp(`<strong>${label}</strong></p></t[dh]>\\s*<td>(.*?)</td>`, "is"))?.[1] ?? "")
    .replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
  const newest = (text, pattern) => Math.max(...[...text.matchAll(pattern)].map((match) => Number(match[1])));
  const notAffected = row("Not affected");
  const fixedIn = newest(notAffected, /\b3\.6\.(\d+) and later/gi);
  if (Number.isFinite(fixedIn)) return patch < fixedIn;
  if (/\bMbed TLS 4\.\d+(\.\d+)? and earlier/i.test(notAffected)) return false;
  const lastAffected = newest(row("Affects"), /\b(?:to|through)(?: and including)? 3\.6\.(\d+)/gi);
  return !Number.isFinite(lastAffected) || patch <= lastAffected;
}

/**
 * Security issues in the pinned versions that `reviewed` doesn't cover: advisories, likely security
 * fixes committed upstream since the pins, and Mozilla's SCTP security bugs. The versions are locked,
 * so a new release alone isn't a finding. A source that can't be checked is.
 */
export async function watch({ upstream, reviewed, sources, now = Date.now() }) {
  const { github, getJSON, getText } = sources;
  const { pins } = upstream;
  const findings = [];
  const check = async (what, run) => {
    try {
      findings.push(...await run());
    } catch (error) {
      findings.push(`Couldn't check ${what}: ${error.message}`);
    }
  };

  for (const [name, repo, pin] of [
    ["libdatachannel", COMPONENTS.libdatachannel.watch, pins.libdatachannel.commit],
    ["libjuice", COMPONENTS.libjuice.watch, pins.libjuice.commit],
    ["libdatachannel's usrsctp fork", new URL(pins.usrsctp.url).pathname.slice(1), pins.usrsctp.commit],
    ["usrsctp", COMPONENTS.usrsctp.watch, upstream.usrsctpBase],
  ]) {
    await check(`${name}'s new commits`, async () => {
      const findings = [];
      for (let page = 1; ; page++) {
        const { commits, total_commits: total } = await github(`/repos/${repo}/compare/${pin}...HEAD?per_page=100&page=${page}`);
        if (!Array.isArray(commits)) throw new Error("the comparison has no commit list");
        for (const { sha, commit, parents } of commits) {
          const title = commit.message.split("\n")[0];
          if (parents.length > 1 || !SECURITY_FIX.test(title) || sha in reviewed.commits) continue;
          if (name === "libdatachannel" && NOT_BUILT.test(title)) continue;
          findings.push(`Possible security fix in ${name}: ${title} (https://github.com/${repo}/commit/${sha})`);
        }
        if (!commits.length || page * 100 >= total) return findings;
      }
    });
  }
  await check("Mbed TLS's support", async () => (
    now >= Date.parse(reviewed.mbedtls36SupportEnd.remindFrom)
      ? ["Mbed TLS 3.6 gets no security fixes after 2027-03-28: move to Mbed TLS 4."] : []
  ));
  await check("Mbed TLS's advisories", async () => {
    const page = await getText(MBEDTLS_ADVISORIES);
    const advisories = new Map();
    for (const [, slug, month] of page.matchAll(/href="(?:[^"]*\/)?(mbedtls-security-advisory-(\d{4}-\d{2})-[\w-]+)\/?"/g)) {
      advisories.set(slug, month);
    }
    if (!advisories.size) throw new Error("no advisories on the page");
    const unreviewed = [...advisories].filter(([slug, month]) => month > reviewed.mbedtlsAdvisoriesThrough
      && !(slug in reviewed.advisories)).map(([slug]) => `${MBEDTLS_ADVISORIES}${slug}/`);
    const pages = await Promise.all(unreviewed.map((url) => getText(url)));
    return unreviewed.filter((_, index) => advisoryAffects(pages[index], pins.mbedtls.version))
      .map((url) => `Mbed TLS advisory that may affect ${pins.mbedtls.version}: ${url}`);
  });
  await check("Mozilla's SCTP security bugs", async () => {
    const bugs = new Map();
    for (const url of MOZILLA_BUG_QUERIES) {
      const response = await getJSON(url);
      if (!Array.isArray(response.bugs)) throw new Error("Bugzilla's response has no bug list");
      for (const bug of response.bugs) bugs.set(String(bug.id), bug.summary);
    }
    return [...bugs].filter(([id]) => !(id in reviewed.mozillaBugs))
      .map(([id, summary]) => `New Mozilla SCTP security bug ${id}: ${summary} `
        + `(https://bugzilla.mozilla.org/show_bug.cgi?id=${id})`);
  });
  await check("OSV", async () => {
    const findings = [];
    const commits = [...Object.entries(pins).map(([name, pin]) => [name, pin.commit]),
      ["usrsctp (sctplab base)", upstream.usrsctpBase]];
    for (const [name, commit] of commits) {
      const { vulns = [] } = await getJSON("https://api.osv.dev/v1/query", { commit });
      for (const { id } of vulns) {
        if (!(id in reviewed.advisories)) findings.push(`OSV lists ${id} for ${name}: https://osv.dev/vulnerability/${id}`);
      }
    }
    return findings;
  });
  await check("GitHub's advisories", async () => {
    const findings = [];
    for (const { watch: repo } of Object.values(COMPONENTS)) {
      for (const advisory of await github(`/repos/${repo}/security-advisories?state=published&per_page=100`)) {
        if (!(advisory.ghsa_id in reviewed.advisories)) {
          findings.push(`New advisory for ${repo}: ${advisory.summary} (${advisory.html_url})`);
        }
      }
    }
    return findings;
  });
  return findings;
}

const liveSources = {
  async github(path) {
    const token = process.env.GITHUB_TOKEN;
    const response = await fetch(`https://api.github.com${path}`, {
      headers: {
        accept: "application/vnd.github+json",
        "user-agent": "draw-things-libdatachannel-watch",
        ...(token ? { authorization: `Bearer ${token}` } : {}),
      },
    });
    if (!response.ok) throw new Error(`GitHub ${path}: HTTP ${response.status}`);
    return response.json();
  },
  async getJSON(url, body) {
    const response = await fetch(url, body
      ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }
      : {});
    if (!response.ok) throw new Error(`${new URL(url).host}: HTTP ${response.status}`);
    return response.json();
  },
  async getText(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${new URL(url).host}: HTTP ${response.status}`);
    return response.text();
  },
};

export function formatReport(findings) {
  if (!findings.length) return "No unreviewed security issues in Vendors/libdatachannel.\n";
  return [
    "# libdatachannel security issues to review", "",
    ...findings.map((finding) => `- ${finding}`), "",
    "For each item, update the vendored code (`node Scripts/libdatachannel/vendor.mjs update`), add a patch "
      + "to `Vendors/libdatachannel/patches`, or record why no action is needed in "
      + "`Scripts/libdatachannel/reviewed.json`. `Vendors/libdatachannel/UPSTREAM.md` has the details.",
  ].join("\n") + "\n";
}

function git(directory, ...args) {
  return execFileSync("git", ["-C", directory, ...args], { encoding: "utf8" }).trim();
}

/** A shallow checkout of `ref` from `url` in `directory`. */
export function gitCheckout(url, ref, directory) {
  execFileSync("git", ["init", "-q", directory]);
  git(directory, "fetch", "-q", "--depth", "1", url, ref);
  git(directory, "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD");
  return directory;
}

/** Copies each component's upstream subset at its pin into `into`, laid out like Vendors/libdatachannel. */
export function assemble(pins, into, work, checkout = gitCheckout) {
  for (const [name, { dirs, license }] of Object.entries(COMPONENTS)) {
    const source = checkout(pins[name].url, pins[name].commit, join(work, name));
    for (const dir of dirs) {
      cpSync(join(source, dir), join(into, name, dir), {
        recursive: true, filter: (path) => !OMITTED.has(basename(path)),
      });
    }
    cpSync(join(source, license), join(into, name, license));
  }
}

function listFiles(root) {
  return readdirSync(root, { recursive: true })
    .filter((path) => basename(path) !== ".DS_Store" && statSync(join(root, path)).isFile());
}

/** How `actual` differs from `expected`, leaving out `local` paths. */
export function compareTrees(expected, actual, local = []) {
  const isLocal = (path) => local.some((entry) => path === entry || path.startsWith(`${entry}/`));
  const want = new Set(listFiles(expected).filter((path) => !isLocal(path)));
  const have = new Set(listFiles(actual).filter((path) => !isLocal(path)));
  const differences = [];
  for (const path of have) {
    if (!want.has(path)) {
      differences.push(`${path}: not upstream's, and not one of the local files`);
    } else if (!readFileSync(join(expected, path)).equals(readFileSync(join(actual, path)))) {
      differences.push(`${path}: differs from upstream plus patches/`);
    }
  }
  for (const path of want) if (!have.has(path)) differences.push(`${path}: missing`);
  return differences.sort();
}

/** Differences between Vendors/libdatachannel and upstream at the pins plus patches/. */
export function verify(upstream, vendor = VENDOR, checkout = gitCheckout) {
  const work = mkdtempSync(join(tmpdir(), "libdatachannel-verify-"));
  try {
    const expected = join(work, "expected");
    assemble(upstream.pins, expected, work, checkout);
    for (const name of upstream.patches) {
      applyPatch(join(vendor, "patches", name), expected);
    }
    return compareTrees(expected, vendor, LOCAL);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

/** UPSTREAM.md with each component's version and commit replaced by `pins`. */
export function updatePins(markdown, oldPins, pins) {
  return markdown.replace(
    /^(\| `(\w+)` \| [^|]*\| )([^|]*)(\| `)([0-9a-f]{40})(` \|)/gm,
    (row, start, name, version, open, commit, close) => !pins[name] ? row
      : start + version.replace(oldPins[name].version, pins[name].version) + open + pins[name].commit + close,
  );
}

/** Replaces the vendored code with a libdatachannel release, and optionally an Mbed TLS 3.6 release. */
export function update(upstream, releases, vendor = VENDOR) {
  const work = mkdtempSync(join(tmpdir(), "libdatachannel-update-"));
  try {
    const pins = structuredClone(upstream.pins);
    const libdatachannel = gitCheckout(pins.libdatachannel.url, `refs/tags/${releases.libdatachannel}`,
      join(work, "libdatachannel"));
    pins.libdatachannel.version = releases.libdatachannel;
    pins.libdatachannel.commit = git(libdatachannel, "rev-parse", "HEAD");
    const modules = readFileSync(join(libdatachannel, ".gitmodules"), "utf8");
    for (const name of ["libjuice", "usrsctp", "plog"]) {
      const url = modules.match(new RegExp(`path = deps/${name}\\s+url = (\\S+)`))?.[1];
      if (!url) throw new Error(`libdatachannel ${releases.libdatachannel} has no deps/${name} submodule.`);
      pins[name].url = url.replace(/\.git$/, "");
      pins[name].commit = git(libdatachannel, "rev-parse", `HEAD:deps/${name}`);
    }
    if (releases.mbedtls) {
      const mbedtls = gitCheckout(pins.mbedtls.url, `refs/tags/mbedtls-${releases.mbedtls}`, join(work, "mbedtls"));
      pins.mbedtls.version = releases.mbedtls;
      pins.mbedtls.commit = git(mbedtls, "rev-parse", "HEAD");
    }
    const expected = join(work, "expected");
    assemble(pins, expected, work);
    const juiceVersion = readFileSync(join(work, "libjuice", "CMakeLists.txt"), "utf8")
      .match(/project\s*\(\s*libjuice[^)]*VERSION\s+([\d.]+)/)?.[1];
    if (juiceVersion) pins.libjuice.version = juiceVersion;

    const upstreamHasIt = [];
    for (const name of upstream.patches) {
      const patchFile = join(vendor, "patches", name);
      const status = patchStatus(patchFile, expected);
      if (status === "present") {
        upstreamHasIt.push(name);
      } else if (status === "neither") {
        throw new Error(`patches/${name} doesn't apply to the new code; port it by hand.`);
      } else {
        applyPatch(patchFile, expected);
      }
    }

    // The local files inside the components survive the copy.
    const kept = join(work, "kept");
    const insideComponents = LOCAL.filter((path) => path.includes("/"));
    for (const path of insideComponents) {
      if (existsSync(join(vendor, path))) cpSync(join(vendor, path), join(kept, path), { recursive: true });
    }
    for (const name of Object.keys(COMPONENTS)) {
      rmSync(join(vendor, name), { recursive: true, force: true });
      cpSync(join(expected, name), join(vendor, name), { recursive: true });
    }
    for (const path of insideComponents) {
      if (existsSync(join(kept, path))) cpSync(join(kept, path), join(vendor, path), { recursive: true });
    }
    const upstreamFile = join(vendor, "UPSTREAM.md");
    writeFileSync(upstreamFile, updatePins(readFileSync(upstreamFile, "utf8"), upstream.pins, pins));
    return { pins, upstreamHasIt };
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

function option(args, name) {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : undefined;
}

async function main([command, ...args]) {
  const upstream = parseUpstream(readFileSync(join(VENDOR, "UPSTREAM.md"), "utf8"));
  if (command === "watch") {
    const findings = await watch({ upstream, reviewed: reviewedItems, sources: liveSources });
    const report = formatReport(findings);
    const reportFile = option(args, "--report");
    if (reportFile) writeFileSync(reportFile, report);
    process.stdout.write(report);
    process.exitCode = findings.length ? 1 : 0;
  } else if (command === "verify") {
    const differences = verify(upstream);
    if (differences.length) {
      console.error(`Vendors/libdatachannel isn't upstream's code at the pins plus patches/:\n${differences.join("\n")}`);
      process.exitCode = 1;
    } else {
      console.log("Vendors/libdatachannel is upstream's code at the pins plus patches/.");
    }
  } else if (command === "update" && option(args, "--libdatachannel")) {
    const { pins, upstreamHasIt } = update(upstream, {
      libdatachannel: option(args, "--libdatachannel"), mbedtls: option(args, "--mbedtls"),
    });
    for (const [name, pin] of Object.entries(pins)) console.log(`${name}: ${pin.version} ${pin.commit} (${pin.url})`);
    for (const name of upstreamHasIt) {
      console.log(`Upstream has patches/${name}: delete it and its row in UPSTREAM.md.`);
    }
    console.log("Next: check upstream's CMakeLists.txt files for new sources or definitions, update "
      + "UPSTREAM.md's notes, then run the validation in UPSTREAM.md and `vendor.mjs verify`.");
  } else {
    console.error("usage: vendor.mjs watch [--report FILE] | verify | "
      + "update --libdatachannel vX.Y.Z [--mbedtls 3.6.N]");
    process.exitCode = 2;
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));
