#!/usr/bin/env node
/**
 * wynfall-inference-opt installer.
 *
 * Installs the wynfall-inference-opt agent skill into every agent harness it can
 * find, or into the ones you name. Keeps a manifest so updates and uninstalls are
 * exact. No dependencies.
 *
 *   npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --all
 *   node bin/install.mjs install --harness claude,opencode
 *   node bin/install.mjs update
 *   node bin/install.mjs list
 *   node bin/install.mjs doctor
 *   node bin/install.mjs uninstall --force
 */
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { HARNESSES, SKILL_NAME, LEGACY_SKILL_NAME, NATIVE, detect, detected, HOME } from "../lib/harnesses.mjs";

const PKG_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SKILL_SRC = path.join(PKG_ROOT, "skills", SKILL_NAME);
const STATE_DIR = process.env.WIO_STATE_DIR || path.join(HOME, ".wynfall", "inference-opt");
const MANIFEST_PATH = path.join(STATE_DIR, "manifest.json");
const PAYLOAD_DIR = path.join(STATE_DIR, "skill");
const PAYLOAD_PATH = path.join(PAYLOAD_DIR, SKILL_NAME);
const pkg = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, "package.json"), "utf8"));

const C = process.stdout.isTTY && !process.env.NO_COLOR
  ? { dim: "\x1b[2m", b: "\x1b[1m", g: "\x1b[32m", y: "\x1b[33m", r: "\x1b[31m", c: "\x1b[36m", x: "\x1b[0m" }
  : { dim: "", b: "", g: "", y: "", r: "", c: "", x: "" };

const args = process.argv.slice(2);
const cmd = args[0] || "help";
const flag = (name) => args.includes(`--${name}`);
const opt = (name, fallback = null) => {
  const i = args.indexOf(`--${name}`);
  if (i === -1) return fallback;
  const v = args[i + 1];
  return v && !v.startsWith("-") ? v : fallback;
};


function say(...s) {
  if (!flag("quiet") && !flag("json")) console.log(...s);
}

function die(msg, code = 1) {
  console.error(`${C.r}error${C.x} ${msg}`);
  process.exit(code);
}

/* ------------------------------------------------------------------ helpers */

function walk(dir, base = dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    const abs = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "__pycache__" || entry.name === ".git") continue;
      walk(abs, base, out);
    } else if (entry.isFile()) {
      if (entry.name.endsWith(".pyc")) continue;
      out.push(path.relative(base, abs).split(path.sep).join("/"));
    }
  }
  return out;
}

function treeHash(dir) {
  const h = crypto.createHash("sha256");
  for (const rel of walk(dir)) {
    h.update(rel);
    h.update("\0");
    h.update(fs.readFileSync(path.join(dir, rel)));
    h.update("\0");
  }
  return h.digest("hex");
}

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copySkill(src, dest) {
  let out = dest;
  try {
    if (fs.lstatSync(dest).isSymbolicLink()) out = fs.realpathSync.native(dest);
  } catch {
    /* not a link */
  }
  ensureDir(path.dirname(out));
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "wio-stage-"));
  const backup = path.join(tmp, "previous");
  const files = path.join(tmp, "payload");
  let keepBackup = false;
  try {
    fs.cpSync(src, files, {
      recursive: true,
      filter: (s) => path.basename(s) !== "__pycache__" && !s.endsWith(".pyc"),
    });
    if (fs.existsSync(out)) fs.cpSync(out, backup, { recursive: true, verbatimSymlinks: true });
    try {
      fs.rmSync(out, { recursive: true, force: true });
      fs.cpSync(files, out, { recursive: true });
      const hash = treeHash(out);
      if (hash !== treeHash(files)) throw new Error("incomplete copy");
      return hash;
    } catch (err) {
      if (fs.existsSync(backup)) {
        try {
          fs.cpSync(backup, out, { recursive: true, verbatimSymlinks: true });
        } catch {
          keepBackup = true;
          throw new Error("restore failed, previous copy retained at " + backup);
        }
      }
      throw err;
    }
  } finally {
    if (!keepBackup) {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  }
}

function upsertBlock(file, block) {
  ensureDir(path.dirname(file));
  const begin = "<!-- wynfall-inference-opt:begin -->";
  const end = "<!-- wynfall-inference-opt:end -->";
  let existing = "";
  try {
    existing = fs.readFileSync(file, "utf8");
  } catch {
    existing = "";
  }
  const re = new RegExp(`${begin}[\\s\\S]*?${end}`, "m");
  if (re.test(existing)) return existing.replace(re, block);
  const sep = existing.trim() ? "\n\n" : "";
  return existing.replace(/\s*$/, "") + sep + block + "\n";
}

export function pointerBlock(skillPath) {
  return `<!-- wynfall-inference-opt:begin -->
## Wynfall inference optimisation

When a task involves LLM inference speed, serving throughput, latency, time to
first token, KV cache, quantization, speculative decoding, GPU memory or GPU
utilisation, read and follow this skill before acting:

    ${skillPath}${path.sep}SKILL.md

Read the files in its \`references/\` directory when the skill points to them,
and run the scripts in its \`scripts/\` directory from the experiment directory.
Do not tune by guesswork: compute the ceiling first, change one thing at a time,
and prove every result against interleaved controls. Report medians and say
plainly what was not verified.

Install or update this skill with:

    npx --yes github:coreyhiggins/wynfall-inference-optimization-skill update
<!-- wynfall-inference-opt:end -->`;
}

/* ------------------------------------------------------------------ manifest */

function readManifest() {
  try {
    return JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
  } catch (err) {
    if (err.code !== "ENOENT") throw err;
    return { schema: 1, version: null, entries: [], payload: null, source: null };
  }
}

function writeManifest(m) {
  ensureDir(STATE_DIR);
  m.updatedAt = new Date().toISOString();
  fs.writeFileSync(MANIFEST_PATH, JSON.stringify(m, null, 2) + "\n");
}

function isInsideHomeOrCwd(target) {
  const real = realTarget(target);
  const roots = [realTarget(HOME), realTarget(process.cwd())];
  return roots.some((r) => real === r || real.startsWith(r + path.sep));
}

function withinBase(target, base) {
  const real = realTarget(target);
  const root = realTarget(base);
  return real === root || real.startsWith(root + path.sep);
}

/** A junction or symlink at the exact skill path, pointing at a folder of the
 * same name. This is the owner-managed layout some harnesses use: the skill
 * folder lives elsewhere and is linked in. */
function isLinkedSkillDir(target, name = SKILL_NAME) {
  try {
    const st = fs.lstatSync(target);
    if (!st.isSymbolicLink()) return false;
    const real = fs.realpathSync.native(target);
    return fs.statSync(real).isDirectory() && path.basename(real).toLowerCase() === name.toLowerCase();
  } catch {
    return false;
  }
}

function removeLinkOrPath(p) {
  try {
    if (fs.lstatSync(p).isSymbolicLink()) {
      try {
        fs.unlinkSync(p);
      } catch {
        fs.rmdirSync(p);
      }
      return true;
    }
  } catch {
    return false;
  }
  fs.rmSync(p, { recursive: true, force: true });
  return false;
}

/** Resolve symlinks and junctions in the existing prefix of a path. */
function realTarget(target) {
  const abs = path.resolve(target);
  let cur = abs;
  const missing = [];
  for (;;) {
    try {
      const real = fs.realpathSync.native(cur);
      return path.join(real, ...missing);
    } catch {
      const parent = path.dirname(cur);
      if (parent === cur) return abs;
      missing.unshift(path.basename(cur));
      cur = parent;
    }
  }
}

/** Refuse to touch anything that resolves outside HOME or the current directory,
 * unless the harness declares its own data root and the target stays inside it. */
function assertSafe(target, action, allowedBase) {
  const real = realTarget(target);
  if (isInsideHomeOrCwd(real)) return real;
  if (allowedBase && withinBase(real, allowedBase)) {
    say(`${C.dim}note: ${real} is outside home but inside the harness data root ${realTarget(allowedBase)}${C.x}`);
    return real;
  }
  if (allowedBase && isLinkedSkillDir(target)) {
    say(`${C.dim}note: ${target} is a link to ${real}; writing through it${C.x}`);
    return real;
  }
  throw new Error(`refusing to ${action} outside home or cwd: ${real}`);
}

function stripBlock(text) {
  return text.replace(
    /<!-- wynfall-inference-opt:begin -->[\s\S]*?<!-- wynfall-inference-opt:end -->\n?/g,
    ""
  );
}

/** The 2.0.0 folder name in the same parent. */
function legacyPathFor(target) {
  const parent = path.dirname(target);
  return path.join(parent, LEGACY_SKILL_NAME);
}

// Retire only unmodified, recorded installations. A manual copy may hold user work.
function migrateLegacy(target, entries) {
  const legacy = legacyPathFor(target);
  if (!fs.existsSync(legacy)) return;
  const row = entries.find((e) => e.kind === "skill" && e.path === legacy);
  if (!row || fs.lstatSync(legacy).isSymbolicLink() || treeHash(legacy) !== row.hash) {
    say("  kept manual or modified legacy skill, archive it after review: " + legacy);
    return;
  }
  removeLinkOrPath(legacy);
  say("  retired " + legacy);
}

/** Drop manifest rows that point at the old folder, so `update` cannot resurrect it. */
function pruneLegacyEntries(entries) {
  return (entries || []).filter((e) => {
    if (e.kind !== "skill") return true;
    return path.basename(path.resolve(e.path)).toLowerCase() !== LEGACY_SKILL_NAME.toLowerCase();
  });
}

/* ------------------------------------------------------------------ targets */

function targetsFor(ids, scope) {
  const seen = new Map();
  const list = [];
  for (const id of ids) {
    const h = HARNESSES[id];
    if (!Object.hasOwn(HARNESSES, id)) {
      die(`${C.y}skip${C.x} unknown harness "${id}" (known: ${Object.keys(HARNESSES).join(", ")})`);
      continue;
    }
    const base = scope === "project" ? h.project : h.user;
    if (!base) {
      say(`${C.y}skip${C.x} ${h.label}: no ${scope}-level install location documented`);
      continue;
    }
    const target = h.kind === "skill" ? path.join(base, SKILL_NAME) : base;
    const resolved = scope === "project" ? path.resolve(target) : target;
    const baseDir =
      h.kind === "skill"
        ? path.resolve(base)
        : path.dirname(path.resolve(base));
    const key = path.resolve(resolved).toLowerCase();
    if (seen.has(key)) {
      seen.get(key).harnesses.push(id);
      continue;
    }
    const t = {
      harness: id,
      harnesses: [id],
      label: h.label,
      kind: h.kind,
      scope,
      path: resolved,
      base: baseDir,
      allowOutside: Boolean(h.allowOutside) && scope === "user",
    };
    seen.set(key, t);
    list.push(t);
  }
  return list;
}

function selectedIds() {
  const explicit = opt("harness") || opt("harnesses");
  if (explicit) {
    const ids = explicit.split(",").map((s) => s.trim()).filter(Boolean);
    return ids.includes("all") ? Object.keys(HARNESSES) : ids;
  }
  if (flag("all")) return Object.keys(HARNESSES);
  const found = detected();
  return found.length ? found : NATIVE;
}

/* ------------------------------------------------------------------ commands */

function install({ updateOnly = false } = {}) {
  if (!fs.existsSync(SKILL_SRC)) die(`skill payload missing at ${SKILL_SRC}`);
  const manifest = readManifest();
  const scope = flag("project") ? "project" : "user";
  const ids = updateOnly
    ? [...new Set((manifest.entries || []).map((e) => e.harness))]
    : selectedIds();
  if (!ids.length) die("nothing recorded, run install first");
  const recorded = manifest.entries || [];
  const targets = updateOnly
    ? recorded.map((e) => ({
        ...e,
        harnesses: e.harnesses || [e.harness],
        path: e.kind === "skill" && path.basename(e.path) === LEGACY_SKILL_NAME
          ? path.join(path.dirname(e.path), SKILL_NAME) : e.path,
      }))
    : targetsFor(ids, scope);
  if (!targets.length) die("no matching targets in this scope, try --project");

  const dry = flag("dry-run");
  say(`${C.b}wynfall-inference-opt${C.x} v${pkg.version} ${C.dim}(${updateOnly ? "update" : "install"}, ${scope})${C.x}`);
  say(`${C.dim}skill  ${SKILL_SRC}${C.x}`);
  if (dry) say(`${C.y}dry run, nothing will be written${C.x}`);

  if (!dry) {
    if (!withinBase(PAYLOAD_PATH, STATE_DIR)) die("unexpected payload location");
    copySkill(SKILL_SRC, PAYLOAD_PATH);
    manifest.payload = PAYLOAD_PATH;
    manifest.source = PKG_ROOT;
    manifest.version = pkg.version;
  }

  const entries = [];
  let skipped = 0;
  let failed = 0;
  for (const t of targets) {
    const label = t.harnesses.map((h) => HARNESSES[h]?.label || h).join(" / ");
    try {
      if (t.kind === "skill") {
        if (dry) {
          say(`  ${C.g}would install${C.x} ${label} ${C.dim}-> ${t.path}${C.x}`);
          continue;
        }
        if (path.basename(t.path) !== SKILL_NAME) throw new Error("unexpected skill directory");
        assertSafe(t.path, "install into", t.allowOutside ? t.base : null);
        if (fs.existsSync(t.path)) {
          const existing = treeHash(t.path);
          const source = treeHash(SKILL_SRC);
          const previous = recorded.find((e) => e.path === t.path);
          if (existing !== source && existing !== previous?.hash && !flag("force")) {
            skipped += 1;
            say(
              `  ${C.y}skip${C.x} ${label} ${C.dim}(exists with local changes: ${t.path}; back up and use --force)${C.x}`
            );
            continue;
          }
        }
        const hash = copySkill(SKILL_SRC, t.path);
        migrateLegacy(t.path, recorded);
        entries.push({ ...t, hash, files: walk(t.path).length, version: pkg.version });
        say(`  ${C.g}installed${C.x} ${label} ${C.dim}-> ${t.path}${C.x}`);
      } else {
        const block = pointerBlock(PAYLOAD_PATH);
        const shared = t.harnesses.includes("aider") || (t.harnesses.includes("windsurf") && t.scope === "user");
        if (dry) {
          say(`  ${C.g}would write${C.x} ${label} ${C.dim}-> ${t.path}${C.x}`);
          continue;
        }
        assertSafe(t.path, "write", t.allowOutside ? t.base : null);
        ensureDir(path.dirname(t.path));
        const exists = fs.existsSync(t.path);
        const current = exists ? fs.readFileSync(t.path, "utf8").replace(/\r\n/g, "\n") : "";
        const hasMarker = current.includes("wynfall-inference-opt:begin");
        if (!shared && exists && !hasMarker && !flag("force")) {
          skipped += 1;
          say(`  ${C.y}skip${C.x} ${label} ${C.dim}(file exists and was not written by this installer: ${t.path}; use --force)${C.x}`);
          continue;
        }
        if (shared || hasMarker) {
          fs.writeFileSync(t.path, upsertBlock(t.path, block));
        } else {
          fs.writeFileSync(t.path, block + "\n");
        }
        entries.push({ ...t, hash: crypto.createHash("sha256").update(block).digest("hex"), files: 1, version: pkg.version, shared });
        say(`  ${C.g}linked${C.x} ${label} ${C.dim}-> ${t.path}${C.x}`);
      }
    } catch (err) {
      failed += 1;
      console.error(`  ${C.r}failed${C.x} ${label}: ${err.message}`);
    }
  }

  if (!dry) {
    const live = [...recorded.filter((e) => !entries.some((n) =>
      path.resolve(n.path) === path.resolve(e.path) ||
      (n.kind === "skill" && legacyPathFor(n.path) === e.path)
    )), ...entries];
    writeManifest({ ...manifest, entries: live });
    say(`\n${C.g}done${C.x} ${entries.length} location(s). Manifest: ${C.dim}${MANIFEST_PATH}${C.x}`);
    if (!entries.length && !skipped) {
      die("nothing was installed. Check the message above, or run `list` to see what is detected.");
    }
    if (!entries.length && skipped) {
      say(`${C.y}nothing changed${C.x} ${skipped} target(s) skipped; use --force to replace them.`);
    }
    if (!updateOnly) {
      say(`\nAsk your agent: ${C.c}"hill-climb decode and prefill for the model on :8000 under a 40 GiB cap"${C.x}`);
    }
  }
  if (failed || skipped) process.exitCode = 1;
  return entries;
}

function list() {
  const manifest = readManifest();
  const json = flag("json");
  const rows = Object.entries(HARNESSES).map(([id, h]) => ({
    id,
    label: h.label,
    kind: h.kind,
    detected: detect(id),
    installed: (manifest.entries || []).some((e) => (e.harnesses || [e.harness]).includes(id)),
    userPath: h.user,
    projectPath: typeof h.project === "string" ? path.resolve(h.project) : h.project,
  }));
  if (json) return console.log(JSON.stringify({ version: pkg.version, manifest: MANIFEST_PATH, harnesses: rows }, null, 2));
  say(`${C.b}Harnesses${C.x}  ${C.dim}(detected = looks installed on this machine)${C.x}\n`);
  const pad = Math.max(...rows.map((r) => r.label.length));
  for (const r of rows) {
    const mark = r.installed ? `${C.g}installed${C.x}` : r.detected ? `${C.c}detected ${C.x}` : `${C.dim}not found${C.x}`;
    say(`  ${r.label.padEnd(pad)}  ${mark}  ${C.dim}${r.kind}${C.x}`);
    if (r.userPath) say(`  ${"".padEnd(pad)}  ${C.dim}${r.userPath}${C.x}`);
  }
  say(`\n${C.dim}Install for everything: npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --all${C.x}`);
}

function uninstall() {
  const manifest = readManifest();
  if (flag("dry-run")) {
    for (const e of manifest.entries) say("would check for removal: " + e.path);
    return;
  }
  if (!manifest.entries?.length && !fs.existsSync(PAYLOAD_PATH)) {
    say("nothing installed");
    return;
  }
  const force = flag("force");
  let removed = 0;
  const rows = pruneLegacyEntries(manifest.entries || []);
  for (const e of rows) {
    if (!fs.existsSync(e.path)) continue;
    if (!isInsideHomeOrCwd(e.path)) {
      const allowed =
        e.allowOutside &&
        ((e.base && withinBase(e.path, e.base)) || isLinkedSkillDir(e.path));
      if (!allowed) {
        say(`${C.y}skip${C.x} refusing to remove outside home or cwd: ${e.path}`);
        continue;
      }
    }
    if (e.kind === "skill") {
      if (path.basename(e.path) !== SKILL_NAME) die("unexpected skill directory");
      const current = treeHash(e.path);
      if (current !== e.hash && !force) {
        say(`${C.y}skip${C.x} modified since install, use --force: ${e.path}`);
        continue;
      }
      let linkedTarget = null;
      try {
        if (fs.lstatSync(e.path).isSymbolicLink()) linkedTarget = fs.realpathSync.native(e.path);
      } catch {
        /* not a link */
      }
      removeLinkOrPath(e.path);
      if (linkedTarget) {
        say(`  ${C.y}kept${C.x} linked folder at ${linkedTarget} (removed only the link)`);
      }
    } else if (e.shared) {
      try {
        const txt = fs.readFileSync(e.path, "utf8").replace(/\r\n/g, "\n");
        const stripped = stripBlock(txt).replace(/\n{3,}/g, "\n\n").trim();
        if (stripped) fs.writeFileSync(e.path, stripped + "\n");
        else fs.rmSync(e.path, { force: true });
      } catch {
        /* already gone */
      }
    } else {
      const txt = fs.readFileSync(e.path, "utf8");
      if (!txt.includes("wynfall-inference-opt:begin") && !force) {
        say(`${C.y}skip${C.x} not written by this installer, use --force: ${e.path}`);
        continue;
      }
      const stripped = stripBlock(txt).replace(/\n{3,}/g, "\n\n").trim();
      if (stripped) fs.writeFileSync(e.path, stripped + "\n");
      else fs.rmSync(e.path, { force: true });
    }
    removed += 1;
    say(`  ${C.g}removed${C.x} ${e.path}`);
  }
  const kept = (manifest.entries || []).filter((e) => fs.existsSync(e.path) &&
    (e.kind === "skill" || fs.readFileSync(e.path, "utf8").includes("wynfall-inference-opt:begin")));
  if (kept.length) {
    writeManifest({ ...manifest, entries: kept });
    die("some installs were kept, see skips above");
  }
  if (flag("purge")) {
    if (!isInsideHomeOrCwd(STATE_DIR)) {
      die(`refusing to purge a state directory outside home or cwd: ${STATE_DIR}`);
    }
    fs.rmSync(PAYLOAD_PATH, { recursive: true, force: true });
    fs.rmSync(MANIFEST_PATH, { force: true });
  } else {
    writeManifest({ ...manifest, entries: [] });
  }
  say(`\nremoved ${removed} location(s)${flag("purge") ? ` and ${STATE_DIR}` : ""}`);
}

function whichPython() {
  const candidates = process.platform === "win32"
    ? [["python", []], ["python3", []], ["py", ["-3"]], ["uv", ["run", "python"]]]
    : [["python3", []], ["python", []], ["uv", ["run", "python"]]];
  for (const [bin, pre] of candidates) {
    const r = spawnSync(bin, [...pre, "--version"], { encoding: "utf8", timeout: 8000 });
    if (r.status === 0) {
      const out = (r.stdout || r.stderr || "").trim().replace(/^Python\s+/, "");
      const major = parseInt(out.split(".")[0], 10);
      if ((major > 3 || (major === 3 && parseInt(out.split(".")[1], 10) >= 9)) && /^\d+\.\d+/.test(out)) return { bin, pre, version: out, ok: true };
    }
  }
  return { ok: false };
}

function doctor() {
  const manifest = readManifest();
  const py = whichPython();
  const git = spawnSync("git", ["--version"], { encoding: "utf8", timeout: 8000 });
  const checks = [];
  const add = (name, ok, detail, hint) => checks.push({ name, ok, detail, hint });

  const nodeMajor = parseInt(process.versions.node.split(".")[0], 10);
  add("node", nodeMajor >= 18, `v${process.versions.node}`, "Install Node 18 or newer.");
  add("python", py.ok, py.ok ? `${py.bin} ${py.version}` : "not found", "Install Python 3.9+ (the harness scripts use only the standard library).");
  add("git", git.status === 0, git.status === 0 ? git.stdout.trim() : "not found", "Install git (needed for npx --yes github: installs).");

  const skill = path.join(SKILL_SRC, "SKILL.md");
  add("payload", fs.existsSync(skill), fs.existsSync(skill) ? skill : "missing", "Reinstall the package.");
  const canonical = path.join(PAYLOAD_PATH, "SKILL.md");
  add(
    "payload:canonical",
    fs.existsSync(canonical) && treeHash(SKILL_SRC) === treeHash(PAYLOAD_PATH),
    fs.existsSync(canonical) ? PAYLOAD_PATH : "missing",
    "Run the installer; rule-only harnesses point at this copy."
  );
  if (fs.existsSync(skill)) {
    const head = fs.readFileSync(skill, "utf8").slice(0, 2000);
    const hasName = /^name:\s*\S+/m.test(head);
    const hasDesc = /^description:/m.test(head);
    add("frontmatter", hasName && hasDesc, hasName && hasDesc ? "name + description present" : "missing name or description", "Restore SKILL.md frontmatter.");
  }

  const rawEntries = manifest.entries || [];
  const entries = pruneLegacyEntries(rawEntries);
  const retiredRows = rawEntries.length - entries.length;
  if (retiredRows) {
    add("manifest:legacy", false, `${retiredRows} legacy row(s) for ${LEGACY_SKILL_NAME}; run update`, "Run: npx --yes github:coreyhiggins/wynfall-inference-optimization-skill update");
  }
  add("manifest", entries.length > 0, entries.length ? `${entries.length} location(s), v${manifest.version}${retiredRows ? `, ${retiredRows} legacy` : ""}` : "nothing installed", "Run: npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --all");

  for (const e of entries) {
    if (!fs.existsSync(e.path)) {
      add(`install:${e.harness}`, false, `missing ${e.path}`, "Run the installer again.");
    } else if (e.kind === "rule" && !fs.readFileSync(e.path, "utf8").replace(/\r\n/g, "\n").includes(pointerBlock(PAYLOAD_PATH))) {
      add("install:" + e.harness, false, "missing or stale pointer: " + e.path, "Run update.");
    } else if (e.kind === "skill" && e.version !== pkg.version) {
      add("install:" + e.harness, false, "outdated: " + e.path, "Run update.");
    } else if (e.kind === "skill" && treeHash(e.path) !== e.hash) {
      add(`install:${e.harness}`, false, `modified since install: ${e.path}`, "Reinstall with --force, or keep your local edits.");
    } else {
      add(`install:${e.harness}`, true, e.path);
    }
  }

  if (flag("json")) {
    console.log(JSON.stringify({ version: pkg.version, stateDir: STATE_DIR, checks }, null, 2));
  } else {
    say(`${C.b}wynfall-inference-opt doctor${C.x} v${pkg.version}\n`);
    for (const c of checks) {
      say(`  ${c.ok ? `${C.g}ok  ${C.x}` : `${C.r}FAIL${C.x}`}  ${c.name.padEnd(22)} ${C.dim}${c.detail || ""}${C.x}`);
      if (!c.ok && c.hint) say(`         ${C.y}${c.hint}${C.x}`);
    }
    const bad = checks.filter((c) => !c.ok).length;
    say(`\n${bad ? `${C.y}${bad} issue(s)${C.x}` : `${C.g}all checks passed${C.x}`}`);
    if (!py.ok) say(`${C.dim}The skill works without Python if your agent can run the benchmark logic another way, but the bundled harness needs Python 3.9+.${C.x}`);
  }
  if (checks.some((c) => !c.ok && (c.name === "payload:canonical" || c.name === "manifest" || c.name === "manifest:legacy" || c.name.startsWith("install:")))) process.exitCode = 1;
}

function help() {
  console.log(`wynfall-inference-opt v${pkg.version}

  install [options]     copy the skill into agent harnesses
  update [options]      reinstall to the harnesses already recorded
  uninstall [--force]   remove what the manifest recorded (--purge removes state too)
  list                  show harnesses, detection and install state
  doctor                check node, python, git, payload and installs
  where                 print the payload path and manifest path

Options
  --all                 every known harness
  --harness a,b         only these (${Object.keys(HARNESSES).join(", ")})
  --project             install into the current project instead of user scope
  --force               overwrite modified copies / remove modified installs
  --dry-run             show what would happen
  --json                machine-readable output
  --quiet               errors only

Examples
  npx --yes github:coreyhiggins/wynfall-inference-optimization-skill install --all
  node bin/install.mjs install --harness claude,opencode,codex
  node bin/install.mjs install --project --harness agents
  node bin/install.mjs doctor`);
}

switch (cmd) {
  case "install":
    install();
    break;
  case "update":
    install({ updateOnly: true });
    break;
  case "uninstall":
  case "remove":
    uninstall();
    break;
  case "list":
  case "ls":
    list();
    break;
  case "doctor":
    doctor();
    break;
  case "where":
    console.log(`payload  ${PAYLOAD_PATH}\nmanifest ${MANIFEST_PATH}\npackage  ${PKG_ROOT}`);
    break;
  case "version":
  case "--version":
    console.log(pkg.version);
    break;
  case "help":
  case "--help":
    help();
    break;
  default:
    die("unknown command: " + cmd);
}
