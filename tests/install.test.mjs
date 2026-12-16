import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CLI = path.join(ROOT, "bin", "install.mjs");
const SKILL = path.join(ROOT, "skills", "wynfall-inference-opt");

function sandbox() {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "wio-home-"));
  const state = fs.mkdtempSync(path.join(os.tmpdir(), "wio-state-"));
  return {
    home,
    state,
    env: { ...process.env, WIO_HOME: home, WIO_STATE_DIR: state, NO_COLOR: "1" },
    cleanup() {
      fs.rmSync(home, { recursive: true, force: true });
      fs.rmSync(state, { recursive: true, force: true });
    },
  };
}

function run(args, env, cwd = ROOT) {
  const p = spawnSync(process.execPath, [CLI, ...args], { env, encoding: "utf8", cwd });
  return { code: p.status, out: (p.stdout || "") + (p.stderr || "") };
}

test("skill payload has valid frontmatter and required references", () => {
  const skill = fs.readFileSync(path.join(SKILL, "SKILL.md"), "utf8");
  assert.match(skill, /^---\nname: wynfall-inference-opt\n/m);
  assert.match(skill, /^description:/m);
  for (const ref of [
    "workload-guide.md",
    "research-2026-12-15.md",
    "ceilings.md",
    "optimisation-ledger.md",
    "host-profiles.md",
    "decision-gates.md",
    "forks-and-kernels.md",
    "methodology.md",
    "levers.md",
    "engines.md",
    "hardware.md",
    "quantization.md",
    "serving.md",
    "gotchas.md",
    "playbooks.md",
    "publishing.md",
  ]) {
    assert.ok(fs.existsSync(path.join(SKILL, "references", ref)), `missing reference ${ref}`);
  }
  for (const script of [
    "bench.py",
    "ceiling.py",
    "capacity.py",
    "compare.py",
    "gate.py",
    "model_inspect.py",
    "llamabench.py",
    "recommend.py",
    "probe.py",
    "report.py",
    "server_probe.py",
    "queue.sh",
    "queue.ps1",
    "mem.sh",
    "mem.ps1",
  ]) {
    assert.ok(fs.existsSync(path.join(SKILL, "scripts", script)), `missing script ${script}`);
  }
});

test("install copies the skill into native harnesses and records a manifest", () => {
  const box = sandbox();
  try {
    const r = run(["install", "--harness", "claude,opencode", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    const claude = path.join(box.home, ".claude", "skills", "wynfall-inference-opt");
    const opencode = path.join(box.home, ".config", "opencode", "skills", "wynfall-inference-opt");
    assert.ok(fs.existsSync(path.join(claude, "SKILL.md")), "claude copy missing");
    assert.ok(fs.existsSync(path.join(opencode, "SKILL.md")), "opencode copy missing");
    assert.ok(fs.existsSync(path.join(claude, "scripts", "bench.py")));
    const manifest = JSON.parse(fs.readFileSync(path.join(box.state, "manifest.json"), "utf8"));
    assert.equal(manifest.version, JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8")).version);
    assert.equal(manifest.entries.length, 2);
  } finally {
    box.cleanup();
  }
});

test("install targets Wynfall Desktop and Code at its data folder", () => {
  const box = sandbox();
  try {
    const r = run(["install", "--harness", "wynfall", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    const skill = path.join(box.home, ".wynfall", "skills", "wynfall-inference-opt", "SKILL.md");
    assert.ok(fs.existsSync(skill), "wynfall copy missing");
    assert.ok(fs.existsSync(path.join(path.dirname(skill), "scripts", "bench.py")));
  } finally {
    box.cleanup();
  }
});

test("Wynfall data folder may live outside home through a junction", () => {
  const box = sandbox();
  const outside = fs.mkdtempSync(path.join(os.tmpdir(), "wio-wf-"));
  try {
    fs.symlinkSync(outside, path.join(box.home, ".wynfall"), "junction");
    const r = run(["install", "--harness", "wynfall", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    const skill = path.join(outside, "skills", "wynfall-inference-opt", "SKILL.md");
    assert.ok(fs.existsSync(skill), "skill not written through the junction");
    const u = run(["uninstall", "--quiet"], box.env);
    assert.equal(u.code, 0, u.out);
    assert.ok(!fs.existsSync(path.join(outside, "skills", "wynfall-inference-opt")));
  } finally {
    fs.rmSync(outside, { recursive: true, force: true });
    box.cleanup();
  }
});

test("Wynfall per-skill junction is written through, and uninstall keeps the linked folder", () => {
  const box = sandbox();
  const outside = fs.mkdtempSync(path.join(os.tmpdir(), "wio-wfskill-"));
  const target = path.join(outside, "wynfall-inference-opt");
  try {
    fs.mkdirSync(target, { recursive: true });
    const link = path.join(box.home, ".wynfall", "skills", "wynfall-inference-opt");
    fs.mkdirSync(path.dirname(link), { recursive: true });
    fs.symlinkSync(target, link, "junction");
    const r = run(["install", "--harness", "wynfall", "--force", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    assert.ok(fs.existsSync(path.join(target, "SKILL.md")), "not written through the junction");
    const u = run(["uninstall", "--quiet"], box.env);
    assert.equal(u.code, 0, u.out);
    assert.ok(!fs.existsSync(link), "the link should be removed");
    assert.ok(fs.existsSync(path.join(target, "SKILL.md")), "the linked folder should remain");
  } finally {
    fs.rmSync(outside, { recursive: true, force: true });
    box.cleanup();
  }
});

test("update reinstalls to the same locations", () => {
  const box = sandbox();
  try {
    assert.equal(run(["install", "--harness", "claude", "--quiet"], box.env).code, 0);
    const skill = path.join(box.home, ".claude", "skills", "wynfall-inference-opt", "SKILL.md");
    fs.appendFileSync(skill, "\nlocal edit\n");
    assert.equal(run(["update", "--quiet"], box.env).code, 1);
    assert.match(fs.readFileSync(skill, "utf8"), /local edit/);
    const r = run(["update", "--force", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    assert.ok(!fs.readFileSync(skill, "utf8").includes("local edit"), "update should replace the copy");
  } finally {
    box.cleanup();
  }
});

test("doctor reports installed locations and exits clean", () => {
  const box = sandbox();
  try {
    assert.equal(run(["install", "--harness", "claude", "--quiet"], box.env).code, 0);
    const r = run(["doctor", "--json"], box.env);
    const data = JSON.parse(r.out);
    assert.ok(data.checks.some((c) => c.name === "install:claude" && c.ok));
    assert.ok(data.checks.some((c) => c.name === "payload" && c.ok));
  } finally {
    box.cleanup();
  }
});

test("rule harness gets a pointer file and repeated installs do not duplicate it", () => {
  const box = sandbox();
  try {
    assert.equal(run(["install", "--harness", "windsurf", "--quiet"], box.env).code, 0);
    const file = path.join(box.home, ".codeium", "windsurf", "memories", "global_rules.md");
    const first = fs.readFileSync(file, "utf8");
    assert.match(first, /wynfall-inference-opt/);
    assert.equal(first.split("wynfall-inference-opt:begin").length - 1, 1);
    assert.equal(run(["install", "--harness", "windsurf", "--quiet"], box.env).code, 0);
    const second = fs.readFileSync(file, "utf8");
    assert.equal(second.split("wynfall-inference-opt:begin").length - 1, 1, "block duplicated");
  } finally {
    box.cleanup();
  }
});

test("uninstall removes installed skill and keeps an unrelated rule file intact", () => {
  const box = sandbox();
  try {
    assert.equal(run(["install", "--harness", "aider,windsurf", "--quiet"], box.env).code, 0);
    const rules = path.join(box.home, ".codeium", "windsurf", "memories", "global_rules.md");
    fs.writeFileSync(rules, "# My rules\n\nAlways use tabs.\n\n" + fs.readFileSync(rules, "utf8"));
    const r = run(["uninstall", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    const after = fs.readFileSync(rules, "utf8");
    assert.match(after, /Always use tabs/);
    assert.doesNotMatch(after, /wynfall-inference-opt:begin/);
  } finally {
    box.cleanup();
  }
});

test("list reports both native and rule harnesses", () => {
  const box = sandbox();
  try {
    const r = run(["list", "--json"], box.env);
    const data = JSON.parse(r.out);
    assert.ok(data.harnesses.some((h) => h.id === "claude"));
    assert.ok(data.harnesses.some((h) => h.id === "windsurf"));
    assert.ok(data.harnesses.some((h) => h.id === "opencode"));
    assert.ok(data.harnesses.some((h) => h.id === "wynfall"));
  } finally {
    box.cleanup();
  }
});

test("dry run writes nothing", () => {
  const box = sandbox();
  try {
    const r = run(["install", "--all", "--dry-run", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    assert.ok(!fs.existsSync(path.join(box.home, ".claude", "skills", "wynfall-inference-opt")));
    assert.ok(!fs.existsSync(path.join(box.state, "manifest.json")));
  } finally {
    box.cleanup();
  }
});

test("a locally modified skill copy is kept unless forced", () => {
  const box = sandbox();
  try {
    assert.equal(run(["install", "--harness", "claude", "--quiet"], box.env).code, 0);
    const skill = path.join(box.home, ".claude", "skills", "wynfall-inference-opt", "SKILL.md");
    fs.appendFileSync(skill, "\nlocal edit\n");
    assert.equal(run(["install", "--harness", "claude", "--quiet"], box.env).code, 1);
    assert.match(fs.readFileSync(skill, "utf8"), /local edit/, "unforced install overwrote local edits");
    assert.equal(run(["install", "--harness", "claude", "--force", "--quiet"], box.env).code, 0);
    assert.doesNotMatch(fs.readFileSync(skill, "utf8"), /local edit/);
  } finally {
    box.cleanup();
  }
});

test("a foreign rule file is not overwritten unless forced", () => {
  const box = sandbox();
  try {
    const file = path.join(box.home, ".roo", "rules", "inference-opt.md");
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, "# My own rules\n\nDo not replace this.\n");
    assert.equal(run(["install", "--harness", "roo", "--quiet"], box.env).code, 1);
    assert.match(fs.readFileSync(file, "utf8"), /Do not replace this/);
    assert.equal(run(["install", "--harness", "roo", "--force", "--quiet"], box.env).code, 0);
    assert.match(fs.readFileSync(file, "utf8"), /wynfall-inference-opt:begin/);
  } finally {
    box.cleanup();
  }
});

test("migrates a 2.0.0 install to the new folder name and retires its manifest row", () => {
  const box = sandbox();
  try {
    const skillDir = path.join(box.home, ".claude", "skills");
    const legacy = path.join(skillDir, "inference-optimisation");
    fs.mkdirSync(path.join(legacy, "scripts"), { recursive: true });
    fs.writeFileSync(
      path.join(legacy, "SKILL.md"),
      "---\nname: inference-optimisation\ndescription: old\n---\nold body\n"
    );
    fs.writeFileSync(path.join(legacy, "scripts", "bench.py"), "# old\n");
    const digest = crypto.createHash("sha256");
    for (const file of ["scripts/bench.py", "SKILL.md"]) {
      digest.update(file + "\0").update(fs.readFileSync(path.join(legacy, file))).update("\0");
    }
    fs.mkdirSync(box.state, { recursive: true });
    fs.writeFileSync(
      path.join(box.state, "manifest.json"),
      JSON.stringify({
        schema: 1,
        version: "2.0.0",
        entries: [
          { harness: "claude", harnesses: ["claude"], label: "Claude Code", kind: "skill", scope: "user", path: legacy, hash: digest.digest("hex"), files: 2, version: "2.0.0" },
        ],
      })
    );
    const r = run(["update", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    assert.ok(fs.existsSync(path.join(skillDir, "wynfall-inference-opt", "SKILL.md")), "new folder missing");
    assert.ok(!fs.existsSync(legacy), "legacy folder was not removed");
    const manifest = JSON.parse(fs.readFileSync(path.join(box.state, "manifest.json"), "utf8"));
    assert.equal(manifest.entries.length, 1);
    assert.ok(manifest.entries[0].path.endsWith("wynfall-inference-opt"));
    const d = run(["doctor", "--json"], box.env);
    const data = JSON.parse(d.out);
    assert.ok(!data.checks.some((c) => c.name === "manifest:legacy"), d.out);
  } finally {
    box.cleanup();
  }
});

test("manual legacy junction and its contents survive installation", () => {
  const box = sandbox();
  const outside = fs.mkdtempSync(path.join(os.tmpdir(), "wio-legacy-"));
  try {
    const skillDir = path.join(box.home, ".claude", "skills");
    fs.mkdirSync(skillDir, { recursive: true });
    const keepDir = path.join(outside, "inference-optimisation");
    fs.mkdirSync(keepDir, { recursive: true });
    const keep = path.join(keepDir, "keepme.txt");
    fs.writeFileSync(keep, "do not delete\n");
    fs.symlinkSync(keepDir, path.join(skillDir, "inference-optimisation"), "junction");
    const r = run(["install", "--harness", "claude", "--quiet"], box.env);
    assert.equal(r.code, 0, r.out);
    assert.ok(fs.existsSync(keep), "folder behind the legacy junction was deleted");
    assert.ok(fs.existsSync(path.join(skillDir, "inference-optimisation")));
    assert.ok(fs.existsSync(path.join(skillDir, "wynfall-inference-opt", "SKILL.md")));
  } finally {
    fs.rmSync(outside, { recursive: true, force: true });
    box.cleanup();
  }
});

test("uninstall strips the pointer block from a CRLF file and keeps user text", () => {
  const box = sandbox();
  try {
    assert.equal(run(["install", "--harness", "windsurf", "--quiet"], box.env).code, 0);
    const file = path.join(box.home, ".codeium", "windsurf", "memories", "global_rules.md");
    const block = fs.readFileSync(file, "utf8");
    const crlf = "# House rules\r\n\r\nUse tabs.\r\n\r\n" + block.replace(/\n/g, "\r\n");
    fs.writeFileSync(file, crlf);
    assert.equal(run(["uninstall", "--quiet"], box.env).code, 0);
    const after = fs.readFileSync(file, "utf8");
    assert.match(after, /Use tabs/);
    assert.doesNotMatch(after, /wynfall-inference-opt:begin/);
  } finally {
    box.cleanup();
  }
});
test("all 13 harnesses install and update in isolated user and project scopes", () => {
  const box = sandbox();
  try {
    const project = fs.mkdtempSync(path.join(box.home, "project-"));
    for (const params of [["install", "--all"], ["install", "--all", "--project"], ["update"], ["doctor", "--json"]]) {
      const r = run(params, box.env, project);
      assert.equal(r.code, 0, r.out);
    }
    const rows = JSON.parse(run(["list", "--json"], box.env, project).out).harnesses;
    assert.equal(rows.length, 13);
    for (const h of rows) {
      assert.ok(h.installed, h.id);
      for (const target of [h.userPath, h.projectPath].filter(Boolean)) {
        assert.ok(target.startsWith(box.home + path.sep), target);
        if (h.kind === "skill") {
          assert.ok(fs.existsSync(path.join(target, "wynfall-inference-opt", "scripts", "bench.py")), target);
        } else {
          const pointer = fs.readFileSync(target, "utf8");
          assert.equal(pointer.split("wynfall-inference-opt:begin").length, 2);
          assert.match(pointer, /wynfall-inference-optimization-skill update/);
        }
      }
    }
    assert.equal(run(["uninstall"], box.env, project).code, 0);
  } finally {
    box.cleanup();
  }
});
