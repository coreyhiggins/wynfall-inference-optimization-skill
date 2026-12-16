/**
 * Harness registry: where each agent looks for skills, and how to install into it.
 *
 * Two kinds of target:
 *   skill  - the harness loads SKILL.md itself; the whole skill directory is copied in.
 *   rule   - the harness only reads instruction files; a short pointer file is written
 *            that tells the agent where the real skill lives.
 *
 * Paths verified against vendor documentation on 2026-12-08. See docs/HARNESSES.md.
 */
import os from "node:os";
import path from "node:path";
import fs from "node:fs";

// WIO_HOME exists so tests can install into a temporary tree without touching
// the real home directory.
const home = process.env.WIO_HOME || os.homedir();
export const HOME = home;

// Wynfall Desktop and Wynfall Code share one data folder. WYNFALL_HOME moves it.
// In tests WIO_HOME takes precedence so nothing touches the real data folder.
const wynfallHome = process.env.WIO_HOME
  ? path.join(process.env.WIO_HOME, ".wynfall")
  : process.env.WYNFALL_HOME || path.join(home, ".wynfall");

/** Honour XDG_CONFIG_HOME on Unix, fall back to ~/.config. Windows agents use ~/.config too. */
export function configHome(...parts) {
  const base = (!process.env.WIO_HOME && process.env.XDG_CONFIG_HOME) || path.join(home, ".config");
  return path.join(base, ...parts);
}

export const SKILL_NAME = "wynfall-inference-opt";
/** The 2.0.0 folder name. The installer removes stale copies of it on update so
 * upgrading does not leave two skills with near-identical descriptions. */
export const LEGACY_SKILL_NAME = "inference-optimisation";

export const HARNESSES = {
  claude: {
    label: "Claude Code",
    kind: "skill",
    user: path.join(home, ".claude", "skills"),
    project: path.join(".claude", "skills"),
    doc: "https://code.claude.com/docs/en/skills",
  },
  agents: {
    label: "Shared Agent Skills (~/.agents)",
    kind: "skill",
    user: path.join(home, ".agents", "skills"),
    project: path.join(".agents", "skills"),
    doc: "https://agentskills.io/specification",
  },
  opencode: {
    label: "OpenCode",
    kind: "skill",
    user: configHome("opencode", "skills"),
    project: path.join(".opencode", "skills"),
    doc: "https://opencode.ai/docs/skills",
  },
  wynfall: {
    label: "Wynfall Desktop and Code",
    kind: "skill",
    // The data folder may be moved with WYNFALL_HOME or a junction, so this is
    // the one root allowed to resolve outside the home directory when the person
    // installs there explicitly.
    allowOutside: true,
    user: path.join(wynfallHome, "skills"),
    project: path.join(".wynfall", "skills"),
  },
  codex: {
    label: "OpenAI Codex CLI",
    kind: "skill",
    user: path.join(home, ".codex", "skills"),
    project: path.join(".agents", "skills"),
    doc: "https://developers.openai.com/codex/skills",
  },
  cursor: {
    label: "Cursor",
    kind: "skill",
    user: path.join(home, ".cursor", "skills"),
    project: path.join(".agents", "skills"),
    doc: "https://cursor.com/docs/skills",
  },
  copilot: {
    label: "GitHub Copilot CLI",
    kind: "skill",
    user: path.join(home, ".copilot", "skills"),
    project: path.join(".github", "skills"),
    doc: "https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-skills",
  },
  gemini: {
    label: "Gemini CLI",
    kind: "skill",
    user: path.join(home, ".gemini", "skills"),
    project: path.join(".agents", "skills"),
    doc: "https://geminicli.com/docs/cli/using-agent-skills/",
  },
  windsurf: {
    label: "Windsurf",
    kind: "rule",
    user: path.join(home, ".codeium", "windsurf", "memories", "global_rules.md"),
    project: path.join(".windsurf", "rules", "inference-opt.md"),
    doc: "https://docs.windsurf.com/windsurf/cascade/agents-md",
  },
  cline: {
    label: "Cline",
    kind: "rule",
    user: path.join(home, "Documents", "Cline", "Rules", "inference-opt.md"),
    project: path.join(".clinerules", "inference-opt.md"),
    doc: "https://docs.cline.bot/features/cline-rules",
  },
  roo: {
    label: "Roo Code",
    kind: "rule",
    user: path.join(home, ".roo", "rules", "inference-opt.md"),
    project: path.join(".roo", "rules", "inference-opt.md"),
    doc: "https://docs.roocode.com/advanced-usage/custom-instructions",
  },
  continue: {
    label: "Continue.dev",
    kind: "rule",
    user: null,
    project: path.join(".continue", "rules", "inference-opt.md"),
    doc: "https://docs.continue.dev/customize/rules",
  },
  aider: {
    label: "Aider",
    kind: "rule",
    user: null,
    project: "CONVENTIONS.md",
    doc: "https://aider.chat/docs/usage/conventions.html",
  },
};

/** Harnesses that load SKILL.md natively. Everything else gets a pointer file. */
export const NATIVE = Object.entries(HARNESSES)
  .filter(([, h]) => h.kind === "skill")
  .map(([id]) => id);

/** Best-guess detection: does the harness look installed on this machine? */
export function detect(id) {
  const h = HARNESSES[id];
  if (!h) return false;
  const probes = {
    claude: [path.join(home, ".claude"), path.join(home, ".claude.json")],
    agents: [path.join(home, ".agents")],
    opencode: [configHome("opencode"), path.join(home, ".opencode")],
    wynfall: [wynfallHome, path.join(wynfallHome, "skills")],
    codex: [path.join(home, ".codex")],
    cursor: [path.join(home, ".cursor"), path.join(home, ".cursor-server")],
    copilot: [path.join(home, ".copilot")],
    gemini: [path.join(home, ".gemini")],
    windsurf: [path.join(home, ".codeium"), path.join(home, ".windsurf")],
    cline: [path.join(home, "Documents", "Cline")],
    roo: [path.join(home, ".roo")],
    continue: [path.join(home, ".continue")],
    aider: [path.join(home, ".aider.conf.yml"), path.join(home, ".config", "aider")],
  };
  const list = probes[id] || [];
  return list.some((p) => {
    try {
      return fs.existsSync(p);
    } catch {
      return false;
    }
  });
}

export function detected() {
  return Object.keys(HARNESSES).filter(detect);
}
