# Harness install matrix

These are dispatch paths from [the registry](../lib/harnesses.mjs). The installer checks files and manifest hashes. Verify discovery in your installed client after reloading it.

## Native skill loaders

These read a `SKILL.md` directory directly. The installer copies the whole skill
in, so `references/`, `scripts/` and `examples/` are available.

| Harness | User-level | Project-level | Required frontmatter |
|---|---|---|---|
| Claude Code | `~/.claude/skills/<name>/SKILL.md` | `.claude/skills/<name>/SKILL.md` | `description` (we ship `name` too) |
| Codex CLI | `~/.codex/skills/<name>/SKILL.md` | `.agents/skills/<name>/SKILL.md` | `name`, `description` |
| OpenCode | `~/.config/opencode/skills/<name>/SKILL.md` | `.opencode/skills/<name>/SKILL.md` | `name`, `description` |
| Wynfall Desktop and Code | `~/.wynfall/skills/<name>/SKILL.md` (or `$WYNFALL_HOME/skills`, or a junction at `~/.wynfall`) | `.wynfall/skills/<name>/SKILL.md` | `name`, `description` |
| Cursor | `~/.cursor/skills/<name>/SKILL.md` | `.agents/skills/<name>/SKILL.md` | `name`, `description` |
| Copilot CLI | `~/.copilot/skills/<name>/SKILL.md` | `.github/skills/<name>/SKILL.md` | `name`, `description` |
| Gemini CLI | `~/.gemini/skills/<name>/SKILL.md` | `.agents/skills/<name>/SKILL.md` | `name`, `description` |
| Shared convention | `~/.agents/skills/<name>/SKILL.md` | `.agents/skills/<name>/SKILL.md` | `name`, `description` |

OpenCode also reads `~/.claude/skills` and `~/.agents/skills` as compatibility
locations. Wynfall Desktop and Wynfall Code also read the other tools' skill roots
(`.claude`, `.agents`, `.opencode`, `.cursor`, `.codex`, `.gemini`), but their own
folder under `~/.wynfall/skills` is the one the person owns and reviews, so install
there when you want it visible in Settings > Skills. Wynfall asks the person to
approve a skill folder on a card before a model may use it, even in Bypass mode;
approve the installed folder and review changes after updates. Project folders also need workspace trust. Claude Code reads only its own tree, which is
why the installer writes separate copies rather than symlinks: symlinks break on
Windows without developer mode, and several harnesses resolve real paths.

The skill ships the portable fields only (`name`, `description`, `license`, `metadata`). Harness-specific extensions such as
`allowed-tools`, `model` or `context` are deliberately omitted so the same files
load everywhere.

## Rule-only harnesses

For these targets the installer uses a short pointer
file that tells the agent where the maintained copy lives, wrapped in HTML
comment markers so updates are idempotent and uninstall can remove exactly one
block.

| Harness | User-level | Project-level |
|---|---|---|
| Windsurf | `~/.codeium/windsurf/memories/global_rules.md` (appended block) | `.windsurf/rules/inference-opt.md` |
| Cline | `~/Documents/Cline/Rules/inference-opt.md` | `.clinerules/inference-opt.md` |
| Roo Code | `~/.roo/rules/inference-opt.md` | `.roo/rules/inference-opt.md` |
| Continue.dev | not documented | `.continue/rules/inference-opt.md` |
| Aider | not documented | `CONVENTIONS.md` (appended block) |

With Aider, load it using [aider --read CONVENTIONS.md](https://aider.chat/docs/usage/conventions.html). For Cline, check the actual Documents location if Windows redirects it.

For these, the canonical payload is `~/.wynfall/inference-opt/skill/wynfall-inference-opt`,
and the pointer file contains its absolute path. That keeps one copy to update
instead of four that disagree.

## Detection

`install` with no flags installs into the harnesses that look present on the
machine, falling back to the native loaders when nothing is detected.
`--all` installs everywhere. `list` shows both states.

## Scope

- User scope (default): available in every project on the machine.
- Project scope (`--project`): committed with the repository, so a team shares
  one version for native skills. Project paths are relative to the current directory.
  Rule pointers contain a local absolute path. Keep those files local, or replace the path with a team convention before committing.

For a team, project scope plus a pinned git ref in CI is the reliable pattern.
For a single workstation, user scope plus `update` is simpler.

## Manual install

If a harness is not listed, copy
`skills/wynfall-inference-opt/` into whatever directory that harness scans for
skills, or paste `PROMPT.md` into the agent as the task prompt. The skill is
plain Markdown and Python; nothing compiles.
