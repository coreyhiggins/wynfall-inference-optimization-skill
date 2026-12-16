#!/usr/bin/env bash
# Public GitHub bootstrap. Pass install, update or any installer command.
set -euo pipefail

REPO=${WIO_REPO:-coreyhiggins/wynfall-inference-optimization-skill}
REF=${WIO_REF:-main}

fail() { echo "error $*" >&2; exit 1; }

command -v git >/dev/null || fail "git is required"
command -v node >/dev/null || fail "Node 18+ is required"

major=$(node --version | tr -d v | cut -d. -f1)
[ "$major" -ge 18 ] || fail "Node 18+ is required, found $(node --version)"

tmp=$(mktemp -d 2>/dev/null || mktemp -d -t wio)
trap 'rm -rf "$tmp"' EXIT

git clone --quiet --depth 1 --branch "$REF" "https://github.com/$REPO.git" "$tmp" || fail "could not clone $REPO at $REF"

if [ "$#" -eq 0 ]; then
  set -- install --all
fi
node "$tmp/bin/install.mjs" "$@"
