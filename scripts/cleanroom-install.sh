#!/usr/bin/env bash
# Clean-room install check: what a brand-new user gets from the PyPI wheel.
#
# Builds the wheel from this checkout, installs it into a fresh virtualenv with a throwaway
# HOME (so your real config, database and agent files are never touched), then walks the README
# quick start. Run it before every PyPI upload. An editable install hides packaging gaps:
# 0.1.0 shipped without its migrations and `hafiz init` failed on every clean machine.
#
#   scripts/cleanroom-install.sh            # build from this checkout
#   WHEEL=dist/hafiz_memory-0.1.1-py3-none-any.whl scripts/cleanroom-install.sh   # test a given wheel
#   KEEP=1 scripts/cleanroom-install.sh     # keep the sandbox and print its path
#
# Needs network (builds with hatchling, downloads the embedding model on first ingest) and
# Python 3.12+.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
SANDBOX="$(mktemp -d)"
cleanup() { [[ "${KEEP:-0}" == "1" ]] && echo "sandbox kept: $SANDBOX" || rm -rf "$SANDBOX"; }
trap cleanup EXIT

step() { printf '\n== %s\n' "$*"; }
fail() { printf '\nFAIL: %s\n' "$*" >&2; exit 1; }

step "wheel"
if [[ -n "${WHEEL:-}" ]]; then
  WHEEL_PATH="$(cd "$(dirname "$WHEEL")" && pwd)/$(basename "$WHEEL")"
else
  "$PYTHON" -m pip wheel "$REPO" --no-deps -q -w "$SANDBOX/wheel"
  WHEEL_PATH="$(ls "$SANDBOX"/wheel/*.whl)"
fi
echo "$WHEEL_PATH"
"$PYTHON" - "$WHEEL_PATH" <<'EOF'
import sys, zipfile
names = zipfile.ZipFile(sys.argv[1]).namelist()
need = ["hafiz/migrations/env.py", "hafiz/data/agents/skills.md"]
missing = [n for n in need if n not in names]
if missing or not any(n.startswith("hafiz/migrations/versions/0001_") for n in names):
    sys.exit(f"wheel is missing files a clean install needs: {missing or 'migrations/versions'}")
print("wheel contains the migrations and the agent skill file")
EOF

step "fresh venv + install"
"$PYTHON" -m venv "$SANDBOX/venv"
"$SANDBOX/venv/bin/pip" install -q "$WHEEL_PATH"

# From here on, the sandbox is the whole world. The daemon is switched off and given its own
# socket path on purpose: a `hafiz serve` already running for your real user listens in
# $XDG_RUNTIME_DIR, outside HOME, and would answer sandbox queries from your real store.
export HOME="$SANDBOX/home" PATH="$SANDBOX/venv/bin:$PATH"
export HAFIZ_NO_DAEMON=1 HAFIZ_DAEMON_SOCKET="$SANDBOX/daemon.sock" XDG_RUNTIME_DIR="$SANDBOX/run"
unset XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME HAFIZ_DATABASE__URL
mkdir -p "$XDG_RUNTIME_DIR"
mkdir -p "$HOME" "$SANDBOX/proj/docs"
cd "$SANDBOX/proj"
printf '# Demo\nThe API listens on port 8443. Tokens expire after 15 minutes.\n' > README.md
printf '# Decisions\nWe chose PostgreSQL over MySQL because we need pgvector.\n' > docs/decisions.md

step "hafiz --version"
hafiz --version

step "hafiz init"
hafiz init

step "hafiz ingest"
hafiz ingest . --project demo

step "hafiz query"
OUT="$(hafiz query "which port does the API listen on" --project demo --format compact)"
echo "$OUT"
grep -q 8443 <<<"$OUT" || fail "query did not return the indexed fact (8443)"

step "hafiz observe + recall"
hafiz observe "Deploys run from main only" --type decision --source agent:cleanroom
OUT="$(hafiz query "where do deploys run from" --observations --min-score 0.05 --format compact)"
echo "$OUT"
grep -q "Deploys run from main only" <<<"$OUT" || fail "the observation just stored was not recalled"

step "hafiz agent install claude-code"
hafiz agent install claude-code
[[ -s "$HOME/.claude/CLAUDE.md" ]] || fail "agent install did not write ~/.claude/CLAUDE.md"

step "hafiz status"
hafiz status

printf '\nPASS: a clean machine can install, init, ingest, query, record and install the agent file.\n'
