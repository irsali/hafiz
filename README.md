# Hafiz
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-irsali-hafiz-274d9917/badge.svg)](https://www.tensorblock.co/mcp/servers/github-irsali-hafiz-274d9917)


<!-- mcp-name: io.github.irsali/hafiz -->

**Local-first memory for AI coding agents.** Hafiz indexes your docs and files for semantic search, and stores the decisions, warnings and learnings your agents record. It runs on a **single local file** by default (SQLite) — no database server, no API key, no account. Postgres + pgvector remains fully supported for shared and multi-machine installs.

Agents use it through a plain CLI with `--json` output, or over MCP when they cannot shell out.

## Quick Start

```bash
pipx install hafiz-memory     # the package is `hafiz-memory`; it installs the `hafiz` command
hafiz init                    # writes a starter config, creates the schema
hafiz ingest . --project my-project
hafiz query "how does authentication work?"
hafiz agent install claude-code   # teach your agent to use it (see "Works with")
```

The PyPI name `hafiz` belongs to an unrelated project, which is why the package is `hafiz-memory`. The command, the config directory and the GitHub repo are all still `hafiz`.

## Works with

| Agent | How | Install |
|---|---|---|
| Claude Code | Instruction file + optional hooks that recall per prompt and capture transcripts | `hafiz agent install claude-code --hooks` |
| Cursor | Rules file (`.cursor/rules/hafiz.mdc`) | `hafiz agent install cursor --local` |
| GitHub Copilot | Instructions file (`.github/copilot-instructions.md`) | `hafiz agent install github-copilot --local` |
| Codex CLI | `~/.codex/AGENTS.md` | `hafiz agent install codex` |
| Hermes Agent | Memory provider plugin, runs alongside Hermes' built-in memory — see [docs/hermes.md](https://github.com/irsali/hafiz/blob/main/docs/hermes.md) | `hafiz agent install hermes` |
| Any MCP client | 14 tools over stdio (no port, no listener) | `pipx install "hafiz-memory[mcp]"`, then `hafiz mcp` |

## Questions

**Does it need an API key or a cloud account?** No. Embeddings run on your machine (`nomic-embed-text-v1.5` through ONNX), and agents record meaning with `hafiz observe` / `hafiz note` — Hafiz never calls an LLM itself.

**Where is my data?** In one file, `~/.local/share/hafiz/hafiz.db`, created owner-only (`0600`). Back it up by copying it. Use PostgreSQL instead if you want one brain shared across machines.

**What happens when a decision changes?** The new one supersedes the old one (`hafiz observe … --supersedes <id>`), and recall stops returning the retired one. [docs/eval.md](https://github.com/irsali/hafiz/blob/main/docs/eval.md) measures that, along with exact-string recall and tokens injected per prompt, on synthetic data you can rerun.

**Is it open source?** It is source-available under [FSL-1.1-MIT](https://github.com/irsali/hafiz/blob/main/LICENSE): free for any use except offering Hafiz as a competing commercial product or service, and each release converts to MIT two years after it ships. It is not OSI-approved open source until then.

**Which Python?** 3.12 or newer.

That's the whole setup. No server, no database to create, no connection string
to get right: `hafiz init` writes `~/.config/hafiz/hafiz.toml` if you don't have
one and creates a single file at `~/.local/share/hafiz/hafiz.db` (owner-only,
`0600` — back it up by copying it).

Running a team, or want one brain shared across machines? See
[Using PostgreSQL](#using-postgresql-shared-or-multi-machine).

See the full setup guide below. Doing a cross-machine or cross-agent test? See [docs/testing-cross-machine.md](https://github.com/irsali/hafiz/blob/main/docs/testing-cross-machine.md).

## Prerequisites

- **Python 3.12+** -- `python3 --version`
- **That's it** for the default setup — the embedded store needs no server. PostgreSQL is optional; see [Using PostgreSQL](#using-postgresql-shared-or-multi-machine).
- **NVIDIA GPU + CUDA drivers** (optional) -- for accelerated embeddings (`nvidia-smi` to verify). Install the `[cuda]` extra (`[gpu]` is a kept alias). CUDA-only: the extra is a no-op on macOS (it resolves to nothing), so Apple Silicon runs CPU embeddings — `pipx install "hafiz-memory[cuda]"` is safe but installs the plain CPU path there.

  > **Verify it actually took.** `onnxruntime`, `onnxruntime-gpu` and
  > `onnxruntime-openvino` all install the *same* `onnxruntime` import package,
  > so only one can be active — whichever is installed last silently overwrites
  > the others. An installed extra is not proof the GPU is in use. Run
  > `hafiz doctor` and look for the `Accelerator: cuda` check; if it reports
  > `shadowed`, the fix is to uninstall the CPU wheel
  > (`pipx runpip hafiz uninstall -y onnxruntime`), **not** to reinstall the
  > extra. Never combine two accelerator extras.

- **Intel NPU / iGPU** (optional, experimental) -- `pipx install "hafiz-memory[openvino]"`.
  Speedup for hafiz's embedding model is **unmeasured**; offered because the
  hardware is otherwise idle. Benchmark before adopting.

## Install

[pipx](https://pipx.pypa.io/) is the recommended way to install Hafiz. It creates an isolated virtual environment and makes the `hafiz` command available globally.

```bash
# Install pipx if you don't have it
sudo apt install pipx   # Debian/Ubuntu
pipx ensurepath          # Add ~/.local/bin to PATH (restart shell after)

# Install Hafiz from PyPI (the package is `hafiz-memory`; the command is `hafiz`)
pipx install hafiz-memory

# With GPU acceleration (requires CUDA drivers). `gpu` is an alias for `cuda`.
pipx install "hafiz-memory[cuda]"

# Or the latest commit from GitHub
pipx install "hafiz-memory @ git+https://github.com/irsali/hafiz.git"

# Upgrade
pipx upgrade hafiz-memory

# Editable install from local clone (changes apply instantly)
pipx install -e ".[gpu]" --force   # or without [gpu]
```

<details>
<summary>Alternative: pip with venv</summary>

```bash
git clone https://github.com/irsali/hafiz.git
cd hafiz
python3 -m venv .venv && source .venv/bin/activate
pip install .          # or pip install ".[gpu]" for GPU support
```

</details>

<details>
<summary>Windows (PowerShell)</summary>

Tested on Windows 11 with PowerShell. Requires [Git for Windows](https://git-scm.com/download/win) (also provides the `bash` interpreter that git hooks use).

```powershell
# Install pipx
python -m pip install --user pipx
python -m pipx ensurepath        # restart PowerShell after this

# Install Hafiz (the package is `hafiz-memory`; the command is `hafiz`)
pipx install hafiz-memory

# With GPU acceleration (requires CUDA drivers)
pipx install "hafiz-memory[gpu]"

# Editable install from local clone
pipx install -e ".[gpu]" --force   # or without [gpu]
```

Config goes in `%APPDATA%\hafiz\hafiz.toml` (or `.\hafiz.toml` in the project). Cache state lives under `%USERPROFILE%\.cache\hafiz\`.

</details>

## Setup

### 1. Nothing to install

The default backend is a single SQLite file with the `sqlite-vec` extension,
both shipped as ordinary dependencies. There is no server to start and no
database to create. Skip to step 2 — or skip to `hafiz init`, which writes the
config for you.

It is also *faster* than Postgres for a solo install, not a compromise:
neither backend has a vector index yet, so both scan linearly, and an
in-process store skips the socket and driver overhead. Measured at 152,247
vectors, k=10: **87.5 ms** (sqlite-vec) vs **150.3 ms** (pgvector).

### 2. Create the config file

**You can skip this step** — `hafiz init` writes a working config for you if
none exists, at `~/.config/hafiz/hafiz.toml` (Linux/macOS) or
`%APPDATA%\hafiz\hafiz.toml` (Windows). It never overwrites an existing one.

Write it by hand only if you want different values up front:

```toml
[database]
# Omit this key entirely to use the default: $XDG_DATA_HOME/hafiz/hafiz.db
url = "sqlite:///~/.local/share/hafiz/hafiz.db"

[embedding]
model = "nomic-ai/nomic-embed-text-v1.5"
provider = "fastembed"
dimensions = 768

[workspace]
root = "/path/to/your/workspace"          # <-- change this
projects = ["my-project"]                 # <-- change this
ignore = [".git", "node_modules", "__pycache__", ".venv", "dist", "build"]
```

Update `root` to your workspace directory and `projects` to your project names.

### 3. Initialize the database

```bash
hafiz init
```

Creates the database file and all tables. On Postgres it also enables the pgvector extension.

### 4. Verify the setup

```bash
hafiz status --diagnose
```

All checks should pass (database connection, vector extension, embeddings, config).

For a deeper health check that also surfaces host capabilities (RAM, GPU, ONNX providers) and per-tunable defaults, run:

```bash
hafiz doctor --probe        # show recommended values for this machine
hafiz doctor --apply        # persist them to the sticky tuning cache
```

### Using PostgreSQL (shared or multi-machine)

The embedded store is one file on one machine. Postgres is the answer when
several machines or several people share one brain, and it stays first-class —
the CLI surface, `--json` shapes and agent contract are identical on both.

```bash
docker run -d \
  --name hafiz-db \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=hafiz \
  -p 5432:5432 \
  --restart unless-stopped \
  pgvector/pgvector:pg17

hafiz config set database.url postgresql+asyncpg://postgres:postgres@localhost:5432/hafiz
hafiz init
```

<details>
<summary>Alternative: native PostgreSQL</summary>

```bash
# Ubuntu / Debian
sudo apt install postgresql postgresql-17-pgvector
sudo systemctl start postgresql && sudo systemctl enable postgresql
sudo -u postgres psql -c "CREATE DATABASE hafiz;"
sudo -u postgres psql -d hafiz -c "CREATE EXTENSION IF NOT EXISTS vector;"

# macOS (Homebrew)
brew install postgresql@17 pgvector
brew services start postgresql@17
createdb hafiz
psql -d hafiz -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

</details>

**Already have data? Move it, don't re-ingest.**

```bash
hafiz migrate-backend --to postgresql+asyncpg://postgres:postgres@localhost:5432/hafiz --dry-run
hafiz migrate-backend --to postgresql+asyncpg://postgres:postgres@localhost:5432/hafiz
hafiz config set database.url postgresql+asyncpg://postgres:postgres@localhost:5432/hafiz
```

Re-ingesting rebuilds docs and files — git is their source. It cannot recover
your **annotations**: decisions, learnings, warnings have no source to
re-derive from. `migrate-backend` copies every table verbatim (retention and
tombstone timestamps included), verifies the row counts, and round-trips a
vector before reporting success. It works in both directions.

### 5. Index your first project

```bash
hafiz ingest /path/to/your/project --project my-project
```

> **The first run downloads the embedding model** — about 520 MB, once per
> machine, into `~/.cache/hafiz/models`. Hafiz says so before it starts, so a
> long first `ingest` isn't a hang. Your first `hafiz query --observations`
> fetches a second, smaller (~90 MB) reranker the same way. After that,
> everything runs locally and offline.

> **Multi-project workspaces:** ingest one project at a time, sequentially in the same shell. Each `hafiz ingest` process loads its own embedding model and embed-call peak RSS scales with `embedding.max_part_chars`; running ingest in parallel (multiple VSCode tasks, CI matrix shards on one host, git hooks firing across sibling repos) multiplies both and can OOM. See [docs/commands.md](https://github.com/irsali/hafiz/blob/main/docs/commands.md#indexing) for the full note.

### 6. Try it out

```bash
# Semantic search
hafiz query "how does authentication work?"

# Full context for a task
hafiz context "implement rate limiting"

# Cross-project context (sibling projects in parent directory)
hafiz context "implement rate limiting" --workspace

# Store a decision
hafiz observe "JWT preferred over sessions" --type decision
```

### 7. Connect an agent

Any agent that can run a shell command can use Hafiz. `hafiz agent install`
writes the agent contract into its config, so it knows the commands and when
to use them:

```bash
hafiz agent install claude-code --hooks   # --hooks also captures transcripts
hafiz agent list
```

For agents that **cannot** shell out — a chat surface, a desktop or hosted
client — the same knowledge layer is served over MCP. The `mcp` extra is not
installed by default, because its SDK pulls in an HTTP server stack a stdio
server never touches:

```bash
pipx install "hafiz-memory[mcp]"
```

Then point the client at it. Transport is stdio only — no port, no listener:

```json
{
  "mcpServers": {
    "hafiz": {
      "command": "hafiz",
      "args": ["mcp"]
    }
  }
}
```

Reads and writes are both available, so an agent can record decisions as well
as search. Install, destructive and long-running commands (`init`, `hooks`,
`config set`, `forget`, `prune`, `ingest`, `import`) are deliberately **not**
exposed — an MCP client calls tools without asking anyone, and those belong
where a human is present. Writes are attributed to the connecting client, so
the audit trail records which agent wrote what. See
[docs/commands.md](https://github.com/irsali/hafiz/blob/main/docs/commands.md) for the tool list.

## The Capture → Distill Loop

Beyond indexing your codebase, Hafiz is a second brain for the work itself — raw thoughts, transcripts, decisions, and what replaced what. The loop is: **capture raw → review → distill into decisions → supersede when things change**.

### Capture

Start a session to auto-tag everything you record next. Sessions are scoped to your terminal (TTY) so two shells don't clobber each other:

```bash
hafiz session start "jwt-migration" --task auth --project my-project
```

Jot raw thoughts as they come (low-bar lane — distill later):

```bash
hafiz note "Wondering if refresh tokens should live in httponly cookies"
```

Pipe a long discussion (Claude Code transcript, meeting notes, whiteboard dump) and Hafiz will chunk it by paragraph / turn:

```bash
cat conversation.md | hafiz capture --title "JWT design meeting"
```

Every observation auto-captures git context (commit hash, branch, dirty state) so you can later ask "what did I decide on `main` at commit `abc123`?".

#### Automatic recall and transcript capture

One command wires hafiz into Claude Code:

```bash
hafiz agent install claude-code --hooks
```

This adds four entries to `~/.claude/settings.json`:

- **`SessionStart` / `UserPromptSubmit` — recall.** Your pinned rules, plus what
  hafiz knows about the repo and branch, arrive at session start; relevant prior
  decisions arrive with each prompt. Pin a rule so it applies in every session
  with `hafiz observe "<rule>" --type learning --tags always` (add
  `--project <name>` to scope it to one workspace). Output is capped at
  `[hooks] max_chars` (default 9000, since Claude Code truncates hook output
  over 10,000 characters) and says how many rules were left out.
- **`PreCompact` / `SessionEnd` — capture.** Agent harnesses rotate their own
  transcripts, so a session you don't capture is gone for good; these save
  each one before context dies.

Every hook is bounded, silent, and always exits 0 — it can't break a turn. Your
own hooks and every other setting are preserved; re-running updates in place
instead of stacking duplicates; and `hafiz agent uninstall claude-code --hooks`
restores the file byte-for-byte. A settings file hafiz can't parse is refused,
never overwritten. If you already have a hand-written recall hook, install
warns you so the same rules aren't injected twice.

Captured transcripts are scoped to the project the session ran in, stay on your
machine, and are retained for 90 days. `hafiz forget <session>` redacts;
`hafiz export --include-transcripts` ejects.

`hafiz status` now reports capture freshness, so an outage can't go unnoticed:

```
201 claude-code transcript(s) on disk are newer than your last capture — last captured 66d ago.
  Import now:      hafiz import claude-code
  Stop the drift:  hafiz agent install claude-code --hooks
```

### Review

See what you recorded, grouped by day — observations and captures together:

```bash
hafiz journal --since 7d
hafiz journal --day yesterday --session jwt-migration
```

### Distill

Turn raw notes into durable decisions. `hafiz distill` **lists** promotable candidates — it does not auto-promote and does not call an LLM. The agent or human reads them and decides:

```bash
hafiz distill --since 7d
# groups candidates into themes; each theme prints the one
# `hafiz observe ... --derived-from <ids>` that would drain it
```

Notes and transcript turns are grouped **together** by similarity, so a note lands with the turns it came from and one observation can cite both.

Promote with `--derived-from` to record lineage (non-destructive):

```bash
hafiz observe "Use httponly cookies for refresh tokens" \
  --type decision \
  --derived-from <note-id>,<note-id>
```

**The backlog drains itself.** Citing a capture is what removes it from the queue, so promoting is the only bookkeeping there is. To decline one instead, retire it: `hafiz forget <id> --annotation`. Nothing is deleted either way, and `hafiz distill --include-promoted` shows what has already been drained.

**Sleep-time distillation.** `--brief` emits token-lean markdown built for a session-start hook, and prints **nothing at all** unless the backlog is big enough or old enough to be worth interrupting you for:

```bash
# In a session-start hook. Never let recall fail a turn.
timeout 10s hafiz distill --since 30d --brief 2>/dev/null || true
```

Your agent then reads the themes and writes the observations — the synthesis stays with whoever can actually judge it. Tune the gate under `[distill]` in `hafiz.toml` (`brief_min_pending`, `brief_min_age_days`, `cluster_threshold`).

### Supersede

When a decision changes, don't delete — **supersede**. The old row stays queryable for audit; the new row records the backref:

```bash
hafiz observe "Use Bearer header, not cookies" \
  --type decision \
  --supersedes <old-decision-id>
```

By default `hafiz query --observations` hides superseded / expired rows. Pass `--include-superseded` to see the full history, dimmed with a `(superseded)` marker.

### Expire

Some learnings become stale by a known date (a version bug, a deadline-bound constraint). Set an explicit lifetime up front:

```bash
hafiz observe "fastembed 0.3 has a GPU bug" --type warning --expires-in 90d
hafiz observe "Migration freeze" --type fact --expires 2026-06-01
```

Recall also shows each row's age (e.g. `3mo ago`) and dims results older than 90 days so fresh decisions win.

## Command Reference

### Search & Query

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz query "<text>"` | Vector similarity search over indexed docs and files | `--type/-t`, `--project/-p`, `--workspace/-w`, `--limit/-l`, `--json/-j`, `--observations` |
| `hafiz query "<text>" --observations` | Search observations (decisions, facts, learnings) | `--type/-t`, `--project/-p`, `--workspace/-w`, `--limit/-l`, `--json/-j` |
| `hafiz context "<task>"` | Synthesize relevant docs, files, and observations for a task | `--project/-p`, `--workspace/-w`, `--json/-j` |

### Observations & Capture

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz observe "<text>"` | Store a fact, decision, learning, pattern, warning, or note | `--type/-t`, `--source/-s`, `--project/-p`, `--tags`, `--confidence/-c`, `--expires-in`, `--expires`, `--session`, `--task`, `--supersedes`, `--derived-from`, `--json/-j` |
| `hafiz note "<text>"` | Shortcut for `observe --type note` — low-bar raw-capture lane | Same as `observe` (minus `--type`) |
| `hafiz capture [TEXT]` | Ingest a transcript / multi-page dump (stdin, `--file`, or positional TEXT) | `--title`, `--file/-f`, `--source/-s`, `--project/-p`, `--tags`, `--session`, `--task`, `--json/-j` |

### Journal & Distill

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz journal` | Time-bounded digest of observations **and** captures, grouped by day | `--since`, `--day`, `--project/-p`, `--workspace/-w`, `--source`, `--type/-t`, `--session`, `--task`, `--limit/-l`, `--json/-j` |
| `hafiz distill` | Surface the promotable backlog, grouped into themes (scanner — no LLM call) | `--since`, `--project/-p`, `--workspace/-w`, `--session`, `--task`, `--no-transcripts`, `--include-promoted`, `--limit/-l`, `--message-limit`, `--brief`, `--json/-j` |

### Sessions

Per-TTY named threads that auto-tag subsequent `observe` / `note` / `capture` with a `session_id` and optional `task`. State lives in `~/.cache/hafiz/session-<tty>.json`. Commands still work without a TTY (CI, piped) — writes are just untagged.

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz session start "<name>"` | Start a session for this terminal | `--task`, `--project/-p`, `--json/-j` |
| `hafiz session show` | Show the active session | `--json/-j` |
| `hafiz session end` | Clear the active session | `--json/-j` |

### Ingestion

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz ingest <path>` | Index files into the knowledge base (chunk + embed + store) | `--project/-p`, `--git-hook`, `--prune`, `--json/-j` |
| `hafiz watch <path>` | Real-time file watcher (re-indexes on change) | `--project/-p`, `--json/-j` |
| `hafiz prune` | Remove chunks for deleted files | `--project/-p`, `--dry-run`, `--json/-j` |
| `hafiz hooks install [path]` | Install git hooks (post-commit + post-merge) | `--project/-p` |
| `hafiz agent install <name>` | Install hafiz skills into an AI agent | `--local`, `--path`, `--file`, `--hooks` |
| `hafiz agent install <name> --hooks` | Wire every-turn memory recall (`SessionStart` + `UserPromptSubmit`) and transcript capture (`PreCompact` + `SessionEnd`) into the agent. `claude-code` only. | `--local`, `--path`, `--file` |
| `hafiz agent install hermes` | Install the Hermes memory plugin and select it in Hermes' config. | `--path` |
| `hafiz import claude-code [path]` | Import session transcripts. Accepts a directory or a single `.jsonl`. | `--project`, `--since`, `--dry-run`, `--no-embed`, `--from-hook` |

**Language support.** Hafiz ships a prose parser for **Markdown** (`doc.heading` / `doc.paragraph` units). Everything else — including code — is indexed whole-file as one `file.raw` unit per file, still searchable by meaning with `hafiz query`. Run `hafiz parsers list` to see what's active.

### System

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz init` | Create database tables and pgvector extension | |
| `hafiz status` | Show database statistics and index health | `--diagnose`, `--json/-j` |
| `hafiz doctor` | Install health + host capabilities + tunable registry. With `--probe` recommends per-tunable values for this host; with `--apply` persists them to the sticky cache. | `--probe`, `--apply`, `--json/-j` |
| `hafiz parsers list` | List registered parsers (in-tree + entry-point-loaded) and their language coverage | `--json/-j` |
| `hafiz review` | Review knowledge quality and get improvement suggestions | `--project/-p`, `--json/-j` |

#### Configuration tunables

`hafiz config` is the user-facing knob layer. Resolution order (lowest precedence wins on the right): env (`HAFIZ_*__*`) → `hafiz.toml` → sticky probed cache → built-in default.

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz config show` | Current values + per-tunable resolution source layer | `--json/-j` |
| `hafiz config get <key>` | One tunable's effective value and source | `--json/-j` |
| `hafiz config set <key> <value>` | Persist to user-scope `~/.config/hafiz/hafiz.toml` (or `--local` for `./hafiz.toml`) | `--local`, `--json/-j` |
| `hafiz config unset <key>` | Remove from `hafiz.toml`; falls through to sticky / default | `--local`, `--json/-j` |
| `hafiz config apply` | Run all probers and persist recommendations to the sticky cache (same as `hafiz doctor --apply`) | `--json/-j` |
| `hafiz config clear-sticky` | Wipe the sticky tuning-state cache | `--json/-j` |

#### Embedding device

`hafiz embedding` inspects and retries the GPU/CPU selection that powers all embedding work. See [Embedding device (GPU vs CPU)](#embedding-device-gpu-vs-cpu) for the full picture.

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz embedding status` | Current device + provenance (config / sticky / probe) | `--json/-j` |
| `hafiz embedding retry` | Clear sticky state and re-probe (after freeing VRAM, upgrading drivers, etc.) | `--json/-j` |

#### Error reporting

Hafiz captures every unhandled exception into `~/.cache/hafiz/errors.log` (NDJSON, capped at 1000 entries). Useful when something feels broken or you want to see what a recent command actually hit.

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `hafiz errors list` | Recent errors, newest first | `--since`, `--limit/-n`, `--json/-j` |
| `hafiz errors show <id>` | Full structured record (traceback, cwd, git branch, host fingerprint). Accepts a unique-prefix id. | `--json/-j` |
| `hafiz errors clear` | Wipe the log; returns the count discarded | `--json/-j` |

### Common Flags

- `--json` / `-j` -- Machine-readable JSON output (for agents)
- `--project` / `-p` -- Filter or tag by project name
- `--type` / `-t` -- Filter by type (varies by command)
- `--limit` / `-l` -- Maximum number of results (default: 10)

### Type Values

- **Unit kinds** (for `query --type`): `doc.heading`, `doc.paragraph`, `file.raw`, …
- **Observation types** (for `observe --type`, `journal --type`): `fact`, `decision`, `learning`, `pattern`, `warning`, `note`

## Ignore Rules

Hafiz respects `.gitignore` and `.hafizignore` files at every directory level, including negation patterns (`!important.py`) and subdirectory overrides. The `workspace.ignore` list in `hafiz.toml` provides additional patterns.

Ignore precedence (later overrides earlier):
1. `workspace.ignore` from `hafiz.toml`
2. Root `.gitignore`
3. Root `.hafizignore`
4. Subdirectory `.gitignore` / `.hafizignore` (deeper overrides shallower)

Create a `.hafizignore` file for hafiz-specific exclusions that shouldn't affect git:

```
# Ignore generated code (not in .gitignore because it's tracked)
src/generated/
!src/generated/manifest.json

# Ignore large data files
*.parquet
*.arrow
```

## Configuration

Hafiz looks for `hafiz.toml` in order:
1. Current directory
2. `~/.config/hafiz/hafiz.toml`
3. `/etc/hafiz/hafiz.toml` (Linux/macOS) or `%APPDATA%\hafiz\hafiz.toml` (Windows)

See [Setup](#setup) for the full config template. Environment variables override config values using the `HAFIZ_` prefix with double-underscore nesting:

```bash
export HAFIZ_DATABASE__URL="postgresql+asyncpg://user:pass@host:5432/hafiz"
export HAFIZ_EMBEDDING__MODEL="nomic-ai/nomic-embed-text-v1.5"
```

### Embedding device (GPU vs CPU)

Hafiz runs embeddings locally via ONNX. By default (`embedding.device = "auto"`) it probes CUDA on first use, falls back to CPU if that fails, and caches the verdict at `~/.cache/hafiz/device_state.json` so subsequent runs skip the probe.

```bash
hafiz embedding status        # what's being used, and why
hafiz embedding retry         # re-probe after freeing VRAM, upgrading drivers, etc.
```

If another process (LM Studio, Whisper, a training job) is holding VRAM, force CPU for the session:

```bash
HAFIZ_EMBEDDING__DEVICE=cpu hafiz ingest .
```

Or lock it in `hafiz.toml` under `[embedding]`: `device = "cpu"` (never touch the GPU), `"gpu"` (require CUDA, fail loudly otherwise), or `"auto"` (default — probe + cache).

## Architecture

```
Workspace Files
      |
      v
  Parsers (prose for Markdown; whole-file for everything else)
      |
      v
  Embeddings (nomic-embed-text-v1.5 via fastembed, local ONNX)
      |
      v
  Units + revisions + embeddings
      |
      v (agent-authored)
  Observations (decisions, learnings, warnings, …)
      |
      All tables ----------------> SQLite+vec or PostgreSQL + pgvector
                                      |
                                      v
                              hafiz CLI (Typer + Rich)
                                      |
              +-----------+-----------+-----------+
              |           |           |           |
         Claude Code   Cursor    Copilot    Any Agent
```

### Data Model

- **Units / revisions / embeddings**: Indexed content (docs split by heading/paragraph; other files as whole-file units), each with 768-dim vector embeddings
- **Observations (annotations)**: High-level facts, decisions, learnings, patterns, and warnings

### Tech Stack

| Component | Technology |
|-----------|-----------|
| CLI | Typer + Rich |
| Database | SQLite + sqlite-vec (default) or PostgreSQL + pgvector |
| ORM | SQLAlchemy 2.0 (async) |
| Embeddings | fastembed (nomic-embed-text-v1.5, local ONNX) |
| Parsing | Prose (Markdown) + whole-file fallback |
| File Watching | watchdog |
| Migrations | Alembic |
| Config | Pydantic + TOML |

## Agent Integration

Hafiz is designed as a standalone tool that any AI agent can use via CLI. Install hafiz skills into your agent so it knows how to use hafiz automatically:

```bash
hafiz agent install claude-code   # Claude Code
hafiz agent install cursor        # Cursor IDE
hafiz agent install github-copilot # GitHub Copilot
hafiz agent install codex         # Codex CLI (writes ~/.codex/AGENTS.md)
hafiz agent install hermes        # Hermes memory plugin (writes ~/.hermes/plugins/hafiz)
```

This writes a skill file to the agent's configuration directory (e.g. `~/.claude/CLAUDE.md` for Claude Code). The skill teaches the agent to use `hafiz context`, `hafiz query`, and `hafiz observe` as part of its workflow.

Hermes is a plugin rather than an instruction file: the install copies the
provider into Hermes' plugin directory and sets `memory.provider: hafiz` in its
`config.yaml`, editing that single line and nothing else. If another provider is
already active it is left alone and you are told what to change. Use
`--path <hermes-home>` (or `$HERMES_HOME`) for a non-default location, and
`hafiz agent uninstall hermes` to remove exactly what was written. Every agent
reads and writes the same local store, so a decision recorded from Claude Code
is recalled in Hermes and Codex.


| Flag | Description |
|------|-------------|
| `--local` | Install into the current project instead of globally |
| `--path <dir>` | Override the destination directory |
| `--file <name>` | Override the filename |

If the target file already exists and was not installed by hafiz, the command skips it to avoid overwriting your work. Files previously installed by hafiz are updated in place.

`hafiz ingest --json` emits newline-delimited JSON progress events, useful for agents and scripts:

```jsonl
{"event":"walk","status":"start","path":"/repo","head":"3f2c…","base":null,"diff_driven":false}
{"event":"walk","status":"done","files":38}
{"event":"index","status":"start","total":38}
{"event":"index","status":"progress","path":"/repo/README.md","parser":"prose","units_seen":24,"revisions_created":24,"embeddings_written":24, …}
{"event":"complete","files_processed":38,"units_seen":412,"revisions_created":412,"embeddings_written":430,"units_tombstoned":0,"files_tombstoned":0,"commits_reconciled":0,"failures":[]}
```

All agents should use `--json` for machine-readable output. The recommended workflow:

1. `hafiz context "<task>" --json` before starting work (or `--workspace` for sibling projects)
2. `hafiz query "<question>" --json` during implementation
3. `hafiz note "<raw thought>"` while working, for anything below decision-grade
4. `hafiz observe "<decision>" --type decision` after deciding (`--supersedes <old-id>` if replacing a prior decision)
5. `hafiz journal --since 7d` / `hafiz distill --since 7d` periodically to review and promote raw notes into decisions

**How well does recall work?** There is a small, synthetic, rerunnable eval — exact-string recall, decision recall (including superseded decisions) and tokens injected per prompt: [docs/eval.md](https://github.com/irsali/hafiz/blob/main/docs/eval.md).

## Development

```bash
git clone https://github.com/irsali/hafiz.git
cd hafiz
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"    # or ".[dev,gpu]" for GPU support
pytest
```

## Project Structure

```
hafiz/
  cli.py               -- Typer CLI entry point + global error backstop
  commands/            -- Presentation layer (thin — delegate to core/)
    agent.py           -- hafiz agent install/uninstall/list
    capture.py         -- hafiz capture (transcripts / multi-page dumps)
    context.py         -- hafiz context
    distill.py         -- hafiz distill (promotable-candidate scanner)
    embedding.py       -- hafiz embedding status/retry
    errors.py          -- hafiz errors list/show/clear
    hooks.py           -- hafiz hooks install
    ingest.py          -- hafiz ingest (with JSON progress)
    journal.py         -- hafiz journal (time-bounded digest)
    maintenance.py     -- hafiz init/status/doctor/config
    observe.py         -- hafiz observe / note (search via query --observations)
    parsers.py         -- hafiz parsers list
    prune.py           -- hafiz prune
    query.py           -- hafiz query
    review.py          -- hafiz review
    session.py         -- hafiz session start/show/end
    watch.py           -- hafiz watch
  core/                -- Business logic; no Typer/Rich imports
    agents.py          -- Agent registry & file operations
    annotations.py     -- Free-floating annotation store (facts/decisions/learnings)
    capture.py         -- Transcript splitter + neighbor expansion
    chunker.py         -- File walking & chunking (.gitignore aware)
    config.py          -- Configuration (TOML + env vars + sticky resolution)
    context.py         -- Context bundle synthesis
    database.py        -- SQLAlchemy 2.0 async models
    device_state.py    -- Sticky GPU/CPU device verdict
    distill.py         -- Distill-candidate scanner
    durations.py       -- Human-readable duration parser (30d, 2w, 6m, 1y)
    embeddings.py      -- fastembed wrapper
    error_log.py       -- ~/.cache/hafiz/errors.log writer + recognizer rules
    git_context.py     -- Per-observation git HEAD capture
    git_hooks.py       -- Git hook utilities
    host_probe.py      -- RAM / CPU / GPU / ONNX provider detection
    journal.py         -- Time-bounded digest assembly
    observations.py    -- Observations store & search (supersession)
    parsers/           -- Prose + whole-file parsers + registry
    probers.py         -- Per-tunable probers driving doctor --probe
    review.py          -- Self-review engine (knowledge quality analysis)
    search.py          -- Vector similarity search + scoping
    session.py         -- Per-TTY session state
    store.py           -- Database store operations
    tunables.py        -- Tunable registry (knob definitions + defaults)
    tuning_state.py    -- Sticky probed-recommendation cache
    watcher.py         -- File system watcher
  data/agents/         -- Distributable agent skill files
    skills.md          -- Universal hafiz skill (installed by hafiz agent install)
tests/                 -- pytest test suite
alembic/               -- Database migrations
hafiz.toml.example     -- Configuration template
CLAUDE.md              -- Project development guide (Claude Code, local agents)
docs/                  -- All narrative documentation
  README.md            -- Docs index
  architecture.md      -- System, data model, key flows, capture gap analysis
  commands.md          -- Authoritative CLI surface + JSON shapes
  roadmap.md           -- Architecture & vision
  agents.md            -- Agent integration playbook (stale; see architecture.md + skills.md)
```

## License

[FSL-1.1-MIT](https://github.com/irsali/hafiz/blob/main/LICENSE) — Functional Source License. Free for any use except
offering Hafiz as a competing commercial product or service. Each release
converts to the MIT License two years after its release date.
