# Hafiz as a Hermes Agent memory provider

Hafiz plugs into [Hermes Agent](https://github.com/NousResearch/hermes-agent) as an
external memory provider. It runs **alongside** Hermes' built-in `MEMORY.md` /
`USER.md` memory, not instead of it, and everything stays on your machine: the
plugin shells out to the local `hafiz` command, so there is no API key and no
network call.

## Install

```bash
pipx install hafiz-memory      # the package is `hafiz-memory`; it installs `hafiz`
hafiz init                     # creates the local store
hafiz agent install hermes     # copies the plugin and selects it
```

`hafiz agent install hermes` writes `~/.hermes/plugins/hafiz/` and sets
`memory.provider: hafiz` in Hermes' `config.yaml` — that one line and nothing
else; comments and key order in the file are left alone. If another provider is
already active, it is left alone and you are told what to change. Restart Hermes
afterwards.

| Option | Meaning |
|---|---|
| `--path <dir>` or `$HERMES_HOME` | A Hermes home other than `~/.hermes` |
| `hafiz agent uninstall hermes` | Removes exactly the files the installer wrote |

Check it took with `hermes memory status` — it should report `Provider: hafiz`.

## What Hermes gets

| Behavior | What happens |
|---|---|
| **Per-turn recall** | Before a turn, Hafiz searches the curated knowledge layer (decisions, facts, learnings, warnings) and injects only close matches. A relative score gate drops the noise floor, and at most 8 lines are injected. Off-topic turns inject nothing. |
| **`hafiz_recall` tool** | The model can search deeper on request. It returns everything ranked, with an optional `type` filter and a `limit` (default 8, max 25). |
| **`hafiz_remember` tool** | The model records a self-contained decision, fact, learning, pattern, warning or note. It is stored verbatim and attributed to `agent:hermes`. |
| **Session capture** | At session end the full conversation goes to Hafiz's hidden source layer (`hafiz capture`), kept for a bounded time and out of default search. |
| **No per-turn writes** | Turn-by-turn chatter is never written to the curated layer. Only explicit `hafiz_remember` calls are. |
| **Project tag** | Taken from the agent workspace, then the git repo name, then the working directory name, then `hermes`. |
| **Safety** | After repeated `hafiz` failures the plugin pauses its calls for two minutes instead of stalling a turn. |

Because every agent reads and writes the same local store, a decision recorded
from Claude Code is recalled in Hermes, and the reverse.

## Configuration

None is required. Optional `$HERMES_HOME/hafiz.json`:

| Key | Default | Meaning |
|---|---|---|
| `bin` | `hafiz` on `PATH` | Path to the `hafiz` executable |
| `project` | auto-derived | Force one `--project` tag |

`HAFIZ_RECALL_MIN_SCORE` overrides the per-turn recall floor.

## Already using Hermes?

Hafiz can also import your existing Hermes sessions into the source layer:
`hafiz import hermes`. See `hafiz guide transcripts`.

## How it compares

Hafiz's own recall numbers, from a small synthetic eval you can rerun, are in
[eval.md](eval.md). That page measures Hafiz only: vendor memory benchmarks are
mostly self-run on different setups, so it makes no cross-product claims.
