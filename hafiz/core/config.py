"""Configuration management for Hafiz.

Loads settings from hafiz.toml with environment variable overrides.
Env vars use HAFIZ_ prefix with double-underscore nesting:
  HAFIZ_DATABASE__URL=postgresql+asyncpg://...
  HAFIZ_EMBEDDING__MODEL=nomic-ai/nomic-embed-text-v1.5
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

CONFIG_FILENAME = "hafiz.toml"


def config_search_paths() -> list[Path]:
    """Search order for the config file. Computed fresh each call so that
    tests (and cwd-changing users) see a consistent view — the module-
    level captured values would bake in whatever ``Path.home()`` /
    ``Path.cwd()`` were at import time."""
    paths = [
        Path.cwd() / CONFIG_FILENAME,
        Path.home() / ".config" / "hafiz" / CONFIG_FILENAME,
    ]
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            paths.append(Path(appdata) / "hafiz" / CONFIG_FILENAME)
    else:
        paths.append(Path("/etc/hafiz") / CONFIG_FILENAME)
    return paths


# Back-compat alias for any external readers that were importing this
# directly. The list is a snapshot at import time — callers wanting a
# live view should use ``config_search_paths()`` instead.
CONFIG_SEARCH_PATHS = config_search_paths()


def find_config_file() -> Path | None:
    """Find the first existing hafiz.toml in search paths."""
    for path in config_search_paths():
        if path.is_file():
            return path
    return None


def load_toml(path: Path) -> dict:
    """Load and parse a TOML file."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def user_config_path() -> Path:
    """Where ``init`` writes a config when the user has none."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "hafiz" / CONFIG_FILENAME
    return Path.home() / ".config" / "hafiz" / CONFIG_FILENAME


DEFAULT_CONFIG_TEMPLATE = """\
# Hafiz configuration — written by `hafiz init`.
# Every value here is also settable via env (HAFIZ_DATABASE__URL, …)
# and via `hafiz config set <key> <value>`.

[database]
# A single file — no server to install, no database to create.
# Switch to Postgres for a shared or multi-machine install:
#   url = "postgresql+asyncpg://postgres:postgres@localhost:5432/hafiz"
# Already have data? `hafiz migrate-backend --to <url>` moves it across
# rather than starting over; re-ingesting cannot recover your annotations.
url = "{database_url}"

[embedding]
model = "{embedding_model}"
provider = "fastembed"
dimensions = {dimensions}
# device = "auto"   # "cpu" never touches the GPU; "gpu" requires CUDA

[workspace]
# The directory containing the projects you want indexed.
root = "{workspace_root}"
projects = []
ignore = [".git", "node_modules", "__pycache__", ".venv", "dist", "build"]
"""


def write_default_config(
    path: Path | None = None,
    *,
    workspace_root: Path | None = None,
) -> Path:
    """Write a working config, and refuse to clobber an existing one.

    First-run friction was the largest drop-off in the install path, and
    the advice it replaced (`cp hafiz.toml.example hafiz.toml`) assumed a
    cloned repo — which a `pipx install hafiz-memory` user does not have. The
    defaults here are the ones the code already uses, so the file is a
    starting point to edit rather than a set of decisions to make before
    anything works.
    """
    path = path or user_config_path()
    if path.exists():
        raise FileExistsError(path)

    # Built from the sub-models' own field defaults, NOT from
    # ``HafizSettings()`` — that merges environment overrides, so a
    # throwaway `HAFIZ_DATABASE__URL=…` in the current shell would be
    # frozen into the user's config file permanently.
    database = DatabaseSettings()
    embedding = EmbeddingSettings()
    content = DEFAULT_CONFIG_TEMPLATE.format(
        database_url=database.url,
        embedding_model=embedding.model,
        dimensions=embedding.dimensions,
        workspace_root=(workspace_root or Path.cwd()).as_posix(),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _default_database_url() -> str:
    """Where a fresh install keeps its brain: a single file, no server.

    Postgres was the default until 2026-09-06. It is still fully supported
    and still the right answer for a shared or multi-machine install — but it
    is the wrong thing to *require* of someone who just wants to try hafiz,
    and "install Postgres, install pgvector, create a database" was the
    largest drop-off in the install path.

    Derived from :func:`hafiz.core.dialect.default_db_path` rather than
    written out here, so there is one definition of where the store lives. A
    hardcoded literal would also have ignored ``XDG_DATA_HOME``, quietly
    disagreeing with every other caller.

    Only reachable by installs with **no config file and no ``HAFIZ_*``
    override** — both outrank this — so switching the default cannot move an
    existing user's database out from under them. To move one deliberately:
    ``hafiz migrate-backend``.
    """
    from hafiz.core.dialect import default_db_path

    return f"sqlite:///{default_db_path()}"


class DatabaseSettings(BaseModel):
    url: str = Field(default_factory=_default_database_url)


class EmbeddingSettings(BaseModel):
    model: str = "nomic-ai/nomic-embed-text-v1.5"
    provider: str = "fastembed"
    dimensions: int = 768
    device: Literal["auto", "cpu", "gpu"] = "auto"
    # Conservative CPU-safe default. ONNX attention is O(n²) in sequence
    # length; a ~2 KB part is ~512 tokens and keeps peak RSS bounded on
    # a 16 GB laptop. GPU hosts can safely raise this via `hafiz config set`
    # or `hafiz doctor --apply`. See: workitems/done/tunable-registry.md.
    max_part_chars: int = 2_000


class RerankSettings(BaseModel):
    """Cross-encoder reranking of recall results (second-stage precision).

    Vector similarity compresses signal and noise into a narrow band; a
    cross-encoder re-scores the top-K candidates against the query and
    separates them sharply. Applied to annotation recall only (not code
    search or per-turn prefetch). The model ships with fastembed — no extra
    dependency — and loads lazily on first use.
    """

    enabled: bool = True
    model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~90 MB on disk
    # Over-fetch this multiple of the requested limit before reranking, so the
    # cross-encoder has real candidates to reorder (it can only reorder what
    # vector recall surfaced).
    candidate_multiplier: int = 3
    # Clean and split long or dictated queries before scoring (see
    # hafiz/core/condense.py). A cross-encoder scores one (query, memory) pair,
    # so a 1,000-char prompt covering four topics matches none of them; on a
    # replay of 120 real long prompts this took the hit rate from 47% to 82%
    # while short prompts searched exactly as before.
    condense_queries: bool = True


class RecallSettings(BaseModel):
    """How observation recall finds candidates, before the cross-encoder.

    Recall is a vector search; an embedding smears exact strings (a port, an
    error code, a file name), so a full-text channel runs beside it and its
    hits join the vector candidates *before* reranking. The reranker and the
    ``--min-score`` floor decide what survives; the channel only widens what
    they get to judge. It runs only when reranking does: with no cross-encoder
    to arbitrate, lexical hits would displace vector hits on nothing but a
    keyword-rank guess, and ``--no-rerank`` is the mode that promises pure
    vector order.
    """

    keyword_channel: bool = True
    # Most keyword-only candidates added per searched text. Small on purpose:
    # each one costs a cross-encoder pass, and the channel exists for the few
    # rows a vector search misses, not for a second full result list.
    keyword_candidates: int = 6
    # The cross-encoder can score a short, plainly worded memory near zero
    # against a chatty prompt that is about exactly it ("what did we settle on
    # for X" vs "Switched to Y because Z"), and the ``--min-score`` floor then
    # drops the one row that mattered. When the closest vector match is at
    # least this similar, it is kept anyway — one row at most, marked
    # ``strong_match``. Replayed on a real 3,270-annotation store: 38 of 515
    # recent prompts that recalled nothing now recall one row, about 6 in 10
    # on topic and the rest loosely related; 40 off-topic prompts stay silent
    # (closest 0.63). Set 1.0 to turn it off.
    strong_match: float = 0.70
    # A second, lower bar for the same one-row safety net, used only when the
    # floor would leave nothing: the closest vector match is kept if the
    # reranker *also* ranks it first, preferring it at least 4x over its
    # runner-up, and its cosine is at least this. Memories that answer a
    # question indirectly ("can I use sqlite in tests?" vs "Tests run against a
    # real Postgres container") rank first but score near zero. The reranker's
    # margin alone does not separate good rescues from bad ones; this bar does.
    # Replayed on a real store: at 0.60, 15 of 515 prompts that recalled
    # nothing gain one row (about 9 on topic, 3 loosely related, 3 not) and 40
    # off-topic prompts stay silent; at 0.54 one off-topic prompt (0.59)
    # leaked. Set 1.0 to turn it off.
    agreement_match: float = 0.60


class DedupSettings(BaseModel):
    """Near-duplicate detection for annotation writes — write hygiene.

    The "supersede on contradiction" contract is a behavioral guarantee
    agents can silently skip. Detection makes the conflict *visible* on
    write: ``store_annotation`` runs one cosine query against live
    annotations of the same kind/project and surfaces any that clear
    ``threshold``. Hafiz detects *similarity*, never *contradiction* — the
    semantic call (supersede? refine? unrelated?) stays with the agent/user.

    Default is surface-only: the write always succeeds and the duplicates
    ride back in the result. ``strict`` flips it to fail-closed — the write
    is refused unless the caller passes ``--supersedes`` or
    ``--allow-duplicate`` — for users who want a hard rail. Never applies to
    ``note`` (the firehose capture path).
    """

    enabled: bool = True
    # Cosine similarity at/above which an existing live annotation counts as a
    # near-duplicate. 0.88 catches genuine restatements while leaving room for
    # distinct-but-related facts (which routinely sit in the 0.80–0.87 band).
    threshold: float = 0.88
    # Fail-closed instead of surface-only. Off by default — a blocking gate
    # that can't tell "contradicts" from "merely similar" trains callers to
    # reflexively bypass it.
    strict: bool = False
    # Cap on how many duplicates to surface per write.
    max_candidates: int = 5


class AnnotationSettings(BaseModel):
    """Write hygiene for annotation *shape*, as distinct from duplication.

    ``kind`` is the only schema an annotation has, so a decision, its
    rationale, its scope and its rejected alternatives all get crammed into
    one prose blob. That drives three separate problems: the record is
    injected whole at recall time; the single embedding covering it is the
    centroid of several unrelated topics, which costs precision; and
    near-duplicate detection compares blob to blob, so two records that share
    a decision but differ in rationale don't look alike.

    Measured on a real 1,099-annotation store, the mean length grew from 746
    to 1,127 chars over eight weeks — the walls get taller on their own. This
    is the cheap brake: advisory only, on ``observe`` and never on the
    ``note`` firehose, warning on the tail rather than the median.
    """

    # Warn above this many characters. 1,500 is ~p90 on the measured store:
    # it fires on the 12.7% of rows that hold 23.5% of all annotation text,
    # and stays quiet for the median 951-char record. Set to 0 to disable.
    max_recommended_chars: int = 1500

    # The read-side half of the same problem: how much of a record `compact`
    # and `md` inject. Those two formats exist to be piped into a prompt;
    # `json` and `rich` always carry the full text, so nothing is unreachable.
    # Records at or under this pass through whole — 480 chars (~120 tokens)
    # trims the long tail while leaving short, single-claim records untouched,
    # which is also what keeps the extraction cost near zero. 0 disables it.
    snippet_chars: int = 480


class DistillSettings(BaseModel):
    """How the promotable backlog is assembled — the sleep-time distill loop.

    ``distill`` stays a scanner: it groups raw captures by theme and hands
    back an ``observe --derived-from`` scaffold per theme. Hafiz never calls
    an LLM, so the synthesis judgement belongs to whoever reads the output —
    "automatic" here means the backlog is assembled, drained and surfaced
    automatically, not that beliefs are written automatically.
    """

    # Cosine similarity at/above which two **notes** land in one theme.
    # Deliberately far below ``dedup.threshold`` (0.88): dedup asks "is this
    # the same claim restated?", clustering asks "are these about the same
    # thing?". A theme is a much looser join, and at 0.88 nothing groups.
    #
    # This value was tuned on notes and only ever applied to notes; see
    # ``cluster_threshold_messages`` for why it must not govern transcript
    # turns as well.
    cluster_threshold: float = 0.65

    # The same, for source-layer transcript turns. Higher on purpose, and the
    # gap is not a preference — it is the density difference between two
    # corpora. Notes are deliberate, hand-written and topically diverse.
    # Turns from one work session share vocabulary and framing, so under
    # single-linkage almost every adjacent pair clears a loose bar and one
    # chain absorbs the corpus. Measured on the live store at 0.65: one theme
    # held 366 of 400 turns and ~nothing was of a readable size — and it did
    # that at every corpus size tried (39 of 50, 105 of 120), so it was never
    # a corpus-size problem. At 0.78: 21 readable themes.
    cluster_threshold_messages: float = 0.78

    # Source-layer turns pulled into the candidate window. Was a hardcoded
    # 50 taken oldest-first, which on a busy window surfaced the least
    # relevant end of it.
    message_limit: int = 50

    # Embedded turns pulled in *for clustering only*, separate from the
    # readable candidates above. These two numbers answer different
    # questions and must not share one cap: `message_limit` bounds how much
    # raw text a reader is handed, while this bounds the corpus themes are
    # grouped from. Sharing one cap made theme quality hostage to the embed
    # ratio — measured on a real 30-day window, only 8.2% of 46,922 turns
    # carry a vector (a 30-token floor plus tool-result suppression, both
    # deliberate), so a 50-row candidate slice offered clustering ~4 rows
    # and produced 4 themes of which 3 were singletons.
    #
    # Clustering is O(n²) in this number: the similarity matrix at 400 is
    # ~1.3 MB and the vectors ~2.4 MB, which is why it is capped at all
    # rather than reading the whole window.
    theme_corpus_limit: int = 400

    # Most members one theme may hold. Oversized clusters are **split into
    # parts, never truncated**: a theme's scaffold cites every member because
    # citing is what drains the queue, so dropping ids to shorten the command
    # would strand those captures in the backlog permanently.
    #
    # This is a correctness cap, not cosmetics. Single-linkage chaining
    # produced an 80-member theme on the live store (366 before the message
    # threshold was separated), whose `--derived-from` was 80 uuids — long
    # enough that nobody would run it, which strands the whole theme just as
    # effectively as truncation would. A chained cluster is not one topic
    # anyway: at that size its ends share nothing.
    #
    # 0 disables splitting.
    max_theme_size: int = 12

    # Cosine at/above which two *message* members of one theme count as the
    # same text and fold onto one representative. Repeats are still cited by
    # the scaffold — citing is what drains — they just stop inflating the
    # theme, which matters because themes sort by size and twelve copies of
    # one string sorted ahead of a real topic.
    #
    # Well above [dedup] threshold (0.88) on purpose: dedup asks "is this the
    # same claim restated?", this asks the narrower "is this the same text?".
    # The case that prompted it is harness-injected skill preambles ("Base
    # directory for this skill: ...") at 0.99-1.00, measured at 57 of 197
    # multi-member theme members. Notes are exempt: a note is deliberate and a
    # repeated one is a signal. 1.0 effectively disables it.
    collapse_threshold: float = 0.98

    # ``--brief`` gates. The backlog only earns an interruption when it is
    # either big enough or old enough; either condition fires it. Below both,
    # ``--brief`` prints nothing at all, so a session hook can pipe it
    # straight into context without filtering.
    brief_min_pending: int = 3
    brief_min_age_days: float = 2.0

    # Themes rendered by ``--brief``, and members shown per theme. Brief has
    # to stay cheap enough to inject on every session start.
    brief_max_themes: int = 5
    brief_max_members: int = 4


class IngestSettings(BaseModel):
    """Policy caps for the ingest pipeline — hard guards, not probed."""

    # Skip any file larger than this (bytes). Minified bundles, vendored
    # build output, and accidentally-committed binaries can sneak past the
    # binary-content probe; this stops them from OOM-ing the embedder.
    # 2 MB comfortably covers every hand-authored file we care about while
    # rejecting the classes of file that blow memory.
    max_file_bytes: int = 2_097_152  # 2 MB


class TelemetrySettings(BaseModel):
    """Local-only record of what was retrieved, so the store can be evaluated.

    Hafiz could not answer the most basic question about itself: which
    annotations have ever been recalled, which surfaced and were useful, and
    which have never come up once. Answering "is this earning its keep?" for a
    3.5-week deployment required parsing 169 Claude Code transcripts, because
    hafiz kept no record of its own reads. Every quality mechanism that might
    grow from here — decaying dead knowledge, promoting proven knowledge,
    noticing that recall quality regressed — needs data it wasn't collecting.

    What's stored is a new *category* of data for this store: the query text is
    what you were **looking for**, not what you concluded. It never leaves the
    machine, and it inherits the source layer's guarantees — bounded retention,
    reachable by ``forget``, included in ``export``. Set ``retrieval = false``
    to record nothing.
    """

    retrieval: bool = True
    # Matches the communications default. Long enough to see a month-over-month
    # trend, short enough that a query log doesn't become a permanent archive.
    retention_days: int = 90
    # Queries below this length are navigational noise ("yes", "continue") and
    # tell you nothing about what the store was asked for.
    min_query_chars: int = 3


class DaemonSettings(BaseModel):
    """The warm daemon that keeps the embedding model and DB pool hot.

    ``idle_timeout`` is the seconds of inactivity before the daemon exits.
    **Set it to 0 to keep the daemon hot indefinitely** — the right choice
    when another process consumes hafiz continuously, where a 30-minute
    shutdown means paying the ~0.9s model-load cost again on the next
    request after every quiet spell.

    Configurable rather than hardcoded because the trade is the user's, not
    ours: a laptop that runs one query an hour wants the memory back, and a
    machine hosting a hafiz-backed service does not.
    """

    idle_timeout: float = 1800.0  # 30 minutes; 0 disables shutdown


class HooksSettings(BaseModel):
    """Budgets for the agent recall hooks (``hafiz hook session|prompt``).

    Both numbers exist because the hook runs inside someone else's process.
    Claude Code truncates hook output over 10,000 characters (it saves the
    full text to a file and the model sees only a ~2 KB preview), so the
    output cap sits safely below that. A hook that outruns its time budget
    must give up silently rather than stall the user's turn.
    """

    # Hard cap on characters printed per hook call. Pins fill it first.
    max_chars: int = Field(default=9000, ge=500)
    # Whole-call wall-clock budget, daemon spawn and model load included.
    timeout_seconds: float = Field(default=20.0, gt=0)
    # When a prompt recalls no observation, fall back to the best matching turns
    # from EARLIER agent conversations (never the current one; never forgotten or
    # past-retention ones). 0.70 cosine kept every useful hit in a replay of 40
    # empty-recall prompts and let a minority of the noise through.
    transcript_fallback: bool = True
    transcript_min_score: float = Field(default=0.70, ge=0, le=1)
    transcript_limit: int = Field(default=2, ge=0)


class WorkspaceSettings(BaseModel):
    root: str = "."
    projects: list[str] = Field(default_factory=list)
    ignore: list[str] = Field(
        default_factory=lambda: [
            ".git",
            "node_modules",
            "__pycache__",
            ".venv",
            "dist",
            "build",
        ]
    )


class HafizSettings(BaseSettings):
    """Main settings object. Loaded from hafiz.toml + env var overrides."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_prefix="HAFIZ_",
        env_nested_delimiter="__",
    )

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    recall: RecallSettings = Field(default_factory=RecallSettings)
    dedup: DedupSettings = Field(default_factory=DedupSettings)
    annotations: AnnotationSettings = Field(default_factory=AnnotationSettings)
    distill: DistillSettings = Field(default_factory=DistillSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    daemon: DaemonSettings = Field(default_factory=DaemonSettings)
    hooks: HooksSettings = Field(default_factory=HooksSettings)
    workspace: WorkspaceSettings = Field(default_factory=WorkspaceSettings)


def env_overridden_keys(environ: dict[str, str] | None = None) -> set[tuple[str, str]]:
    """``(section, key)`` pairs that a ``HAFIZ_<SECTION>__<KEY>`` env var sets.

    Only two-level names are recognised, which is the whole shape of this
    config (``[database] url`` → ``HAFIZ_DATABASE__URL``).
    """
    environ = environ if environ is not None else dict(os.environ)
    out: set[tuple[str, str]] = set()
    for name in environ:
        if not name.startswith("HAFIZ_"):
            continue
        remainder = name[len("HAFIZ_") :]
        if "__" not in remainder:
            continue
        section, _, key = remainder.partition("__")
        if section and key and "__" not in key:
            out.add((section.lower(), key.lower()))
    return out


#: Sections hafiz once read and no longer does. Settings reject unknown keys,
#: so a config file written by an older ``hafiz init`` would stop every command
#: from loading; these are dropped on read instead. ``llm`` belonged to the
#: removed API-key extraction path, ``graph`` to the removed code graph.
RETIRED_SECTIONS = ("llm", "graph")


def load_settings() -> HafizSettings:
    """Load settings from hafiz.toml (if found), with env var overrides.

    TOML values are passed as init kwargs, and in pydantic-settings init
    arguments outrank environment variables. Left alone, that inverts the
    documented resolution order — ``env → hafiz.toml → sticky → default``
    — and an override like ``HAFIZ_EMBEDDING__DEVICE=cpu hafiz ingest .``
    is silently ignored for any key the config file happens to set.

    So any key an env var addresses is dropped from the init kwargs,
    leaving pydantic-settings' env source to supply it. That restores the
    documented precedence exactly, without a custom settings source.
    """
    config_path = find_config_file()
    if not config_path:
        return HafizSettings()

    toml_data = load_toml(config_path)
    for section in RETIRED_SECTIONS:
        toml_data.pop(section, None)
    for section, key in env_overridden_keys():
        values = toml_data.get(section)
        if isinstance(values, dict):
            values.pop(key, None)
    return HafizSettings(**toml_data)


# Singleton for convenience
_settings: HafizSettings | None = None


def get_settings() -> HafizSettings:
    """Get the global settings instance (lazy-loaded)."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def reset_settings() -> None:
    """Reset the cached settings (useful for testing)."""
    global _settings
    _settings = None
