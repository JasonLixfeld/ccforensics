from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .attribution import (
    backfill_spawn_depths,
    backfill_spawn_totals,
    find_invariant_violators,
    recompute_session_rollups,
)
from .jsonl import _dedup_preference, annotate_cost, dedup_key, parse_file
from .models import SpawnMeta, TranscriptEntry, load_meta_json
from .paths import claude_home, claude_plugins_cache_dir, decode_project_dirname
from .registry import populate_registry
from .skills import build_resolver_from_paths, populate_from_session_files
from .thrash import SubagentSpawnInfo, populate_session_signals, primary_model
from .tree import discover_spawn

logger = logging.getLogger("ccforensics.index")

_AUTOCOMPACT_FILENAME = re.compile(r"^agent-acompact-([0-9a-f]+)\.jsonl$", re.IGNORECASE)
_SUBAGENT_FILENAME = re.compile(r"^agent-([0-9a-f]+)\.jsonl$", re.IGNORECASE)
_WORKFLOW_AGENT_RE = re.compile(
    r"subagents/workflows/wf_[^/]+/agent-([0-9a-f]+)\.jsonl$", re.IGNORECASE
)

# Parent transcripts held in memory during a reconcile walk. Small enough to
# stay bounded on a huge corpus, large enough that a session's main file plus
# a few nested-spawn parents coexist.
_PARENT_CACHE_MAX = 8

_COMMAND_WRAPPER_RE = re.compile(
    r"<command-(name|message|args)>.*?</command-\1>",
    re.DOTALL,
)
_LOCAL_WRAPPER_RE = re.compile(
    r"<(local-command-(?:caveat|stdout|stderr)|bash-(?:input|stdout|stderr))>.*?</\1>",
    re.DOTALL,
)
_IDE_ATTACHMENT_RE = re.compile(
    r"<ide[^>]*>.*?<file[^>]*>(?P<path>[^<]+)</file>.*?</ide[^>]*>",
    re.DOTALL,
)
_HOOK_INJECTION_MARKER = "<session-start-hook>"


def _sanitize_prompt(text: str) -> str:
    """Strip wrappers, replace IDE attachments, collapse whitespace, cap at 1000.
    Empty result is meaningful — callers fall through to the next candidate."""
    text = _LOCAL_WRAPPER_RE.sub("", text)
    text = _COMMAND_WRAPPER_RE.sub("", text)
    text = _IDE_ATTACHMENT_RE.sub(lambda m: f"\U0001f4ce {m.group('path').strip()}", text)
    text = " ".join(text.split())
    return text[:1000]


def _is_pure_hook_injection(text: str) -> bool:
    """Heuristic: length-gated marker check to skip hook-bootstrap blobs as summaries.

    Returns True only when the text both contains the ``<session-start-hook>``
    marker AND exceeds 500 characters. Real hook-bootstrap payloads are
    multi-KB, so 500 comfortably separates them from a legitimate user
    message that merely mentions the marker string (e.g., a user asking
    about hooks) while still matching any plausible bootstrap blob.
    """
    return _HOOK_INJECTION_MARKER in text and len(text) > 500


CURRENT_SCHEMA_VERSION = 8

MIGRATIONS: list[list[str]] = [
    [
        """CREATE TABLE files (
            path            TEXT PRIMARY KEY,
            mtime_ns        INTEGER NOT NULL,
            size            INTEGER NOT NULL,
            session_id      TEXT NOT NULL,
            kind            TEXT NOT NULL,
            agent_id        TEXT,
            schema_version  TEXT,
            parse_warnings  INTEGER NOT NULL DEFAULT 0,
            last_parsed_at  INTEGER NOT NULL
        )""",
        "CREATE INDEX idx_files_session ON files(session_id)",
        """CREATE TABLE messages (
            dedup_key                   TEXT PRIMARY KEY,
            file_path                   TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
            session_id                  TEXT NOT NULL,
            uuid                        TEXT,
            parent_uuid                 TEXT,
            source_tool_use_id          TEXT,
            source_tool_assistant_uuid  TEXT,
            tool_use_id                 TEXT,
            tool_name                   TEXT,
            agent_id                    TEXT,
            role                        TEXT NOT NULL,
            type                        TEXT NOT NULL,
            model                       TEXT,
            ts                          INTEGER NOT NULL,
            is_sidechain                INTEGER NOT NULL DEFAULT 0,
            is_meta                     INTEGER NOT NULL DEFAULT 0,
            input_tokens                INTEGER,
            output_tokens               INTEGER,
            cache_creation              INTEGER,
            cache_read                  INTEGER,
            cost_usd                    REAL,
            raw_pointer                 INTEGER
        )""",
        "CREATE INDEX idx_messages_session ON messages(session_id)",
        "CREATE INDEX idx_messages_tool_use_id ON messages(tool_use_id)",
        "CREATE INDEX idx_messages_source_tool ON messages(source_tool_use_id)",
        "CREATE INDEX idx_messages_agent ON messages(agent_id)",
        "CREATE INDEX idx_messages_ts ON messages(ts)",
        # ``parent_message_dedup_key`` uses ``ON DELETE SET NULL`` so that
        # re-reconciling a main session file (which purges-then-reinserts its
        # messages) doesn't crash on the FK when a subagent spawn from a prior
        # run still references one of those messages. The post-walk
        # orphan-spawn re-resolve pass re-establishes the linkage using the
        # freshly parsed parent entries — see ``_reresolve_spawns_for_sessions``.
        """CREATE TABLE subagent_spawns (
            spawn_id                  TEXT PRIMARY KEY,
            parent_session_id         TEXT NOT NULL,
            parent_message_dedup_key  TEXT REFERENCES messages(dedup_key) ON DELETE SET NULL,
            child_agent_id            TEXT,
            child_file_path           TEXT,
            subagent_type             TEXT,
            description               TEXT,
            model                     TEXT,
            ts_spawned                INTEGER NOT NULL,
            ts_returned               INTEGER,
            total_cost_usd            REAL,
            total_input               INTEGER,
            total_output              INTEGER,
            total_cache_create        INTEGER,
            total_cache_read          INTEGER
        )""",
        "CREATE INDEX idx_spawns_session ON subagent_spawns(parent_session_id)",
        "CREATE INDEX idx_spawns_type ON subagent_spawns(subagent_type)",
        """CREATE TABLE skill_activations (
            id                       INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id               TEXT NOT NULL,
            skill_path               TEXT NOT NULL,
            skill_name               TEXT NOT NULL,
            plugin_name              TEXT,
            source                   TEXT NOT NULL,
            activated_at             INTEGER NOT NULL,
            activated_by_dedup_key   TEXT,
            content_size             INTEGER,
            estimated_cost_usd       REAL,
            estimated_cost_band_usd  REAL
        )""",
        "CREATE INDEX idx_skills_session ON skill_activations(session_id)",
        "CREATE INDEX idx_skills_plugin ON skill_activations(plugin_name)",
        """CREATE TABLE plugins (
            name           TEXT PRIMARY KEY,
            version        TEXT,
            install_path   TEXT NOT NULL,
            scope          TEXT,
            manifest_json  TEXT
        )""",
        """CREATE TABLE user_level_artifacts (
            path  TEXT PRIMARY KEY,
            kind  TEXT NOT NULL,
            name  TEXT NOT NULL
        )""",
        """CREATE TABLE session_summaries (
            session_id       TEXT PRIMARY KEY,
            project_path     TEXT,
            project_display  TEXT,
            started_at       INTEGER NOT NULL,
            last_active_at   INTEGER NOT NULL,
            duration_s       INTEGER NOT NULL,
            turn_count       INTEGER NOT NULL,
            total_cost_usd   REAL,
            summary_text     TEXT,
            summary_source   TEXT
        )""",
        """CREATE TABLE session_rollups (
            session_id     TEXT NOT NULL,
            bucket_kind    TEXT NOT NULL,
            bucket_name    TEXT NOT NULL,
            cost_usd       REAL NOT NULL,
            input_tokens   INTEGER NOT NULL,
            output_tokens  INTEGER NOT NULL,
            cache_create   INTEGER NOT NULL,
            cache_read     INTEGER NOT NULL,
            PRIMARY KEY (session_id, bucket_kind, bucket_name)
        )""",
        "PRAGMA user_version = 1",
    ],
    # v1 → v2: rebuild ``subagent_spawns`` so its FK to ``messages.dedup_key``
    # is ``ON DELETE SET NULL`` instead of the default NO ACTION. Existing
    # rows carry valid dedup_keys (populated by the same code path that still
    # exists post-migration), so the data copy is safe. Indexes are attached
    # to the renamed table and get dropped with it; we recreate them.
    [
        "ALTER TABLE subagent_spawns RENAME TO _subagent_spawns_v1",
        """CREATE TABLE subagent_spawns (
            spawn_id                  TEXT PRIMARY KEY,
            parent_session_id         TEXT NOT NULL,
            parent_message_dedup_key  TEXT REFERENCES messages(dedup_key) ON DELETE SET NULL,
            child_agent_id            TEXT,
            child_file_path           TEXT,
            subagent_type             TEXT,
            description               TEXT,
            model                     TEXT,
            ts_spawned                INTEGER NOT NULL,
            ts_returned               INTEGER,
            total_cost_usd            REAL,
            total_input               INTEGER,
            total_output              INTEGER,
            total_cache_create        INTEGER,
            total_cache_read          INTEGER
        )""",
        "INSERT INTO subagent_spawns SELECT * FROM _subagent_spawns_v1",
        "DROP TABLE _subagent_spawns_v1",
        "CREATE INDEX idx_spawns_session ON subagent_spawns(parent_session_id)",
        "CREATE INDEX idx_spawns_type ON subagent_spawns(subagent_type)",
        "PRAGMA user_version = 2",
    ],
    # v2 → v3: add messages.service_tier column and new message_tool_uses
    # table (one row per tool_use block on an assistant message — the writer
    # currently stores only the first). ``UPDATE files SET mtime_ns = 0``
    # forces cold backfill on next reconcile so existing data populates.
    [
        "ALTER TABLE messages ADD COLUMN service_tier TEXT",
        """CREATE TABLE message_tool_uses (
            message_dedup_key  TEXT NOT NULL REFERENCES messages(dedup_key) ON DELETE CASCADE,
            ordinal            INTEGER NOT NULL,
            tool_use_id        TEXT NOT NULL,
            tool_name          TEXT NOT NULL,
            mcp_server         TEXT,
            args_size_bytes    INTEGER NOT NULL,
            PRIMARY KEY (message_dedup_key, ordinal)
        )""",
        "CREATE INDEX idx_mtu_tool_name ON message_tool_uses(tool_name)",
        "CREATE INDEX idx_mtu_mcp_server ON message_tool_uses(mcp_server) WHERE mcp_server IS NOT NULL",
        "UPDATE files SET mtime_ns = 0",
        "PRAGMA user_version = 3",
    ],
    # v3 → v4: thrash detection metadata. Adds three columns to
    # session_rollups (score, score_version, escalation_event JSON) plus a
    # new session_signals table keyed by (session_id, signal_type) that
    # holds per-signal counts + evidence JSON. ``thrash_score_version``
    # tracks the SIGNAL_VERSION constant in ``thrash.py`` so threshold or
    # weight changes invalidate prior scores. None of these participate
    # in the bucket-attribution invariant; they are pure metadata.
    # ``UPDATE files SET mtime_ns = 0`` forces cold backfill so existing
    # sessions get signals populated on the next reconcile.
    [
        "ALTER TABLE session_rollups ADD COLUMN thrash_score REAL",
        "ALTER TABLE session_rollups ADD COLUMN thrash_score_version INTEGER",
        "ALTER TABLE session_rollups ADD COLUMN escalation_event TEXT",
        """CREATE TABLE session_signals (
            session_id     TEXT NOT NULL,
            signal_type    TEXT NOT NULL,
            count          INTEGER NOT NULL,
            evidence       TEXT NOT NULL,
            signal_version INTEGER NOT NULL,
            PRIMARY KEY (session_id, signal_type)
        )""",
        "CREATE INDEX idx_signals_session ON session_signals(session_id)",
        "UPDATE files SET mtime_ns = 0",
        "PRAGMA user_version = 4",
    ],
    # v4 → v5: per-TTL cache-creation token split + speed capture.
    # ``cache_creation_1h`` / ``cache_creation_5m`` populate from
    # ``usage.cache_creation.ephemeral_*_input_tokens`` (emitted by Claude
    # Code when ``ENABLE_PROMPT_CACHING_1H`` is active — default on Max
    # since 2.1.108). 1h tokens price at 2.0x input vs 5m at 1.25x —
    # collapsing them caused systematic under-counting on 1h-cache-heavy
    # sessions. ``speed`` captures the ``usage.speed`` field (``standard``
    # or ``fast``) as a precursor to fast-mode pricing. The legacy
    # ``cache_creation`` column stays as the total for back-compat; new
    # rows fill the split, old rows leave it NULL (cost recomputes from
    # total at 5m rate to preserve prior semantics).
    # ``UPDATE files SET mtime_ns = 0`` forces cold backfill so existing
    # sessions re-price with the split.
    [
        "ALTER TABLE messages ADD COLUMN cache_creation_1h INTEGER",
        "ALTER TABLE messages ADD COLUMN cache_creation_5m INTEGER",
        "ALTER TABLE messages ADD COLUMN speed TEXT",
        "UPDATE files SET mtime_ns = 0",
        "PRAGMA user_version = 5",
    ],
    # v5 → v6: dynamic-workflow attribution. Workflow-tool agents live at
    # ``<enc>/<sess>/subagents/workflows/wf_<id>/agent-<hex>.jsonl`` — two
    # levels below ``subagents/`` — so the pre-v6 ``_classify_file`` mislabeled
    # them as ``main`` sessions named ``agent-<hex>`` (and ``journal``). Purge
    # those phantom rows, drop the workflow files rows (CASCADE removes their
    # messages), then cold-reconcile so the files re-classify into the new
    # ``workflow:<name>`` bucket.
    [
        "DELETE FROM session_rollups WHERE session_id LIKE 'agent-%' OR session_id = 'journal'",
        "DELETE FROM session_summaries WHERE session_id LIKE 'agent-%' OR session_id = 'journal'",
        "DELETE FROM session_signals WHERE session_id LIKE 'agent-%' OR session_id = 'journal'",
        "DELETE FROM skill_activations WHERE session_id LIKE 'agent-%' OR session_id = 'journal'",
        "DELETE FROM messages WHERE session_id LIKE 'agent-%' OR session_id = 'journal'",
        "DELETE FROM files WHERE path LIKE '%/subagents/workflows/%'",
        "UPDATE files SET mtime_ns = 0",
        "PRAGMA user_version = 6",
    ],
    # v6 → v7: nested (depth-3+) subagent attribution. A subagent that spawns
    # its own subagent writes the child *flat* into ``<sess>/subagents/``, so
    # the path alone can't distinguish it from a main-loop spawn — only
    # meta.json's ``parentAgentId`` can. Pre-v7, spawn discovery always scanned
    # the main session file, so a nested child bound to whichever unrelated
    # Agent/Task call happened to precede it (or to nothing at all). Record the
    # real parent agent plus a computed depth, then cold-reconcile so existing
    # transcripts re-resolve against the correct parent transcript.
    [
        "ALTER TABLE subagent_spawns ADD COLUMN parent_agent_id TEXT",
        "ALTER TABLE subagent_spawns ADD COLUMN spawn_depth INTEGER",
        "CREATE INDEX idx_spawns_parent_agent ON subagent_spawns(parent_agent_id)",
        "UPDATE files SET mtime_ns = 0",
        "PRAGMA user_version = 7",
    ],
    # v7 → v8: track a subagent's ``agent-<hex>.meta.json`` sidecar's own
    # ``(mtime_ns, size)`` so incremental reconcile notices when it changes
    # independently of the paired ``.jsonl`` (e.g. ``parentAgentId`` is added
    # or corrected after the transcript has already stabilized). Before this,
    # ``_row_is_unchanged`` only ever looked at the ``.jsonl``'s own stat, so a
    # sidecar-only edit was invisible to the walk forever — the file's
    # (mtime_ns, size) never changes again, so it keeps getting skipped.
    #
    # No ``UPDATE files SET mtime_ns = 0`` here: unlike prior
    # migrations, this one doesn't need a corpus-wide cold reparse. Existing
    # subagent rows get NULL in both new columns, which mismatches any real
    # on-disk sidecar's stat — that mismatch alone is what makes the next
    # walk re-run spawn discovery for exactly the subagent files that have a
    # meta.json, without re-parsing every message in the corpus.
    [
        "ALTER TABLE files ADD COLUMN meta_mtime_ns INTEGER",
        "ALTER TABLE files ADD COLUMN meta_size INTEGER",
        "PRAGMA user_version = 8",
    ],
]


def open_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    cur = conn.execute("PRAGMA user_version")
    current = cur.fetchone()[0]
    if current > CURRENT_SCHEMA_VERSION:
        raise RuntimeError(
            f"index schema version {current} is newer than this ccforensics "
            f"build supports ({CURRENT_SCHEMA_VERSION}). Upgrade ccforensics."
        )
    for target in range(current, CURRENT_SCHEMA_VERSION):
        for ddl in MIGRATIONS[target]:
            conn.execute(ddl)
    conn.commit()


def _classify_file(path: Path) -> tuple[str, str | None, str]:
    """Return ``(kind, agent_id, session_id)``.

    - Main session:  ``<enc>/<sessionId>.jsonl``
    - Subagent:      ``<enc>/<sessionId>/subagents/agent-<hex>.jsonl``
    - Auto-compact:  ``<enc>/<sessionId>/subagents/agent-acompact-<hex>.jsonl``
    - Workflow:      ``<enc>/<sessionId>/subagents/workflows/wf_<id>/agent-<hex>.jsonl``

    Auto-compact files are Claude Code's internal context-compaction
    artifacts (no meta.json, no parent Agent/Task call). They still carry
    billable cost but don't belong in ``subagent_spawns``; they get their
    own bucket at attribution time.

    Dynamic-workflow agents nest two levels below ``subagents/``; they are
    classified as ``subagent`` with the orchestrator session id (the dir
    three levels up) so spawn discovery can link them to the parent
    ``Workflow`` tool_use — see ``discover_spawn(is_workflow=True)``.

    Files under ``subagents/`` that match neither pattern are classified
    as ``subagent`` with ``agent_id=None`` and a warning is logged — never
    silently mislabeled as ``main``.
    """
    wf = _WORKFLOW_AGENT_RE.search(path.as_posix())
    if wf:
        # parents: [0]=wf_<id>, [1]=workflows, [2]=subagents, [3]=<session>
        return ("subagent", wf.group(1), path.parents[3].name)
    name = path.name
    if path.parent.name == "subagents":
        m = _AUTOCOMPACT_FILENAME.match(name)
        if m:
            return ("auto-compact", f"acompact-{m.group(1)}", path.parent.parent.name)
        m = _SUBAGENT_FILENAME.match(name)
        if m:
            return ("subagent", m.group(1), path.parent.parent.name)
        logger.warning(
            "subagent file %s under subagents/ doesn't match agent-<hex>.jsonl; "
            "classifying as subagent with no agent_id",
            path,
        )
        return ("subagent", None, path.parent.parent.name)
    return ("main", None, path.stem)


def _parent_session_path(subagent_path: Path) -> Path:
    """Subagent file → its orchestrator ``<enc>/<sess>.jsonl``.

    Direct subagents nest one level (``<sess>/subagents/``); workflow agents
    nest three (``<sess>/subagents/workflows/wf_<id>/``)."""
    if _WORKFLOW_AGENT_RE.search(subagent_path.as_posix()):
        session_dir = subagent_path.parents[3]
    else:
        session_dir = subagent_path.parent.parent
    return session_dir.parent / f"{session_dir.name}.jsonl"


def _subagents_root(subagent_path: Path) -> Path | None:
    """Nearest enclosing ``subagents/`` directory, or None if not under one."""
    for parent in subagent_path.parents:
        if parent.name == "subagents":
            return parent
    return None


def _nested_parent_agent_path(subagent_path: Path, parent_agent_id: str) -> Path | None:
    """Locate ``agent-<parent_agent_id>.jsonl`` under this session's
    ``subagents/`` tree, or None if it isn't on disk.

    Nested subagents are written *flat* into ``<sess>/subagents/`` regardless
    of depth — only workflow agents get a subdirectory. So the parent is
    usually a plain sibling, but a workflow agent that spawns a nested child
    lives one tree over (``subagents/workflows/wf_<id>/``); the recursive
    search covers that case.
    """
    root = _subagents_root(subagent_path)
    if root is None:
        return None
    filename = f"agent-{parent_agent_id}.jsonl"
    sibling = root / filename
    if sibling.is_file():
        return sibling
    try:
        return next((p for p in root.rglob(filename) if p.is_file()), None)
    except OSError:
        logger.warning("failed to search %s for nested parent %s", root, filename, exc_info=True)
        return None


def _spawn_parent_path(subagent_path: Path, meta: SpawnMeta | None) -> Path:
    """The transcript that emitted this subagent's spawning tool_use.

    For an ordinary main-loop spawn that's the session's main file. When
    meta.json carries ``parentAgentId`` the spawner was itself a subagent
    (depth 3+), so the Agent/Task call lives in *that* agent's transcript —
    scanning the main file instead would silently bind the nested child to
    whichever unrelated Agent call happened to precede it.

    Falls back to the main session file (with a warning) when the named
    parent transcript is missing, which at worst restores the old behaviour.
    """
    if meta is not None and meta.parent_agent_id:
        nested = _nested_parent_agent_path(subagent_path, meta.parent_agent_id)
        if nested is not None:
            return nested
        logger.warning(
            "subagent %s names parentAgentId %s but no agent-%s.jsonl exists; "
            "falling back to the main session file",
            subagent_path,
            meta.parent_agent_id,
            meta.parent_agent_id,
        )
    return _parent_session_path(subagent_path)


def _load_parent_entries_cached(
    parent_path: Path,
    cache: dict[Path, list[TranscriptEntry]],
) -> list[TranscriptEntry]:
    """Bounded cache keyed on ``parent_path``. Missing/unreadable → [].

    Holds a handful of entries rather than one: with nested subagents the walk
    alternates between the (large) main session file and parent *subagent*
    files, and a size-1 cache would re-parse the main file on every switch.
    Cleared wholesale when full — the working set is a single session's
    parents, so a full clear is the right eviction shape.
    """
    if parent_path in cache:
        return cache[parent_path]
    if len(cache) >= _PARENT_CACHE_MAX:
        cache.clear()
    try:
        entries = list(parse_file(parent_path).entries)
    except FileNotFoundError:
        logger.warning(
            "parent session file %s not found; spawn will be unresolvable",
            parent_path,
        )
        entries = []
    except OSError:
        logger.warning(
            "failed to read parent session file %s; spawn will be unresolvable",
            parent_path,
            exc_info=True,
        )
        entries = []
    cache[parent_path] = entries
    return entries


def _reconcile_spawn(
    conn: sqlite3.Connection,
    subagent_path: Path,
    session_id: str,
    agent_id: str | None,
    parent_cache: dict[Path, list[TranscriptEntry]],
) -> bool:
    """Write the subagent_spawns row. Caller must have run reconcile_file first.

    Returns True when this spawn is nested (its parent is another subagent),
    which the walk uses to schedule a post-walk re-resolution pass.
    """
    if agent_id is None:
        logger.warning("subagent %s has no agent_id; skipping spawn discovery", subagent_path)
        return False

    try:
        child_entries = list(parse_file(subagent_path).entries)
    except (FileNotFoundError, OSError):
        logger.warning(
            "subagent file %s vanished mid-reconcile; no spawn row written",
            subagent_path,
            exc_info=True,
        )
        return False

    meta_path = subagent_path.with_suffix(".meta.json")
    meta = load_meta_json(meta_path)

    # meta.json decides which transcript to scan, so it must be read first.
    parent_path = _spawn_parent_path(subagent_path, meta)
    parent_entries = _load_parent_entries_cached(parent_path, parent_cache)

    spawn = discover_spawn(
        parent_session_id=session_id,
        child_agent_id=agent_id,
        child_file_path=subagent_path,
        child_entries=child_entries,
        parent_entries=parent_entries,
        meta=meta,
        is_workflow=bool(_WORKFLOW_AGENT_RE.search(subagent_path.as_posix())),
    )
    if spawn is None:
        return bool(meta and meta.parent_agent_id)

    # Parallel Agent tool_uses in one response share a dedup_key, so looking
    # up messages by uuid or tool_use_id would miss. Compute the key from
    # the raw parent entry and look up by that instead.
    parent_dedup_key: str | None = None
    if spawn.parent_message_uuid is not None:
        raw_parent = next(
            (e for e in parent_entries if e.uuid == spawn.parent_message_uuid),
            None,
        )
        if raw_parent is not None:
            raw_key = dedup_key(raw_parent)
            if raw_key is not None:
                row = conn.execute(
                    "SELECT dedup_key FROM messages WHERE dedup_key=?",
                    (raw_key,),
                ).fetchone()
                if row is not None:
                    parent_dedup_key = row[0]
    if parent_dedup_key is None and spawn.parent_tool_use_id is not None:
        # Fallback: match on the recorded ``tool_use_id`` (useful when the
        # raw parent entry has no ``message.id`` and thus no dedup_key).
        row = conn.execute(
            "SELECT dedup_key FROM messages WHERE session_id=? AND tool_use_id=?",
            (session_id, spawn.parent_tool_use_id),
        ).fetchone()
        if row is not None:
            parent_dedup_key = row[0]
    if parent_dedup_key is None and spawn.parent_message_uuid is not None:
        logger.warning(
            "spawn parent uuid %s / tool_use_id %s not resolvable to a messages row for session %s",
            spawn.parent_message_uuid,
            spawn.parent_tool_use_id,
            session_id,
        )

    # ``spawn_depth`` is intentionally left NULL here — it depends on the whole
    # session's parent chain, so ``attribution.backfill_spawn_depths`` fills it
    # after every file has been indexed.
    conn.execute(
        """INSERT OR REPLACE INTO subagent_spawns (
            spawn_id, parent_session_id, parent_message_dedup_key,
            child_agent_id, child_file_path,
            subagent_type, description, model,
            ts_spawned, ts_returned,
            total_cost_usd, total_input, total_output,
            total_cache_create, total_cache_read,
            parent_agent_id, spawn_depth
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            str(subagent_path),
            spawn.parent_session_id,
            parent_dedup_key,
            spawn.child_agent_id,
            spawn.child_file_path,
            spawn.subagent_type,
            spawn.description,
            spawn.model_hint,
            int(spawn.ts_spawned.timestamp()),
            None,
            None,
            None,
            None,
            None,
            None,
            spawn.parent_agent_id,
            None,
        ),
    )
    return spawn.parent_agent_id is not None


def _reresolve_spawns_for_sessions(
    conn: sqlite3.Connection,
    session_ids: set[str],
    parent_cache: dict[Path, list[TranscriptEntry]],
) -> None:
    """Re-run spawn discovery for every subagent in the given sessions.

    Needed because reconciling a main session file DELETEs its ``messages``
    rows before re-inserting them, which under the v2 ``ON DELETE SET NULL``
    FK cascades every pointing spawn's ``parent_message_dedup_key`` to NULL.
    ``_reconcile_spawn`` writes via INSERT OR REPLACE, so re-running it on
    subagent files whose own mtime didn't change is safe and idempotent.
    """
    for sid in session_ids:
        rows = conn.execute(
            "SELECT path, agent_id FROM files WHERE session_id=? AND kind='subagent'",
            (sid,),
        ).fetchall()
        for sub_path, agent_id in rows:
            try:
                _reconcile_spawn(conn, Path(sub_path), sid, agent_id, parent_cache)
            except (OSError, sqlite3.Error):
                logger.warning(
                    "failed to re-resolve spawn for %s (session %s); leaving prior state",
                    sub_path,
                    sid,
                    exc_info=True,
                )


def _row_is_unchanged(conn: sqlite3.Connection, path: Path, mtime_ns: int, size: int) -> bool:
    cur = conn.execute("SELECT mtime_ns, size FROM files WHERE path=?", (str(path),))
    row = cur.fetchone()
    return bool(row) and row[0] == mtime_ns and row[1] == size


def _sidecar_meta_stat(subagent_path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)`` of a subagent's ``.meta.json`` sidecar, or None
    when it doesn't exist (or isn't readable)."""
    try:
        stat = subagent_path.with_suffix(".meta.json").stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _subagent_meta_unchanged(conn: sqlite3.Connection, subagent_path: Path) -> bool:
    """True when this subagent's sidecar stat matches what's stored in
    ``files``. Only meaningful once the ``.jsonl`` itself has a row — the
    caller only consults this when the ``.jsonl`` was already unchanged."""
    row = conn.execute(
        "SELECT meta_mtime_ns, meta_size FROM files WHERE path=?", (str(subagent_path),)
    ).fetchone()
    if row is None:
        return False
    stored = (row[0], row[1])
    current = _sidecar_meta_stat(subagent_path) or (None, None)
    return stored == current


def _update_subagent_meta_stat(conn: sqlite3.Connection, subagent_path: Path) -> None:
    """Persist the sidecar's current stat without touching the rest of the
    ``files`` row — used when only ``.meta.json`` changed."""
    meta_stat = _sidecar_meta_stat(subagent_path)
    conn.execute(
        "UPDATE files SET meta_mtime_ns=?, meta_size=? WHERE path=?",
        (
            meta_stat[0] if meta_stat else None,
            meta_stat[1] if meta_stat else None,
            str(subagent_path),
        ),
    )


def _purge_file_rows(conn: sqlite3.Connection, path: Path) -> None:
    s = str(path)
    conn.execute("DELETE FROM subagent_spawns WHERE child_file_path=?", (s,))
    conn.execute(
        "DELETE FROM skill_activations WHERE activated_by_dedup_key IN "
        "(SELECT dedup_key FROM messages WHERE file_path=?)",
        (s,),
    )
    conn.execute("DELETE FROM messages WHERE file_path=?", (s,))
    conn.execute("DELETE FROM files WHERE path=?", (s,))


def _insert_message(
    conn: sqlite3.Connection,
    file_path: str,
    session_id: str,
    agent_id: str | None,
    entry: TranscriptEntry,
    cost_usd: float | None,
    key: str,
) -> None:
    msg = entry.message
    usage = msg.usage if msg else None
    tool_use_id = None
    tool_name = None
    tool_uses_for_aux: list[tuple[int, str, str, object]] = []
    if msg and msg.content:
        for ordinal, block in enumerate(msg.content):
            if block.type == "tool_use" and block.id is not None and block.name is not None:
                if tool_use_id is None:
                    tool_use_id = block.id
                    tool_name = block.name
                tool_uses_for_aux.append((ordinal, block.id, block.name, block.input))
    cache_detail = usage.cache_creation if usage else None
    cache_1h = cache_detail.ephemeral_1h_input_tokens if cache_detail else None
    cache_5m = cache_detail.ephemeral_5m_input_tokens if cache_detail else None
    conn.execute(
        """INSERT OR REPLACE INTO messages (
            dedup_key, file_path, session_id, uuid, parent_uuid,
            source_tool_use_id, source_tool_assistant_uuid,
            tool_use_id, tool_name, agent_id, role, type, model, ts,
            is_sidechain, is_meta,
            input_tokens, output_tokens, cache_creation, cache_read, cost_usd,
            service_tier, cache_creation_1h, cache_creation_5m, speed
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            key,
            file_path,
            session_id,
            entry.uuid,
            entry.parent_uuid,
            entry.source_tool_use_id,
            entry.source_tool_assistant_uuid,
            tool_use_id,
            tool_name,
            agent_id or entry.agent_id,
            (msg.role if msg else entry.type),
            entry.type,
            msg.model if msg else None,
            int(entry.timestamp.timestamp()),
            1 if entry.is_sidechain else 0,
            1 if entry.is_meta else 0,
            usage.input_tokens if usage else None,
            usage.output_tokens if usage else None,
            usage.cache_creation_input_tokens if usage else None,
            usage.cache_read_input_tokens if usage else None,
            cost_usd,
            usage.service_tier if usage else None,
            cache_1h,
            cache_5m,
            usage.speed if usage else None,
        ),
    )
    for ordinal, tu_id, tu_name, tu_input in tool_uses_for_aux:
        mcp_server = (
            tu_name.split("__", 2)[1]
            if tu_name.startswith("mcp__") and tu_name.count("__") >= 2
            else None
        )
        try:
            args_size = len(json.dumps(tu_input))
        except (TypeError, ValueError):
            args_size = 0
        conn.execute(
            """INSERT OR REPLACE INTO message_tool_uses
               (message_dedup_key, ordinal, tool_use_id, tool_name, mcp_server, args_size_bytes)
               VALUES (?,?,?,?,?,?)""",
            (key, ordinal, tu_id, tu_name, mcp_server, args_size),
        )


def reconcile_file(conn: sqlite3.Connection, path: Path, pricing_data: dict[str, Any]) -> None:
    stat = path.stat()
    mtime_ns = stat.st_mtime_ns
    size = stat.st_size

    if _row_is_unchanged(conn, path, mtime_ns, size):
        return

    _purge_file_rows(conn, path)

    kind, agent_id, session_id = _classify_file(path)

    result = parse_file(path)
    annotated = annotate_cost(result.entries, pricing_data)

    unresolved_models = {
        a.pricing_unresolved_model for a in annotated if a.pricing_unresolved_model
    }
    for model in sorted(unresolved_models):
        logger.warning(
            "pricing unresolved for model %r in %s — messages recorded with NULL cost",
            model,
            path,
        )

    seen: dict[str, tuple[TranscriptEntry, float | None]] = {}
    kept_non_keyed: list[tuple[TranscriptEntry, float | None]] = []
    for a in annotated:
        key = dedup_key(a.entry)
        if key is None:
            kept_non_keyed.append((a.entry, a.cost_usd))
            continue
        prev = seen.get(key)
        if prev is None or _dedup_preference(a.entry) > _dedup_preference(prev[0]):
            seen[key] = (a.entry, a.cost_usd)

    meta_stat = _sidecar_meta_stat(path) if kind == "subagent" else None
    conn.execute(
        """INSERT OR REPLACE INTO files
           (path, mtime_ns, size, session_id, kind, agent_id, schema_version,
            parse_warnings, last_parsed_at, meta_mtime_ns, meta_size)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            str(path),
            mtime_ns,
            size,
            session_id,
            kind,
            agent_id,
            min(result.seen_versions, default=None),
            len(result.warnings),
            int(time.time()),
            meta_stat[0] if meta_stat else None,
            meta_stat[1] if meta_stat else None,
        ),
    )

    for key, (entry, cost) in seen.items():
        _insert_message(conn, str(path), session_id, agent_id, entry, cost, key)

    for i, (entry, cost) in enumerate(kept_non_keyed):
        synth = f"file:{path}:{i}"
        _insert_message(conn, str(path), session_id, agent_id, entry, cost, synth)


def count_messages_for_file(conn: sqlite3.Connection, path: Path) -> int:
    row = conn.execute("SELECT COUNT(*) FROM messages WHERE file_path=?", (str(path),)).fetchone()
    return int(row[0])


def _first_text_block(entry: TranscriptEntry) -> str | None:
    """Return the first ``text`` content block's text, or ``None``."""
    if entry.message is None or not entry.message.content:
        return None
    for block in entry.message.content:
        if block.type == "text" and block.text:
            return block.text
    return None


def _extract_summary(
    entries: list[TranscriptEntry],
    session_id: str,
) -> tuple[str, str]:
    """Apply the summary-extraction priority chain.

    Returns ``(summary_text, summary_source)`` where source is one of
    ``'claude-summary'``, ``'first-prompt'``, or ``'none'``.
    """
    session_uuids = {e.uuid for e in entries if e.uuid and e.session_id == session_id}

    # Priority 1: type='summary' whose leafUuid matches a uuid in this session.
    summary_matches: list[TranscriptEntry] = [
        e
        for e in entries
        if e.type == "summary" and e.leaf_uuid and e.leaf_uuid in session_uuids and e.summary
    ]
    if summary_matches:
        winner = max(summary_matches, key=lambda e: e.timestamp)
        # Sanitize even Claude-emitted summaries — they're plain text, but
        # collapse whitespace and cap length to keep the schema invariant.
        return (_sanitize_prompt(winner.summary or ""), "claude-summary")

    # Priority 2: isCompactSummary=true entries in this session, most recent.
    compact = [e for e in entries if e.is_compact_summary and e.session_id == session_id]
    if compact:
        winner = max(compact, key=lambda e: e.timestamp)
        text = _first_text_block(winner) or winner.summary or ""
        if text:
            return (_sanitize_prompt(text), "claude-summary")

    # Priority 3: first eligible user prompt — sanitized; skip pure-hook-injection.
    user_prompts = sorted(
        (
            e
            for e in entries
            if e.type == "user"
            and not e.is_meta
            and not e.is_sidechain
            and e.session_id == session_id
            and e.message is not None
            and e.message.role == "user"
        ),
        key=lambda e: e.timestamp,
    )
    for prompt in user_prompts:
        prompt_text = _first_text_block(prompt)
        if prompt_text is None:
            continue
        if _is_pure_hook_injection(prompt_text):
            continue
        sanitized = _sanitize_prompt(prompt_text)
        if sanitized:
            return (sanitized, "first-prompt")

    return ("<no summary available>", "none")


def recompute_session_summary(conn: sqlite3.Connection, session_id: str) -> None:
    """Recompute session_summaries. Re-parses the main JSONL because the
    messages table doesn't carry cwd or per-entry summary text."""
    agg = conn.execute(
        """SELECT MIN(ts), MAX(ts),
                  SUM(CASE WHEN role='user' AND is_meta=0 AND is_sidechain=0 THEN 1 ELSE 0 END),
                  SUM(cost_usd),
                  SUM(CASE WHEN cost_usd IS NOT NULL THEN 1 ELSE 0 END)
             FROM messages WHERE session_id=?""",
        (session_id,),
    ).fetchone()
    started_at, last_active_at, turn_count, cost_sum, cost_non_null = agg
    if started_at is None:
        # No messages → no row to write.
        return

    total_cost: float | None = float(cost_sum) if cost_non_null else None
    duration_s = int(last_active_at) - int(started_at)
    turn_count = int(turn_count or 0)

    main_row = conn.execute(
        "SELECT path FROM files WHERE session_id=? AND kind='main' LIMIT 1",
        (session_id,),
    ).fetchone()

    project_path: str | None = None
    project_display: str | None = None
    summary_text = "<no summary available>"
    summary_source = "none"

    if main_row is not None:
        main_path = Path(main_row[0])
        # Caller (reconcile_projects_dir) catches FileNotFoundError/OSError
        # to isolate mid-pass deletes.
        result = parse_file(main_path)
        entries = result.entries

        cwd_entry = next(
            (e for e in sorted(entries, key=lambda e: e.timestamp) if e.cwd),
            None,
        )
        if cwd_entry is not None and cwd_entry.cwd:
            project_path = cwd_entry.cwd
        else:
            try:
                project_path = str(decode_project_dirname(main_path.parent.name))
            except ValueError:
                project_path = None

        if project_path:
            project_display = Path(project_path).name[:30]

        summary_text, summary_source = _extract_summary(entries, session_id)

    conn.execute(
        """INSERT OR REPLACE INTO session_summaries (
            session_id, project_path, project_display,
            started_at, last_active_at, duration_s,
            turn_count, total_cost_usd,
            summary_text, summary_source
        ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            session_id,
            project_path,
            project_display,
            int(started_at),
            int(last_active_at),
            duration_s,
            turn_count,
            total_cost,
            summary_text,
            summary_source,
        ),
    )


@dataclass
class ReconcileStats:
    files_scanned: int = 0
    files_indexed: int = 0
    files_changed: int = 0
    files_skipped_unchanged: int = 0
    sessions_recomputed: set[str] = field(default_factory=set)


def reconcile_projects_dir(
    conn: sqlite3.Connection,
    projects_dir: Path,
    pricing_data: dict[str, Any],
) -> ReconcileStats:
    """Walk the projects dir and reconcile every *.jsonl. Commits per file
    so a mid-walk interrupt only drops the file currently being parsed."""
    stats = ReconcileStats()
    if not projects_dir.exists():
        return stats

    parent_cache: dict[Path, list[TranscriptEntry]] = {}
    # Sessions whose main file was re-ingested this pass. The v2 FK on
    # ``subagent_spawns.parent_message_dedup_key`` cascades to NULL when the
    # parent message row is DELETEd during the main file's purge, so every
    # subagent in these sessions needs spawn discovery re-run to restore the
    # linkage — including subagents whose own files didn't change.
    main_touched_sessions: set[str] = set()
    # Sessions in which a nested (depth-3+) subagent was reconciled this pass.
    # Nested children are siblings of their parent in ``subagents/``, so the
    # sorted walk can reach a child before the parent's messages are indexed —
    # its ``parent_message_dedup_key`` would come out NULL. A single post-walk
    # re-resolution fixes any depth, because by then every file is indexed.
    nested_touched_sessions: set[str] = set()

    # Sort by string form (not Path's part-by-part compare) so that
    # ``<enc>/<sess>.jsonl`` sorts before ``<enc>/<sess>/subagents/...``.
    # That ordering guarantees a subagent's spawn discovery sees its
    # parent main file already indexed.
    for path in sorted(projects_dir.rglob("*.jsonl"), key=str):
        if path.name == "journal.jsonl":
            # Workflow orchestration log — not a transcript, carries no billable
            # usage. Skipping avoids a phantom 'journal' session.
            continue
        stats.files_scanned += 1
        stat = path.stat()
        kind, agent_id, session_id = _classify_file(path)
        if _row_is_unchanged(conn, path, stat.st_mtime_ns, stat.st_size):
            if kind != "subagent" or _subagent_meta_unchanged(conn, path):
                stats.files_skipped_unchanged += 1
                continue
            # Only the .meta.json sidecar changed — the transcript's own
            # messages are still current, so skip the full reparse and just
            # persist the sidecar's new stat before spawn discovery re-runs
            # below.
            _update_subagent_meta_stat(conn, path)
        else:
            reconcile_file(conn, path, pricing_data)
            # This path's previously cached parse (if any) is now stale
            # relative to what was just written to `messages` — evict it so
            # a later lookup (this walk or the post-walk re-resolve pass)
            # re-parses instead of reusing the earlier snapshot.
            parent_cache.pop(path, None)
        if kind == "subagent":
            if _reconcile_spawn(conn, path, session_id, agent_id, parent_cache):
                nested_touched_sessions.add(session_id)
        elif kind == "main":
            main_touched_sessions.add(session_id)
        conn.commit()
        stats.files_indexed += 1
        stats.files_changed += 1
        stats.sessions_recomputed.add(session_id)

    # A re-ingested *subagent* file cascades its nested children's
    # ``parent_message_dedup_key`` to NULL exactly as a main file does, and the
    # child's own mtime hasn't changed — so any touched session that contains
    # nesting needs the same re-resolution treatment, not just the ones whose
    # main file moved.
    nested_sessions = {
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT parent_session_id FROM subagent_spawns "
            "WHERE parent_agent_id IS NOT NULL"
        )
    }
    to_reresolve = main_touched_sessions | nested_touched_sessions
    to_reresolve |= nested_sessions & stats.sessions_recomputed
    if to_reresolve:
        _reresolve_spawns_for_sessions(conn, to_reresolve, parent_cache)
        conn.commit()

    # Refresh the plugin + user-level registry once per reconcile pass.
    # Cheap (~100ms on a real install) and keeps the registry in lockstep
    # with on-disk plugin updates.
    try:
        populate_registry(conn, claude_plugins_cache_dir(), claude_home())
        conn.commit()
    except (OSError, sqlite3.Error):
        logger.warning("failed to populate plugin registry; skipping", exc_info=True)

    skill_resolver = build_resolver_from_paths()

    for sid in stats.sessions_recomputed:
        _recompute_session_aggregates(conn, sid, skill_resolver)

    # Self-heal: any session whose rollup sum disagrees with messages sum
    # (typically because a prior reconcile's recompute hit a transient I/O
    # error reading the main file and bailed before rollups got refreshed).
    # Subsequent incremental reconciles can't catch this — the file's
    # mtime/size hasn't changed so the session never re-enters
    # ``sessions_recomputed``. Sweep them up here in one pass.
    healed = set(find_invariant_violators(conn)) - stats.sessions_recomputed
    for sid in healed:
        _recompute_session_aggregates(conn, sid, skill_resolver)
    if healed:
        logger.info("self-healed %d session(s) with stale rollups", len(healed))

    conn.commit()
    return stats


def _recompute_session_aggregates(
    conn: sqlite3.Connection,
    sid: str,
    skill_resolver: Any,
) -> None:
    """Run the four per-session recompute steps with isolated error handling.

    Each step is in its own try/except so a transient failure in one
    (notably ``recompute_session_summary`` reading the main file) doesn't
    skip the purely-SQL steps below it. ``recompute_session_rollups`` and
    ``backfill_spawn_totals`` operate only on tables already in the DB and
    can heal stale state even when the on-disk JSONL is unreachable.

    TOCTOU: Claude Code may delete/rotate a main file between the file
    walk and this pass, so ``parse_file`` raises ``FileNotFoundError``
    (an OSError subclass). Programmer errors (KeyError, AttributeError,
    ValueError) deliberately propagate — they indicate real bugs and
    should not be silently swallowed.
    """
    try:
        recompute_session_summary(conn, sid)
    except (OSError, sqlite3.Error):
        logger.warning(
            "recompute_session_summary failed for session_id=%s; skipping",
            sid,
            exc_info=True,
        )
    try:
        recompute_session_rollups(conn, sid)
    except sqlite3.Error:
        logger.warning(
            "recompute_session_rollups failed for session_id=%s; skipping",
            sid,
            exc_info=True,
        )
    try:
        backfill_spawn_totals(conn, sid)
    except sqlite3.Error:
        logger.warning(
            "backfill_spawn_totals failed for session_id=%s; skipping",
            sid,
            exc_info=True,
        )
    try:
        backfill_spawn_depths(conn, sid)
    except sqlite3.Error:
        logger.warning(
            "backfill_spawn_depths failed for session_id=%s; skipping",
            sid,
            exc_info=True,
        )
    try:
        populate_from_session_files(conn, sid, skill_resolver)
    except (OSError, sqlite3.Error):
        logger.warning(
            "populate_from_session_files failed for session_id=%s; skipping",
            sid,
            exc_info=True,
        )
    try:
        _populate_thrash_for_session(conn, sid)
    except (OSError, sqlite3.Error):
        logger.warning(
            "populate_thrash failed for session_id=%s; skipping",
            sid,
            exc_info=True,
        )


def _populate_thrash_for_session(conn: sqlite3.Connection, session_id: str) -> None:
    """Re-parse the session's main file, run thrash signal extractors,
    and write results to ``session_signals`` + ``session_rollups``.

    Includes subagent-dispatch escalation by querying ``subagent_spawns``
    + parsing each child subagent file's primary model.

    Baseline (BaselineStats for trajectory_length_zscore) is built by
    T7 calibration; for now we pass None so the extractor returns [].
    """
    row = conn.execute(
        "SELECT path FROM files WHERE session_id=? AND kind='main' LIMIT 1",
        (session_id,),
    ).fetchone()
    if row is None:
        return
    main_path = Path(row[0])
    try:
        result = parse_file(main_path)
    except FileNotFoundError:
        return
    parent_entries = list(result.entries)
    spawns = _gather_subagent_spawns(conn, session_id, parent_entries)
    populate_session_signals(
        conn,
        session_id,
        parent_entries,
        baseline=None,
        subagent_spawns=spawns,
    )


def _gather_subagent_spawns(
    conn: sqlite3.Connection,
    session_id: str,
    parent_entries: list[TranscriptEntry],
) -> list[SubagentSpawnInfo]:
    """Build the ``SubagentSpawnInfo`` list that
    ``detect_subagent_escalation`` consumes.

    For each ``subagent_spawns`` row whose parent linkage resolved
    (``parent_message_dedup_key IS NOT NULL``):

    1. Locate the parent message in ``parent_entries`` by re-computing
       its dedup_key — translates dedup_key to the parent assistant
       turn index that escalation detection needs.
    2. Parse the child subagent file once to extract its primary model.
    3. Pull the Agent/Task tool_use's ``input.prompt`` from the parent
       message for ``subagent_prompt_excerpt`` audit-trail context.
    4. Use ``subagent_spawns.total_cost_usd`` populated by
       ``backfill_spawn_totals`` (runs before this hook) as the child
       session's full cost.

    Failures in child-file parsing are logged and skipped — the
    main-session escalation detection still runs.
    """
    rows = conn.execute(
        """SELECT parent_message_dedup_key, child_file_path, total_cost_usd
             FROM subagent_spawns
            WHERE parent_session_id = ?
              AND parent_message_dedup_key IS NOT NULL
              AND child_file_path IS NOT NULL""",
        (session_id,),
    ).fetchall()
    if not rows:
        return []

    dedup_to_turn: dict[str, int] = {}
    dedup_to_prompt: dict[str, str | None] = {}
    assistant_turn = -1
    for entry in parent_entries:
        if not entry.message or entry.message.role != "assistant":
            continue
        assistant_turn += 1
        key = dedup_key(entry)
        if key is None:
            continue
        dedup_to_turn[key] = assistant_turn
        # Pull the FIRST tool_use's input.prompt for an excerpt.
        prompt_excerpt: str | None = None
        for block in entry.message.content:
            if block.type == "tool_use" and block.input:
                prompt = block.input.get("prompt") or block.input.get("description")
                if isinstance(prompt, str) and prompt:
                    prompt_excerpt = prompt[:200]
                    break
        dedup_to_prompt[key] = prompt_excerpt

    spawns: list[SubagentSpawnInfo] = []
    for parent_key, child_path_str, total_cost in rows:
        if parent_key not in dedup_to_turn:
            continue
        child_path = Path(child_path_str)
        try:
            child_result = parse_file(child_path)
        except FileNotFoundError:
            logger.debug("subagent file missing: %s", child_path)
            continue
        except OSError:
            logger.warning("subagent parse failed: %s", child_path, exc_info=True)
            continue
        child_model = primary_model(list(child_result.entries))
        spawns.append(
            SubagentSpawnInfo(
                parent_message_dedup_key=parent_key,
                child_session_cost_usd=float(total_cost or 0.0),
                child_primary_model=child_model,
                child_prompt_excerpt=dedup_to_prompt.get(parent_key),
                parent_assistant_turn_index=dedup_to_turn[parent_key],
            )
        )
    return spawns


@dataclass
class IndexStats:
    files: int
    messages: int
    sessions: int
    subagent_spawns: int
    skill_activations: int
    db_size_bytes: int
    last_refresh: int | None


def collect_stats(conn: sqlite3.Connection, db_path: Path) -> IndexStats:
    def count(query: str) -> int:
        row = conn.execute(query).fetchone()
        return int(row[0])

    def distinct_sessions() -> int:
        row = conn.execute("SELECT COUNT(DISTINCT session_id) FROM files").fetchone()
        return int(row[0])

    last_row = conn.execute("SELECT MAX(last_parsed_at) FROM files").fetchone()
    last_refresh = int(last_row[0]) if last_row and last_row[0] else None

    size = db_path.stat().st_size if db_path.exists() else 0

    return IndexStats(
        files=count("SELECT COUNT(*) FROM files"),
        messages=count("SELECT COUNT(*) FROM messages"),
        sessions=distinct_sessions(),
        subagent_spawns=count("SELECT COUNT(*) FROM subagent_spawns"),
        skill_activations=count("SELECT COUNT(*) FROM skill_activations"),
        db_size_bytes=size,
        last_refresh=last_refresh,
    )
