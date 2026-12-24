# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`ccforensics` is a CLI that parses `~/.claude/projects/**/*.jsonl` and attributes every message's cost to exactly one bucket — `main`, `subagent:<type>`, `workflow:<name>`, `auto-compact`, or `unattributed` — so a user can tell which plugins/skills/subagents are driving their Claude Code spend. See `docs/specs/design.md` for the normative design and `docs/specs/problem-statement.md` for motivation.

Additional reports layered on the same index: cache efficiency + savings (cost-weighted, exact arithmetic), per-tool / per-MCP-server spend (`tools` command — isolated cost is exact, shared exposure is an upper bound), and `service_tier` capture (precursor to fast-mode pricing; pricing branch deferred). See `docs/specs/2026-05-02-cache-tools-tier-design.md`.

## Commands

All development uses `uv` (never `pip`). Python 3.13 required.

```bash
uv sync --all-extras --dev                              # install deps
uv run pytest                                           # full test suite
uv run pytest tests/test_attribution.py::test_foo       # single test
uv run pytest --cov=ccforensics --cov-report=term-missing --cov-fail-under=85  # CI coverage gate
uv run ruff check                                       # lint
uv run ruff format --check                              # format check
uv run mypy src/                                        # strict type check (configured in pyproject.toml)
uv run ccforensics --help                               # run the CLI locally
```

CI runs all five checks (ruff check, ruff format --check, mypy, pytest with ≥85% coverage) on Ubuntu + macOS with Python 3.13.

## macOS + iCloud workaround — run after every `uv sync`

This repo lives under `~/Documents/` which is iCloud-synced. iCloud sets `UF_HIDDEN` on uv-installed `.pth` files, and `site.py` silently skips hidden `.pth`s, breaking `import ccforensics` at test collection and CLI invocation. Fix after any `uv sync`, `uv sync --reinstall`, or `rm -rf .venv`:

```bash
chflags nohidden .venv/lib/python3.*/site-packages/*.pth
```

Do NOT paper over this with `pythonpath` in pyproject.toml or `dev-mode-exact = true` — CI does not have this problem and we want local config to match CI. Full context: `.claude/env_pth_hidden_flag.md`. `tests/conftest.py` prepends `src/` to `sys.path` as defense-in-depth.

## Architecture

The data flow is **filesystem → JSONL parser → SQLite index → reports**. The SQLite index lives at `~/.cache/ccforensics/index.sqlite` and is incrementally reconciled by `(path, mtime_ns, size)`.

### Reconcile pipeline (`src/ccforensics/index.py::reconcile_projects_dir`)

For every `*.jsonl` under `~/.claude/projects/` (sorted by string so `<enc>/<sess>.jsonl` is processed **before** `<enc>/<sess>/subagents/*.jsonl` — subagent spawn discovery needs the parent already indexed; nested subagents are siblings of their parent, so ordering alone can't save them — the post-walk re-resolve pass does):

1. `_row_is_unchanged` — skip if `(mtime_ns, size)` match. For `subagent` files this is necessary but not sufficient: `_subagent_meta_unchanged` also has to agree, otherwise a `.meta.json` sidecar edited after the `.jsonl` stabilized (see v8) would never be re-read.
2. `_classify_file` — classify into `main` | `subagent` | `auto-compact` from filename pattern.
3. `reconcile_file` — purge stale rows, `jsonl.parse_file` → `jsonl.annotate_cost` (via `pricing.resolve_pricing`) → dedup → bulk `INSERT OR REPLACE INTO messages`. Skipped when only the sidecar changed — `_update_subagent_meta_stat` persists the new stat instead.
4. `_reconcile_spawn` (subagents only) — read `agent-<hex>.meta.json` **first** (its `parentAgentId` decides which transcript to scan — see v7), load that parent's entries (`_load_parent_entries_cached`, evicted for a path as soon as `reconcile_file` re-ingests it — see v8's cache-staleness fix below), call `tree.discover_spawn` to link to the parent Agent/Task tool_use, then write the `subagent_spawns` row. Parent linkage is recomputed via `dedup_key` of the raw parent entry, not by `uuid`/`tool_use_id` — because parallel Agent tool_uses in one LLM response share a `dedup_key` and the messages column only holds one `tool_use_id`.
5. Commit per file (mid-walk interrupt only drops the in-flight file).

After the walk: `_reresolve_spawns_for_sessions` for every touched session whose main file was re-ingested **or** that contains nested spawns (see v7), then `registry.populate_registry` (plugin + user-level artifact scan), then for each touched session `recompute_session_summary` + `attribution.recompute_session_rollups` + `attribution.backfill_spawn_totals` + `attribution.backfill_spawn_depths` + `skills.populate_from_session_files`.

### Attribution model (`src/ccforensics/attribution.py`)

The bucket decision is made in one place, the temp view `message_buckets`, by SQL CASE expressions over `files.kind`, `subagent_spawns.parent_message_dedup_key` and `subagent_spawns.subagent_type`. `ensure_message_buckets_view` creates the view on the connection, and both the session rollups and the `plugins` report read it. **Hard invariant:** `sum(session_rollups.cost_usd) == sum(messages.cost_usd)` per session, tolerance `1e-6` — verified by `verify_invariant` and asserted in `test_attribution.py`. Don't add a code path that can route cost to more than one bucket or drop it entirely.

- `main`: primary session file.
- `subagent:<type>`: subagent file **and** `subagent_spawns` has a resolved `parent_message_dedup_key` + `subagent_type`. Nested (depth-3+) subagents bucket by their **own** type, exactly like a direct spawn — nesting changes which transcript the parent call is looked up in, never which bucket the cost lands in, so the invariant is untouched.
- `workflow:<name>`: dynamic-workflow agent (`subagents/workflows/wf_<id>/agent-<hex>.jsonl`) — first-class bucket, `subagent_type LIKE 'workflow:%'` set from the parent `Workflow` tool_use input. Reuses the `subagent_spawns` plumbing.
- `auto-compact`: `agent-acompact-*.jsonl` — real billable cost from Claude Code's context-compaction worker, explicitly bucketed, not routed to `unattributed`.
- `unattributed`: subagent file whose parent Agent/Task (or `Workflow`) call couldn't be resolved (~0.5% on real corpus).

### Schema (current: v8)

Migrations live in `index.py::MIGRATIONS` and are gated by `PRAGMA user_version`. Each migration ends with its own literal `PRAGMA user_version = N`, because `ensure_schema` only runs the statements and does not set the version itself. A migration that needs every transcript read again includes `_FORCE_COLD_RECONCILE`, which is `UPDATE files SET mtime_ns = 0`. `CURRENT_SCHEMA_VERSION` in the same file pins the active target.

**v8 (2026-07-30)** — track the subagent `.meta.json` sidecar's own stat:

- `files.meta_mtime_ns` / `files.meta_size` — nullable INTEGER, populated for `kind='subagent'` rows only. `_row_is_unchanged` only ever compared the `.jsonl`'s own `(mtime_ns, size)`, so a sidecar edited after its paired transcript had already stabilized (e.g. `parentAgentId` added or corrected post-hoc) was invisible to the walk forever — the `.jsonl` never changes again, so it kept getting skipped and the stale (or missing) parent linkage never healed.
- The walk (`reconcile_projects_dir`) now checks both stats independently for `subagent` files: `.jsonl` unchanged + sidecar unchanged → skip as before; `.jsonl` unchanged but sidecar changed → skip the (expensive) full reparse, persist the new sidecar stat, and still re-run `_reconcile_spawn` so spawn discovery re-reads the corrected `meta.json`.
- No `UPDATE files SET mtime_ns = 0` — existing subagent rows get NULL in both new columns, which mismatches any real on-disk sidecar's stat and alone is enough to trigger a one-time spawn re-discovery for exactly the subagent files that have a `meta.json`, without a corpus-wide reparse.
- Same release, separate bug: `_load_parent_entries_cached`'s bounded cache (keyed by parent path) could serve a stale parse to the post-walk `_reresolve_spawns_for_sessions` pass — if a nested child was walked while its parent subagent file was still incomplete on disk, the cache latched onto that incomplete snapshot, and nothing evicted it even after `reconcile_file` re-ingested the parent's newer content moments later in the same walk. Fixed by popping a path from `parent_cache` right after `reconcile_file` re-ingests it, so any later read (same walk or the post-walk pass) re-parses instead of reusing the earlier snapshot.

**v7 (2026-07-30)** — nested (depth-3+) subagent attribution (spec: `docs/specs/2026-07-30-nested-subagent-attribution.md`):

- A subagent that spawns its own subagent writes the child **flat** into `<enc>/<sess>/subagents/agent-<hex>.jsonl` — the same directory as a main-loop spawn (only workflow agents get a subdirectory). The path therefore carries no evidence of nesting; the only signal is `agent-<hex>.meta.json`'s `parentAgentId`, which Claude Code emits **only** when the spawner was itself an agent.
- Pre-v7, `_parent_session_path` always pointed spawn discovery at `<sess>.jsonl`, so a nested child bound to whichever unrelated main-loop Agent/Task call last preceded it — wrong parent linkage (and therefore wrong per-spawn attribution), or no linkage at all. Bucket totals were unaffected: `subagent_type` comes from meta.json, so the cost was always in the right `subagent:<type>` bucket.
- `SpawnMeta.parent_agent_id` → `index._spawn_parent_path` picks the parent transcript: sibling `agent-<parentAgentId>.jsonl` when nested, else the main session file. A workflow agent's nested child lives one tree over (parent under `subagents/workflows/wf_<id>/`), so the lookup falls back to an `rglob` under `subagents/`. A named-but-missing parent transcript warns and degrades to the old main-file scan.
- New columns `subagent_spawns.parent_agent_id` / `spawn_depth`. Depth counts transcripts (main = 1, direct subagent = 2, nested = 3, …) and is computed by `attribution.backfill_spawn_depths` — a recursive CTE over the `parent_agent_id` chain, capped at `MAX_SPAWN_DEPTH` — **not** read from meta.json's `spawnDepth`, which Claude Code only writes on some spawn paths. A broken chain leaves `spawn_depth` NULL rather than guessing.
- **Walk ordering:** nested children are siblings of their parent, so the sorted walk can reach a child before the parent's messages are indexed, and re-ingesting a *parent subagent* cascades its children's `parent_message_dedup_key` to NULL (`ON DELETE SET NULL`) while the child's own mtime is untouched. Both are handled by extending the post-walk `_reresolve_spawns_for_sessions` pass to sessions that contain nesting. One pass suffices at any depth — by then every file is indexed.
- `UPDATE files SET mtime_ns = 0` forces a cold re-reconcile so existing transcripts re-resolve against the correct parent.

**v6 (2026-06-08)** — dynamic-workflow attribution:

- Workflow-tool agents (`<enc>/<sess>/subagents/workflows/wf_<id>/agent-<hex>.jsonl`) classify as `subagent` kind with the **orchestrator** session id (path `parents[3]`), via `_WORKFLOW_AGENT_RE` in `_classify_file` — not phantom `main` sessions named `agent-<hex>`. `discover_spawn(is_workflow=True)` matches the parent `Workflow` tool_use (nearest-before) and sets `subagent_type = "workflow:<name>"` from `_workflow_name` (input `name` → `scriptPath` stem → inline `meta.name` → `wf_<id>` fallback), **ignoring** the per-agent `meta.agentType` (which can be `Explore`, `workflow-subagent`, …). One `Workflow` call → N agents share one `parent_message_dedup_key`. `journal.jsonl` is skipped in the reconcile walk. The `message_buckets` view in `attribution.py` gives it a first-class `workflow:<name>` bucket (`bucket_kind = 'workflow'`). The migration purges pre-existing `agent-<hex>`/`journal` phantom sessions (across messages/rollups/summaries/signals/skill_activations) and cold-reconciles. Known limit: a workflow launched from inside a subagent file may not resolve a parent → `unattributed`.

**v5 (2026-05-22)** — per-TTL cache-creation split + speed capture:

- `messages.cache_creation_1h` / `messages.cache_creation_5m` — nullable INTEGER. Populated from `usage.cache_creation.ephemeral_*_input_tokens` (emitted by Claude Code 2.1.108+ when `ENABLE_PROMPT_CACHING_1H` is active — default on Max subscriptions). When both are NULL on a row, the legacy `messages.cache_creation` total is charged at the 5m rate for back-compat with older transcripts.
- `messages.speed` — nullable TEXT, captured verbatim from `usage.speed`. Fast-mode pricing branch deferred (no rate in LiteLLM yet).
- 1h tokens price at the 2.0× input rate (`ModelPrice.cache_creation_1h_cost`), 5m at 1.25×. Collapsing them caused systematic under-counting (~37%) on 1h-cache-heavy sessions.
- `UPDATE files SET mtime_ns = 0` forces a cold re-reconcile on first command after upgrade so existing sessions re-price with the split.

**v4 (2026-05-05)** — thrash detection metadata: `session_rollups.thrash_score`, `thrash_score_version`, `escalation_event` JSON; `session_signals` table with one row per session and signal type (count + evidence JSON). `thrash_score_version` records the `thrash.SIGNAL_VERSION` that produced the score. None of these take part in the bucket-attribution invariant. `UPDATE files SET mtime_ns = 0` forces a cold re-reconcile so existing sessions get their signals.

**v3 (2026-05-02)** — added:

- `messages.service_tier` — nullable TEXT, captured verbatim from `usage.service_tier`. No pricing branch yet — fast-mode pricing requires a verifiable real fast-mode session.
- `message_tool_uses` table — keyed `(message_dedup_key, ordinal)` with FK `ON DELETE CASCADE` to `messages(dedup_key)`. One row per `tool_use` block on an assistant message; `mcp_server` column derived from `mcp__<server>__<rest>` pattern. `messages.tool_name`/`messages.tool_use_id` still latch onto the FIRST tool_use of the turn — load-bearing for `tree.discover_spawn`. Don't change that.
- `UPDATE files SET mtime_ns = 0` in the v3 migration forces a cold re-reconcile on first command after upgrade so the new column/table populate from existing transcripts.

### Reports layered on top of attribution

- **Cache efficiency** — `report/_cache.py::cache_metrics` is a pure helper. `savings_usd = sum(cache_read * (input_price - read_price))` per model; `eff_pct = sum(cache_read * read_price) / sum(cache_read*read_price + cache_create*create_price + input*input_price) * 100`. Cost-weighted (not token-ratio) because `cache_read` is ~10× cheaper than `input`. Unknown-model rows are excluded and counted (drives footer warning). `session show` and `aggregate` consume it via `_load_cache_metrics` / `_aggregate_cache_metrics`. JSON output exposes `cache_read_tokens`, `cache_creation_tokens`, `cache_eff_pct`, `cache_savings_usd` at top level.
- **Per-tool / per-MCP** — `report/tools.py::query_tool_costs` is a CTE that splits each turn into isolated (`n_tools=1`) vs shared (`n_tools>1`). `isolated_cost_usd` is exact (single-tool turns); `shared_exposure_usd` is an upper bound (the same turn cost appears under each sibling — never sum across rows). Default render is server-rolled (`mcp__<server>__*` collapse to one row); `--detail` expands. **This report does NOT participate in the bucket-attribution invariant.** Spec invariant for the report itself: `Σ isolated_cost_usd across rows == Σ cost_usd of single-tool turns in messages` (asserted in `tests/test_tools_report.py`).
- **Service-tier breakdown** — `_load_service_tier_breakdown` / `_aggregate_service_tier_breakdown` count assistant messages by `service_tier` (NULL → `'unknown'`). Render line suppressed when only `standard` / `unknown` present (avoids noise on the 99.9% standard case). Both queries exclude `model NOT LIKE '<%>'` for symmetry with cache queries.
- **Aggregate JSON envelope** — `aggregate --json` emits `{rows: [...], cache_*: ..., service_tier_breakdown: {...}}`. Breaking change vs the pre-v3 bare-list output. CSV stays row-shaped (cache totals are scalar, don't fit the row schema).

### Dedup policy (`src/ccforensics/jsonl.py`)

Dedup key tiers (prefix prevents cross-tier collisions):

1. `req:<message.id>:<requestId>` — billing-accurate.
2. `session:<message.id>:<sessionId>` — fallback.
3. `None` — passed through un-deduped.

On collision the content-richest entry wins (`_dedup_preference`): `tool_use` block present > more non-empty content blocks > later timestamp. This matters because Claude Code sometimes writes the same LLM response twice (streamed text first, then tool_use on resolve); token usage is identical so cost is unaffected, but keeping the tool_use-bearing copy is load-bearing for cross-file spawn discovery in `tree.py`.

### Module responsibilities

- `models.py` — permissive pydantic schemas (`extra="allow"`) for transcript entries. Unknown fields preserved in `.extras`. `parse_entry` normalizes legacy field names (`parentToolUseId` → `sourceToolUseID`) and wraps bare-string `message.content` into a single text block.
- `jsonl.py` — streaming parser with a 16 MB line cap and truncated-tail detection; dedup; cost annotation.
- `pricing.py` — LiteLLM fetch (24h cache, 10 MB cap, `platformdirs`), fuzzy model resolver, hardcoded fallback for current Claude models. Live LiteLLM data always wins; the hardcoded table is the last resort. LiteLLM currently carries every model in that table — including `claude-opus-5` and `claude-fable-5`, at rates matching the hardcoded entries — so today it is purely offline insurance. `claude-sonnet-5` is the one **time-dependent** entry: `fallback_hardcoded(at=...)` serves the launch promo ($2/$10) before `SONNET_5_PROMO_ENDS` (2026-09-01 UTC) and list price ($3/$15) after. `at` threads through `resolve_pricing(model, data, at=...)`, and `jsonl.annotate_cost` passes **each message's own timestamp** — so a message is billed the rate in effect when it was sent, and an untouched transcript doesn't change cost just because the index was rebuilt after a cutover. `at` defaults to wall clock for callers with no specific instant (the `_cache.py` savings estimates, which aggregate by model and have no single timestamp); naive datetimes are read as UTC. Cache rates are written as literals, not derived — `0.000002 * 1.25` is not exactly `0.0000025` in binary float, and the offline table must compare equal to LiteLLM's. A test pins that Sonnet 5 is the *only* entry that changes across the cutover. Still absent from both tables: `claude-mythos-5` (Glasswing-only; would resolve to NULL cost offline). Fast-mode (`usage.speed`) rates are **not** modelled — Opus 5 fast mode bills at $10/$50 per MTok vs the standard $5/$25, so fast-mode sessions under-count until that branch lands.
- `tree.py` — within-session tool-use graph + `discover_spawn` nearest-before Agent|Task heuristic with `(type_match, timestamp)` composite rank. `discover_spawn` scans whatever `parent_entries` it's handed; choosing the right transcript (main file vs. the parent subagent's, for nested spawns) is `index._spawn_parent_path`'s job.
- `index.py` — schema migrations (via `PRAGMA user_version`), reconcile orchestration, summary extraction priority chain.
- `attribution.py` — bucket SQL + invariant verifier.
- `registry.py` — `~/.claude/plugins/cache/<market>/<plugin>/<version>/` scan; multiple versions collapse to highest semver; user-level artifacts from `~/.claude/{skills,agents}/`. `BUILTIN_AGENTS` is the frozenset of Claude Code's built-ins.
- `skills.py` — activation detection via three channels (Skill tool call, Read of SKILL.md, SessionStart hook injection with frontmatter fallback). Anchored to full SKILL.md path so plugin vs. user-level name collisions don't confuse attribution.
- `report/` — query + render modules (`session.py`, `session_list.py`, `aggregate.py`, `plugins.py`, `tools.py`, `resolver.py` for session-id prefix/path resolution, `_dates.py` for `Nd`/`YYYY-MM-DD`/`today`/`yesterday` parsing, `_cache.py` for cache-metrics arithmetic, `_format.py` for shared formatting, the `--model` filter pattern `dashed_model_pattern` (shared by `aggregate` and `plugins`) + `human_count` / `render_cache_line` / `render_service_tier_line` shared between `session` and `aggregate`).
- `cli.py` — click command tree. Every report command refreshes the index first by default (`--no-refresh` to skip), and `--json`/`--csv` are mutually exclusive.
- `paths.py` — `~/.claude` + `platformdirs` path resolution; `encode_project_path` / `decode_project_dirname` (**decode is lossy** for paths containing `-`; prefer the `cwd` field from JSONL when available).

## Test fixtures

Real session JSONL in `tests/fixtures/real/redacted_session.jsonl` is redacted via `scripts/redact_jsonl.py` before committing — the script preserves everything cost-related and replaces text content with `[REDACTED]`. Use the same script for any new real-data fixtures.

## Development workflow

Follow the global policy in `~/.claude/CLAUDE.md`: issue → branch → implement+test → PR. Never commit directly to `main`. Every bug fix and behaviour change must include tests — LLM-boundary tests must assert the **content** passed to the mock, not just that the call happened (see global CLAUDE.md).

Progress is tracked in `docs/plans/2026-04-21-initial-implementation.md` and `docs/plans/2026-05-02-cache-tools-tier.md`. Review findings live in `docs/reviews/`.
