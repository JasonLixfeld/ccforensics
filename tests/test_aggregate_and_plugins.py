from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from ccforensics.index import ensure_schema, open_connection, reconcile_projects_dir
from ccforensics.report.aggregate import (
    AggregateReport,
    GroupBy,
    query_aggregate,
    query_aggregate_report,
    render_aggregate_footer,
)
from ccforensics.report.plugins import PluginRollup, query_plugins, render_plugins

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def pricing_data() -> dict[str, Any]:
    return json.loads((FIXTURES / "litellm" / "model_prices.json").read_text())


def _write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for e in entries:
            f.write(json.dumps(e))
            f.write("\n")


def _make_session(
    proj: Path,
    sid: str,
    *,
    cwd: str = "/home/test",
    ts: str = "2026-04-22T10:00:00Z",
    subagent_type: str | None = None,
    model: str = "claude-sonnet-4-5-20250929",
) -> None:
    """Build a minimal main-only or main+subagent session."""
    enc = proj / "-home-test"
    main_content: list[dict[str, Any]] = [{"type": "text", "text": "ok"}]
    if subagent_type:
        main_content = [
            {
                "type": "tool_use",
                "id": f"tu-{sid}",
                "name": "Agent",
                "input": {"subagent_type": subagent_type},
            }
        ]
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            {
                "type": "user",
                "uuid": f"u-{sid}-1",
                "sessionId": sid,
                "timestamp": ts,
                "isSidechain": False,
                "isMeta": False,
                "cwd": cwd,
                "message": {"role": "user", "content": "hi"},
            },
            {
                "type": "assistant",
                "uuid": f"u-{sid}-2",
                "sessionId": sid,
                "timestamp": ts,
                "isSidechain": False,
                "isMeta": False,
                "requestId": f"r-{sid}",
                "message": {
                    "id": f"m-{sid}",
                    "role": "assistant",
                    "model": model,
                    "content": main_content,
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
        ],
    )
    if subagent_type:
        sub_dir = enc / sid / "subagents"
        sub_dir.mkdir(parents=True)
        # agent-<hex>.jsonl — the regex requires pure hex in the id slot.
        child_id = "".join(f"{ord(c):02x}" for c in sid)
        _write_jsonl(
            sub_dir / f"agent-{child_id}.jsonl",
            [
                {
                    "type": "assistant",
                    "uuid": f"c-{sid}-1",
                    "sessionId": sid,
                    "agentId": child_id,
                    "timestamp": ts,
                    "isSidechain": True,
                    "isMeta": False,
                    "requestId": f"cr-{sid}",
                    "message": {
                        "id": f"cm-{sid}",
                        "role": "assistant",
                        "model": "claude-sonnet-4-5-20250929",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    },
                },
            ],
        )
        (sub_dir / f"agent-{child_id}.meta.json").write_text(
            json.dumps({"agentType": subagent_type, "description": "x"})
        )


# ---------- aggregate ----------


def test_aggregate_group_none_sums_all(tmp_path: Path, pricing_data: dict) -> None:
    proj = tmp_path / "projects"
    _make_session(proj, "s1")
    _make_session(proj, "s2")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, group_by="none")
    assert len(rows) == 1
    assert rows[0].group_key == "(all)"
    assert rows[0].session_count == 2
    assert rows[0].total_cost_usd > 0


def test_aggregate_group_by_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pricing_data: dict
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "projects"
    _make_session(proj, "s1", cwd="/home/proj-c")
    _make_session(proj, "s2", cwd="/home/proj-c")
    _make_session(proj, "s3", cwd="/home/proj-b")
    _make_session(proj, "s4", cwd="/home/proj-a")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, group_by="project")
    assert [(r.group_key, r.session_count) for r in rows] == [
        ("/home/proj-c", 2),
        ("/home/proj-a", 1),
        ("/home/proj-b", 1),
    ]


@pytest.mark.parametrize("group_by", ["none", "project", "day", "plugin", "model"])
@pytest.mark.parametrize(
    ("scope", "kept"),
    [
        ({"project": "proj-a"}, 1),
        ({"until": datetime(2026, 4, 1, tzinfo=UTC)}, 1),
        ({"since": datetime(2026, 4, 1, tzinfo=UTC)}, 2),
    ],
    ids=["project", "until", "since"],
)
def test_aggregate_report_keeps_to_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pricing_data: dict,
    scope: dict[str, Any],
    kept: int,
    group_by: GroupBy,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "projects"
    for n, cwd, ts in [
        (1, "/home/proj-a", "2026-03-01T10:00:00Z"),
        (2, "/home/proj-b", "2026-04-22T10:00:00Z"),
    ]:
        reply = _assistant_with_cache_tier(
            "u2", f"s{n}", ts, msg_id=f"m{n}", req_id="r", cache_read=n, service_tier=f"t{n}"
        )
        _write_jsonl(proj / "-p" / f"s{n}.jsonl", [_user_entry("u1", f"s{n}", ts, cwd=cwd), reply])
    conn = open_connection(tmp_path / "i.sqlite")
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    report = query_aggregate_report(conn, group_by=group_by, **scope)

    assert sum(r.cache_read for r in report.rows) == kept
    assert report.cache_read_tokens == kept
    assert report.service_tier_breakdown == {f"t{kept}": 1}


def test_aggregate_group_by_plugin_classifies(tmp_path: Path, pricing_data: dict) -> None:
    """Subagent types resolve to their plugin (or 'unknown' when not
    in the plugins table)."""
    proj = tmp_path / "projects"
    _make_session(proj, "s1", subagent_type="pr-review-toolkit:code-reviewer")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)
    # Clear the real plugins registry so the classification is
    # deterministic (matches the similar pattern in test_report_session).
    conn.execute("DELETE FROM plugins")
    conn.execute(
        "INSERT INTO plugins (name, install_path, scope) VALUES (?,?,?)",
        ("pr-review-toolkit", "/fake", "user"),
    )
    conn.commit()

    rows = query_aggregate(conn, group_by="plugin")
    keys = {r.group_key for r in rows}
    assert "pr-review-toolkit" in keys
    assert "main" in keys


@pytest.mark.parametrize(
    ("since", "total"),
    [(None, 0.1 + 0.2 + 0.3), (datetime(1970, 1, 1, tzinfo=UTC), 0.3 + 0.2 + 0.1)],
    ids=["unfiltered-sums-by-session-id", "filtered-sums-by-insertion"],
)
def test_aggregate_group_by_plugin_orders_cost_ties(
    tmp_path: Path, since: datetime | None, total: float
) -> None:
    conn = open_connection(tmp_path / "idx.sqlite")
    ensure_schema(conn)
    for sid, tied, tied_cost, cost in [
        ("c", "main", 0.5, 0.3),
        ("b", "auto-compact", 1.0, 0.2),
        ("a", "main", 0.5, 0.1),
    ]:
        conn.execute(
            "INSERT INTO session_summaries"
            " (session_id, started_at, last_active_at, duration_s, turn_count)"
            " VALUES (?, 1, 1, 0, 1)",
            (sid,),
        )
        conn.executemany(
            "INSERT INTO session_rollups"
            " (session_id, bucket_kind, bucket_name, cost_usd, input_tokens,"
            " output_tokens, cache_create, cache_read)"
            " VALUES (?, ?, ?, ?, 0, 0, 0, 0)",
            [(sid, tied, tied, tied_cost), (sid, "unattributed", "unattributed", cost)],
        )

    rows = query_aggregate(conn, since=since, group_by="plugin")

    assert [(r.group_key, r.total_cost_usd) for r in rows] == [
        ("auto-compact", 1.0),
        ("main", 1.0),
        ("unattributed", total),
    ]


def test_aggregate_group_by_day_uses_last_active(tmp_path: Path, pricing_data: dict) -> None:
    proj = tmp_path / "projects"
    _make_session(proj, "a", ts="2026-04-22T10:00:00Z")
    _make_session(proj, "b", ts="2026-04-22T18:00:00Z")
    _make_session(proj, "c", ts="2026-04-23T09:00:00Z")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, group_by="day")
    keys = {r.group_key: r.session_count for r in rows}
    assert keys.get("2026-04-22") == 2
    assert keys.get("2026-04-23") == 1


# ---------- aggregate: --group-by model & --model filter ----------


def test_aggregate_group_by_model_orders_by_cost_then_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pricing_data: dict
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "projects"
    _make_session(proj, "s-1", model="b-unpriced")
    _make_session(proj, "s-2", model="a-unpriced")
    _make_session(proj, "s-sonnet", model="claude-sonnet-4-5-20250929")
    _make_session(proj, "s-opus", model="claude-opus-4-7")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, group_by="model")
    assert [r.group_key for r in rows] == [
        "claude-opus-4-7",
        "claude-sonnet-4-5-20250929",
        "a-unpriced",
        "b-unpriced",
    ]


def test_aggregate_model_filter_restricts_cost_to_matching_messages(
    tmp_path: Path, pricing_data: dict
) -> None:
    """``--model opus`` over a session that used BOTH opus and sonnet returns
    only the opus cost, not whole-session cost — this is the whole point of
    adding a message-level model filter."""
    proj = tmp_path / "projects"
    enc = proj / "-home-mixed"
    sid = "mixed"
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:00Z",
                "isSidechain": False,
                "isMeta": False,
                "cwd": "/home/mixed",
                "message": {"role": "user", "content": "hi"},
            },
            {
                "type": "assistant",
                "uuid": "u2",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:01Z",
                "isSidechain": False,
                "isMeta": False,
                "requestId": "r-sonnet",
                "message": {
                    "id": "m-sonnet",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [{"type": "text", "text": "a"}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
            {
                "type": "assistant",
                "uuid": "u3",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:02Z",
                "isSidechain": False,
                "isMeta": False,
                "requestId": "r-opus",
                "message": {
                    "id": "m-opus",
                    "role": "assistant",
                    "model": "claude-opus-4-7",
                    "content": [{"type": "text", "text": "b"}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
        ],
    )

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    unfiltered = query_aggregate(conn, group_by="none")
    opus_only = query_aggregate(conn, model="opus", group_by="none")

    # Both are a single '(all)' row; both > 0. Opus-only must be STRICTLY
    # less than the total (since there's at least one sonnet message).
    assert unfiltered[0].total_cost_usd > 0
    assert opus_only[0].total_cost_usd > 0
    assert opus_only[0].total_cost_usd < unfiltered[0].total_cost_usd


def test_aggregate_model_filter_combines_with_project_group(
    tmp_path: Path, pricing_data: dict
) -> None:
    """``--model X --group-by project`` gives per-project cost for model X only."""
    proj = tmp_path / "projects"
    _make_session(proj, "s-a-opus", cwd="/home/proj-a", model="claude-opus-4-7")
    _make_session(proj, "s-a-sonnet", cwd="/home/proj-a", model="claude-sonnet-4-5-20250929")
    _make_session(proj, "s-b-opus", cwd="/home/proj-b", model="claude-opus-4-7")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, model="opus", group_by="project")
    by_proj = {r.group_key: r for r in rows}
    # Both projects had opus activity → both appear.
    assert "/home/proj-a" in by_proj
    assert "/home/proj-b" in by_proj
    # Sonnet-only projects must not appear; the session_count for proj-a
    # counts ONLY the opus session, not the sonnet one.
    assert by_proj["/home/proj-a"].session_count == 1
    assert by_proj["/home/proj-b"].session_count == 1


def test_aggregate_model_filter_is_case_insensitive_substring(
    tmp_path: Path, pricing_data: dict
) -> None:
    """Mirrors ``--project`` semantics — ``opus`` matches ``claude-opus-4-7``."""
    proj = tmp_path / "projects"
    _make_session(proj, "s1", model="claude-opus-4-7")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    lower = query_aggregate(conn, model="opus", group_by="none")
    upper = query_aggregate(conn, model="OPUS", group_by="none")
    assert lower[0].total_cost_usd > 0
    assert upper[0].total_cost_usd == lower[0].total_cost_usd


def test_aggregate_group_by_model_excludes_synthetic_placeholder(
    tmp_path: Path, pricing_data: dict
) -> None:
    """Claude Code writes ``<synthetic>`` as a literal model string on
    non-LLM-call assistant entries (compaction stubs, continuation markers).
    Those aren't real models and must not appear as a row in ``--group-by model``.
    The filter pattern ``NOT LIKE '<%>'`` excludes this and any future
    angle-bracket placeholders without hardcoding a name list.
    """
    proj = tmp_path / "projects"
    enc = proj / "-home-test"
    sid = "s-synth"
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:00Z",
                "isSidechain": False,
                "isMeta": False,
                "cwd": "/home/test",
                "message": {"role": "user", "content": "hi"},
            },
            {
                "type": "assistant",
                "uuid": "u2",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:01Z",
                "isSidechain": False,
                "isMeta": False,
                "requestId": "r-real",
                "message": {
                    "id": "m-real",
                    "role": "assistant",
                    "model": "claude-opus-4-7",
                    "content": [{"type": "text", "text": "a"}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
            {
                "type": "assistant",
                "uuid": "u3",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:02Z",
                "isSidechain": False,
                "isMeta": False,
                "requestId": "r-synth",
                "message": {
                    "id": "m-synth",
                    "role": "assistant",
                    "model": "<synthetic>",
                    "content": [{"type": "text", "text": "b"}],
                },
            },
        ],
    )

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, group_by="model")
    keys = {r.group_key for r in rows}
    assert "claude-opus-4-7" in keys
    assert "<synthetic>" not in keys


def test_aggregate_model_filter_rejects_plugin_group(tmp_path: Path, pricing_data: dict) -> None:
    """Combining ``--model`` with ``--group-by plugin`` is out of scope for v1:
    plugin bucketing routes through ``session_rollups``, which has no model
    dimension. We reject the combo loudly rather than silently returning
    whole-session cost that ignores the model filter.
    """
    proj = tmp_path / "projects"
    _make_session(proj, "s1", model="claude-opus-4-7")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    with pytest.raises(ValueError, match=r"model.*plugin"):
        query_aggregate(conn, model="opus", group_by="plugin")


# ---------- plugins ----------


def test_plugins_reports_main_and_subagent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pricing_data: dict
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "projects"
    _make_session(proj, "s1", subagent_type="ghost")
    _make_session(proj, "s2", subagent_type="Explore")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_plugins(conn)
    assert [r.plugin for r in rows] == ["main", "builtin", "unknown"]  # 'Explore' is a builtin
    assert rows[1].total_cost_usd == rows[2].total_cost_usd
    assert rows[1].most_used_agent_type == "Explore"


@pytest.mark.parametrize(
    ("scope", "skills"),
    [
        ({"until": datetime(2026, 4, 1, tzinfo=UTC)}, 1),
        ({"since": datetime(2026, 4, 1, tzinfo=UTC)}, 2),
    ],
    ids=["until", "since"],
)
def test_plugins_since_until_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pricing_data: dict,
    scope: dict[str, Any],
    skills: int,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "projects"
    _make_session(proj, "old", ts="2026-03-01T10:00:00Z", subagent_type="kit:agent")
    _make_session(proj, "new", ts="2026-04-22T10:00:00Z", subagent_type="kit:agent")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)
    conn.execute("INSERT INTO plugins (name, install_path) VALUES ('kit', '/fake')")
    conn.executemany(
        "INSERT INTO skill_activations"
        " (session_id, skill_path, skill_name, plugin_name, source, activated_at)"
        " VALUES (?, '/fake', 'lint', 'kit', 'skill-tool', 1)",
        [("old",), ("new",), ("new",)],
    )

    rows = query_plugins(conn, **scope)
    by_plugin = {r.plugin: r for r in rows}
    assert by_plugin["main"].session_count == 1
    assert by_plugin["kit"].skill_count == skills


def test_plugins_reports_top_model(tmp_path: Path, pricing_data: dict) -> None:
    """Each plugin source surfaces its highest-cost model — the model that
    drove the most spend in that bucket. Lets a user spot e.g. opus dominating
    a particular plugin without flipping to ``aggregate --group-by model``."""
    proj = tmp_path / "projects"
    _make_session(proj, "s1", model="claude-opus-4-7")
    _make_session(proj, "s2", model="claude-sonnet-4-5-20250929")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_plugins(conn)
    main = next((r for r in rows if r.plugin == "main"), None)
    assert main is not None
    # Opus is more expensive per token, so opus should be the top model
    # despite having the same usage volume as sonnet.
    assert main.most_used_model == "claude-opus-4-7"
    assert main.model_count == 2  # two distinct models contributed


def test_plugins_model_filter_restricts_cost(tmp_path: Path, pricing_data: dict) -> None:
    """``--model opus`` returns only opus cost, mirroring ``aggregate --model``.
    Sessions whose only matches are sonnet drop out."""
    proj = tmp_path / "projects"
    _make_session(proj, "s-opus", model="claude-opus-4-7")
    _make_session(proj, "s-sonnet", model="claude-sonnet-4-5-20250929")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    unfiltered = query_plugins(conn)
    opus_only = query_plugins(conn, model="opus")

    main_unfiltered = next(r for r in unfiltered if r.plugin == "main")
    main_opus = next(r for r in opus_only if r.plugin == "main")
    # Opus-only cost is strictly less than the all-models total (sonnet
    # contributed too) and the filtered top-model is opus only.
    assert main_opus.total_cost_usd < main_unfiltered.total_cost_usd
    assert main_opus.most_used_model == "claude-opus-4-7"
    assert main_opus.model_count == 1


def test_plugins_model_filter_dot_form_matches_dash_in_model(
    tmp_path: Path, pricing_data: dict
) -> None:
    """User-friendly ``opus-4.7`` matches the literal ``claude-opus-4-7``.

    On disk Claude writes models as ``claude-opus-4-7`` with dashes. The
    user-facing version notation is ``4.7``. Without normalization the
    filter would silently miss; with normalization the dot is rewritten
    to a dash before the LIKE pattern is built.
    """
    proj = tmp_path / "projects"
    _make_session(proj, "s-opus", model="claude-opus-4-7")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_plugins(conn, model="opus-4.7")
    main = next((r for r in rows if r.plugin == "main"), None)
    assert main is not None
    assert main.total_cost_usd > 0


def test_aggregate_model_filter_dot_form_matches_dash_in_model(
    tmp_path: Path, pricing_data: dict
) -> None:
    """Same dot-tolerant behaviour applies to ``aggregate --model`` so
    `--model opus-4.7` works consistently across commands."""
    proj = tmp_path / "projects"
    _make_session(proj, "s-opus", model="claude-opus-4-7")

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_aggregate(conn, model="opus-4.7", group_by="none")
    assert rows[0].total_cost_usd > 0


def test_plugins_model_filter_excludes_synthetic_placeholder(
    tmp_path: Path, pricing_data: dict
) -> None:
    """``<synthetic>`` is Claude Code's literal model string for non-LLM-call
    placeholder entries. ``--model synth`` must NOT match it — the angle-bracket
    placeholders never contribute to cost or top-model rankings."""
    proj = tmp_path / "projects"
    enc = proj / "-home-test"
    sid = "s-synth"
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:00Z",
                "isSidechain": False,
                "isMeta": False,
                "cwd": "/home/test",
                "message": {"role": "user", "content": "hi"},
            },
            {
                "type": "assistant",
                "uuid": "u2",
                "sessionId": sid,
                "timestamp": "2026-04-22T10:00:01Z",
                "isSidechain": False,
                "isMeta": False,
                "requestId": "r-synth",
                "message": {
                    "id": "m-synth",
                    "role": "assistant",
                    "model": "<synthetic>",
                    "content": [{"type": "text", "text": "x"}],
                },
            },
        ],
    )

    db = tmp_path / "idx.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    rows = query_plugins(conn, model="synth")
    # The only message is ``<synthetic>``; it must not match a model filter.
    assert rows == []


def test_render_plugins_appends_totals_row() -> None:
    """The plugin rollup table ends with a bold ``Totals`` row summing cost
    and the per-row session count."""
    from io import StringIO

    from rich.console import Console

    rollups = [
        PluginRollup(
            plugin="main",
            total_cost_usd=2.50,
            session_count=3,
            most_used_agent_type=None,
            agent_type_count=0,
            most_used_skill=None,
            skill_count=0,
            most_used_model="claude-opus-4-7",
            model_count=1,
            first_seen=1_700_000_000,
            last_seen=1_700_000_100,
        ),
        PluginRollup(
            plugin="builtin",
            total_cost_usd=1.25,
            session_count=2,
            most_used_agent_type="Explore",
            agent_type_count=1,
            most_used_skill=None,
            skill_count=0,
            most_used_model="claude-sonnet-4-5-20250929",
            model_count=1,
            first_seen=1_700_000_000,
            last_seen=1_700_000_100,
        ),
    ]
    buf = StringIO()
    Console(file=buf, width=200, force_terminal=False).print(render_plugins(rollups))
    out = buf.getvalue()
    assert "Totals" in out
    # Cost total: $3.75. Sessions total: 5.
    assert "$3.75" in out


def test_render_aggregate_appends_totals_row() -> None:
    """``aggregate``'s rendered table ends with a bold ``Totals`` row."""
    from io import StringIO

    from rich.console import Console

    from ccforensics.report.aggregate import AggregateRow, render_aggregate

    rows = [
        AggregateRow(
            group_key="proj-a",
            total_cost_usd=1.00,
            session_count=2,
            input_tokens=100,
            output_tokens=50,
            cache_create=10,
            cache_read=20,
        ),
        AggregateRow(
            group_key="proj-b",
            total_cost_usd=2.50,
            session_count=3,
            input_tokens=200,
            output_tokens=80,
            cache_create=15,
            cache_read=30,
        ),
    ]
    buf = StringIO()
    Console(file=buf, width=200, force_terminal=False).print(render_aggregate(rows, "project"))
    out = buf.getvalue()
    assert "Totals" in out
    assert "$3.50" in out
    # in tokens: 300 (formatted with comma at >=1000 — here just compare digits)
    assert "300" in out


def test_render_plugins_preserves_epoch_zero_seen() -> None:
    """first_seen=0 / last_seen=0 must render as 1970-01-01, not '-'.

    Guards against a falsy-check regression (``if r.first_seen``) that would
    otherwise misreport a session legitimately anchored at epoch 0.
    """
    from io import StringIO

    from rich.console import Console

    rollup = PluginRollup(
        plugin="main",
        total_cost_usd=0.0,
        session_count=1,
        most_used_agent_type=None,
        agent_type_count=0,
        most_used_skill=None,
        skill_count=0,
        most_used_model=None,
        model_count=0,
        first_seen=0,
        last_seen=0,
    )
    buf = StringIO()
    Console(file=buf, width=120, force_terminal=False).print(render_plugins([rollup]))
    out = buf.getvalue()
    # Exactly two date cells: first_seen + last_seen both render as 1970-01-01.
    assert out.count("1970-01-01") == 2


# ---------- query_aggregate_report (cache + service-tier envelope) ----------


def _assistant_with_cache_tier(
    uuid: str,
    sid: str,
    ts: str,
    *,
    msg_id: str,
    req_id: str,
    model: str = "claude-sonnet-4-5-20250929",
    input_tokens: int = 10,
    output_tokens: int = 5,
    cache_creation: int = 0,
    cache_read: int = 0,
    service_tier: str | None = None,
) -> dict[str, Any]:
    """Assistant entry with explicit usage / service_tier knobs — the
    aggregate cache + tier tests need to plant cache and tier values that
    ``_make_session`` doesn't expose, and a local helper keeps the broad
    existing aggregate tests untouched."""
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
    }
    if service_tier is not None:
        usage["service_tier"] = service_tier
    return {
        "type": "assistant",
        "uuid": uuid,
        "sessionId": sid,
        "timestamp": ts,
        "isSidechain": False,
        "isMeta": False,
        "requestId": req_id,
        "message": {
            "id": msg_id,
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "ok"}],
            "usage": usage,
        },
    }


def _user_entry(uuid: str, sid: str, ts: str, *, cwd: str = "/home/test") -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": uuid,
        "sessionId": sid,
        "timestamp": ts,
        "isSidechain": False,
        "isMeta": False,
        "cwd": cwd,
        "message": {"role": "user", "content": "hi"},
    }


def test_aggregate_report_includes_cache_totals(tmp_path: Path, pricing_data: dict) -> None:
    """query_aggregate_report exposes cache_read_tokens, cache_creation_tokens,
    cache_eff_pct, cache_savings_usd at the top level, computed from the same
    rows the table aggregates over.

    Asserts exact computed values from the fixture pricing so the math is
    locked in: efficiency is cost-weighted (``num = cache_read * read_price``,
    ``den = num + cache_create * create_price + input * input_price``);
    savings is ``cache_read * (input_price - read_price)``."""
    proj = tmp_path / "projects"
    enc = proj / "-home-test"
    sid = "sess-cache"
    input_tokens = 1000
    cache_creation = 2000
    cache_read = 8000
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            _user_entry("u1", sid, "2026-04-22T10:00:00Z"),
            _assistant_with_cache_tier(
                "u2",
                sid,
                "2026-04-22T10:00:05Z",
                msg_id="m1",
                req_id="r1",
                input_tokens=input_tokens,
                output_tokens=50,
                cache_creation=cache_creation,
                cache_read=cache_read,
                service_tier="standard",
            ),
        ],
    )
    db = tmp_path / "i.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    report = query_aggregate_report(conn, group_by="none", pricing_data=pricing_data)

    sonnet = pricing_data["claude-sonnet-4-5-20250929"]
    input_price = sonnet["input_cost_per_token"]
    create_price = sonnet["cache_creation_input_token_cost"]
    read_price = sonnet["cache_read_input_token_cost"]
    expected_savings = cache_read * (input_price - read_price)
    num = cache_read * read_price
    den = num + cache_creation * create_price + input_tokens * input_price
    expected_eff_pct = num / den * 100.0

    assert isinstance(report, AggregateReport)
    assert report.cache_read_tokens == cache_read
    assert report.cache_creation_tokens == cache_creation
    assert report.cache_eff_pct == pytest.approx(expected_eff_pct)
    assert report.cache_savings_usd == pytest.approx(expected_savings)
    assert report.cache_excluded_unknown_models == 0
    # Rows from query_aggregate are intact in the envelope.
    assert len(report.rows) == 1
    assert report.rows[0].group_key == "(all)"


def test_aggregate_report_cache_totals_exclude_placeholder_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pricing_data: dict[str, Any]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "projects"
    sid = "sess-placeholder"
    ts = "2026-04-22T10:00:00Z"
    _write_jsonl(
        proj / "-home-test" / f"{sid}.jsonl",
        [
            _user_entry("u1", sid, ts),
            _assistant_with_cache_tier(
                "u2", sid, ts, msg_id="m1", req_id="r1", cache_creation=20, cache_read=80
            ),
            _assistant_with_cache_tier(
                "u3",
                sid,
                ts,
                msg_id="m2",
                req_id="r2",
                model="<synthetic>",
                cache_creation=1000,
                cache_read=4000,
            ),
        ],
    )
    conn = open_connection(tmp_path / "i.sqlite")
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    report = query_aggregate_report(conn, pricing_data=pricing_data)

    assert report.cache_creation_tokens == 20
    assert report.cache_read_tokens == 80
    assert report.cache_excluded_unknown_models == 0


def test_aggregate_report_service_tier_breakdown(tmp_path: Path, pricing_data: dict) -> None:
    """Mixed standard + priority assistant rows surface in the breakdown
    dict; user-role rows are excluded (no service_tier on user messages)."""
    proj = tmp_path / "projects"
    enc = proj / "-home-test"
    sid = "sess-tiers"
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            _user_entry("u1", sid, "2026-04-22T10:00:00Z"),
            _assistant_with_cache_tier(
                "u2",
                sid,
                "2026-04-22T10:00:05Z",
                msg_id="m1",
                req_id="r1",
                service_tier="standard",
            ),
            _assistant_with_cache_tier(
                "u3",
                sid,
                "2026-04-22T10:00:10Z",
                msg_id="m2",
                req_id="r2",
                service_tier="priority",
            ),
            _assistant_with_cache_tier(
                "u4",
                sid,
                "2026-04-22T10:00:15Z",
                msg_id="m3",
                req_id="r3",
                service_tier="priority",
            ),
        ],
    )
    db = tmp_path / "i.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    report = query_aggregate_report(conn, group_by="none", pricing_data=pricing_data)

    assert report.service_tier_breakdown == {"standard": 1, "priority": 2}


def test_aggregate_report_no_cache_activity(tmp_path: Path, pricing_data: dict) -> None:
    """Zero cache_read AND zero cache_creation → cache fields all zero; no
    division-by-zero in the cost-weighted efficiency calc."""
    proj = tmp_path / "projects"
    enc = proj / "-home-test"
    sid = "sess-nocache"
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            _user_entry("u1", sid, "2026-04-22T10:00:00Z"),
            _assistant_with_cache_tier(
                "u2",
                sid,
                "2026-04-22T10:00:05Z",
                msg_id="m1",
                req_id="r1",
                input_tokens=1000,
                output_tokens=50,
                cache_creation=0,
                cache_read=0,
            ),
        ],
    )
    db = tmp_path / "i.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    report = query_aggregate_report(conn, group_by="none", pricing_data=pricing_data)

    assert report.cache_read_tokens == 0
    assert report.cache_creation_tokens == 0
    assert report.cache_eff_pct == 0.0
    assert report.cache_savings_usd == 0.0
    assert report.cache_excluded_unknown_models == 0


def test_aggregate_report_model_filter_scopes_cache_metrics(
    tmp_path: Path, pricing_data: dict
) -> None:
    """The cache + tier metrics must honour the same ``--model`` filter as
    the row aggregation. A session with mixed models filtered to one should
    only count that model's cache / tier rows."""
    proj = tmp_path / "projects"
    enc = proj / "-home-test"
    sid = "sess-mixed"
    _write_jsonl(
        enc / f"{sid}.jsonl",
        [
            _user_entry("u1", sid, "2026-04-22T10:00:00Z"),
            _assistant_with_cache_tier(
                "u2",
                sid,
                "2026-04-22T10:00:05Z",
                msg_id="m1",
                req_id="r1",
                model="claude-sonnet-4-5-20250929",
                input_tokens=1000,
                output_tokens=50,
                cache_creation=2000,
                cache_read=8000,
                service_tier="priority",
            ),
            _assistant_with_cache_tier(
                "u3",
                sid,
                "2026-04-22T10:00:10Z",
                msg_id="m2",
                req_id="r2",
                model="claude-haiku-4-5-20251001",
                input_tokens=500,
                output_tokens=20,
                cache_creation=1000,
                cache_read=4000,
                service_tier="standard",
            ),
        ],
    )
    db = tmp_path / "i.sqlite"
    conn = open_connection(db)
    ensure_schema(conn)
    reconcile_projects_dir(conn, proj, pricing_data)

    # Filter to the sonnet rows only — cache metrics + tier should reflect
    # only the priority+sonnet message.
    report = query_aggregate_report(
        conn, group_by="none", model="sonnet", pricing_data=pricing_data
    )

    assert report.cache_read_tokens == 8000
    assert report.cache_creation_tokens == 2000
    assert report.service_tier_breakdown == {"priority": 1}


def test_render_aggregate_footer_includes_cache_line(
    pricing_data: dict,
) -> None:
    """render_aggregate_footer emits the Cache: line when there is cache
    activity, and the Service tiers: line only for non-standard tiers."""
    from io import StringIO

    from rich.console import Console

    sonnet = pricing_data["claude-sonnet-4-5-20250929"]
    expected_savings = 8000 * (
        sonnet["input_cost_per_token"] - sonnet["cache_read_input_token_cost"]
    )
    report = AggregateReport(
        rows=[],
        cache_read_tokens=8000,
        cache_creation_tokens=2000,
        cache_eff_pct=42.5,
        cache_savings_usd=expected_savings,
        cache_excluded_unknown_models=0,
        service_tier_breakdown={"standard": 3, "priority": 2},
    )

    footer = render_aggregate_footer(report)
    assert footer is not None

    buf = StringIO()
    Console(file=buf, width=200, force_terminal=False, color_system=None).print(footer)
    out = buf.getvalue()

    assert "Cache:" in out
    assert "8.0K read" in out
    assert "2.0K created" in out
    assert "42.5% efficiency" in out
    assert f"saved ${expected_savings:.2f}" in out
    # Non-standard tier present ⇒ Service tiers: line should appear.
    assert "Service tiers:" in out
    assert "priority 2 msgs" in out


def test_render_aggregate_footer_returns_none_when_idle() -> None:
    """No cache activity AND only standard/unknown tiers → no footer at
    all. Suppressing the empty footer keeps the report clean for vanilla
    sessions; same rule as ``session show``."""
    report = AggregateReport(
        rows=[],
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cache_eff_pct=0.0,
        cache_savings_usd=0.0,
        service_tier_breakdown={"standard": 5, "unknown": 1},
    )
    assert render_aggregate_footer(report) is None
