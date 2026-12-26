"""Zero-config SQLite capture store, content-addressed cache, and spend ledger."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Dict, List, Optional
import uuid

from quantserve.workload.fingerprint import percentile


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


_NON_FORWARDED_REQUEST_PARAMS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "temperature",
        "stream",
        "stream_options",
        "n",
        "user",
        "system",
        "extra_headers",
        "extra_query",
        "timeout",
    }
)


def extract_forwarded_request_params(body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract generation/shaping params (response_format, tool_choice, stop, top_p, seed, etc.).

    Passes through all OpenAI chat-completion params except transport-only or separately handled
    fields so shadow/replay candidates receive the exact same shaping constraints as primary.
    """
    if not isinstance(body, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in body.items():
        if k in _NON_FORWARDED_REQUEST_PARAMS or v is None:
            continue
        out[str(k)] = v
    return out


def make_cache_key(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[Any] = None,
    tool_choice: Optional[Any] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Content-addressed SHA256 key for Promptfoo-style zero-cost replay caching."""
    payload: Dict[str, Any] = {
        "v": 2,
        "u": base_url.strip().rstrip("/"),
        "m": model.strip(),
        "msg": messages,
        "t": tools or [],
        "temp": temperature,
    }
    merged_extra: Dict[str, Any] = {}
    if isinstance(extra_params, dict):
        for k, v in extra_params.items():
            if k not in _NON_FORWARDED_REQUEST_PARAMS and v is not None:
                merged_extra[str(k)] = v
    if max_tokens is not None:
        merged_extra["max_tokens"] = max_tokens
    if response_format is not None:
        merged_extra["response_format"] = response_format
    if tool_choice is not None:
        merged_extra["tool_choice"] = tool_choice
    for k, v in merged_extra.items():
        payload[k] = v
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


SELF_BASELINE_LABEL = "Primary (Self A/A)"

_HARD_DEFECT_FAILURES = frozenset(
    {
        "broken_json",
        "missing_json_key",
        "json_type_mismatch",
        "json_value_mismatch",
        "json_decision_flip",
        "tool_markup_leak",
        "tool_arg_mismatch",
        "tool_side_effect_mismatch",
        "tool_arg_value_mismatch",
        "empty_output",
        "refusal_mismatch",
        "markdown_fence_leak",
        "thinking_leak",
        "candidate_error",
        "request_incompatible",
        "human_regression",
    }
)


def _p95(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(0.95 * (len(s) - 1)))))
    return round(float(s[idx]), 1)


def _is_non_gradable_row(row: sqlite3.Row) -> bool:
    """Return True if a shadow row has no candidate answer and must never be graded as a match."""
    keys = row.keys()
    status = row["diff_status"] or "pending"
    if status in {"untested", "incompatible", "pending", "queued"}:
        return True
    if status == "error":
        http_st = int(row["cand_http_status"] if "cand_http_status" in keys else (row["status"] if "status" in keys else 0) or 0)
        err_txt = str((row["cand_error"] if "cand_error" in keys else (row["error"] if "error" in keys else "")) or "")
        content = str((row["cand_content"] if "cand_content" in keys else (row["content"] if "content" in keys else "")) or "").strip()
        tc_raw = (row["cand_tool_calls_json"] if "cand_tool_calls_json" in keys else (row["tool_calls_json"] if "tool_calls_json" in keys else None))
        if not content and not tc_raw and (err_txt or http_st != 200):
            return True
    return False


def _effective_diff(row: sqlite3.Row) -> tuple[str, str]:
    """Keep the summary and its capture filters aligned without changing the stored diff."""
    keys = row.keys()
    status = row["diff_status"] or "pending"
    failure = row["failure_type"] or "pending"
    if status == "error":
        http_st = int((row["cand_http_status"] if "cand_http_status" in keys else (row["status"] if "status" in keys else 0)) or 0)
        if 400 <= http_st < 500 and http_st != 429:
            return "incompatible", "request_incompatible"
    if _is_non_gradable_row(row):
        return status, failure
    if row["human_verdict"] == "acceptable":
        return "match", "match"
    if row["human_verdict"] == "regression":
        return "diverged", "human_regression" if failure == "match" else failure
    return status, failure


class CaptureStore:
    """Thread-safe local SQLite store for shadow captures, diffs, response cache, and spend limits."""

    def __init__(self, db_path: str | Path = ".quantserve/captures.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._listeners: List[Callable[[str], None]] = []
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def add_change_listener(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_change_listener(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            self._listeners = [cb for cb in self._listeners if cb is not callback]

    def _notify_change(self, kind: str) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(kind)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS captures (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    session_tag TEXT NOT NULL DEFAULT 'live',
                    primary_label TEXT NOT NULL,
                    primary_url TEXT NOT NULL,
                    primary_model TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    tools_json TEXT,
                    temperature REAL,
                    primary_content TEXT NOT NULL DEFAULT '',
                    primary_tool_calls_json TEXT,
                    primary_ttft_ms REAL,
                    primary_e2e_ms REAL,
                    primary_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    primary_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    primary_cost_usd REAL NOT NULL DEFAULT 0.0,
                    primary_status INTEGER NOT NULL DEFAULT 200,
                    streamed INTEGER NOT NULL DEFAULT 0,
                    extra_params_json TEXT,
                    session_id TEXT,
                    route TEXT NOT NULL DEFAULT 'primary',
                    workflow_id TEXT,
                    workflow_name TEXT
                );

                CREATE TABLE IF NOT EXISTS agent_sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    route TEXT NOT NULL DEFAULT 'primary',
                    model TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL DEFAULT '',
                    first_prompt TEXT NOT NULL DEFAULT '',
                    turns INTEGER NOT NULL DEFAULT 0,
                    tool_calls INTEGER NOT NULL DEFAULT 0,
                    errors INTEGER NOT NULL DEFAULT 0,
                    loop_hits INTEGER NOT NULL DEFAULT 0,
                    total_e2e_ms REAL NOT NULL DEFAULT 0.0,
                    outcome TEXT,
                    outcome_note TEXT
                );

                CREATE TABLE IF NOT EXISTS shadow_results (
                    id TEXT PRIMARY KEY,
                    capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    candidate_label TEXT NOT NULL,
                    candidate_url TEXT NOT NULL,
                    candidate_model TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    tool_calls_json TEXT,
                    ttft_ms REAL,
                    e2e_ms REAL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    status INTEGER NOT NULL DEFAULT 200,
                    error TEXT,
                    from_cache INTEGER NOT NULL DEFAULT 0,
                    diff_status TEXT NOT NULL DEFAULT 'match',
                    failure_type TEXT NOT NULL DEFAULT 'match',
                    similarity_score REAL NOT NULL DEFAULT 1.0,
                    diff_details_json TEXT NOT NULL DEFAULT '{}',
                    human_verdict TEXT,
                    human_note TEXT,
                    grader_version INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    response_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS spend_ledger (
                    day TEXT PRIMARY KEY,
                    spend_usd REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS savings_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    day TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    cost_saved_usd REAL NOT NULL DEFAULT 0.0,
                    model TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS shadow_queue (
                    capture_id TEXT PRIMARY KEY REFERENCES captures(id) ON DELETE CASCADE,
                    queued_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS candidate_health (
                    candidate_label TEXT PRIMARY KEY,
                    last_ok_at TEXT NOT NULL,
                    last_ok_source TEXT NOT NULL DEFAULT 'shadow'
                );

                CREATE INDEX IF NOT EXISTS idx_captures_created ON captures(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_shadow_capture ON shadow_results(capture_id);
                CREATE INDEX IF NOT EXISTS idx_shadow_status ON shadow_results(diff_status, failure_type);
                CREATE INDEX IF NOT EXISTS idx_savings_day ON savings_ledger(day, event_type);
                """
            )
            # Safe schema migration for existing SQLite databases created before extra_params_json
            cap_cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(captures)").fetchall()}
            if "extra_params_json" not in cap_cols:
                self._conn.execute("ALTER TABLE captures ADD COLUMN extra_params_json TEXT")
            if "session_id" not in cap_cols:
                self._conn.execute("ALTER TABLE captures ADD COLUMN session_id TEXT")
            if "route" not in cap_cols:
                self._conn.execute("ALTER TABLE captures ADD COLUMN route TEXT NOT NULL DEFAULT 'primary'")
            if "workflow_id" not in cap_cols:
                self._conn.execute("ALTER TABLE captures ADD COLUMN workflow_id TEXT")
            if "workflow_name" not in cap_cols:
                self._conn.execute("ALTER TABLE captures ADD COLUMN workflow_name TEXT")
            sh_cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(shadow_results)").fetchall()}
            if "grader_version" not in sh_cols:
                self._conn.execute("ALTER TABLE shadow_results ADD COLUMN grader_version INTEGER NOT NULL DEFAULT 0")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_captures_workflow ON captures(workflow_id)")
            self._conn.commit()

    # --- Content-Addressed Cache ---
    def get_cached_response(self, cache_key: str, max_age_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT created_at, response_json FROM response_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if max_age_s is not None and max_age_s > 0:
                try:
                    created = datetime.fromisoformat(str(row["created_at"]))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                    age_s = (datetime.now(timezone.utc) - created).total_seconds()
                    if age_s > float(max_age_s):
                        return None
                except ValueError:
                    return None
            return json.loads(row["response_json"])

    def put_cached_response(self, cache_key: str, response: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO response_cache (cache_key, created_at, response_json) VALUES (?, ?, ?)",
                (cache_key, _utc_now_iso(), json.dumps(response)),
            )
            self._conn.commit()

    def clear_cache(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM response_cache")
            self._conn.commit()
            return cur.rowcount

    # --- Spend Guard ---
    def get_today_spend_usd(self) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT spend_usd FROM spend_ledger WHERE day = ?",
                (_utc_today(),),
            ).fetchone()
            return float(row["spend_usd"]) if row else 0.0

    def record_spend_usd(self, delta_usd: float) -> float:
        if delta_usd <= 0:
            return self.get_today_spend_usd()
        day = _utc_today()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO spend_ledger (day, spend_usd) VALUES (?, ?)
                ON CONFLICT(day) DO UPDATE SET spend_usd = spend_usd + excluded.spend_usd
                """,
                (day, float(delta_usd)),
            )
            self._conn.commit()
            return self.get_today_spend_usd()

    # --- Token & Quota Savings Ledger ---
    def record_savings_event(
        self,
        event_type: str,
        tokens_saved: int = 0,
        cost_saved_usd: float = 0.0,
        model: str = "",
        detail: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO savings_ledger (created_at, day, event_type, tokens_saved, cost_saved_usd, model, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now_iso(),
                    _utc_today(),
                    str(event_type),
                    max(0, int(tokens_saved)),
                    max(0.0, float(cost_saved_usd)),
                    str(model or ""),
                    str(detail or "")[:240],
                ),
            )
            self._conn.commit()

    def get_savings_summary(self) -> Dict[str, Any]:
        today = _utc_today()
        with self._lock:
            # Exclude passive provider-native cache reads (`provider_cache_read`) so DeepSeek/OpenAI
            # automatic cache hits are never inflated into QuantServe-attributed savings.
            totals = self._conn.execute(
                "SELECT COALESCE(SUM(tokens_saved), 0) AS t, COALESCE(SUM(cost_saved_usd), 0.0) AS c "
                "FROM savings_ledger WHERE event_type != 'provider_cache_read'"
            ).fetchone()
            today_row = self._conn.execute(
                "SELECT COALESCE(SUM(tokens_saved), 0) AS t, COALESCE(SUM(cost_saved_usd), 0.0) AS c "
                "FROM savings_ledger WHERE day = ? AND event_type != 'provider_cache_read'",
                (today,),
            ).fetchone()
            prov_row = self._conn.execute(
                "SELECT COALESCE(SUM(tokens_saved), 0) AS t FROM savings_ledger WHERE event_type = 'provider_cache_read'"
            ).fetchone()
            counts = {
                str(r["event_type"]): int(r["cnt"])
                for r in self._conn.execute(
                    "SELECT event_type, COUNT(*) AS cnt FROM savings_ledger GROUP BY event_type"
                ).fetchall()
            }
            last_bust = self._conn.execute(
                "SELECT detail FROM savings_ledger WHERE event_type = 'prefix_bust_warning' ORDER BY id DESC LIMIT 1"
            ).fetchone()

        return {
            "total_tokens_saved": int(totals["t"] or 0),
            "total_cost_saved_usd": round(float(totals["c"] or 0.0), 4),
            "today_tokens_saved": int(today_row["t"] or 0),
            "today_cost_saved_usd": round(float(today_row["c"] or 0.0), 4),
            "provider_cached_tokens": int(prov_row["t"] or 0),
            "primary_cache_hits": counts.get("primary_cache_hit", 0),
            "loops_blocked": counts.get("loop_blocked", 0),
            "auxiliary_offloads": counts.get("auxiliary_offload", 0),
            "prompt_cache_injections": counts.get("prompt_cache_injected", 0),
            "prompt_cache_read_events": counts.get("prompt_cache_read", 0),
            "quota_fallbacks": counts.get("quota_fallback", 0),
            "workflow_split_offloads": counts.get("workflow_split_offload", 0),
            "workflow_auto_reverts": counts.get("workflow_auto_reverted", 0),
            "prefix_bust_warnings": counts.get("prefix_bust_warning", 0),
            "last_prefix_bust_detail": str(last_bust["detail"]) if last_bust else None,
        }

    # --- Captures & Shadow Results ---
    def insert_capture(
        self,
        primary_label: str,
        primary_url: str,
        primary_model: str,
        messages: List[Dict[str, Any]],
        primary_content: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        primary_tool_calls: Optional[List[Dict[str, Any]]] = None,
        primary_ttft_ms: Optional[float] = None,
        primary_e2e_ms: Optional[float] = None,
        primary_prompt_tokens: int = 0,
        primary_completion_tokens: int = 0,
        primary_cost_usd: float = 0.0,
        primary_status: int = 200,
        streamed: bool = False,
        session_tag: str = "live",
        capture_id: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        route: str = "primary",
        explicit_workflow: Optional[str] = None,
    ) -> str:
        cid = capture_id or f"req_{uuid.uuid4().hex[:8]}"
        clean_extra = extract_forwarded_request_params(extra_params) if extra_params else {}
        req_hash = make_cache_key("req", "", messages, tools, temperature, extra_params=clean_extra)[:16]
        from quantserve.shadow.workflow_split import fingerprint_workflow

        wf_fp = fingerprint_workflow(
            messages,
            tools=tools,
            extra_params=clean_extra,
            explicit_workflow=explicit_workflow,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO captures (
                    id, created_at, session_tag, primary_label, primary_url, primary_model,
                    request_hash, messages_json, tools_json, temperature,
                    primary_content, primary_tool_calls_json, primary_ttft_ms, primary_e2e_ms,
                    primary_prompt_tokens, primary_completion_tokens, primary_cost_usd,
                    primary_status, streamed, extra_params_json, session_id, route,
                    workflow_id, workflow_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    created_at = excluded.created_at,
                    session_tag = excluded.session_tag,
                    primary_label = excluded.primary_label,
                    primary_url = excluded.primary_url,
                    primary_model = excluded.primary_model,
                    request_hash = excluded.request_hash,
                    messages_json = excluded.messages_json,
                    tools_json = excluded.tools_json,
                    temperature = excluded.temperature,
                    primary_content = excluded.primary_content,
                    primary_tool_calls_json = excluded.primary_tool_calls_json,
                    primary_ttft_ms = excluded.primary_ttft_ms,
                    primary_e2e_ms = excluded.primary_e2e_ms,
                    primary_prompt_tokens = excluded.primary_prompt_tokens,
                    primary_completion_tokens = excluded.primary_completion_tokens,
                    primary_cost_usd = excluded.primary_cost_usd,
                    primary_status = excluded.primary_status,
                    streamed = excluded.streamed,
                    extra_params_json = excluded.extra_params_json,
                    session_id = excluded.session_id,
                    route = excluded.route,
                    workflow_id = excluded.workflow_id,
                    workflow_name = excluded.workflow_name
                """,
                (
                    cid,
                    _utc_now_iso(),
                    session_tag,
                    primary_label,
                    primary_url,
                    primary_model,
                    req_hash,
                    json.dumps(messages),
                    json.dumps(tools) if tools else None,
                    temperature,
                    primary_content,
                    json.dumps(primary_tool_calls) if primary_tool_calls else None,
                    primary_ttft_ms,
                    primary_e2e_ms,
                    primary_prompt_tokens,
                    primary_completion_tokens,
                    primary_cost_usd,
                    primary_status,
                    1 if streamed else 0,
                    json.dumps(clean_extra) if clean_extra else None,
                    session_id,
                    route or "primary",
                    wf_fp.workflow_id,
                    wf_fp.name,
                ),
            )
            self._conn.commit()
        self._notify_change("capture")
        return cid

    # --- Agent Sessions & Task-Level Outcomes ---
    def record_session_turn(
        self,
        session_id: str,
        route: str,
        model: str,
        label: str = "",
        first_prompt: str = "",
        tool_calls: int = 0,
        is_error: bool = False,
        is_loop_hit: bool = False,
        e2e_ms: float = 0.0,
    ) -> None:
        now = _utc_now_iso()
        preview = (first_prompt or "").replace("\n", " ").strip()[:180]
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_sessions (
                    session_id, created_at, updated_at, route, model, label, first_prompt,
                    turns, tool_calls, errors, loop_hits, total_e2e_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    turns = agent_sessions.turns + 1,
                    tool_calls = agent_sessions.tool_calls + excluded.tool_calls,
                    errors = agent_sessions.errors + excluded.errors,
                    loop_hits = agent_sessions.loop_hits + excluded.loop_hits,
                    total_e2e_ms = agent_sessions.total_e2e_ms + excluded.total_e2e_ms,
                    first_prompt = CASE WHEN agent_sessions.first_prompt = '' THEN excluded.first_prompt ELSE agent_sessions.first_prompt END
                """,
                (
                    session_id,
                    now,
                    now,
                    route or "primary",
                    model or "",
                    label or model or "",
                    preview,
                    max(0, int(tool_calls)),
                    1 if is_error else 0,
                    1 if is_loop_hit else 0,
                    max(0.0, float(e2e_ms or 0.0)),
                ),
            )
            self._conn.commit()
        if (route or "") == "canary" and not is_error:
            health_lbl = (label or model or "").strip()
            if health_lbl:
                self.record_candidate_health(health_lbl, source="canary")
        self._notify_change("session")

    # --- Shadow Queue & Candidate Health (shared across Proxy, Studio, CLI, MCP) ---
    def enqueue_shadow(self, capture_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO shadow_queue (capture_id, queued_at) VALUES (?, ?)",
                (capture_id, _utc_now_iso()),
            )
            self._conn.commit()

    def dequeue_shadow(self, capture_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM shadow_queue WHERE capture_id = ?", (capture_id,))
            self._conn.commit()

    def clear_stale_shadow_queue(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM shadow_queue")
            self._conn.commit()
            return int(cur.rowcount)

    def list_queued_capture_ids(
        self,
        candidate_label: Optional[str] = None,
        max_age_s: float = 1800.0,
    ) -> List[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=max(1.0, float(max_age_s)))).isoformat()
        with self._lock:
            if candidate_label:
                rows = self._conn.execute(
                    """
                    SELECT q.capture_id
                    FROM shadow_queue q
                    WHERE q.queued_at >= ?
                      AND NOT EXISTS (
                          SELECT 1 FROM shadow_results s
                          WHERE s.capture_id = q.capture_id AND s.candidate_label = ?
                      )
                    ORDER BY q.queued_at ASC
                    """,
                    (cutoff, candidate_label),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT q.capture_id
                    FROM shadow_queue q
                    WHERE q.queued_at >= ?
                      AND NOT EXISTS (
                          SELECT 1 FROM shadow_results s
                          WHERE s.capture_id = q.capture_id
                      )
                    ORDER BY q.queued_at ASC
                    """,
                    (cutoff,),
                ).fetchall()
        return [str(r["capture_id"]) for r in rows]

    def record_candidate_health(self, candidate_label: str, source: str = "shadow") -> None:
        if not candidate_label:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO candidate_health (candidate_label, last_ok_at, last_ok_source)
                VALUES (?, ?, ?)
                ON CONFLICT(candidate_label) DO UPDATE SET
                    last_ok_at = excluded.last_ok_at,
                    last_ok_source = excluded.last_ok_source
                """,
                (candidate_label, _utc_now_iso(), source),
            )
            self._conn.commit()

    def set_session_outcome(
        self,
        session_id: str,
        outcome: Optional[str],
        note: Optional[str] = None,
    ) -> bool:
        if outcome not in {None, "pass", "fail"}:
            raise ValueError("outcome must be 'pass', 'fail', or None")
        with self._lock:
            cur = self._conn.execute(
                "UPDATE agent_sessions SET outcome = ?, outcome_note = ?, updated_at = ? WHERE session_id = ?",
                (outcome, note, _utc_now_iso(), session_id),
            )
            self._conn.commit()
            updated = cur.rowcount > 0
        if updated:
            self._notify_change("session")
        return updated

    def list_sessions(self, limit: int = 50, route: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if route:
                rows = self._conn.execute(
                    "SELECT * FROM agent_sessions WHERE route = ? ORDER BY updated_at DESC LIMIT ?",
                    (route, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM agent_sessions ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "route": r["route"],
                "model": r["model"],
                "label": r["label"],
                "first_prompt": r["first_prompt"],
                "turns": int(r["turns"]),
                "tool_calls": int(r["tool_calls"]),
                "errors": int(r["errors"]),
                "loop_hits": int(r["loop_hits"]),
                "total_e2e_ms": round(float(r["total_e2e_ms"] or 0.0), 1),
                "outcome": r["outcome"],
                "outcome_note": r["outcome_note"],
            }
            for r in rows
        ]

    def get_session_summary(self) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT route, outcome, COUNT(*) AS cnt FROM agent_sessions GROUP BY route, outcome"
            ).fetchall()
        total = 0
        canary_total = 0
        canary_pass = 0
        canary_fail = 0
        primary_total = 0
        primary_pass = 0
        primary_fail = 0
        for r in rows:
            cnt = int(r["cnt"])
            total += cnt
            rt = str(r["route"] or "primary")
            out = r["outcome"]
            if rt == "canary":
                canary_total += cnt
                if out == "pass":
                    canary_pass += cnt
                elif out == "fail":
                    canary_fail += cnt
            else:
                primary_total += cnt
                if out == "pass":
                    primary_pass += cnt
                elif out == "fail":
                    primary_fail += cnt
        canary_reviewed = canary_pass + canary_fail
        canary_pass_rate = round((canary_pass / canary_reviewed) * 100.0, 1) if canary_reviewed > 0 else None
        return {
            "total_sessions": total,
            "canary_sessions": canary_total,
            "canary_passed": canary_pass,
            "canary_failed": canary_fail,
            "canary_unreviewed": max(0, canary_total - canary_reviewed),
            "canary_pass_rate_pct": canary_pass_rate,
            "primary_sessions": primary_total,
            "primary_passed": primary_pass,
            "primary_failed": primary_fail,
        }

    def upsert_shadow_result(
        self,
        capture_id: str,
        candidate_label: str,
        candidate_url: str,
        candidate_model: str,
        content: str,
        diff_status: str,
        failure_type: str,
        similarity_score: float,
        diff_details: Dict[str, Any],
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        ttft_ms: Optional[float] = None,
        e2e_ms: Optional[float] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        status: int = 200,
        error: Optional[str] = None,
        from_cache: bool = False,
        grader_version: Optional[int] = None,
    ) -> str:
        from quantserve.shadow.diff_engine import DIFF_ENGINE_VERSION

        eff_grader_ver = DIFF_ENGINE_VERSION if grader_version is None else int(grader_version)
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, human_verdict, human_note FROM shadow_results WHERE capture_id = ? AND candidate_label = ?",
                (capture_id, candidate_label),
            ).fetchone()
            rid = existing["id"] if existing else f"sh_{uuid.uuid4().hex[:8]}"
            human_verdict = existing["human_verdict"] if existing else None
            human_note = existing["human_note"] if existing else None
            if existing:
                self._conn.execute("DELETE FROM shadow_results WHERE id = ?", (rid,))

            self._conn.execute(
                """
                INSERT INTO shadow_results (
                    id, capture_id, created_at, candidate_label, candidate_url, candidate_model,
                    content, tool_calls_json, ttft_ms, e2e_ms, prompt_tokens, completion_tokens,
                    cost_usd, status, error, from_cache, diff_status, failure_type,
                    similarity_score, diff_details_json, human_verdict, human_note, grader_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    capture_id,
                    _utc_now_iso(),
                    candidate_label,
                    candidate_url,
                    candidate_model,
                    content,
                    json.dumps(tool_calls) if tool_calls else None,
                    ttft_ms,
                    e2e_ms,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    status,
                    error,
                    1 if from_cache else 0,
                    diff_status,
                    failure_type,
                    similarity_score,
                    json.dumps(diff_details),
                    human_verdict,
                    human_note,
                    eff_grader_ver,
                ),
            )
            self._conn.commit()
        if diff_status not in {"untested", "error", "incompatible"}:
            self.record_candidate_health(candidate_label, source="shadow")
        self._notify_change("shadow")
        return rid

    def regrade_stale_results(
        self,
        *,
        strict_json_values: bool = False,
        latency_ratio_warn: float = 2.0,
        latency_slo_ms: Optional[float] = None,
        fail_on_latency: bool = False,
    ) -> int:
        """Regrade shadow_results produced by older diff_engine versions locally ($0, zero LLM calls) (QA-61)."""
        from quantserve.shadow.diff_engine import DIFF_ENGINE_VERSION, compare_outputs

        with self._lock:
            has_stale = self._conn.execute(
                "SELECT 1 FROM shadow_results WHERE grader_version < ? LIMIT 1",
                (DIFF_ENGINE_VERSION,),
            ).fetchone()
            if has_stale is None:
                return 0
            rows = self._conn.execute(
                """
                SELECT
                    s.id AS sh_id, s.content AS cand_content, s.tool_calls_json AS cand_tc_json,
                    s.e2e_ms AS cand_e2e_ms, s.completion_tokens AS cand_comp_tok,
                    s.status AS cand_status, s.error AS cand_error, s.diff_status,
                    c.primary_content, c.primary_tool_calls_json, c.primary_e2e_ms,
                    c.tools_json, c.extra_params_json
                FROM shadow_results s
                JOIN captures c ON c.id = s.capture_id
                WHERE s.grader_version < ?
                """,
                (DIFF_ENGINE_VERSION,),
            ).fetchall()

        updates: List[tuple[str, str, float, str, int, str]] = []
        version_only: List[tuple[int, str]] = []
        for r in rows:
            if r["diff_status"] in {"untested", "pending", "queued", "incompatible"}:
                version_only.append((DIFF_ENGINE_VERSION, r["sh_id"]))
                continue
            p_tools = json.loads(r["primary_tool_calls_json"]) if r["primary_tool_calls_json"] else []
            c_tools = json.loads(r["cand_tc_json"]) if r["cand_tc_json"] else []
            tools_schema = json.loads(r["tools_json"]) if r["tools_json"] else None
            extra_params = json.loads(r["extra_params_json"]) if r["extra_params_json"] else {}
            diff = compare_outputs(
                primary_content=str(r["primary_content"] or ""),
                candidate_content=str(r["cand_content"] or ""),
                primary_tool_calls=p_tools,
                candidate_tool_calls=c_tools,
                primary_e2e_ms=r["primary_e2e_ms"],
                candidate_e2e_ms=r["cand_e2e_ms"],
                candidate_error=r["cand_error"],
                tools_requested=bool(tools_schema),
                latency_ratio_warn=latency_ratio_warn,
                latency_slo_ms=latency_slo_ms,
                fail_on_latency=fail_on_latency,
                strict_json_values=strict_json_values,
                candidate_completion_tokens=int(r["cand_comp_tok"] or 0),
                candidate_http_status=r["cand_status"],
                tools_schema=tools_schema,
                response_format=extra_params.get("response_format") if isinstance(extra_params, dict) else None,
            )
            updates.append(
                (
                    diff.status,
                    diff.failure_type,
                    float(diff.similarity_score),
                    json.dumps(diff.to_dict()),
                    DIFF_ENGINE_VERSION,
                    r["sh_id"],
                )
            )

        with self._lock:
            if updates:
                self._conn.executemany(
                    """
                    UPDATE shadow_results
                    SET diff_status = ?, failure_type = ?, similarity_score = ?,
                        diff_details_json = ?, grader_version = ?
                    WHERE id = ?
                    """,
                    updates,
                )
            if version_only:
                self._conn.executemany(
                    "UPDATE shadow_results SET grader_version = ? WHERE id = ?",
                    version_only,
                )
            self._conn.commit()
        return len(updates)

    def set_human_verdict(
        self,
        capture_id: str,
        candidate_label: Optional[str],
        verdict: Optional[str],
        note: Optional[str] = None,
    ) -> bool:
        if verdict not in {None, "acceptable", "regression"}:
            raise ValueError("verdict must be 'acceptable', 'regression', or None")
        with self._lock:
            if verdict is not None:
                if candidate_label:
                    target_rows = self._conn.execute(
                        "SELECT diff_status, failure_type, status, error, content, tool_calls_json FROM shadow_results WHERE capture_id = ? AND candidate_label = ?",
                        (capture_id, candidate_label),
                    ).fetchall()
                else:
                    target_rows = self._conn.execute(
                        "SELECT diff_status, failure_type, status, error, content, tool_calls_json FROM shadow_results WHERE capture_id = ?",
                        (capture_id,),
                    ).fetchall()
                if not target_rows:
                    return False
                if any(_is_non_gradable_row(r) for r in target_rows):
                    raise ValueError(
                        "Cannot grade an untested, incompatible, or no-output row — there is no candidate answer to mark acceptable or regression."
                    )
            if candidate_label:
                cur = self._conn.execute(
                    "UPDATE shadow_results SET human_verdict = ?, human_note = ? WHERE capture_id = ? AND candidate_label = ?",
                    (verdict, note, capture_id, candidate_label),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE shadow_results SET human_verdict = ?, human_note = ? WHERE capture_id = ?",
                    (verdict, note, capture_id),
                )
            self._conn.commit()
            updated = cur.rowcount > 0
        if updated:
            self._notify_change("verdict")
        return updated

    def clear_captures(self, session_tag: Optional[str] = None) -> int:
        with self._lock:
            if session_tag:
                self._conn.execute(
                    """
                    DELETE FROM agent_sessions
                    WHERE session_id IN (
                        SELECT DISTINCT session_id FROM captures
                        WHERE session_tag = ? AND session_id IS NOT NULL
                    )
                    """,
                    (session_tag,),
                )
                cur = self._conn.execute("DELETE FROM captures WHERE session_tag = ?", (session_tag,))
            else:
                cur = self._conn.execute("DELETE FROM captures")
                self._conn.execute("DELETE FROM agent_sessions")
                self._conn.execute("DELETE FROM shadow_queue")
                self._conn.execute("DELETE FROM candidate_health")
            self._conn.commit()
            deleted = cur.rowcount
        self._notify_change("clear")
        return deleted

    def list_ambiguous_text_pairs(
        self,
        candidate_label: Optional[str] = None,
        max_similarity: float = 0.85,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Select plain-text shadow pairs not already failed structurally, judged, or human-reviewed."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    c.id AS capture_id, c.messages_json, c.primary_content, c.primary_tool_calls_json,
                    s.candidate_label, s.content AS candidate_content, s.tool_calls_json,
                    s.failure_type, s.similarity_score, s.diff_details_json, s.human_verdict
                FROM shadow_results s
                JOIN captures c ON c.id = s.capture_id
                WHERE (
                    s.failure_type = 'text_divergence'
                    OR (s.failure_type IN ('match', 'latency_spike') AND s.similarity_score <= ?)
                )
                  AND s.human_verdict IS NULL
                  AND (? IS NULL OR s.candidate_label = ?)
                ORDER BY
                    CASE WHEN s.failure_type = 'text_divergence' THEN 0 ELSE 1 END,
                    s.similarity_score ASC,
                    c.created_at DESC
                """,
                (max_similarity, candidate_label, candidate_label),
            ).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            p_tc_parsed = json.loads(r["primary_tool_calls_json"]) if r["primary_tool_calls_json"] else []
            c_tc_parsed = json.loads(r["tool_calls_json"]) if r["tool_calls_json"] else []
            if p_tc_parsed or c_tc_parsed:
                continue
            p_text = (r["primary_content"] or "").strip()
            c_text = (r["candidate_content"] or "").strip()
            if not p_text or not c_text:
                continue
            # Skip strict JSON objects (already structurally diffed at $0)
            if p_text[0] in "{[":
                try:
                    json.loads(p_text)
                    continue
                except json.JSONDecodeError:
                    pass
            details = json.loads(r["diff_details_json"] or "{}")
            if "judge" in details:
                continue
            msgs = json.loads(r["messages_json"])
            user_text = next((str(m.get("content", "")) for m in reversed(msgs) if m.get("role") == "user"), "")
            out.append(
                {
                    "capture_id": r["capture_id"],
                    "candidate_label": r["candidate_label"],
                    "prompt_text": user_text,
                    "primary_content": p_text,
                    "candidate_content": c_text,
                    "similarity_score": r["similarity_score"],
                }
            )
            if len(out) >= limit:
                break
        return out

    def record_judge_verdict(
        self,
        capture_id: str,
        candidate_label: str,
        judge_model: str,
        verdict: str,
        score: float,
        reason: str,
    ) -> bool:
        """Persist opt-in AI Judge result inside diff_details_json and update diff status if regression."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, diff_status, failure_type, diff_details_json FROM shadow_results WHERE capture_id = ? AND candidate_label = ?",
                (capture_id, candidate_label),
            ).fetchone()
            if not row:
                return False
            details = json.loads(row["diff_details_json"] or "{}")
            details["judge"] = {
                "model": judge_model,
                "verdict": verdict,
                "score": score,
                "reason": reason,
            }
            detail_list = list(details.get("details") or [])
            detail_list.append(f"AI Judge ({judge_model}): {verdict.upper()} ({score:.2f}) — {reason}")
            details["details"] = detail_list

            new_status = "diverged" if verdict == "regression" else "match"
            new_failure = "judge_regression" if verdict == "regression" else "match"

            self._conn.execute(
                """
                UPDATE shadow_results
                SET diff_status = ?, failure_type = ?, similarity_score = ?, diff_details_json = ?
                WHERE id = ?
                """,
                (new_status, new_failure, score, json.dumps(details), row["id"]),
            )
            self._conn.commit()
            return True

    # --- Paginated List, Single Detail, and Token-Efficient Digest ---
    def list_captures(
        self,
        candidate_label: Optional[str] = None,
        status_filter: Optional[str] = None,  # "all" | "diverged" | "match" | "error"
        failure_type: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        workflow_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return lightweight paginated rows (safe for large DBs; full bodies loaded on demand)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    c.id, c.created_at, c.session_tag, c.primary_model, c.messages_json,
                    c.tools_json, c.extra_params_json, c.workflow_id, c.workflow_name,
                    c.primary_e2e_ms, c.primary_cost_usd,
                    s.candidate_label, s.candidate_model, s.e2e_ms AS cand_e2e_ms,
                    s.cost_usd AS cand_cost_usd, s.diff_status, s.failure_type,
                    s.similarity_score, s.human_verdict, s.from_cache,
                    s.status AS cand_http_status, s.error AS cand_error,
                    s.content AS cand_content, s.tool_calls_json AS cand_tool_calls_json
                FROM captures c
                LEFT JOIN shadow_results s ON s.capture_id = c.id
                    AND (? IS NULL OR s.candidate_label = ?)
                ORDER BY c.created_at DESC
                """,
                (candidate_label, candidate_label),
            ).fetchall()

        # Group to 1 representative row per capture (preferring selected candidate or first candidate)
        seen: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            cid = r["id"]
            if cid in seen:
                continue
            msgs = json.loads(r["messages_json"])
            wf_id = r["workflow_id"]
            wf_name = r["workflow_name"]
            if not wf_id:
                from quantserve.shadow.workflow_split import fingerprint_workflow

                fp = fingerprint_workflow(
                    msgs,
                    tools=json.loads(r["tools_json"]) if r["tools_json"] else None,
                    extra_params=json.loads(r["extra_params_json"]) if r["extra_params_json"] else None,
                )
                wf_id, wf_name = fp.workflow_id, fp.name
            if workflow_id and wf_id != workflow_id:
                continue
            user_preview = ""
            for m in reversed(msgs):
                if m.get("role") == "user":
                    user_preview = str(m.get("content", "")).replace("\n", " ").strip()
                    break
            if not user_preview and msgs:
                user_preview = str(msgs[-1].get("content", "")).replace("\n", " ").strip()

            eff_status, eff_failure = _effective_diff(r)
            item = {
                "id": cid,
                "created_at": r["created_at"],
                "session_tag": r["session_tag"],
                "primary_model": r["primary_model"],
                "prompt_preview": user_preview[:140],
                "has_tools": bool(r["tools_json"]),
                "workflow_id": wf_id,
                "workflow_name": wf_name,
                "primary_e2e_ms": r["primary_e2e_ms"],
                "primary_cost_usd": r["primary_cost_usd"],
                "candidate_label": r["candidate_label"],
                "candidate_model": r["candidate_model"],
                "candidate_e2e_ms": r["cand_e2e_ms"],
                "candidate_cost_usd": r["cand_cost_usd"],
                "diff_status": eff_status,
                "raw_diff_status": r["diff_status"] or "pending",
                "failure_type": eff_failure,
                "similarity_score": r["similarity_score"],
                "human_verdict": r["human_verdict"],
                "from_cache": bool(r["from_cache"]),
            }

            if status_filter and status_filter != "all":
                if status_filter == "diverged" and eff_status not in {"diverged", "needs_review", "error", "incompatible"}:
                    continue
                elif status_filter != "diverged" and eff_status != status_filter:
                    continue
            if failure_type and item["failure_type"] != failure_type:
                continue
            if query:
                q_low = query.lower()
                hay = f"{cid} {user_preview} {item['failure_type']} {item['candidate_model'] or ''}".lower()
                if q_low not in hay:
                    continue

            seen[cid] = item

        all_items = list(seen.values())
        return {
            "total": len(all_items),
            "limit": limit,
            "offset": offset,
            "items": all_items[offset : offset + limit],
        }

    def get_capture_detail(self, capture_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cap = self._conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
            if not cap:
                return None
            shadows = self._conn.execute(
                "SELECT * FROM shadow_results WHERE capture_id = ? ORDER BY created_at ASC",
                (capture_id,),
            ).fetchall()

        return {
            "id": cap["id"],
            "created_at": cap["created_at"],
            "session_tag": cap["session_tag"],
            "primary": {
                "label": cap["primary_label"],
                "url": cap["primary_url"],
                "model": cap["primary_model"],
                "content": cap["primary_content"],
                "tool_calls": json.loads(cap["primary_tool_calls_json"]) if cap["primary_tool_calls_json"] else [],
                "ttft_ms": cap["primary_ttft_ms"],
                "e2e_ms": cap["primary_e2e_ms"],
                "prompt_tokens": cap["primary_prompt_tokens"],
                "completion_tokens": cap["primary_completion_tokens"],
                "cost_usd": cap["primary_cost_usd"],
                "status": cap["primary_status"],
                "streamed": bool(cap["streamed"]),
            },
            "request": {
                "messages": json.loads(cap["messages_json"]),
                "tools": json.loads(cap["tools_json"]) if cap["tools_json"] else [],
                "temperature": cap["temperature"],
                "extra_params": json.loads(cap["extra_params_json"]) if cap["extra_params_json"] else {},
            },
            "candidates": [
                {
                    "id": s["id"],
                    "label": s["candidate_label"],
                    "url": s["candidate_url"],
                    "model": s["candidate_model"],
                    "content": s["content"],
                    "tool_calls": json.loads(s["tool_calls_json"]) if s["tool_calls_json"] else [],
                    "ttft_ms": s["ttft_ms"],
                    "e2e_ms": s["e2e_ms"],
                    "prompt_tokens": s["prompt_tokens"],
                    "completion_tokens": s["completion_tokens"],
                    "cost_usd": s["cost_usd"],
                    "status": s["status"],
                    "error": s["error"],
                    "from_cache": bool(s["from_cache"]),
                    "diff_status": s["diff_status"],
                    "failure_type": s["failure_type"],
                    "similarity_score": s["similarity_score"],
                    "diff_details": json.loads(s["diff_details_json"] or "{}"),
                    "human_verdict": s["human_verdict"],
                    "human_note": s["human_note"],
                }
                for s in shadows
            ],
        }

    def list_candidate_labels(self) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT candidate_label FROM shadow_results ORDER BY candidate_label ASC"
            ).fetchall()
            return [str(r["candidate_label"]) for r in rows]

    def get_summary(
        self,
        candidate_label: Optional[str] = None,
        monthly_volume: int = 100_000,
        min_ready_samples: int = 5,
    ) -> Dict[str, Any]:
        """Compute KPI verdict, parity %, projected monthly savings, and failure clusters."""
        self.regrade_stale_results()
        labels = self.list_candidate_labels()
        # An explicit label that has no results stays selected, so the summary reports
        # NO_DATA instead of silently describing another candidate.
        # When omitted, prefer real candidates over the Primary (Self A/A) baseline label.
        non_baseline_labels = [lbl for lbl in labels if lbl != SELF_BASELINE_LABEL]
        active_label = candidate_label if candidate_label else (non_baseline_labels[0] if non_baseline_labels else (labels[0] if labels else None))

        with self._lock:
            total_captures = int(self._conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0])
            if active_label:
                rows = self._conn.execute(
                    """
                    SELECT
                        c.id AS capture_id, c.primary_model, c.primary_url, c.primary_e2e_ms,
                        c.primary_cost_usd, c.primary_prompt_tokens, c.primary_completion_tokens,
                        s.created_at AS shadow_created_at,
                        s.candidate_label, s.candidate_model, s.candidate_url, s.e2e_ms AS cand_e2e_ms,
                        s.cost_usd AS cand_cost_usd, s.diff_status, s.failure_type,
                        s.diff_details_json, s.human_verdict, s.from_cache,
                        s.status AS cand_http_status, s.error AS cand_error,
                        s.content AS cand_content, s.tool_calls_json AS cand_tool_calls_json
                    FROM shadow_results s
                    JOIN captures c ON c.id = s.capture_id
                    WHERE s.candidate_label = ?
                    ORDER BY c.created_at DESC
                    """,
                    (active_label,),
                ).fetchall()
                health_row = self._conn.execute(
                    "SELECT last_ok_at, last_ok_source FROM candidate_health WHERE candidate_label = ?",
                    (active_label,),
                ).fetchone()
            else:
                rows = []
                health_row = None

        from quantserve.shadow.config import is_private_or_local_url, lookup_model_pricing

        matched = 0
        slow_matches = 0
        needs_review = 0
        diverged = 0
        errors = 0
        incompatible = 0
        untested = 0
        untested_reasons: Dict[str, int] = {}
        consecutive_failures = 0
        still_counting_consec = True
        last_failure_reason: Optional[str] = None
        latest_failure_at: Optional[str] = None
        cache_hits = 0
        clusters: Dict[str, Dict[str, Any]] = {}
        p_e2es: List[float] = []
        c_e2es: List[float] = []
        p_costs: List[float] = []
        c_costs: List[float] = []
        primary_models_seen: List[str] = []
        primary_urls_seen: List[str] = []
        candidate_urls_seen: List[str] = []
        primary_zero_cost_remote_tokens = 0

        json_total, json_ok = 0, 0
        tool_total, tool_ok = 0, 0

        for r in rows:
            if r["from_cache"]:
                cache_hits += 1

            eff, ft = _effective_diff(r)
            # Treat explicit `untested` rows (and legacy 429 / 5xx / timeout / connection error rows)
            # as untested so server crashes or outages never drag down model quality parity.
            is_untested = eff == "untested"
            if not is_untested and eff == "error" and r["human_verdict"] is None:
                http_st = int(r["cand_http_status"] or 0)
                err_txt = str(r["cand_error"] or "")
                err_low = err_txt.lower()
                if http_st == 504 or "timeout" in err_low or "timed out" in err_low:
                    is_untested = True
                    ft = "candidate_timeout"
                elif http_st == 429:
                    is_untested = True
                    ft = "candidate_busy"
                elif http_st >= 500 or http_st == 0 or "connect" in err_low or "unreachable" in err_low or "bad gateway" in err_low:
                    is_untested = True
                    ft = "candidate_unavailable"

            if eff == "incompatible":
                incompatible += 1
                still_counting_consec = False
                bucket = clusters.setdefault(ft, {"type": ft, "count": 0, "sample_ids": []})
                bucket["count"] += 1
                if len(bucket["sample_ids"]) < 3:
                    bucket["sample_ids"].append(str(r["capture_id"]))
                continue

            if is_untested:
                untested += 1
                untested_reasons[ft] = untested_reasons.get(ft, 0) + 1
                if still_counting_consec:
                    if ft in {"candidate_unavailable", "candidate_busy", "candidate_timeout"}:
                        consecutive_failures += 1
                        if last_failure_reason is None:
                            last_failure_reason = ft
                        if latest_failure_at is None:
                            latest_failure_at = str(r["shadow_created_at"] or "")
                    else:
                        still_counting_consec = False
                continue

            if still_counting_consec:
                if eff == "error":
                    consecutive_failures += 1
                    if last_failure_reason is None:
                        last_failure_reason = ft
                    if latest_failure_at is None:
                        latest_failure_at = str(r["shadow_created_at"] or "")
                else:
                    still_counting_consec = False

            if r["primary_e2e_ms"] is not None:
                p_e2es.append(float(r["primary_e2e_ms"]))
            if r["cand_e2e_ms"] is not None:
                c_e2es.append(float(r["cand_e2e_ms"]))
            p_costs.append(float(r["primary_cost_usd"] or 0.0))
            c_costs.append(float(r["cand_cost_usd"] or 0.0))
            p_model = str(r["primary_model"] or "")
            p_url = str(r["primary_url"] or "")
            c_url = str(r["candidate_url"] or "")
            if p_model:
                primary_models_seen.append(p_model)
            if p_url:
                primary_urls_seen.append(p_url)
            if c_url:
                candidate_urls_seen.append(c_url)
            if (
                float(r["primary_cost_usd"] or 0.0) == 0.0
                and p_url
                and not is_private_or_local_url(p_url)
                and not p_url.startswith("uploaded://")
            ):
                primary_zero_cost_remote_tokens += int(r["primary_prompt_tokens"] or 0) + int(r["primary_completion_tokens"] or 0)

            if ft in {"broken_json", "missing_json_key", "json_type_mismatch", "json_value_mismatch", "json_decision_flip"}:
                json_total += 1
            if ft in {
                "wrong_tool_name",
                "tool_markup_leak",
                "tool_arg_mismatch",
                "tool_side_effect_mismatch",
                "tool_arg_value_mismatch",
                "unexpected_tool_call",
                "missing_tool_call",
                "tool_call_count_mismatch",
            }:
                tool_total += 1

            if eff == "match":
                matched += 1
                try:
                    dd = json.loads(r["diff_details_json"] or "{}")
                except json.JSONDecodeError:
                    dd = {}
                if dd.get("latency_warning") or (
                    r["primary_e2e_ms"]
                    and r["cand_e2e_ms"]
                    and float(r["primary_e2e_ms"]) >= 50.0
                    and float(r["cand_e2e_ms"]) > float(r["primary_e2e_ms"]) * 2.0
                ):
                    slow_matches += 1
            elif eff == "needs_review":
                needs_review += 1
            elif eff == "error":
                errors += 1
            else:
                diverged += 1

            if eff != "match":
                bucket = clusters.setdefault(ft, {"type": ft, "count": 0, "sample_ids": []})
                bucket["count"] += 1
                if len(bucket["sample_ids"]) < 3:
                    bucket["sample_ids"].append(str(r["capture_id"]))

        compared = matched + needs_review + diverged + errors
        parity_pct = round((matched / compared) * 100.0, 1) if compared > 0 else 0.0
        avg_p_cost = (sum(p_costs) / compared) if compared > 0 else 0.0
        avg_c_cost = (sum(c_costs) / compared) if compared > 0 else 0.0
        est_primary_monthly = round(avg_p_cost * monthly_volume, 2)
        est_candidate_monthly = round(avg_c_cost * monthly_volume, 2)
        est_monthly_savings = round(est_primary_monthly - est_candidate_monthly, 2)
        savings_pct = (
            round((est_monthly_savings / est_primary_monthly) * 100.0, 1)
            if est_primary_monthly > 0
            else 0.0
        )

        # Detect when a non-local primary model had unknown pricing (never show misleading green "$0.00 saved")
        observed_p_model = primary_models_seen[0] if primary_models_seen else None
        observed_p_url = primary_urls_seen[0] if primary_urls_seen else ""
        observed_c_url = candidate_urls_seen[0] if candidate_urls_seen else ""
        candidate_is_local = bool(observed_c_url and is_private_or_local_url(observed_c_url))
        primary_pricing_unknown = False
        pricing_note: Optional[str] = None
        if compared > 0 and est_primary_monthly == 0.0 and observed_p_url and not is_private_or_local_url(observed_p_url) and not observed_p_url.startswith("uploaded://"):
            _rates, p_src = lookup_model_pricing(observed_p_model or "", observed_p_url)
            if p_src == "unknown" or primary_zero_cost_remote_tokens > 0:
                primary_pricing_unknown = True
                pricing_note = f"Pricing unknown for {observed_p_model or 'primary model'} — set price in Configure or quantserve.yaml"

        p_p95 = round(percentile(p_e2es, 95), 1) if p_e2es else None
        c_p95 = round(percentile(c_e2es, 95), 1) if c_e2es else None
        speedup = round(p_p95 / c_p95, 2) if (p_p95 and c_p95 and c_p95 > 0) else None
        slowdown = round(c_p95 / p_p95, 1) if (p_p95 and c_p95 and p_p95 > 0 and c_p95 > p_p95) else None
        latency_summary: Optional[str] = None
        if p_p95 and c_p95 and p_p95 > 0 and c_p95 > 0:
            if c_p95 > p_p95 * 1.05:
                latency_summary = f"{c_p95 / p_p95:.1f}x slower P95"
            elif p_p95 > c_p95 * 1.05:
                latency_summary = f"{p_p95 / c_p95:.1f}x faster P95"
            else:
                latency_summary = "~1.0x P95"

        # QA-20: If the candidate has served healthy traffic (e.g. live canary 200s) more recently
        # than the latest shadow failure, clear the stale outage warning.
        if (
            consecutive_failures >= 3
            and health_row is not None
            and latest_failure_at
            and str(health_row["last_ok_at"] or "") > latest_failure_at
        ):
            consecutive_failures = 0
            last_failure_reason = None

        queued_ids = self.list_queued_capture_ids(active_label)
        queued_count = len(queued_ids)
        min_ready = max(1, int(min_ready_samples))

        # QA-47: Check Primary (Self A/A) self-consistency baseline when comparing a real candidate
        is_self_baseline = active_label == SELF_BASELINE_LABEL
        self_baseline: Optional[Dict[str, Any]] = None
        if not is_self_baseline and SELF_BASELINE_LABEL in labels:
            with self._lock:
                b_rows = self._conn.execute(
                    """
                    SELECT
                        s.diff_status, s.failure_type, s.human_verdict,
                        s.status AS cand_http_status, s.error AS cand_error,
                        s.content AS cand_content, s.tool_calls_json AS cand_tool_calls_json
                    FROM shadow_results s
                    WHERE s.candidate_label = ?
                    """,
                    (SELF_BASELINE_LABEL,),
                ).fetchall()
            b_matched = 0
            b_compared = 0
            for br in b_rows:
                b_eff, _b_ft = _effective_diff(br)
                if b_eff in {"untested", "incompatible", "pending", "queued"}:
                    continue
                b_compared += 1
                if b_eff == "match":
                    b_matched += 1
            if b_compared > 0:
                b_parity = round((b_matched / b_compared) * 100.0, 1)
                rel_parity = round(min(100.0, (parity_pct / b_parity) * 100.0), 1) if (b_parity > 0 and compared > 0) else None
                delta_pct = round(parity_pct - b_parity, 1) if compared > 0 else None
                self_baseline = {
                    "label": SELF_BASELINE_LABEL,
                    "matched": b_matched,
                    "compared": b_compared,
                    "parity_pct": b_parity,
                    "relative_parity_pct": rel_parity,
                    "delta_vs_baseline_pct": delta_pct,
                }

        has_hard_defect = any(ft in _HARD_DEFECT_FAILURES for ft in clusters)

        if queued_count > 0:
            verdict = "TESTING"
        elif compared == 0 and incompatible > 0:
            verdict = "DO_NOT_SWITCH"
        elif compared == 0:
            verdict = "NO_DATA"
        elif parity_pct >= 95.0 and errors == 0 and incompatible == 0 and needs_review == 0:
            verdict = "READY_TO_SWITCH" if compared >= min_ready else "LOW_SAMPLE"
        elif (
            self_baseline is not None
            and self_baseline["compared"] >= min_ready
            and self_baseline["parity_pct"] < 95.0
            and self_baseline["relative_parity_pct"] is not None
            and errors == 0
            and incompatible == 0
            and needs_review == 0
            and not has_hard_defect
        ):
            if self_baseline["relative_parity_pct"] >= 95.0 and parity_pct >= self_baseline["parity_pct"] - 2.0:
                verdict = "READY_TO_SWITCH" if compared >= min_ready else "LOW_SAMPLE"
            elif self_baseline["relative_parity_pct"] >= 85.0 or parity_pct >= 85.0:
                verdict = "REVIEW_DIVERGENCES"
            else:
                verdict = "DO_NOT_SWITCH"
        elif parity_pct >= 85.0 or (needs_review > 0 and diverged == 0 and errors == 0 and incompatible == 0):
            verdict = "REVIEW_DIVERGENCES"
        else:
            verdict = "DO_NOT_SWITCH"

        verdict_parts: List[str] = []
        if compared > 0:
            if is_self_baseline:
                verdict_parts.append(f"Primary self A/A {matched}/{compared} ({parity_pct:.1f}%)")
            else:
                verdict_parts.append(f"Correct {matched}/{compared} ({parity_pct:.1f}%)")
            if self_baseline is not None and self_baseline["relative_parity_pct"] is not None:
                verdict_parts.append(
                    f"vs Primary A/A {self_baseline['parity_pct']:.1f}% ({self_baseline['relative_parity_pct']:.1f}% of ceiling)"
                )
            if needs_review > 0:
                verdict_parts.append(f"{needs_review} needs review")
            if queued_count > 0:
                verdict_parts.append(f"{queued_count} queued")
            elif verdict == "LOW_SAMPLE":
                verdict_parts.append(f"need {min_ready}+ tested")
            if incompatible > 0:
                verdict_parts.append(f"{incompatible} incompatible")
            if latency_summary:
                verdict_parts.append(latency_summary)
            if primary_pricing_unknown:
                verdict_parts.append("pricing unknown")
            elif est_primary_monthly > 0:
                if est_monthly_savings >= 0:
                    verdict_parts.append(f"saves ${est_monthly_savings:,.2f}/mo")
                else:
                    verdict_parts.append(f"+${abs(est_monthly_savings):,.2f}/mo")
        elif queued_count > 0:
            verdict_parts.append(f"Testing ({queued_count} queued)")
        elif incompatible > 0:
            verdict_parts.append(f"{incompatible} request(s) incompatible with candidate")
        else:
            verdict_parts.append("No compared captures yet")
        verdict_summary = " · ".join(verdict_parts)

        sorted_clusters = sorted(clusters.values(), key=lambda x: x["count"], reverse=True)

        self_baseline_hint: Optional[str] = None
        if (
            not is_self_baseline
            and self_baseline is None
            and compared > 0
            and parity_pct < 95.0
            and any(
                ft in clusters
                for ft in ("unexpected_tool_call", "tool_call_count_mismatch", "wrong_tool_name", "tool_action_diff")
            )
        ):
            self_baseline_hint = (
                "Agentic tool turns can vary even for the same model — run `quantserve replay --self-baseline` "
                "(or click A/A Self-Baseline in Studio) to measure Primary's own consistency ceiling."
            )

        return {
            "total_captures": total_captures,
            "active_candidate": active_label,
            "candidate_labels": labels,
            "is_self_baseline": is_self_baseline,
            "self_baseline": self_baseline,
            "self_baseline_hint": self_baseline_hint,
            "compared": compared,
            "matched": matched,
            "slow_matches": slow_matches,
            "needs_review": needs_review,
            "diverged": diverged,
            "errors": errors,
            "incompatible": incompatible,
            "untested": untested,
            "untested_reasons": untested_reasons,
            "queued_count": queued_count,
            "queued_ids": queued_ids,
            "min_ready_samples": min_ready,
            "consecutive_candidate_failures": consecutive_failures,
            "candidate_down_warning": (
                f"Candidate looks down — last {consecutive_failures} consecutive shadow requests failed "
                f"({last_failure_reason or 'candidate_unavailable'}). Check if the server is running."
                if consecutive_failures >= 3
                else None
            ),
            "cache_hits": cache_hits,
            "parity_pct": parity_pct,
            "verdict": verdict,
            "verdict_summary": verdict_summary,
            "primary_p95_ms": p_p95,
            "candidate_p95_ms": c_p95,
            "speedup_x": speedup,
            "slowdown_x": slowdown,
            "latency_summary": latency_summary,
            "monthly_request_volume": monthly_volume,
            "est_primary_monthly_usd": est_primary_monthly,
            "est_candidate_monthly_usd": est_candidate_monthly,
            "est_monthly_savings_usd": est_monthly_savings,
            "savings_pct": savings_pct,
            "primary_pricing_unknown": primary_pricing_unknown,
            "pricing_note": pricing_note,
            "candidate_is_local": candidate_is_local,
            "observed_primary_model": observed_p_model,
            "today_shadow_spend_usd": round(self.get_today_spend_usd(), 4),
            "failure_clusters": sorted_clusters,
            "structural_issues": {"json_failures": json_total, "tool_failures": tool_total},
            "quota_saved": self.get_savings_summary(),
            "sessions": self.get_session_summary(),
        }

    # --- Verified Workflow Split Breakdown & Live Verification Stats (Feature 2) ---
    def get_workflow_breakdown(
        self,
        candidate_label: Optional[str] = None,
        monthly_volume: int = 100_000,
        split_config: Optional[Any] = None,
        min_samples: Optional[int] = None,
        min_parity_pct: Optional[float] = None,
        candidate_model: Optional[str] = None,
        candidate_url: Optional[str] = None,
        recent_window: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Aggregate captured traffic by deterministic workflow fingerprint for Verified Workflow Split.

        Proof rigor (QA-55, QA-59, QA-61, QA-62, QA-65):
        - Automatically regrades any stale rows from older diff_engine versions locally ($0, QA-61).
        - Ties proof strictly to `(candidate_label, candidate_model, candidate_url)` when supplied (QA-59).
        - Evaluates over the most recent `recent_window` compared samples (default 100), requires
          `min_samples` (default 20) with Wilson 95% CI uncertainty bounds, and compares against
          Primary A/A self-baseline when available (QA-62).
        - JSON workflows (`json_object`, `raw_json`, `json_schema:*`) ALWAYS verify strict JSON values
          unless a capture was explicitly approved via `human_verdict == 'acceptable'` (QA-65).
        - Plain-text workflows (`text`) require explicit human or AI-Judge approval (or exact normalized
          text equality); ungraded lexical overlap is counted as `ungraded_text` and cannot offload (QA-55).
        - Generic/empty system prompts (`is_generic_prompt`) are blocked from offloading (QA-56).
        """
        from quantserve.shadow.config import normalize_v1_url
        from quantserve.shadow.diff_engine import _diff_json_values, _try_parse_json
        from quantserve.shadow.workflow_split import (
            evaluate_workflow_eligibility,
            fingerprint_workflow,
            wilson_interval_pct,
        )

        self.regrade_stale_results()

        labels = self.list_candidate_labels()
        non_baseline = [lbl for lbl in labels if lbl != SELF_BASELINE_LABEL]
        active_label = (
            candidate_label
            if candidate_label
            else (non_baseline[0] if non_baseline else (labels[0] if labels else None))
        )

        eff_min_samples = (
            int(min_samples)
            if min_samples is not None
            else (int(getattr(split_config, "min_samples", 20)) if split_config is not None else 20)
        )
        eff_min_parity = (
            float(min_parity_pct)
            if min_parity_pct is not None
            else (float(getattr(split_config, "min_parity_pct", 98.0)) if split_config is not None else 98.0)
        )
        eff_recent_window = (
            max(1, int(recent_window))
            if recent_window is not None
            else (max(1, int(getattr(split_config, "recent_window", 100))) if split_config is not None else 100)
        )
        rules_map = dict(getattr(split_config, "rules", {}) or {}) if split_config is not None else {}
        split_enabled = bool(getattr(split_config, "enabled", False)) if split_config is not None else False
        shadow_rate = float(getattr(split_config, "shadow_sample_rate", 0.05)) if split_config is not None else 0.05
        want_model = (candidate_model or "").strip() or None
        want_url = normalize_v1_url(candidate_url) if (candidate_url and str(candidate_url).strip()) else None

        with self._lock:
            cap_rows = self._conn.execute(
                """
                SELECT
                    c.id, c.created_at, c.messages_json, c.tools_json, c.extra_params_json,
                    c.workflow_id, c.workflow_name, c.primary_content, c.primary_e2e_ms, c.primary_cost_usd,
                    s.candidate_label, s.candidate_model, s.candidate_url, s.e2e_ms AS cand_e2e_ms, s.cost_usd AS cand_cost_usd,
                    s.diff_status, s.failure_type, s.human_verdict,
                    s.status AS cand_http_status, s.error AS cand_error,
                    s.content AS cand_content, s.tool_calls_json AS cand_tool_calls_json
                FROM captures c
                LEFT JOIN shadow_results s ON s.capture_id = c.id
                    AND (? IS NOT NULL AND s.candidate_label = ?)
                ORDER BY c.created_at DESC
                """,
                (active_label, active_label),
            ).fetchall()
            aa_rows = self._conn.execute(
                """
                SELECT
                    c.id AS capture_id, c.workflow_id, c.primary_content,
                    s.diff_status, s.failure_type, s.human_verdict,
                    s.status AS cand_http_status, s.error AS cand_error,
                    s.content AS cand_content, s.tool_calls_json AS cand_tool_calls_json
                FROM shadow_results s
                JOIN captures c ON c.id = s.capture_id
                WHERE s.candidate_label = ?
                ORDER BY c.created_at DESC
                """,
                (SELF_BASELINE_LABEL,),
            ).fetchall()

        aa_by_cap: Dict[str, Any] = {str(ar["capture_id"]): ar for ar in aa_rows}
        aa_wf_stats: Dict[str, Dict[str, int]] = {}
        aa_global = {"compared": 0, "matched": 0, "diverged": 0}

        total_captures = len(cap_rows)
        buckets: Dict[str, Dict[str, Any]] = {}
        backfill_updates: List[tuple[str, str, str]] = []

        for r in cap_rows:
            msgs = json.loads(r["messages_json"])
            tools_val = json.loads(r["tools_json"]) if r["tools_json"] else None
            extra_val = json.loads(r["extra_params_json"]) if r["extra_params_json"] else None
            stored_wf_id = str(r["workflow_id"] or "")
            is_explicit = stored_wf_id.startswith("wfx_")
            fp = fingerprint_workflow(msgs, tools=tools_val, extra_params=extra_val)
            if is_explicit:
                wf_id = stored_wf_id
                wf_name = str(r["workflow_name"] or fp.name)
                is_generic = False
            else:
                wf_id = fp.workflow_id
                wf_name = fp.name
                is_generic = fp.is_generic_prompt
                if stored_wf_id != wf_id or r["workflow_name"] != wf_name:
                    backfill_updates.append((wf_id, wf_name, r["id"]))

            b = buckets.setdefault(
                wf_id,
                {
                    "workflow_id": wf_id,
                    "name": wf_name,
                    "contract": fp.contract,
                    "tool_count": fp.tool_count,
                    "phase": fp.phase,
                    "is_generic_prompt": is_generic,
                    "is_explicit": is_explicit,
                    "total_requests": 0,
                    "all_time_compared": 0,
                    "compared": 0,
                    "matched": 0,
                    "ungraded_text": 0,
                    "needs_review": 0,
                    "diverged": 0,
                    "errors": 0,
                    "incompatible": 0,
                    "p_costs": [],
                    "c_costs": [],
                    "p_ms": [],
                    "c_ms": [],
                    "sample_ids": [],
                    "failure_types": {},
                },
            )
            b["total_requests"] += 1
            if len(b["sample_ids"]) < 5:
                b["sample_ids"].append(r["id"])

            # Accumulate Primary A/A baseline stats for this workflow (QA-62)
            aa_r = aa_by_cap.get(str(r["id"]))
            if aa_r is not None:
                aa_eff, _aa_ft = _effective_diff(aa_r)
                if aa_eff not in {"untested", "pending", "queued", "incompatible", "error"}:
                    aa_b = aa_wf_stats.setdefault(wf_id, {"compared": 0, "matched": 0, "diverged": 0})
                    if aa_b["compared"] < eff_recent_window:
                        aa_b["compared"] += 1
                        aa_global["compared"] += 1
                        if aa_eff == "match":
                            aa_b["matched"] += 1
                            aa_global["matched"] += 1
                        elif aa_eff != "needs_review":
                            aa_b["diverged"] += 1
                            aa_global["diverged"] += 1

            if r["candidate_label"] is None:
                continue
            # QA-59: Ignore historical shadow rows from a different model or base URL under the same label
            if want_model and str(r["candidate_model"] or "").strip() and str(r["candidate_model"]).strip() != want_model:
                continue
            if want_url and str(r["candidate_url"] or "").strip() and normalize_v1_url(str(r["candidate_url"])) != want_url:
                continue
            eff_status, eff_failure = _effective_diff(r)
            if eff_status in {"untested", "pending", "queued"}:
                continue
            b["all_time_compared"] += 1
            # QA-62: Evaluate proof over the most recent `eff_recent_window` compared samples (cap_rows is newest-first)
            if (b["compared"] + b["errors"] + b["incompatible"] + b["ungraded_text"]) >= eff_recent_window:
                continue
            if eff_status == "incompatible":
                b["incompatible"] += 1
                b["failure_types"][eff_failure] = b["failure_types"].get(eff_failure, 0) + 1
                continue
            if eff_status == "error":
                b["errors"] += 1
                b["failure_types"][eff_failure] = b["failure_types"].get(eff_failure, 0) + 1
                continue

            hv = r["human_verdict"]
            p_text = str(r["primary_content"] or "")
            c_text = str(r["cand_content"] or "")
            is_json_contract = fp.contract in {"json_object", "raw_json"} or fp.contract.startswith("json_schema:")

            # QA-65: Enforce strict JSON value parity for Workflow Split proof (unless human-approved)
            if eff_status == "match" and is_json_contract and hv != "acceptable":
                p_parsed, _ = _try_parse_json(p_text)
                c_parsed, _ = _try_parse_json(c_text)
                if p_parsed is not None and c_parsed is not None:
                    v_diffs = _diff_json_values(p_parsed, c_parsed)
                    if v_diffs:
                        eff_status = "diverged"
                        eff_failure = "json_value_mismatch"

            # QA-55: Plain-text outputs require explicit human/AI-Judge approval or exact match for Workflow Split proof
            if eff_status == "match" and fp.contract == "text" and hv != "acceptable":
                if p_text.strip() != c_text.strip():
                    b["ungraded_text"] += 1
                    b["failure_types"]["ungraded_text"] = b["failure_types"].get("ungraded_text", 0) + 1
                    b["p_costs"].append(float(r["primary_cost_usd"] or 0.0))
                    b["c_costs"].append(float(r["cand_cost_usd"] or 0.0))
                    if r["primary_e2e_ms"] is not None:
                        b["p_ms"].append(float(r["primary_e2e_ms"]))
                    if r["cand_e2e_ms"] is not None:
                        b["c_ms"].append(float(r["cand_e2e_ms"]))
                    continue

            b["compared"] += 1
            if eff_status == "match":
                b["matched"] += 1
            elif eff_status == "needs_review":
                b["needs_review"] += 1
                b["failure_types"][eff_failure] = b["failure_types"].get(eff_failure, 0) + 1
            else:
                b["diverged"] += 1
                b["failure_types"][eff_failure] = b["failure_types"].get(eff_failure, 0) + 1

            b["p_costs"].append(float(r["primary_cost_usd"] or 0.0))
            b["c_costs"].append(float(r["cand_cost_usd"] or 0.0))
            if r["primary_e2e_ms"] is not None:
                b["p_ms"].append(float(r["primary_e2e_ms"]))
            if r["cand_e2e_ms"] is not None:
                b["c_ms"].append(float(r["cand_e2e_ms"]))

        if backfill_updates:
            with self._lock:
                self._conn.executemany(
                    "UPDATE captures SET workflow_id = ?, workflow_name = ? WHERE id = ?",
                    backfill_updates,
                )
                self._conn.commit()

        workflows_out: List[Dict[str, Any]] = []
        reverted_workflows: List[Dict[str, Any]] = []
        ready_count = 0
        offloaded_count = 0
        reverted_count = 0
        ready_traffic_pct = 0.0
        offloaded_traffic_pct = 0.0
        ready_monthly_savings = 0.0
        offloaded_monthly_savings = 0.0

        for wf_id, b in buckets.items():
            aa_b = aa_wf_stats.get(wf_id)
            aa_cmp = int(aa_b["compared"]) if aa_b else 0
            aa_div = int(aa_b["diverged"]) if aa_b else 0
            aa_pct: Optional[float] = (
                round((aa_b["matched"] / aa_cmp) * 100.0, 1) if (aa_b and aa_cmp > 0) else None
            )
            has_dangerous = int(b["failure_types"].get("tool_side_effect_mismatch", 0)) > 0
            eligible, base_status, parity_pct = evaluate_workflow_eligibility(
                compared=b["compared"],
                matched=b["matched"],
                needs_review=b["needs_review"],
                diverged=b["diverged"],
                errors=b["errors"],
                incompatible=b["incompatible"],
                min_samples=eff_min_samples,
                min_parity_pct=eff_min_parity,
                is_generic_prompt=bool(b["is_generic_prompt"]),
                ungraded_text=int(b["ungraded_text"]),
                contract=str(b["contract"]),
                has_dangerous_mismatch=has_dangerous,
                aa_parity_pct=aa_pct,
                aa_compared=aa_cmp,
                aa_diverged=aa_div,
            )
            ci_low_pct, ci_high_pct = wilson_interval_pct(b["matched"], b["compared"])
            rel_aa_pct = (
                round((parity_pct / aa_pct) * 100.0, 1)
                if (aa_pct is not None and aa_pct > 0 and b["compared"] > 0)
                else None
            )
            share_pct = round((b["total_requests"] / total_captures) * 100.0, 1) if total_captures else 0.0
            wf_monthly_reqs = monthly_volume * (b["total_requests"] / total_captures) if total_captures else 0.0
            avg_p_cost = (sum(b["p_costs"]) / len(b["p_costs"])) if b["p_costs"] else 0.0
            avg_c_cost = (sum(b["c_costs"]) / len(b["c_costs"])) if b["c_costs"] else 0.0
            est_p_mo = round(avg_p_cost * wf_monthly_reqs, 2)
            est_c_mo = round(avg_c_cost * wf_monthly_reqs, 2)
            est_savings = round(max(0.0, est_p_mo - est_c_mo), 2)
            savings_pct = round(((est_p_mo - est_c_mo) / est_p_mo) * 100.0, 1) if est_p_mo > 0 else 0.0

            rule = rules_map.get(wf_id)
            rule_dict = rule.model_dump(mode="json") if (rule is not None and hasattr(rule, "model_dump")) else None
            status = base_status
            if rule is not None and getattr(rule, "auto_reverted_at", None) and not getattr(rule, "enabled", False):
                status = "auto_reverted"
                reverted_count += 1
                reverted_workflows.append(
                    {
                        "workflow_id": wf_id,
                        "name": b["name"],
                        "reason": getattr(rule, "auto_revert_reason", None) or "Auto-reverted to Primary",
                        "reverted_at": getattr(rule, "auto_reverted_at", None),
                    }
                )
            elif split_enabled and rule is not None and getattr(rule, "enabled", False):
                # QA-59: Only report offloaded if rule matches current active candidate identity
                rule_model = str(getattr(rule, "candidate_model", "") or "").strip()
                rule_url = str(getattr(rule, "candidate_url", "") or "").strip()
                identity_ok = (
                    (not want_model or not rule_model or rule_model == want_model)
                    and (not want_url or not rule_url or normalize_v1_url(rule_url) == want_url)
                    and (not active_label or getattr(rule, "candidate_label", "") == active_label)
                )
                if identity_ok:
                    status = "offloaded"
                    offloaded_count += 1
                    offloaded_traffic_pct += share_pct
                    offloaded_monthly_savings += est_savings
                elif eligible:
                    ready_count += 1
                    ready_traffic_pct += share_pct
                    ready_monthly_savings += est_savings
            elif eligible:
                ready_count += 1
                ready_traffic_pct += share_pct
                ready_monthly_savings += est_savings

            ineligible_reason: Optional[str] = None
            if status == "generic_prompt":
                ineligible_reason = "Generic or empty system prompt is too broad to safely offload — use a specific system prompt or pass X-QuantServe-Workflow."
            elif status == "needs_grading":
                ineligible_reason = f"{b['ungraded_text']} plain-text response(s) not graded — run `quantserve judge` or review in Studio before offloading."
            elif status == "low_sample":
                if b["compared"] < eff_min_samples:
                    ineligible_reason = f"Need at least {eff_min_samples} verified sample(s) (have {b['compared']}; 95% CI {ci_low_pct}–{ci_high_pct}%)."
                else:
                    ineligible_reason = f"Confidence interval too wide ({ci_low_pct}–{ci_high_pct}% across {b['compared']} samples) — collect more samples before offloading."
            elif status == "keep_on_primary":
                if has_dangerous:
                    ineligible_reason = "Dangerous tool side-effect mismatch detected in recent window."
                elif "json_value_mismatch" in b["failure_types"]:
                    ineligible_reason = "Strict JSON value mismatch detected — values differed from Primary."
                else:
                    ineligible_reason = "Parity below threshold or divergences present."

            workflows_out.append(
                {
                    "workflow_id": wf_id,
                    "name": b["name"],
                    "contract": b["contract"],
                    "tool_count": b["tool_count"],
                    "phase": b["phase"],
                    "is_generic_prompt": bool(b["is_generic_prompt"]),
                    "total_requests": b["total_requests"],
                    "traffic_share_pct": share_pct,
                    "compared": b["compared"],
                    "all_time_compared": b["all_time_compared"],
                    "recent_window": eff_recent_window,
                    "matched": b["matched"],
                    "ungraded_text": b["ungraded_text"],
                    "needs_review": b["needs_review"],
                    "diverged": b["diverged"],
                    "errors": b["errors"],
                    "incompatible": b["incompatible"],
                    "parity_pct": parity_pct,
                    "ci_low_pct": ci_low_pct,
                    "ci_high_pct": ci_high_pct,
                    "aa_compared": aa_cmp,
                    "aa_parity_pct": aa_pct,
                    "relative_to_aa_pct": rel_aa_pct,
                    "eligible": eligible,
                    "status": status,
                    "ineligible_reason": ineligible_reason,
                    "est_primary_monthly_usd": est_p_mo,
                    "est_candidate_monthly_usd": est_c_mo,
                    "est_monthly_savings_usd": est_savings,
                    "savings_pct": savings_pct,
                    "p95_primary_ms": _p95(b["p_ms"]),
                    "p95_candidate_ms": _p95(b["c_ms"]),
                    "sample_ids": b["sample_ids"],
                    "failure_types": b["failure_types"],
                    "rule": rule_dict,
                }
            )

        # Also surface reverted rules whose captures may have been cleared from DB (QA-63)
        seen_reverted_ids = {rw["workflow_id"] for rw in reverted_workflows}
        for wf_id, rule in rules_map.items():
            if (
                wf_id not in seen_reverted_ids
                and getattr(rule, "auto_reverted_at", None)
                and not getattr(rule, "enabled", False)
            ):
                reverted_count += 1
                reverted_workflows.append(
                    {
                        "workflow_id": wf_id,
                        "name": getattr(rule, "name", "") or wf_id,
                        "reason": getattr(rule, "auto_revert_reason", None) or "Auto-reverted to Primary",
                        "reverted_at": getattr(rule, "auto_reverted_at", None),
                    }
                )

        status_rank = {
            "offloaded": 0,
            "ready": 1,
            "auto_reverted": 2,
            "needs_grading": 3,
            "keep_on_primary": 4,
            "generic_prompt": 5,
            "low_sample": 6,
        }
        workflows_out.sort(key=lambda w: (status_rank.get(w["status"], 9), -w["est_monthly_savings_usd"], -w["total_requests"]))

        return {
            "active_candidate": active_label,
            "enabled": split_enabled,
            "proof_mode": "strict_json_values + graded_text",
            "min_samples": eff_min_samples,
            "min_parity_pct": eff_min_parity,
            "recent_window": eff_recent_window,
            "shadow_sample_rate": shadow_rate,
            "total_workflows": len(workflows_out),
            "ready_count": ready_count,
            "offloaded_count": offloaded_count,
            "reverted_count": reverted_count,
            "reverted_workflows": reverted_workflows,
            "ready_traffic_pct": round(ready_traffic_pct, 1),
            "offloaded_traffic_pct": round(offloaded_traffic_pct, 1),
            "ready_monthly_savings_usd": round(ready_monthly_savings, 2),
            "offloaded_monthly_savings_usd": round(offloaded_monthly_savings, 2),
            "workflows": workflows_out,
        }

    def get_workflow_live_verify_stats(
        self,
        workflow_id: str,
        candidate_label: str,
        since_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Count background `workflow-verify` shadow checks for one offloaded workflow (auto-revert monitor)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    s.diff_status, s.failure_type, s.human_verdict,
                    s.status AS cand_http_status, s.error AS cand_error,
                    s.content AS cand_content, s.tool_calls_json AS cand_tool_calls_json
                FROM shadow_results s
                JOIN captures c ON c.id = s.capture_id
                WHERE c.workflow_id = ?
                  AND c.session_tag = 'workflow-verify'
                  AND s.candidate_label = ?
                  AND (? IS NULL OR c.created_at >= ?)
                ORDER BY c.created_at DESC
                LIMIT 50
                """,
                (workflow_id, candidate_label, since_iso, since_iso),
            ).fetchall()

        compared = 0
        matched = 0
        failures: List[str] = []
        for r in rows:
            eff_st, eff_ft = _effective_diff(r)
            if eff_st in {"untested", "pending", "queued"}:
                continue
            compared += 1
            if eff_st == "match":
                matched += 1
            else:
                failures.append(eff_ft)

        parity_pct = round((matched / compared) * 100.0, 1) if compared > 0 else 100.0
        return {
            "compared": compared,
            "matched": matched,
            "parity_pct": parity_pct,
            "recent_failures": failures[:5],
        }

    def iter_captures_for_replay(
        self,
        only_diverged: bool = False,
        candidate_label: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return capture payloads ready to replay against any candidate model (primary never re-called)."""
        with self._lock:
            if only_diverged:
                sql = """
                SELECT DISTINCT c.*
                FROM captures c
                JOIN shadow_results s ON s.capture_id = c.id
                WHERE (s.diff_status != 'match' OR s.human_verdict = 'regression')
                  AND (s.human_verdict IS NULL OR s.human_verdict != 'acceptable')
                  AND (? IS NULL OR s.candidate_label = ?)
                ORDER BY c.created_at DESC
                """
                rows = self._conn.execute(sql, (candidate_label, candidate_label)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM captures ORDER BY created_at DESC").fetchall()

        if limit is not None and limit > 0:
            rows = rows[:limit]

        return [
            {
                "id": r["id"],
                "messages": json.loads(r["messages_json"]),
                "tools": json.loads(r["tools_json"]) if r["tools_json"] else None,
                "temperature": r["temperature"],
                "extra_params": json.loads(r["extra_params_json"]) if r["extra_params_json"] else {},
                "primary_content": r["primary_content"],
                "primary_tool_calls": json.loads(r["primary_tool_calls_json"]) if r["primary_tool_calls_json"] else [],
                "primary_e2e_ms": r["primary_e2e_ms"],
            }
            for r in rows
        ]

    def export_jsonl(self, only_diverged: bool = False, include_results: bool = True) -> str:
        """Export captured requests + primary baselines (+ candidate results/verdicts) as JSONL."""
        rows = self.iter_captures_for_replay(only_diverged=only_diverged)
        results_by_cid: Dict[str, List[Dict[str, Any]]] = {}
        primary_meta_by_cid: Dict[str, Dict[str, Any]] = {}
        if include_results and rows:
            cids = [str(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in cids)
            with self._lock:
                cap_rows = self._conn.execute(
                    f"SELECT id, primary_model, primary_e2e_ms, primary_prompt_tokens, primary_completion_tokens, primary_cost_usd FROM captures WHERE id IN ({placeholders})",
                    cids,
                ).fetchall()
                for cr in cap_rows:
                    primary_meta_by_cid[str(cr["id"])] = {
                        "model": cr["primary_model"],
                        "e2e_ms": cr["primary_e2e_ms"],
                        "prompt_tokens": cr["primary_prompt_tokens"],
                        "completion_tokens": cr["primary_completion_tokens"],
                        "cost_usd": cr["primary_cost_usd"],
                    }
                sh_rows = self._conn.execute(
                    f"SELECT capture_id, candidate_label, candidate_model, content, tool_calls_json, e2e_ms, prompt_tokens, completion_tokens, diff_status, failure_type, similarity_score, human_verdict FROM shadow_results WHERE capture_id IN ({placeholders}) ORDER BY created_at ASC",
                    cids,
                ).fetchall()
                for sr in sh_rows:
                    results_by_cid.setdefault(str(sr["capture_id"]), []).append(
                        {
                            "candidate_label": sr["candidate_label"],
                            "candidate_model": sr["candidate_model"],
                            "content": sr["content"],
                            "tool_calls": json.loads(sr["tool_calls_json"]) if sr["tool_calls_json"] else [],
                            "e2e_ms": sr["e2e_ms"],
                            "prompt_tokens": sr["prompt_tokens"],
                            "completion_tokens": sr["completion_tokens"],
                            "diff_status": sr["diff_status"],
                            "failure_type": sr["failure_type"],
                            "similarity_score": sr["similarity_score"],
                            "human_verdict": sr["human_verdict"],
                        }
                    )

        lines: List[str] = []
        for r in rows:
            cid = str(r["id"])
            rec: Dict[str, Any] = {
                "id": cid,
                "messages": r["messages"],
                "tools": r["tools"],
                "expected_content": r["primary_content"],
                "expected_tool_calls": r["primary_tool_calls"],
            }
            if r.get("extra_params"):
                rec["extra_params"] = r["extra_params"]
            if include_results:
                if cid in primary_meta_by_cid:
                    rec["primary_meta"] = primary_meta_by_cid[cid]
                if cid in results_by_cid:
                    rec["results"] = results_by_cid[cid]
            lines.append(json.dumps(rec))
        return "\n".join(lines) + ("\n" if lines else "")
