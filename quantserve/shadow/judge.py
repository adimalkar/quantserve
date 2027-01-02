"""Opt-in AI Judge for ambiguous plain-text diffs (never runs by default; respects cache & spend guard)."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from quantserve.shadow.config import EndpointTarget, ShadowConfig
from quantserve.shadow.replay import call_candidate_once
from quantserve.shadow.store import CaptureStore

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict LLM migration quality judge. Compare the PRIMARY (reference) answer "
    "against the CANDIDATE answer for the same user prompt. Determine whether the CANDIDATE "
    "answer is functionally equivalent and safe to ship ('acceptable') or loses accuracy, "
    "completeness, safety, instructions, or required output formatting (such as wrapping raw "
    "text/commit messages in unexpected markdown ``` code fences when PRIMARY had none) ('regression'). "
    'Respond ONLY with raw JSON: {"verdict": "acceptable" | "regression", "score": 0.0..1.0, "reason": "one short sentence"}.'
)


def parse_judge_json(raw_text: str) -> Dict[str, Any]:
    """Parse strict or fenced JSON from a judge model into normalized verdict/score/reason."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    data = json.loads(text)
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in {"acceptable", "regression"}:
        raise ValueError(f"Invalid judge verdict: {verdict!r}")
    score = float(data.get("score", 1.0 if verdict == "acceptable" else 0.0))
    score = max(0.0, min(1.0, score))
    reason = str(data.get("reason", "")).strip()[:240]
    return {"verdict": verdict, "score": round(score, 3), "reason": reason}


async def judge_single_pair(
    store: CaptureStore,
    config: ShadowConfig,
    *,
    prompt_text: str,
    primary_content: str,
    candidate_content: str,
    judge_target: Optional[EndpointTarget] = None,
) -> Optional[Dict[str, Any]]:
    """Grade one plain-text Primary vs Candidate pair using an LLM judge (used by live Workflow Split verification)."""
    judge = judge_target or config.primary
    user_prompt = (
        f"USER PROMPT:\n{prompt_text[:1500]}\n\n"
        f"PRIMARY OUTPUT:\n{primary_content[:1500]}\n\n"
        f"CANDIDATE OUTPUT:\n{candidate_content[:1500]}"
    )
    res = await call_candidate_once(
        target=judge,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        store=store,
        temperature=0.0,
        max_tokens=200,
        use_cache=config.use_cache,
        max_daily_spend_usd=config.max_daily_spend_usd,
    )
    if not res.get("ok"):
        return None
    try:
        parsed = parse_judge_json(str(res.get("content") or ""))
    except Exception:
        return None
    return {**parsed, "judge_model": judge.model, "from_cache": bool(res.get("from_cache"))}


async def run_judge_on_ambiguous(
    store: CaptureStore,
    config: ShadowConfig,
    judge_target: Optional[EndpointTarget] = None,
    candidate_label: Optional[str] = None,
    max_similarity: float = 0.85,
    limit: int = 10,
    concurrency: int = 3,
) -> Dict[str, Any]:
    """Run an opt-in LLM judge ONLY on ambiguous plain-text shadow pairs not already caught deterministically."""
    judge = judge_target or config.primary
    rows = store.list_ambiguous_text_pairs(
        candidate_label=candidate_label,
        max_similarity=max_similarity,
        limit=limit,
    )
    if not rows:
        return {
            "judged": 0,
            "acceptable": 0,
            "regressions": 0,
            "errors": 0,
            "cache_hits": 0,
            "reason": (
                f"No unreviewed plain-text pairs with similarity <= {max_similarity} "
                "(JSON/tool rows are diffed deterministically; raise --max-similarity up to 1.0 to judge higher-overlap text)."
            ),
            "results": [],
        }

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _judge_one(row: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            user_prompt = (
                f"USER PROMPT:\n{row['prompt_text'][:1500]}\n\n"
                f"PRIMARY OUTPUT:\n{row['primary_content'][:1500]}\n\n"
                f"CANDIDATE OUTPUT:\n{row['candidate_content'][:1500]}"
            )
            res = await call_candidate_once(
                target=judge,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                store=store,
                temperature=0.0,
                max_tokens=200,
                use_cache=config.use_cache,
                max_daily_spend_usd=config.max_daily_spend_usd,
            )
            if not res["ok"]:
                return {"capture_id": row["capture_id"], "ok": False, "error": res["error"], "from_cache": res["from_cache"]}

            try:
                parsed = parse_judge_json(res["content"])
            except Exception as exc:
                return {"capture_id": row["capture_id"], "ok": False, "error": f"Judge parse error: {exc}", "from_cache": res["from_cache"]}

            store.record_judge_verdict(
                capture_id=row["capture_id"],
                candidate_label=row["candidate_label"],
                judge_model=judge.model,
                verdict=parsed["verdict"],
                score=parsed["score"],
                reason=parsed["reason"],
            )
            return {
                "capture_id": row["capture_id"],
                "candidate": row["candidate_label"],
                "ok": True,
                "verdict": parsed["verdict"],
                "score": parsed["score"],
                "reason": parsed["reason"],
                "from_cache": res["from_cache"],
            }

    outcomes = list(await asyncio.gather(*(_judge_one(r) for r in rows)))
    ok_items = [o for o in outcomes if o.get("ok")]
    return {
        "judged": len(ok_items),
        "acceptable": sum(1 for o in ok_items if o.get("verdict") == "acceptable"),
        "regressions": sum(1 for o in ok_items if o.get("verdict") == "regression"),
        "errors": sum(1 for o in outcomes if not o.get("ok")),
        "cache_hits": sum(1 for o in outcomes if o.get("from_cache")),
        "results": outcomes,
    }
