"""CLI command handlers for QuantServe v2 (Web UI + Shadow Proxy, CLI, Agent, and v1 tools)."""
from __future__ import annotations

import asyncio
import errno
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional
import webbrowser

from aiohttp import web
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantserve.agent.mcp_server import (
    format_compact_inspect,
    format_compact_summary,
    run_stdio_mcp_server,
)
from quantserve.agent.skill import install_skill
from quantserve.bench.runner import run_benchmark
from quantserve.gate.policy import evaluate_gate, load_gate_policy
from quantserve.hardware.catalog import list_gpu_keys
from quantserve.hardware.probe import probe_hardware
from quantserve.planner.exporters import (
    export_docker_compose,
    export_kubernetes_manifest,
    export_llamacpp_command,
    export_ollama_modelfile,
    export_sglang_command,
    export_vllm_yaml,
)
from quantserve.planner.hf_config import resolve_model_spec
from quantserve.planner.sizing import build_plan
from quantserve.reporting.compare import compare_reports, load_bench_report
from quantserve.reporting.html_report import render_html_report
from quantserve.reporting.markdown import render_compare_markdown, render_gate_markdown
from quantserve.shadow.bridge import prove_bridge_profile, synthesize_bridge_profile
from quantserve.shadow.config import (
    DEFAULT_CONFIG_PATH,
    BridgeProfile,
    EndpointTarget,
    ShadowConfig,
    check_primary_env_warning,
    detect_all_primaries_from_env,
    discover_local_servers,
    get_cloud_provider_preset,
    infer_provider_env_for_url,
    is_private_or_local_url,
    load_shadow_config,
    redact_payload,
    save_shadow_config,
)
from quantserve.shadow.demo_data import load_demo_dataset
from quantserve.shadow.judge import run_judge_on_ambiguous
from quantserve.shadow.proxy import STATE_KEY, create_shadow_app
from quantserve.shadow.replay import parse_uploaded_logs, replay_captures
from quantserve.shadow.repo_scanner import (
    run_codebase_scan_comparison,
    scan_codebase,
    serialize_scan_result,
)
from quantserve.shadow.store import CaptureStore
from quantserve.workload.drift import WorkloadDriftDetector
from quantserve.workload.fingerprint import WorkloadFingerprinter
from quantserve.workload.trace_parser import TraceParser

console = Console()


# =============================================================================
# v2 Tri-Surface Commands: UI + Shadow Proxy, Init, Status, Inspect, Replay, MCP, Skill
# =============================================================================

_CI_ENV_VARS = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "JENKINS_URL",
    "BUILDKITE",
    "CIRCLECI",
    "TF_BUILD",
    "CODEBUILD_BUILD_ID",
    "TRAVIS",
    "CONTINUOUS_INTEGRATION",
)
_SSH_ENV_VARS = ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")
_FALSY_ENV_VALUES = frozenset({"", "0", "false", "no", "off"})


def should_auto_open_browser(
    cfg: ShadowConfig,
    no_open_flag: bool = False,
    *,
    env: Optional[Mapping[str, str]] = None,
    stdin_isatty: Optional[bool] = None,
    stdout_isatty: Optional[bool] = None,
    platform: Optional[str] = None,
) -> bool:
    """Decide whether `quantserve` should auto-open a Studio browser tab (QA-66)."""
    if no_open_flag or not getattr(cfg, "open_browser", True):
        return False
    cur_env = os.environ if env is None else env
    for key in _CI_ENV_VARS:
        val = str(cur_env.get(key) or "").strip().lower()
        if val not in _FALSY_ENV_VALUES:
            return False
    for key in _SSH_ENV_VARS:
        if str(cur_env.get(key) or "").strip():
            return False
    in_tty = sys.stdin.isatty() if stdin_isatty is None else bool(stdin_isatty)
    out_tty = sys.stdout.isatty() if stdout_isatty is None else bool(stdout_isatty)
    if not (in_tty and out_tty):
        return False
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux") and not (cur_env.get("DISPLAY") or cur_env.get("WAYLAND_DISPLAY")):
        return False
    return True


def _is_addr_in_use_error(exc: OSError) -> bool:
    return exc.errno in {errno.EADDRINUSE, 10048}


def _check_port_available(host: str, port: int) -> None:
    """Verify `(host, port)` can be bound before printing startup banners or opening a browser (QA-67)."""
    if not port:
        return
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return
    for family, socktype, proto, _canon, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            return
        except OSError as exc:
            if _is_addr_in_use_error(exc):
                raise
        finally:
            sock.close()


def _open_browser_when_idle(
    ui_url: str,
    state: Any,
    stop_event: threading.Event,
    *,
    wait_s: float = 3.4,
    poll_s: float = 0.15,
    open_fn: Optional[Callable[[str], Any]] = None,
) -> bool:
    """Wait briefly for an already-open Studio tab to reconnect via SSE/polling before opening a new tab (QA-66)."""
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        if stop_event.is_set():
            return False
        if state is not None and state.has_ui_client():
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        stop_event.wait(min(poll_s, remaining))
    if stop_event.is_set() or (state is not None and state.has_ui_client()):
        return False
    try:
        (open_fn or webbrowser.open)(ui_url)
        return True
    except Exception:
        return False


def cmd_ui(args: Any) -> int:
    """Launch the unified Local Web UI + Drop-In OpenAI Shadow Proxy."""
    cfg_path = Path(args.config) if getattr(args, "config", None) else DEFAULT_CONFIG_PATH
    cfg = load_shadow_config(cfg_path)
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "port", None):
        cfg.port = args.port
    if getattr(args, "db", None):
        cfg.db_path = args.db

    ui_url = f"http://{cfg.host}:{cfg.port}"
    proxy_url = f"{ui_url}/v1"

    try:
        _check_port_available(cfg.host, cfg.port)
    except OSError as exc:
        if _is_addr_in_use_error(exc):
            print(
                f"Port {cfg.port} is already in use. Is QuantServe already running at {ui_url}? Use --port to pick another.",
                file=sys.stderr,
            )
            return 1
        raise

    store = CaptureStore(cfg.db_path)
    if getattr(args, "demo", False):
        load_demo_dataset(store)

    app = create_shadow_app(config=cfg, store=store, config_path=cfg_path)
    state = app[STATE_KEY]

    info = Table(show_header=False, box=None)
    info.add_column("k", style="bold cyan")
    info.add_column("v")
    info.add_row("Web Studio UI", f"[bold green]{ui_url}[/bold green]")
    info.add_row("Shadow Proxy", f"[bold]{proxy_url}[/bold]  (set OPENAI_BASE_URL={proxy_url})")
    info.add_row("Primary", f"{cfg.primary.label} → {cfg.primary.model}")
    if cfg.candidates:
        info.add_row("Candidate", f"{cfg.candidates[0].label} → {cfg.candidates[0].model}")
    info.add_row("SQLite Store", str(Path(cfg.db_path).resolve()))
    info.add_row("Spend Guard", f"${cfg.max_daily_spend_usd:.2f}/day · sample={int(cfg.sample_rate * 100)}% · cache={'on' if cfg.use_cache else 'off'}")
    info.add_row(
        "Quota Savers",
        f"auto_cache={'on' if cfg.auto_prompt_cache else 'off'} · loop_guard={cfg.loop_guard_max_identical} · "
        f"retry_ttl={cfg.primary_cache_ttl_s}s · aux_offload={'on' if cfg.offload_auxiliary else 'off'} · "
        f"429_failover={'on' if cfg.quota_fallback_to_candidate else 'off'}",
    )
    console.print(Panel(info, title="QuantServe Studio & Shadow Proxy", border_style="cyan"))

    stop_event = threading.Event()
    if should_auto_open_browser(cfg, no_open_flag=bool(getattr(args, "no_open", False))):
        threading.Thread(
            target=_open_browser_when_idle,
            args=(ui_url, state, stop_event),
            daemon=True,
        ).start()

    try:
        web.run_app(app, host=cfg.host, port=cfg.port, print=None)
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        if _is_addr_in_use_error(exc):
            print(
                f"Port {cfg.port} is already in use. Is QuantServe already running at {ui_url}? Use --port to pick another.",
                file=sys.stderr,
            )
            return 1
        raise
    finally:
        stop_event.set()
        store.close()
    return 0


def cmd_init(args: Any) -> int:
    """Quick setup wizard: auto-detects provider API keys & local LLM servers and writes quantserve.yaml."""
    cfg_path = Path(args.config) if getattr(args, "config", None) else DEFAULT_CONFIG_PATH
    existed = cfg_path.is_file()
    backup_path: Path | None = None
    if existed:
        if not getattr(args, "json", False) and not getattr(args, "force", False) and os.sys.stdin.isatty():
            try:
                ans = input(f"{cfg_path} already exists. Overwrite (backup will be saved to {cfg_path}.bak)? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans not in {"y", "yes"}:
                console.print(f"[yellow]Kept existing {cfg_path} unchanged.[/yellow]")
                return 0
    cfg = load_shadow_config(cfg_path)
    found = asyncio.run(discover_local_servers())
    warnings: List[str] = []

    # Select Primary via --primary-preset, or auto-detect from environment (prompting in TTY if multiple keys exist)
    explicit_preset = getattr(args, "primary_preset", None)
    explicit_primary = bool(explicit_preset or getattr(args, "primary_url", None) or getattr(args, "primary_model", None))
    detected_provider: str | None = None
    available_env_providers: List[str] = []
    if explicit_preset:
        preset_match = get_cloud_provider_preset(explicit_preset)
        if preset_match is None:
            raise ValueError(f"Unknown --primary-preset '{explicit_preset}'")
        detected_provider, cfg.primary = preset_match
    elif not existed and not explicit_primary:
        detected_all = detect_all_primaries_from_env()
        available_env_providers = [slug for slug, _name, _ep in detected_all]
        if len(detected_all) == 1:
            _slug, detected_provider, cfg.primary = detected_all[0]
        elif len(detected_all) > 1:
            chosen_idx = 0
            if not getattr(args, "json", False) and os.sys.stdin.isatty():
                console.print("[bold]Multiple provider API keys detected in environment:[/bold]")
                for idx, (slug, name, ep) in enumerate(detected_all, start=1):
                    console.print(f"  [{idx}] {name} ({ep.model})  --primary-preset {slug}")
                try:
                    raw_choice = input(f"Choose Primary provider [1-{len(detected_all)}, default 1]: ").strip()
                    if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(detected_all):
                        chosen_idx = int(raw_choice) - 1
                except (EOFError, KeyboardInterrupt):
                    pass
            _slug, detected_provider, cfg.primary = detected_all[chosen_idx]

    if found:
        first = found[0]
        local_models = first.get("models") or []
        prev_cand_model = cfg.candidates[0].model if (existed and cfg.candidates) else None
        if prev_cand_model and prev_cand_model in local_models:
            default_idx = local_models.index(prev_cand_model) + 1
            model = prev_cand_model
        else:
            default_idx = 1
            model = local_models[0] if local_models else "local-model"
        if (
            len(local_models) > 1
            and not getattr(args, "candidate_model", None)
            and not getattr(args, "candidate_url", None)
            and not getattr(args, "json", False)
            and os.sys.stdin.isatty()
        ):
            shown_models = list(local_models[:12])
            if prev_cand_model and prev_cand_model in local_models and prev_cand_model not in shown_models:
                shown_models[-1] = prev_cand_model
                default_idx = len(shown_models)
            console.print(f"[bold]{first['name']} ({first['base_url']}) serves {len(local_models)} models:[/bold]")
            for idx, m_id in enumerate(shown_models, start=1):
                tag = " [dim](current)[/dim]" if prev_cand_model and m_id == prev_cand_model else ""
                console.print(f"  [{idx}] {m_id}{tag}")
            try:
                raw_m = input(f"Choose Candidate model [1-{len(shown_models)}, default {default_idx}]: ").strip()
                if raw_m.isdigit() and 1 <= int(raw_m) <= len(shown_models):
                    model = shown_models[int(raw_m) - 1]
            except (EOFError, KeyboardInterrupt):
                pass
        cfg.candidates = [
            EndpointTarget(
                label=f"{first['name']} ({model})",
                base_url=first["base_url"],
                model=model,
                api_key_env="",
            )
        ]

    if getattr(args, "primary_url", None):
        cfg.primary.base_url = args.primary_url
        if is_private_or_local_url(args.primary_url):
            cfg.primary.api_key_env = ""
        else:
            inferred_env, inferred_proto = infer_provider_env_for_url(args.primary_url)
            if inferred_env:
                cfg.primary.api_key_env = inferred_env
            if inferred_proto in {"openai", "anthropic"}:
                cfg.primary.protocol = inferred_proto  # type: ignore[assignment]
    if getattr(args, "primary_model", None):
        cfg.primary.model = args.primary_model
        cfg.primary.label = f"Primary ({args.primary_model})"
    if getattr(args, "candidate_url", None):
        c_model = getattr(args, "candidate_model", None) or (cfg.candidates[0].model if cfg.candidates else "local-model")
        cfg.candidates = [
            EndpointTarget(
                label=f"Candidate ({c_model})",
                base_url=args.candidate_url,
                model=c_model,
                api_key_env="",
            )
        ]
    elif getattr(args, "candidate_model", None) and cfg.candidates:
        cfg.candidates[0].model = args.candidate_model
        base_lbl = found[0]["name"] if found else "Candidate"
        cfg.candidates[0].label = f"{base_lbl} ({args.candidate_model})"

    env_warn = check_primary_env_warning(cfg.primary)
    if env_warn:
        warnings.append(env_warn)

    if existed:
        backup_path = cfg_path.with_name(f"{cfg_path.name}.bak")
        shutil.copy2(cfg_path, backup_path)

    saved = save_shadow_config(cfg, cfg_path)
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "saved": str(saved),
                    "backup": str(backup_path) if backup_path else None,
                    "detected_primary_provider": detected_provider,
                    "available_env_providers": available_env_providers,
                    "discovered_local": found,
                    "warnings": warnings,
                    "config": cfg.model_dump(mode="json"),
                },
                indent=2,
            )
        )
        return 0

    if backup_path:
        console.print(f"[dim]Backed up previous config to {backup_path}[/dim]")
    console.print(f"[bold green]Wrote {saved}[/bold green]")
    if detected_provider:
        console.print(f"Primary: [cyan]{detected_provider}[/cyan] -> {cfg.primary.model}")
        if len(available_env_providers) > 1:
            others = ", ".join(available_env_providers)
            console.print(f"[dim]Other provider keys detected ({others}); switch anytime with --primary-preset <name>.[/dim]")
    else:
        console.print(f"Primary: [cyan]{cfg.primary.label}[/cyan] ({cfg.primary.model} @ {cfg.primary.base_url})")
    if found:
        names = ", ".join(f"{s['name']} ({s['base_url']})" for s in found)
        console.print(f"Auto-detected local servers: [cyan]{names}[/cyan]")
        first_models = found[0].get("models") or []
        if len(first_models) > 1 and not getattr(args, "candidate_model", None):
            console.print(
                f"[dim]{found[0]['name']} serves {len(first_models)} models ({', '.join(first_models[:8])}). "
                f"Selected '{cfg.candidates[0].model}'; switch anytime with --candidate-model <id> or Web Studio Configure.[/dim]"
            )
    else:
        console.print("[dim]No local Ollama/vLLM/SGLang/llama.cpp servers detected right now (you can configure them anytime in the Web UI).[/dim]")
    for w in warnings:
        console.print(f"[bold yellow]Warning:[/bold yellow] {w}")
    console.print("Next step: run [bold]quantserve[/bold] (or [bold]quantserve --demo[/bold] to explore immediately).")
    return 0


def cmd_status(args: Any) -> int:
    """Show shadow migration status — compact ~150-token digest in `--agent` mode."""
    cfg = load_shadow_config(getattr(args, "config", None))
    db_path = getattr(args, "db", None) or cfg.db_path
    store = CaptureStore(db_path)
    try:
        if getattr(args, "demo", False) and store.get_summary()["total_captures"] == 0:
            load_demo_dataset(store)
        vol = getattr(args, "monthly_volume", None) or cfg.monthly_request_volume
        summary = store.get_summary(candidate_label=getattr(args, "candidate", None), monthly_volume=vol)
        wf_ov = store.get_workflow_breakdown(
            candidate_label=summary.get("active_candidate"),
            monthly_volume=vol,
            split_config=cfg.workflow_split,
        )
        summary["workflow_split"] = {
            "enabled": wf_ov["enabled"],
            "total_workflows": wf_ov["total_workflows"],
            "ready_count": wf_ov["ready_count"],
            "offloaded_count": wf_ov["offloaded_count"],
            "reverted_count": wf_ov["reverted_count"],
            "reverted_workflows": wf_ov.get("reverted_workflows") or [],
            "ready_traffic_pct": wf_ov["ready_traffic_pct"],
            "offloaded_traffic_pct": wf_ov["offloaded_traffic_pct"],
            "ready_monthly_savings_usd": wf_ov["ready_monthly_savings_usd"],
            "offloaded_monthly_savings_usd": wf_ov["offloaded_monthly_savings_usd"],
        }
    finally:
        store.close()

    min_parity = getattr(args, "min_parity", None)
    exit_code = 0
    if min_parity is not None:
        if (
            summary["compared"] == 0
            or summary["parity_pct"] < min_parity
            or summary["errors"] > 0
            or summary.get("incompatible", 0) > 0
            or summary.get("queued_count", 0) > 0
        ):
            exit_code = 1

    if getattr(args, "agent", False):
        print(json.dumps(format_compact_summary(summary), separators=(",", ":")))
        return exit_code

    if getattr(args, "json", False):
        print(json.dumps(summary, indent=2))
        return exit_code

    table = Table(title=f"QuantServe Shadow Status ({summary['active_candidate'] or 'No candidate'})", show_header=False, box=None)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    verdict_detail = summary.get("verdict_summary") or f"{summary['parity_pct']}% parity across {summary['compared']} reqs"
    verdict_line = f"[bold]{summary['verdict']}[/bold] ({verdict_detail})"
    table.add_row("Verdict", verdict_line)
    sb = summary.get("self_baseline")
    if isinstance(sb, dict) and sb.get("compared", 0) > 0:
        rel = f" · candidate is {sb['relative_parity_pct']}% of Primary ceiling" if sb.get("relative_parity_pct") is not None else ""
        table.add_row("Primary A/A Baseline", f"{sb['parity_pct']}% ({sb['matched']}/{sb['compared']}){rel}")
    elif summary.get("self_baseline_hint"):
        table.add_row("A/A Tip", f"[dim]{summary['self_baseline_hint']}[/dim]")
    breakdown = f"matched={summary['matched']}"
    if summary.get("slow_matches", 0) > 0:
        breakdown += f" ({summary['slow_matches']} slow)"
    if summary.get("needs_review", 0) > 0:
        breakdown += f" · needs_review={summary['needs_review']}"
    breakdown += f" · diverged={summary['diverged']} · errors={summary['errors']}"
    if summary.get("incompatible", 0) > 0:
        breakdown += f" · incompatible={summary['incompatible']}"
    if summary.get("queued_count", 0) > 0:
        breakdown += f" · queued={summary['queued_count']}"
    if summary.get("untested", 0) > 0:
        reason_labels = {
            "primary_empty": "primary returned empty",
            "candidate_unavailable": "candidate unreachable",
            "candidate_timeout": "candidate timeout",
            "candidate_busy": "candidate busy",
            "spend_limit": "daily spend cap",
        }
        items = [(k, v) for k, v in (summary.get("untested_reasons") or {}).items() if v]
        if len(items) == 1:
            reasons = reason_labels.get(items[0][0], items[0][0].replace("_", " "))
        else:
            reasons = ", ".join(f"{v} {reason_labels.get(k, k.replace('_', ' '))}" for k, v in items)
        breakdown += f" · untested={summary['untested']} ({reasons or 'skipped'})"
    breakdown += f" · replay_cache_hits={summary['cache_hits']}"
    table.add_row("Breakdown", breakdown)
    if summary.get("primary_pricing_unknown"):
        note = summary.get("pricing_note") or f"Pricing unknown for {summary.get('observed_primary_model') or 'primary'} — set price in Configure or quantserve.yaml"
        table.add_row("Est. Monthly Savings", f"[yellow]{note}[/yellow]")
    ws_ov = summary.get("workflow_split") or {}
    if ws_ov.get("reverted_count", 0) > 0:
        rev_list = ws_ov.get("reverted_workflows") or []
        rev_desc = "; ".join(
            f"{rw.get('workflow_id')}: {rw.get('reason')}" for rw in rev_list[:3]
        ) or f"{ws_ov['reverted_count']} workflow(s) reverted to Primary"
        table.add_row(
            "Workflow Auto-Reverts",
            f"[bold red]⚠ {ws_ov['reverted_count']} AUTO-REVERTED[/bold red] ({rev_desc})",
        )
    if ws_ov.get("offloaded_count", 0) > 0:
        table.add_row(
            "Workflow Split",
            f"[bold green]ACTIVE[/bold green] ({ws_ov['offloaded_count']}/{ws_ov['total_workflows']} workflows offloaded · "
            f"{ws_ov['offloaded_traffic_pct']}% traffic · saves ${ws_ov['offloaded_monthly_savings_usd']:.2f}/mo)",
        )
    elif ws_ov.get("ready_count", 0) > 0:
        table.add_row(
            "Workflow Split",
            f"[cyan]{ws_ov['ready_count']}/{ws_ov['total_workflows']} verified 100%-parity workflows ready[/cyan] "
            f"({ws_ov['ready_traffic_pct']}% traffic · save ${ws_ov['ready_monthly_savings_usd']:.2f}/mo via `quantserve split --apply`)",
        )
    else:
        cand_tag = " · candidate: local ($0)" if summary.get("candidate_is_local") else ""
        table.add_row(
            "Est. Monthly Savings",
            f"${summary['est_monthly_savings_usd']:,.2f}/mo ({summary['savings_pct']}% at {summary['monthly_request_volume']:,} req/mo{cand_tag})",
        )
    if summary.get("latency_summary"):
        table.add_row(
            "P95 Latency",
            f"{summary['primary_p95_ms']} ms → {summary['candidate_p95_ms']} ms ({summary['latency_summary']})",
        )
    elif summary.get("speedup_x"):
        table.add_row("P95 Latency", f"{summary['primary_p95_ms']} ms → {summary['candidate_p95_ms']} ms ({summary['speedup_x']}x)")
    table.add_row("Today Shadow Spend", f"${summary['today_shadow_spend_usd']:.4f}")
    sess = summary.get("sessions") or {}
    if int(sess.get("canary_sessions", 0)) > 0:
        rate = f"{sess['canary_pass_rate_pct']}%" if sess.get("canary_pass_rate_pct") is not None else "unreviewed"
        table.add_row(
            "Canary Tasks",
            f"{sess['canary_sessions']} session(s) · pass={sess['canary_passed']} · fail={sess['canary_failed']} · unreviewed={sess['canary_unreviewed']} ({rate})",
        )
    qs = summary.get("quota_saved") or {}
    if (
        qs.get("total_tokens_saved")
        or qs.get("loops_blocked")
        or qs.get("quota_fallbacks")
        or qs.get("prefix_bust_warnings")
    ):
        parts = [
            f"{int(qs.get('total_tokens_saved', 0)):,} tok (${float(qs.get('total_cost_saved_usd', 0.0)):.4f})",
            f"loops={qs.get('loops_blocked', 0)}",
            f"retry_cache={qs.get('primary_cache_hits', 0)}",
            f"aux_offload={qs.get('auxiliary_offloads', 0)}",
            f"429_failover={qs.get('quota_fallbacks', 0)}",
        ]
        table.add_row("Quota & Token Savers", " · ".join(parts))
        if qs.get("prefix_bust_warnings"):
            detail = qs.get("last_prefix_bust_detail") or "System prefix changed mid-session."
            table.add_row("Prefix Cache Warning", f"[bold yellow]{qs['prefix_bust_warnings']}x — {detail}[/bold yellow]")
    console.print(Panel(table, border_style="green" if summary["verdict"] == "READY_TO_SWITCH" else "yellow"))

    if summary["failure_clusters"] or summary.get("slow_matches", 0) > 0:
        ft = Table(title="Failure Clusters & Notes (inspect with `quantserve inspect <id>`)")
        ft.add_column("Type", style="bold red")
        ft.add_column("Count", justify="right")
        ft.add_column("Sample IDs")
        for c in summary["failure_clusters"]:
            ft.add_row(c["type"], str(c["count"]), ", ".join(c["sample_ids"]))
        if summary.get("slow_matches", 0) > 0:
            ft.add_row("[yellow]correct_but_slow (info)[/yellow]", str(summary["slow_matches"]), "—")
        console.print(ft)
    return exit_code


def cmd_inspect(args: Any) -> int:
    """Inspect one captured request ID (compact ~200-token output in `--agent` mode)."""
    cfg = load_shadow_config(getattr(args, "config", None))
    store = CaptureStore(getattr(args, "db", None) or cfg.db_path)
    try:
        detail = store.get_capture_detail(args.capture_id)
    finally:
        store.close()

    if not detail:
        print(f"Error: Capture '{args.capture_id}' not found. Run `quantserve status` to list sample IDs.", file=os.sys.stderr)
        return 1

    compact = format_compact_inspect(
        detail,
        candidate_label=getattr(args, "candidate", None),
        full=bool(getattr(args, "full", False)),
    )
    if getattr(args, "agent", False):
        print(json.dumps(compact, separators=(",", ":")))
        return 0
    if getattr(args, "json", False):
        print(json.dumps(detail, indent=2))
        return 0

    table = Table(title=f"Capture {detail['id']} — {compact['failure_type']}", show_header=False, box=None)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Prompt", compact["prompt"])
    table.add_row("Primary", f"[{compact['primary_model']}] {compact['primary_output']}")
    table.add_row("Candidate", f"[{compact['candidate']}] {compact['candidate_output']}")
    table.add_row("Diff Details", "; ".join(compact["diff_details"]) or "—")
    table.add_row("Cost Delta", f"${compact['cost_delta_usd']:.6f}/req")
    console.print(Panel(table, border_style="cyan"))
    return 0


def cmd_replay(args: Any) -> int:
    """Replay captured SQLite requests or an uploaded JSONL/CSV log against a candidate model."""
    cfg = load_shadow_config(getattr(args, "config", None))
    if getattr(args, "db", None):
        cfg.db_path = args.db
    if getattr(args, "no_cache", False):
        cfg.use_cache = False

    store = CaptureStore(cfg.db_path)
    try:
        # Optional JSONL/CSV import first
        if getattr(args, "file", None):
            fpath = Path(args.file)
            if not fpath.is_file():
                raise FileNotFoundError(f"Log file not found: {args.file}")
            rows = parse_uploaded_logs(fpath.read_text(encoding="utf-8"), filename=fpath.name)
            from quantserve.shadow.config import estimate_cost_usd

            for row in rows:
                p_tok = int(row.get("primary_prompt_tokens") or 0)
                c_tok = int(row.get("primary_completion_tokens") or 0)
                if row.get("primary_cost_usd") is not None:
                    p_cost = float(row["primary_cost_usd"])
                elif p_tok > 0 or c_tok > 0:
                    p_cost = estimate_cost_usd(row["primary_model"], "https://api.openai.com/v1", p_tok, c_tok)
                else:
                    p_cost = 0.0
                store.insert_capture(
                    capture_id=row.get("id"),
                    session_tag="replay-import",
                    session_id=row.get("session_id"),
                    primary_label=row["primary_model"],
                    primary_url="uploaded://logs",
                    primary_model=row["primary_model"],
                    messages=redact_payload(row["messages"]) if cfg.redact_pii else row["messages"],
                    tools=row.get("tools"),
                    temperature=row.get("temperature"),
                    extra_params=row.get("extra_params"),
                    primary_content=redact_payload(row["expected_content"]) if cfg.redact_pii else row["expected_content"],
                    primary_tool_calls=(
                        redact_payload(row.get("expected_tool_calls"))
                        if cfg.redact_pii
                        else row.get("expected_tool_calls")
                    ),
                    primary_e2e_ms=row.get("primary_e2e_ms"),
                    primary_prompt_tokens=p_tok,
                    primary_completion_tokens=c_tok,
                    primary_cost_usd=p_cost,
                )

        is_self_baseline = bool(getattr(args, "self_baseline", False))
        if is_self_baseline:
            from quantserve.shadow.store import SELF_BASELINE_LABEL

            cand = cfg.primary.model_copy(update={"label": getattr(args, "label", None) or SELF_BASELINE_LABEL})
            if getattr(args, "candidate_url", None):
                cand = cand.model_copy(update={"base_url": args.candidate_url})
            if getattr(args, "candidate_model", None):
                cand = cand.model_copy(update={"model": args.candidate_model})
            if getattr(args, "api_key", None):
                cand = cand.model_copy(update={"api_key": args.api_key})
        elif getattr(args, "candidate_url", None) and getattr(args, "candidate_model", None):
            cand = EndpointTarget(
                label=getattr(args, "label", None) or args.candidate_model,
                base_url=args.candidate_url,
                model=args.candidate_model,
                api_key=getattr(args, "api_key", None),
            )
        elif cfg.candidates:
            cand = cfg.candidates[0]
            if getattr(args, "candidate_model", None):
                cand = cand.model_copy(update={"model": args.candidate_model, "label": getattr(args, "label", None) or args.candidate_model})
        else:
            raise ValueError("No candidate configured. Pass --candidate-url & --candidate-model or run `quantserve init`.")

        only_diverged = False if is_self_baseline else bool(getattr(args, "only_diverged", False))
        no_cache = True if is_self_baseline else bool(getattr(args, "no_cache", False))
        use_cache_override: Optional[bool] = False if no_cache else None
        is_machine_out = bool(getattr(args, "agent", False) or getattr(args, "json", False))

        from quantserve.shadow.config import is_local_url

        req_conc = getattr(args, "concurrency", None)
        concurrency = int(req_conc) if req_conc is not None else (1 if is_local_url(cand.base_url) else 4)

        def _print_progress(done: int, total: int, cid: str, outcome: Dict[str, Any]) -> None:
            tag = "cached" if outcome.get("from_cache") else f"{round(float(outcome.get('e2e_ms') or 0))}ms"
            st = outcome.get("failure_type") or outcome.get("status") or "done"
            console.print(f"[dim][{done}/{total}][/dim] {cid} → {st} ({tag})")

        result = asyncio.run(
            replay_captures(
                store=store,
                config=cfg,
                candidate=cand,
                only_diverged=only_diverged,
                limit=getattr(args, "limit", None),
                concurrency=concurrency,
                use_cache=use_cache_override,
                on_progress=None if is_machine_out else _print_progress,
            )
        )
    finally:
        store.close()

    if getattr(args, "agent", False):
        compact = {
            "replayed": result["replayed"],
            "cache_hits": result.get("cache_hits", 0),
            "summary": format_compact_summary(result["summary"]),
        }
        print(json.dumps(compact, separators=(",", ":")))
        return 0
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
        return 0

    s = result["summary"]
    cache_hits = int(result.get("cache_hits", 0))
    cache_note = f"{cache_hits} result(s) reused from cache — pass --no-cache to re-run fresh" if cache_hits > 0 else "0 cached"
    console.print(
        f"[bold green]Replayed {result['replayed']} request(s)[/bold green] "
        f"({cache_note}) → "
        f"[bold]{s['verdict']}[/bold] ({s['parity_pct']}% parity, est. savings ${s['est_monthly_savings_usd']:,.2f}/mo)"
    )
    return 0


def cmd_scan(args: Any) -> int:
    """Auto-scan a codebase for Mode 1 LLM traces/sessions ($0 Primary) & Mode 2 full-scale repo benchmarks."""
    cfg_path = Path(args.config) if getattr(args, "config", None) else DEFAULT_CONFIG_PATH
    cfg = load_shadow_config(cfg_path)
    db_path = getattr(args, "db", None) or cfg.db_path

    # Optional ad-hoc candidate override
    extra_candidates: List[EndpointTarget] = []
    if getattr(args, "candidate_url", None) and getattr(args, "candidate_model", None):
        ad_hoc = EndpointTarget(
            label=str(getattr(args, "label", None) or args.candidate_model),
            base_url=str(args.candidate_url),
            model=str(args.candidate_model),
            api_key=getattr(args, "api_key", None),
        )
        extra_candidates.append(ad_hoc)

    raw_cands = getattr(args, "candidates", None)
    selected_cand_labels: List[str] | None = None
    if raw_cands and str(raw_cands).strip().lower() != "all":
        selected_cand_labels = [x.strip() for x in str(raw_cands).split(",") if x.strip()]
    elif extra_candidates:
        selected_cand_labels = [c.label for c in extra_candidates]

    preview_candidates = list(cfg.candidates)
    existing_lbls = {c.label for c in preview_candidates}
    for ec in extra_candidates:
        if ec.label not in existing_lbls:
            preview_candidates.append(ec)
            existing_lbls.add(ec.label)
    if selected_cand_labels is not None:
        want = set(selected_cand_labels)
        preview_candidates = [c for c in preview_candidates if c.label in want or c.model in want]

    max_rows_per_trace = max(0, int(getattr(args, "max_rows_per_trace", 25)))
    scan_res = scan_codebase(
        getattr(args, "path", "."),
        primary=cfg.primary,
        candidates=preview_candidates,
        include_traces=not bool(getattr(args, "no_traces", False)),
        include_agent_sessions=not bool(getattr(args, "no_agent_sessions", False)),
        include_code=not bool(getattr(args, "no_code", False)),
        max_files=max(1, int(getattr(args, "max_files", 24))),
        max_git_commits=max(0, int(getattr(args, "max_commits", 6))),
        max_rows_per_trace=max_rows_per_trace or None,
    )

    do_run = bool(getattr(args, "run", False))
    do_import_traces = bool(getattr(args, "import_traces", False))
    serialized = serialize_scan_result(scan_res, primary=cfg.primary, candidates=preview_candidates)

    # Dry-run mode (default): zero LLM calls, show full inventory + cost estimate
    if not do_run and not do_import_traces:
        if getattr(args, "agent", False):
            est = serialized["cost_estimate"]
            compact = {
                "repo": serialized["repo_name"],
                "repo_root": serialized["repo_root"],
                "scanned_files": serialized["scanned_files_count"],
                "traces": [
                    {"id": t["id"], "source": t["source"], "path": t["rel_path"], "rows": t["row_count"], "kb": round(t["size_bytes"] / 1024, 1)}
                    for t in serialized["traces"]
                ],
                "tasks_count": len(serialized["tasks"]),
                "task_categories": sorted({tk["category"] for tk in serialized["tasks"]}),
                "est_primary_usd": est.get("primary", {}).get("total_cost_usd", 0.0),
                "est_total_usd": est.get("total_estimated_usd", 0.0),
            }
            print(json.dumps(compact, separators=(",", ":")))
            return 0
        if getattr(args, "json", False):
            print(json.dumps(serialized, indent=2))
            return 0

        console.print(
            Panel(
                f"[bold]{serialized['repo_name']}[/bold] ({serialized['repo_root']})\n"
                f"Scanned [cyan]{serialized['scanned_files_count']}[/cyan] repo files · "
                f"Mode 1 traces/sessions: [green]{len(serialized['traces'])}[/green] ($0 Primary) · "
                f"Mode 2 full-scale repo tasks: [cyan]{len(serialized['tasks'])}[/cyan]",
                title="QuantServe Codebase Auto-Scan (Dry Run — 0 API Calls Made)",
                border_style="cyan",
            )
        )

        if serialized["traces"]:
            t_tbl = Table(title="Mode 1 · Discovered Traces & Coding-Agent Sessions ($0 Primary Cost)")
            t_tbl.add_column("Source", style="bold green")
            t_tbl.add_column("File / Session")
            t_tbl.add_column("Rows", justify="right")
            t_tbl.add_column("Size", justify="right")
            t_tbl.add_column("Models")
            for t in serialized["traces"][:20]:
                t_tbl.add_row(
                    t["source"],
                    t["rel_path"],
                    str(t["row_count"]),
                    f"{t['size_bytes'] / 1024:.1f} KB",
                    ", ".join(t["models"][:2]) or "—",
                )
            console.print(t_tbl)

        if serialized["tasks"]:
            k_tbl = Table(title="Mode 2 · Synthesized Full-Scale Codebase Tasks")
            k_tbl.add_column("Category", style="bold cyan")
            k_tbl.add_column("Source File / Commit")
            k_tbl.add_column("Payload", justify="right")
            k_tbl.add_column("Workflow")
            for tk in serialized["tasks"][:25]:
                k_tbl.add_row(
                    tk["category"],
                    tk["rel_path"],
                    f"{tk['char_count']:,} chars (~{tk['estimated_prompt_tokens']:,} tok)",
                    tk["workflow_name"],
                )
            console.print(k_tbl)

        est = serialized["cost_estimate"]
        c_tbl = Table(title="Estimated Pre-Run Cost (Before Calling Any Model)")
        c_tbl.add_column("Role / Model", style="bold")
        c_tbl.add_column("Pricing")
        c_tbl.add_column("Traces Cost", justify="right")
        c_tbl.add_column("Codebase Tasks", justify="right")
        c_tbl.add_column("Total Est.", justify="right", style="bold green")
        p_est = est.get("primary") or {}
        c_tbl.add_row(
            f"Primary · {p_est.get('model', cfg.primary.model)}",
            str(p_est.get("pricing_source", "—")),
            "$0.0000",
            f"${float(p_est.get('tasks_cost_usd', 0.0)):.4f}",
            f"${float(p_est.get('total_cost_usd', 0.0)):.4f}",
        )
        for ce in est.get("candidates") or []:
            c_tbl.add_row(
                f"Candidate · {ce['label']} ({ce['model']})",
                str(ce.get("pricing_source", "—")),
                f"${float(ce.get('traces_cost_usd', 0.0)):.4f}",
                f"${float(ce.get('tasks_cost_usd', 0.0)):.4f}",
                f"${float(ce.get('total_cost_usd', 0.0)):.4f}",
            )
        console.print(c_tbl)
        console.print(
            "[dim]Next steps:[/dim]\n"
            "  • [bold]quantserve scan --import-traces[/bold]   → Import Mode 1 traces/sessions & replay ($0 Primary)\n"
            "  • [bold]quantserve scan --run[/bold]             → Run full Mode 1 + Mode 2 multi-model comparison"
        )
        return 0

    # Execution mode (--import-traces or --run)
    sel_trace_ids = [t.id for t in scan_res["traces"]] if scan_res["traces"] else []
    sel_task_ids = [tk.id for tk in scan_res["tasks"]] if (do_run and scan_res["tasks"]) else []

    if not sel_trace_ids and not sel_task_ids:
        msg = "No matching traces or codebase benchmark tasks found to execute."
        if getattr(args, "json", False) or getattr(args, "agent", False):
            print(json.dumps({"ok": False, "error": msg}))
        else:
            console.print(f"[yellow]{msg}[/yellow]")
        return 1

    est_primary_usd = float((serialized["cost_estimate"].get("primary") or {}).get("tasks_cost_usd", 0.0))
    if do_run and sel_task_ids and est_primary_usd > 0 and not getattr(args, "yes", False):
        if os.sys.stdin.isatty() and not (getattr(args, "json", False) or getattr(args, "agent", False)):
            ans = input(
                f"Estimated Primary spend for {len(sel_task_ids)} full-scale repo task(s) is ~${est_primary_usd:.4f}. Continue? [y/N]: "
            ).strip().lower()
            if ans not in {"y", "yes"}:
                console.print("[yellow]Aborted before calling any upstream model.[/yellow]")
                return 0

    store = CaptureStore(db_path)
    try:
        run_res = asyncio.run(
            run_codebase_scan_comparison(
                store=store,
                config=cfg,
                scan_result=scan_res,
                trace_ids=sel_trace_ids,
                task_ids=sel_task_ids,
                candidate_labels=selected_cand_labels,
                extra_candidates=extra_candidates,
                max_rows_per_trace=max_rows_per_trace,
                include_self_baseline=bool(getattr(args, "self_baseline", False)),
                use_cache=False if getattr(args, "no_cache", False) else None,
            )
        )
    finally:
        store.close()

    if getattr(args, "agent", False):
        compact = {
            "ok": True,
            "repo": run_res["repo_name"],
            "trace_rows": run_res["imported_trace_rows"],
            "tasks_captured": run_res["primary_captured"],
            "primary_errors": len(run_res["primary_errors"]),
            "comparisons": [
                {
                    "candidate": c["candidate"],
                    "model": c["model"],
                    "verdict": c["verdict"],
                    "parity_pct": c["parity_pct"],
                    "matched": c["matched"],
                    "compared": c["compared"],
                    "savings_usd": c["est_monthly_savings_usd"],
                    "ready_workflows": c["ready_workflows"],
                }
                for c in run_res["comparisons"]
            ],
        }
        print(json.dumps(compact, separators=(",", ":")))
        return 0
    if getattr(args, "json", False):
        print(json.dumps(run_res, indent=2))
        return 0

    console.print(
        f"[bold green]Codebase scan comparison complete[/bold green] ({run_res['repo_name']}): "
        f"{run_res['imported_trace_rows']} trace row(s) imported · "
        f"{run_res['primary_captured']}/{run_res['executed_tasks']} codebase task(s) captured."
    )
    if run_res["primary_errors"]:
        console.print(f"[yellow]Primary errors ({len(run_res['primary_errors'])}): {run_res['primary_errors'][0]['error']}[/yellow]")
    if run_res["comparisons"]:
        cmp_tbl = Table(title="Multi-Model Comparison Results")
        cmp_tbl.add_column("Candidate", style="bold cyan")
        cmp_tbl.add_column("Model")
        cmp_tbl.add_column("Parity", justify="right")
        cmp_tbl.add_column("Verdict")
        cmp_tbl.add_column("Est. Savings", justify="right", style="green")
        cmp_tbl.add_column("Split Ready", justify="right")
        for c in run_res["comparisons"]:
            cmp_tbl.add_row(
                c["candidate"],
                c["model"],
                f"{c['parity_pct']:.1f}% ({c['matched']}/{c['compared']})",
                c["verdict"],
                f"${c['est_monthly_savings_usd']:.2f}/mo",
                str(c["ready_workflows"]),
            )
        console.print(cmp_tbl)
    return 0


def cmd_mcp(args: Any) -> int:
    """Run the ultra-thin 3-tool stdio MCP server."""
    cfg = load_shadow_config(getattr(args, "config", None))
    if getattr(args, "db", None):
        cfg.db_path = args.db
    return run_stdio_mcp_server(config=cfg)


def cmd_skill(args: Any) -> int:
    """Install QuantServe's progressive-disclosure SKILL.md for Claude Code / Cursor / Gemini / Codex."""
    dest = install_skill(target=args.target)
    if getattr(args, "json", False):
        print(json.dumps({"installed": str(dest), "target": args.target}))
        return 0
    console.print(f"[bold green]Installed QuantServe SKILL.md[/bold green] → {dest}")
    return 0


def cmd_bridge(args: Any) -> int:
    """Synthesize a Candidate Auto-Bridge adapter from shadow failures, prove parity lift at $0 Primary cost, and optionally enable it."""
    cfg_path = Path(getattr(args, "config", None) or DEFAULT_CONFIG_PATH)
    cfg = load_shadow_config(cfg_path)
    if getattr(args, "db", None):
        cfg.db_path = args.db

    if getattr(args, "disable", False):
        if not cfg.candidates:
            raise ValueError("No candidate configured in quantserve.yaml.")
        cand_label = getattr(args, "candidate", None)
        target_cand = next((c for c in cfg.candidates if c.label == cand_label), None) or cfg.candidates[0]
        if target_cand.bridge is not None:
            target_cand.bridge.enabled = False
        saved = save_shadow_config(cfg, cfg_path)
        if getattr(args, "json", False) or getattr(args, "agent", False):
            print(json.dumps({"ok": True, "candidate": target_cand.label, "enabled": False, "saved": str(saved)}))
        else:
            console.print(f"[bold yellow]Auto-Bridge disabled[/bold yellow] for {target_cand.label} ({saved})")
        return 0

    store = CaptureStore(cfg.db_path)
    try:
        res = asyncio.run(
            prove_bridge_profile(
                store=store,
                config=cfg,
                candidate_label=getattr(args, "candidate", None),
                offline_only=bool(getattr(args, "offline", False)),
                limit=int(getattr(args, "limit", 50)),
            )
        )
    finally:
        store.close()

    applied_saved: Optional[str] = None
    if getattr(args, "apply", False):
        profile = BridgeProfile.model_validate({**res["profile"], "enabled": True})
        if not profile.has_rules():
            if not (getattr(args, "json", False) or getattr(args, "agent", False)):
                console.print("[yellow]No bridgeable compatibility failures found; nothing to apply.[/yellow]")
        elif cfg.candidates:
            target_cand = next((c for c in cfg.candidates if c.label == res["candidate"]), None) or cfg.candidates[0]
            target_cand.bridge = profile
            applied_saved = str(save_shadow_config(cfg, cfg_path))
            res["applied"] = True
            res["saved_yaml"] = applied_saved

    if getattr(args, "agent", False):
        compact = {
            "candidate": res["candidate"],
            "mode": res["mode"],
            "before": res["before"],
            "after": res["after"],
            "fixed_count": res["fixed_count"],
            "fixed_by_type": res["fixed_by_type"],
            "rationale": res["profile"].get("rationale", []),
            "applied": bool(res.get("applied", False)),
        }
        print(json.dumps(compact, separators=(",", ":")))
        return 0
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
        return 0

    b, a = res["before"], res["after"]
    table = Table(title=f"QuantServe Auto-Bridge Proof ({res['candidate'] or 'No candidate'})", show_header=False, box=None)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row("Proof Mode", res["mode_label"])
    table.add_row("Before", f"{b['verdict']} — {b['matched']}/{b['compared']} ({b['parity_pct']}%) · incompatible={b['incompatible']}")
    table.add_row("After", f"[bold green]{a['verdict']}[/bold green] — {a['matched']}/{a['compared']} ({a['parity_pct']}%) · incompatible={a['incompatible']}")
    table.add_row("Proven Fixes", f"{res['fixed_count']} of {res['tested_count']} tested failure(s)")
    console.print(table)
    for item in res["profile"].get("rationale") or []:
        console.print(f"  • {item}")
    if applied_saved:
        console.print(f"\n[bold green]Auto-Bridge enabled live[/bold green] and saved to {applied_saved}")
    elif res["profile"].get("rationale"):
        console.print("\n[dim]Run `quantserve bridge --apply` to enable these shims live on your proxy & save to quantserve.yaml.[/dim]")
    return 0


def cmd_judge(args: Any) -> int:
    """Opt-in AI Judge: grades ONLY ambiguous plain-text shadow diffs not already caught deterministically."""
    cfg = load_shadow_config(getattr(args, "config", None))
    if getattr(args, "db", None):
        cfg.db_path = args.db
    store = CaptureStore(cfg.db_path)
    try:
        judge_target = None
        if getattr(args, "judge_url", None) and getattr(args, "judge_model", None):
            judge_target = EndpointTarget(
                label=args.judge_model,
                base_url=args.judge_url,
                model=args.judge_model,
                api_key=getattr(args, "api_key", None),
            )
        res = asyncio.run(
            run_judge_on_ambiguous(
                store=store,
                config=cfg,
                judge_target=judge_target,
                candidate_label=getattr(args, "candidate", None),
                max_similarity=float(getattr(args, "max_similarity", 0.85)),
                limit=int(getattr(args, "limit", 10)),
            )
        )
    finally:
        store.close()

    if getattr(args, "agent", False):
        compact = {k: res[k] for k in ("judged", "acceptable", "regressions", "errors", "cache_hits")}
        print(json.dumps(compact, separators=(",", ":")))
        return 0 if res["regressions"] == 0 else 1
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
        return 0 if res["regressions"] == 0 else 1

    console.print(
        f"[bold]AI Judge complete:[/bold] judged={res['judged']} · acceptable={res['acceptable']} · "
        f"regressions={res['regressions']} · errors={res['errors']} · cache_hits={res['cache_hits']}"
    )
    if res["judged"] == 0 and res.get("reason"):
        console.print(f"[dim]{res['reason']}[/dim]")
    return 0 if res["regressions"] == 0 else 1


def cmd_split(args: Any) -> int:
    """Inspect or enable Verified Workflow Split (`quantserve split [--apply|--disable|--workflow wf_...]`)."""
    from datetime import datetime, timezone
    from quantserve.shadow.config import WorkflowSplitRule, normalize_v1_url

    cfg_path = Path(args.config) if getattr(args, "config", None) else DEFAULT_CONFIG_PATH
    cfg = load_shadow_config(cfg_path)
    db_path = getattr(args, "db", None) or cfg.db_path
    vol = getattr(args, "monthly_volume", None) or cfg.monthly_request_volume
    ws_cfg = cfg.workflow_split

    is_demo = bool(getattr(args, "demo", False))
    wants_mutation = bool(
        getattr(args, "apply", False)
        or getattr(args, "disable", False)
        or getattr(args, "workflow", None)
    )
    # QA-60: Never write --demo workflow rules into a real project's quantserve.yaml
    if is_demo and wants_mutation:
        print(
            "Error: Refusing to save --demo workflow rules into quantserve.yaml; --demo is preview-only.",
            file=os.sys.stderr,
        )
        return 1

    if getattr(args, "min_samples", None) is not None:
        ws_cfg.min_samples = max(1, int(args.min_samples))
    elif is_demo:
        # Demo bundle has 4-5 captures per workflow; real traffic uses default min_samples (20).
        ws_cfg.min_samples = 4
    if getattr(args, "min_parity", None) is not None:
        ws_cfg.min_parity_pct = max(50.0, min(100.0, float(args.min_parity)))
    if getattr(args, "shadow_rate", None) is not None:
        ws_cfg.shadow_sample_rate = max(0.0, min(1.0, float(args.shadow_rate)))

    def _save_with_backup() -> None:
        if cfg_path.is_file():
            shutil.copy2(cfg_path, cfg_path.with_suffix(cfg_path.suffix + ".bak"))
        save_shadow_config(cfg, cfg_path)

    store = CaptureStore(db_path)
    try:
        if is_demo and store.get_summary()["total_captures"] == 0:
            load_demo_dataset(store)
        ws_cfg.revoke_rules_for_changed_candidates(cfg.candidates, cfg.candidates)
        cand_arg = getattr(args, "candidate", None)
        if cand_arg:
            eff_cand_lbl = cand_arg
        else:
            from quantserve.shadow.store import SELF_BASELINE_LABEL

            db_labels = store.list_candidate_labels()
            non_base = [lbl for lbl in db_labels if lbl != SELF_BASELINE_LABEL]
            eff_cand_lbl = non_base[0] if non_base else (db_labels[0] if db_labels else (cfg.candidates[0].label if cfg.candidates else None))
        cfg_cand_pre = next((c for c in cfg.candidates if eff_cand_lbl and c.label == eff_cand_lbl), None)
        breakdown = store.get_workflow_breakdown(
            candidate_label=cand_arg,
            monthly_volume=vol,
            split_config=ws_cfg,
            candidate_model=cfg_cand_pre.model if cfg_cand_pre else None,
            candidate_url=cfg_cand_pre.base_url if cfg_cand_pre else None,
        )
        target_cand = breakdown.get("active_candidate") or (cfg.candidates[0].label if cfg.candidates else None)
        target_cand_obj = next((c for c in cfg.candidates if c.label == target_cand), None)
        target_model = target_cand_obj.model if target_cand_obj else ""
        target_url = normalize_v1_url(target_cand_obj.base_url) if target_cand_obj else ""
        applied = False
        now_iso = datetime.now(timezone.utc).isoformat()
        force_flag = bool(getattr(args, "force", False))

        if getattr(args, "disable", False) and not getattr(args, "workflow", None):
            ws_cfg.enabled = False
            for r in ws_cfg.rules.values():
                r.enabled = False
            _save_with_backup()
            applied = True
        elif getattr(args, "workflow", None):
            wf_id = str(args.workflow).strip()
            wf_match = next((w for w in breakdown["workflows"] if w["workflow_id"] == wf_id), None)
            if getattr(args, "disable", False):
                if wf_id not in ws_cfg.rules and wf_match is None:
                    print(f"Error: Workflow '{wf_id}' not found.", file=os.sys.stderr)
                    return 1
                if wf_id in ws_cfg.rules:
                    ws_cfg.rules[wf_id].enabled = False
                    ws_cfg.rules[wf_id].auto_reverted_at = None
                    ws_cfg.rules[wf_id].auto_revert_reason = None
            else:
                if not target_cand:
                    print("Error: No candidate available to offload workflow to.", file=os.sys.stderr)
                    return 1
                # QA-60: Reject unknown workflow IDs and enforce Studio's eligibility gate unless --force
                if wf_match is None:
                    print(
                        f"Error: Workflow '{wf_id}' not found in capture database. Run `quantserve split` to list known workflow IDs.",
                        file=os.sys.stderr,
                    )
                    return 1
                if not wf_match["eligible"] and not force_flag:
                    reason = (
                        wf_match.get("ineligible_reason")
                        or f"status={wf_match['status']}, parity={wf_match['parity_pct']}% ({wf_match['matched']}/{wf_match['compared']})"
                    )
                    print(
                        f"Error: Refusing to offload ineligible workflow '{wf_id}' ({reason}). Pass --force to override.",
                        file=os.sys.stderr,
                    )
                    return 1
                ws_cfg.rules[wf_id] = WorkflowSplitRule(
                    workflow_id=wf_id,
                    name=wf_match["name"],
                    candidate_label=target_cand,
                    candidate_model=target_model,
                    candidate_url=target_url,
                    enabled=True,
                    verified_parity_pct=float(wf_match["parity_pct"]),
                    verified_samples=int(wf_match["compared"]),
                    enabled_at=now_iso,
                    auto_reverted_at=None,
                    auto_revert_reason=None,
                )
            ws_cfg.enabled = any(r.enabled for r in ws_cfg.rules.values())
            _save_with_backup()
            applied = True
        elif getattr(args, "apply", False):
            if not target_cand:
                print("Error: No candidate available to offload workflows to.", file=os.sys.stderr)
                return 1
            for wf in breakdown["workflows"]:
                if wf["eligible"] or wf["status"] == "offloaded":
                    ws_cfg.rules[wf["workflow_id"]] = WorkflowSplitRule(
                        workflow_id=wf["workflow_id"],
                        name=wf["name"],
                        candidate_label=target_cand,
                        candidate_model=target_model,
                        candidate_url=target_url,
                        enabled=True,
                        verified_parity_pct=float(wf["parity_pct"]),
                        verified_samples=int(wf["compared"]),
                        enabled_at=now_iso,
                        auto_reverted_at=None,
                        auto_revert_reason=None,
                    )
            ws_cfg.enabled = any(r.enabled for r in ws_cfg.rules.values())
            _save_with_backup()
            applied = True

        if applied:
            breakdown = store.get_workflow_breakdown(
                candidate_label=target_cand,
                monthly_volume=vol,
                split_config=ws_cfg,
                candidate_model=target_model or None,
                candidate_url=target_url or None,
            )
    finally:
        store.close()

    if getattr(args, "agent", False):
        compact = {
            "candidate": breakdown["active_candidate"],
            "enabled": breakdown["enabled"],
            "applied": applied,
            "ready_count": breakdown["ready_count"],
            "offloaded_count": breakdown["offloaded_count"],
            "reverted_count": breakdown["reverted_count"],
            "ready_traffic_pct": breakdown["ready_traffic_pct"],
            "offloaded_traffic_pct": breakdown["offloaded_traffic_pct"],
            "ready_monthly_savings_usd": breakdown["ready_monthly_savings_usd"],
            "offloaded_monthly_savings_usd": breakdown["offloaded_monthly_savings_usd"],
            "shadow_sample_rate": breakdown["shadow_sample_rate"],
            "workflows": [
                {
                    "id": w["workflow_id"],
                    "name": w["name"],
                    "status": w["status"],
                    "parity_pct": w["parity_pct"],
                    "matched": w["matched"],
                    "compared": w["compared"],
                    "share_pct": w["traffic_share_pct"],
                    "savings_usd": w["est_monthly_savings_usd"],
                }
                for w in breakdown["workflows"]
            ],
        }
        print(json.dumps(compact, separators=(",", ":")))
        return 0

    if getattr(args, "json", False):
        print(json.dumps({"applied": applied, **breakdown}, indent=2))
        return 0

    if not breakdown["workflows"]:
        console.print("[dim]No captured workflows yet. Send live traffic or run `quantserve split --demo`.[/dim]")
        return 0

    tbl = Table(
        title=(
            f"QuantServe Verified Workflow Split ({breakdown['active_candidate'] or 'No candidate'} · "
            f"strict JSON + graded text · shadow verify {int(round(breakdown['shadow_sample_rate'] * 100))}% · auto-revert ON)"
        )
    )
    tbl.add_column("Workflow ID", style="bold cyan")
    tbl.add_column("Workflow")
    tbl.add_column("Parity", justify="right")
    tbl.add_column("Traffic", justify="right")
    tbl.add_column("Est. Savings", justify="right", style="green")
    tbl.add_column("Status")
    status_styles = {
        "offloaded": "[bold green]⚡ OFFLOADED[/bold green]",
        "ready": "[bold cyan]✓ READY TO OFFLOAD[/bold cyan]",
        "auto_reverted": "[bold yellow]⚠ AUTO-REVERTED[/bold yellow]",
        "needs_grading": "[yellow]Needs AI Judge / Review[/yellow]",
        "generic_prompt": "[dim]Generic prompt (blocked)[/dim]",
        "keep_on_primary": "[dim]Keep on Primary[/dim]",
        "low_sample": "[dim]Low sample[/dim]",
    }
    for w in breakdown["workflows"]:
        tbl.add_row(
            w["workflow_id"],
            w["name"],
            f"{w['parity_pct']:.1f}% ({w['matched']}/{w['compared']})",
            f"{w['traffic_share_pct']:.1f}%",
            f"${w['est_monthly_savings_usd']:.2f}/mo",
            status_styles.get(w["status"], w["status"]),
        )
    console.print(tbl)
    if breakdown["offloaded_count"] > 0:
        console.print(
            f"[bold green]⚡ Active:[/bold green] {breakdown['offloaded_count']} workflow(s) offloaded "
            f"({breakdown['offloaded_traffic_pct']}% traffic · saves ${breakdown['offloaded_monthly_savings_usd']:.2f}/mo). "
            f"Unseen prompt shapes stay on Primary."
        )
    elif breakdown["ready_count"] > 0:
        console.print(
            f"[bold cyan]Next step:[/bold cyan] Run [bold]quantserve split --apply[/bold] to safely offload "
            f"{breakdown['ready_count']} verified 100%-parity workflow(s) and save ${breakdown['ready_monthly_savings_usd']:.2f}/mo."
        )
    return 0


def cmd_task(args: Any) -> int:
    """List agent sessions or mark task-level pass/fail outcomes (`quantserve task mark|list`)."""
    cfg = load_shadow_config(getattr(args, "config", None))
    store = CaptureStore(getattr(args, "db", None) or cfg.db_path)
    try:
        action = getattr(args, "task_action", "list")
        if action == "mark":
            outcome = None if args.outcome == "clear" else args.outcome
            updated = store.set_session_outcome(args.session_id, outcome, getattr(args, "note", None))
            if not updated:
                print(f"Error: Session '{args.session_id}' not found. Run `quantserve task list` to see sessions.", file=os.sys.stderr)
                return 1
            if getattr(args, "json", False):
                print(json.dumps({"ok": True, "session_id": args.session_id, "outcome": outcome}))
                return 0
            console.print(f"[bold green]Marked session {args.session_id}[/bold green] → {args.outcome}")
            return 0

        sessions = store.list_sessions(limit=int(getattr(args, "limit", 30)), route=getattr(args, "route", None))
        summary = store.get_session_summary()
    finally:
        store.close()

    if getattr(args, "agent", False):
        print(json.dumps({"summary": summary, "sessions": sessions[:15]}, separators=(",", ":")))
        return 0
    if getattr(args, "json", False):
        print(json.dumps({"summary": summary, "sessions": sessions}, indent=2))
        return 0

    if not sessions:
        console.print("[dim]No agent sessions recorded yet.[/dim]")
        return 0

    tbl = Table(title="QuantServe Agent Sessions (mark with `quantserve task mark <session_id> pass|fail`)")
    tbl.add_column("Session ID", style="bold cyan")
    tbl.add_column("Route")
    tbl.add_column("Model")
    tbl.add_column("Turns", justify="right")
    tbl.add_column("Tools", justify="right")
    tbl.add_column("Outcome")
    tbl.add_column("First Prompt")
    for s in sessions:
        tbl.add_row(
            s["session_id"],
            s["route"],
            s["model"],
            str(s["turns"]),
            str(s["tool_calls"]),
            s["outcome"] or "unreviewed",
            (s["first_prompt"] or "")[:55],
        )
    console.print(tbl)
    return 0


# =============================================================================
# v1 Foundation Commands (Hardware, Plan, Bench, Compare, Gate, Analyze)
# =============================================================================

def cmd_hardware(args: Any) -> int:
    if args.list:
        keys = list_gpu_keys()
        if args.json:
            print(json.dumps({"gpus": keys}, indent=2))
            return 0
        console.print(Panel(", ".join(keys), title=f"QuantServe GPU Catalog ({len(keys)} presets)"))
        return 0

    spec = probe_hardware(preset=args.gpu, gpu_count=args.count)
    if args.json:
        print(spec.model_dump_json(indent=2))
        return 0

    table = Table(title="QuantServe Hardware Profile", show_header=False, box=None)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Device", f"{spec.name} (x{spec.gpu_count})")
    table.add_row("Source", spec.source)
    table.add_row("Architecture", f"{spec.arch} (CC {spec.compute_capability})")
    table.add_row("VRAM", f"{spec.total_vram_gb:.2f} GB ({spec.vram_gb:.2f} GB/GPU)")
    table.add_row("Memory Bandwidth", f"{spec.memory_bandwidth_gbs:.1f} GB/s")
    table.add_row("Peak FP16 / FP8", f"{spec.fp16_tflops:.1f} / {spec.fp8_tflops:.1f} TFLOP/s")
    table.add_row("Ridge Point", f"{spec.ridge_point_flops_per_byte:.1f} FLOPs/Byte")
    table.add_row("Native FP8 / BF16", f"{'Yes' if spec.supports_fp8 else 'No'} / {'Yes' if spec.supports_bf16 else 'No'}")
    if spec.hourly_rate_usd > 0:
        table.add_row("Ref Hourly Rate", f"${spec.hourly_rate_usd * spec.gpu_count:.2f}/hr")
    console.print(Panel(table, border_style="cyan"))
    return 0


def cmd_plan(args: Any) -> int:
    hardware = probe_hardware(preset=args.gpu, gpu_count=args.gpu_count)
    model = resolve_model_spec(
        model_id=args.model,
        config_path=args.model_config,
        allow_network=not args.offline,
    )
    plan = build_plan(
        model=model,
        hardware=hardware,
        context_len=args.context,
        target_concurrency=args.concurrency,
        gpu_memory_utilization=args.gpu_memory_utilization,
        preferred_quant=args.quant,
    )

    if args.export_output:
        out_path = Path(args.export_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = args.export_format
        if fmt == "vllm":
            content = export_vllm_yaml(model.model_id, plan.recommended)
        elif fmt == "docker":
            content = export_docker_compose(model.model_id, plan.recommended)
        elif fmt == "k8s":
            content = export_kubernetes_manifest(model.model_id, plan.recommended)
        elif fmt == "sglang":
            content = export_sglang_command(model.model_id, plan.recommended) + "\n"
        elif fmt == "llamacpp":
            content = (plan.llamacpp_command or export_llamacpp_command(model.model_id, plan.recommended)) + "\n"
        elif fmt == "ollama":
            content = export_ollama_modelfile(model.model_id, plan.recommended)
        else:
            content = plan.model_dump_json(indent=2) + "\n"
        out_path.write_text(content, encoding="utf-8")

    if args.json:
        print(plan.model_dump_json(indent=2))
        return 0

    rec = plan.recommended
    status = "[bold green]FITS[/bold green]" if rec.fits_hardware else "[bold red]DOES NOT FIT[/bold red]"
    info = Table(show_header=False, box=None)
    info.add_column("Key", style="bold cyan")
    info.add_column("Val")
    info.add_row("Model", f"{model.model_id} ({model.params_billion:.2f}B, {model.num_layers}L, KV heads={model.num_kv_heads}, source={model.source})")
    info.add_row("Hardware", f"{hardware.name} x{hardware.gpu_count} ({hardware.total_vram_gb:.1f} GB VRAM)")
    info.add_row("Status", status)
    info.add_row("Recommended", f"quant={rec.quantization} · kv={rec.kv_cache_dtype} · TP={rec.tensor_parallel_size} · max_seqs={rec.max_num_seqs} · ctx={rec.max_model_len}")
    info.add_row(
        "VRAM Breakdown",
        f"Weights {rec.weight_vram_gb:.2f} GB + KV {rec.kv_cache_vram_gb:.2f} GB + Overhead {rec.activation_overhead_gb:.2f} GB = "
        f"[bold]{rec.total_estimated_vram_gb:.2f} GB[/bold] (headroom: {rec.vram_headroom_gb:+.2f} GB)",
    )
    console.print(Panel(info, title="QuantServe Analytical Plan (Estimate — Verify Live)", border_style="cyan" if rec.fits_hardware else "red"))
    if rec.fits_hardware:
        console.print(f"[bold]vLLM command:[/bold]\n  {plan.vllm_command}\n")
        console.print(f"[bold]SGLang command:[/bold]\n  {plan.sglang_command}\n")
        if plan.llamacpp_command:
            console.print(f"[bold]llama.cpp command:[/bold]\n  {plan.llamacpp_command}\n")
        if plan.ollama_command:
            console.print(f"[bold]Ollama command:[/bold]\n  {plan.ollama_command}\n")
    else:
        if plan.fit_suggestions:
            bullets = "\n".join(f"• {s}" for s in plan.fit_suggestions)
            console.print(Panel(bullets, title="What WOULD Fit on This Hardware", border_style="yellow"))
        if plan.llamacpp_command:
            console.print(f"[bold]llama.cpp partial-offload command:[/bold]\n  {plan.llamacpp_command}\n")
        if plan.ollama_command:
            console.print(f"[bold]Ollama command (uses automatic partial GPU offload):[/bold]\n  {plan.ollama_command}\n")
    if args.export_output:
        console.print(f"[green]Exported {args.export_format} artifact to {args.export_output}[/green]")
    return 0


def cmd_bench(args: Any) -> int:
    from quantserve.probes.registry import SAFE_DEFAULT_PROBES, resolve_probe_names

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("QUANTSERVE_API_KEY")
    allow_code_exec = bool(getattr(args, "allow_code_exec", False))
    if args.probes is None:
        probe_list: List[str] = ["all"] if allow_code_exec else list(SAFE_DEFAULT_PROBES)
    else:
        probe_list = list(args.probes)
        resolved = resolve_probe_names(probe_list)
        if "coding_canary" in resolved and not allow_code_exec:
            raise ValueError(
                "The 'coding_canary' probe executes LLM-generated Python in a sandboxed subprocess. "
                "Re-run with --allow-code-exec to opt in, or omit coding_canary."
            )

    report = asyncio.run(
        run_benchmark(
            base_url=args.url,
            model=args.model,
            api_key=api_key,
            label=args.label,
            profile=args.profile,
            trace_file=args.trace,
            num_requests=args.requests,
            warmup_requests=args.warmup,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            slo_ttft_ms=args.slo_ttft,
            slo_tpot_ms=args.slo_tpot,
            hourly_rate_usd=args.hourly_rate,
            quantization=args.quant,
            kv_cache_dtype=args.kv_cache,
            probes=probe_list,
            custom_probe_dataset=args.dataset,
            probe_tier=args.probe_tier,
            collect_local_gpu=not args.no_gpu_telemetry,
            collect_prometheus=not args.no_prometheus,
            timeout_s=args.timeout,
        )
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0 if report.serving.failed_requests == 0 else 2

    srv = report.serving
    tel = report.telemetry
    table = Table(title=f"QuantServe Live Benchmark — {report.label}", show_header=False, box=None)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Measured Value")
    table.add_row("Endpoint / Engine", f"{report.base_url} ({report.engine})")
    table.add_row("Model / Profile", f"{report.model} · profile={report.profile} · C={report.concurrency}")
    table.add_row("Requests (OK / Fail)", f"{srv.successful_requests} / {srv.failed_requests} (warmup excluded: {srv.warmup_requests_excluded})")
    table.add_row("TTFT (P50 / P95 / P99)", f"{srv.ttft_p50_ms} / {srv.ttft_p95_ms} / {srv.ttft_p99_ms} ms")
    table.add_row("TPOT (P50 / P95 / P99)", f"{srv.tpot_p50_ms} / {srv.tpot_p95_ms} / {srv.tpot_p99_ms} ms")
    table.add_row("Throughput", f"{srv.output_tokens_per_s:.1f} out tok/s · {srv.request_throughput_rps:.2f} req/s")
    table.add_row(
        "SLO Goodput",
        f"{srv.slo_goodput_rps:.2f} req/s ({srv.slo_compliance_pct:.1f}% · targets: TTFT≤{srv.slo_ttft_ms:.0f}ms, TPOT≤{srv.slo_tpot_ms:.0f}ms)",
    )
    if srv.cost_per_1m_output_tokens_usd is not None:
        table.add_row("Cost / 1M Output Tok", f"${srv.cost_per_1m_output_tokens_usd:.4f}")
    if tel.peak_vram_gb is not None:
        table.add_row("Peak GPU VRAM", f"{tel.peak_vram_gb:.2f} GB")
    if tel.kv_cache_usage_peak_pct is not None:
        table.add_row("Server KV Cache Peak", f"{tel.kv_cache_usage_peak_pct:.1f}%")
    console.print(Panel(table, border_style="green" if srv.failed_requests == 0 else "yellow"))
    if (
        srv.successful_requests > 0
        and srv.slo_compliance_pct < 50.0
        and args.slo_ttft is None
        and args.slo_tpot is None
    ):
        console.print(
            "[dim]Tip: Default SLO targets are tuned for datacenter GPUs. "
            "For local GPUs, pass e.g. --slo-ttft 5000 --slo-tpot 100.[/dim]"
        )

    if report.quality is not None:
        q_table = Table(title=f"Quantization Canary Quality ({report.quality.overall_pass_rate * 100:.1f}% overall)")
        q_table.add_column("Probe", style="bold")
        q_table.add_column("Passed")
        q_table.add_column("Pass Rate")
        for name, suite in report.quality.suites.items():
            pct = suite.pass_rate * 100.0
            style = "green" if pct >= 90 else ("yellow" if pct >= 70 else "red")
            q_table.add_row(name, f"{suite.passed_cases}/{suite.total_cases}", f"[{style}]{pct:.1f}%[/{style}]")
        console.print(q_table)

    if args.output:
        console.print(f"[green]Saved measured report to {args.output}[/green]")
    return 0 if srv.failed_requests == 0 else 2


def cmd_compare(args: Any) -> int:
    baseline = load_bench_report(args.baseline)
    candidates = [load_bench_report(p) for p in args.candidates]
    comp = compare_reports(baseline, candidates)

    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_report(comp, raw_reports=[baseline, *candidates]), encoding="utf-8")

    md = render_compare_markdown(comp)
    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    if args.json:
        print(comp.model_dump_json(indent=2))
        return 0

    console.print(md)
    return 0


def cmd_gate(args: Any) -> int:
    baseline = load_bench_report(args.baseline)
    candidate = load_bench_report(args.candidate)
    policy = load_gate_policy(args.policy)

    updates = {}
    if args.max_ttft_increase is not None:
        updates["max_ttft_p95_increase_pct"] = args.max_ttft_increase
    if args.max_tpot_increase is not None:
        updates["max_tpot_p95_increase_pct"] = args.max_tpot_increase
    if args.max_quality_drop is not None:
        updates["max_overall_quality_drop_pp"] = args.max_quality_drop
    if args.max_error_rate is not None:
        updates["max_error_rate_pct"] = args.max_error_rate
    if updates:
        policy = policy.model_copy(update=updates)

    result = evaluate_gate(baseline, candidate, policy=policy)
    md = render_gate_markdown(result)

    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0 if result.passed else 1

    console.print(md)
    return 0 if result.passed else 1


def cmd_analyze(args: Any) -> int:
    records = TraceParser.parse_file(args.trace_file)
    fp = WorkloadFingerprinter.analyze(records)
    drift = None
    if args.compare_baseline:
        base_records = TraceParser.parse_file(args.compare_baseline)
        drift = WorkloadDriftDetector.compare(base_records, records)

    if args.json:
        payload: dict[str, Any] = {"fingerprint": fp.to_dict()}
        if drift is not None:
            payload["drift"] = drift.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    table = Table(title="QuantServe Workload Fingerprint", show_header=False, box=None)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    for k, v in fp.to_dict().items():
        table.add_row(k, str(v))
    console.print(Panel(table, border_style="cyan"))

    if drift is not None:
        style = "red" if drift.drift_detected else "green"
        console.print(Panel(drift.details, title=f"Workload Drift ({drift.severity})", border_style=style))
    return 0
