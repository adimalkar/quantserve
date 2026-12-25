"""Tests for CLI startup ergonomics: smart browser auto-open (QA-66) and friendly port-in-use error (QA-67)."""
from __future__ import annotations

from argparse import Namespace
import socket
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from aiohttp import web

from quantserve.cli.commands import (
    _open_browser_when_idle,
    cmd_ui,
    should_auto_open_browser,
)
from quantserve.shadow.config import ShadowConfig, load_shadow_config, save_shadow_config
from quantserve.shadow.proxy import STATE_KEY, create_shadow_app
from quantserve.shadow.store import CaptureStore


def test_qa66_should_auto_open_browser_guards():
    """QA-66: Only auto-open in an interactive local desktop terminal, never in CI, SSH, headless, non-TTY, or when disabled."""
    cfg = ShadowConfig()
    desktop_env = {"DISPLAY": ":0"}

    # Normal interactive desktop TTY -> opens
    assert should_auto_open_browser(
        cfg, False, env=desktop_env, stdin_isatty=True, stdout_isatty=True, platform="linux"
    ) is True
    assert should_auto_open_browser(
        cfg, False, env={}, stdin_isatty=True, stdout_isatty=True, platform="darwin"
    ) is True

    # --no-open flag disables
    assert should_auto_open_browser(
        cfg, True, env=desktop_env, stdin_isatty=True, stdout_isatty=True, platform="linux"
    ) is False

    # open_browser: false in quantserve.yaml disables
    cfg_off = ShadowConfig(open_browser=False)
    assert should_auto_open_browser(
        cfg_off, False, env=desktop_env, stdin_isatty=True, stdout_isatty=True, platform="linux"
    ) is False

    # Non-TTY (background / nohup / script / service) disables
    assert should_auto_open_browser(
        cfg, False, env=desktop_env, stdin_isatty=False, stdout_isatty=True, platform="linux"
    ) is False
    assert should_auto_open_browser(
        cfg, False, env=desktop_env, stdin_isatty=True, stdout_isatty=False, platform="linux"
    ) is False

    # CI environments disable
    for ci_key in ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "JENKINS_URL", "BUILDKITE"):
        assert should_auto_open_browser(
            cfg, False, env={**desktop_env, ci_key: "true"}, stdin_isatty=True, stdout_isatty=True, platform="linux"
        ) is False
    # Explicit CI=false still allows local desktop open
    assert should_auto_open_browser(
        cfg, False, env={**desktop_env, "CI": "false"}, stdin_isatty=True, stdout_isatty=True, platform="linux"
    ) is True

    # SSH sessions disable even if DISPLAY is forwarded or set
    for ssh_key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        assert should_auto_open_browser(
            cfg, False, env={**desktop_env, ssh_key: "1.2.3.4 12345 5.6.7.8 22"}, stdin_isatty=True, stdout_isatty=True, platform="linux"
        ) is False

    # Headless Linux without DISPLAY / WAYLAND_DISPLAY disables
    assert should_auto_open_browser(
        cfg, False, env={}, stdin_isatty=True, stdout_isatty=True, platform="linux"
    ) is False
    # Wayland desktop allows
    assert should_auto_open_browser(
        cfg, False, env={"WAYLAND_DISPLAY": "wayland-0"}, stdin_isatty=True, stdout_isatty=True, platform="linux"
    ) is True


def test_qa66_open_browser_yaml_roundtrip(tmp_path: Path):
    """QA-66: open_browser persists cleanly in quantserve.yaml."""
    cfg_path = tmp_path / "quantserve.yaml"
    save_shadow_config(ShadowConfig(open_browser=False), cfg_path)
    loaded = load_shadow_config(cfg_path)
    assert loaded.open_browser is False


@pytest.mark.asyncio
async def test_qa66_reconnecting_studio_tab_suppresses_duplicate_browser_tab(tmp_path: Path):
    """QA-66: If an already-open Studio tab reconnects (via /api/events or /api/summary), do NOT open another tab."""
    store = CaptureStore(tmp_path / "sse.db")
    app = create_shadow_app(ShadowConfig(db_path=str(tmp_path / "sse.db")), store)
    state = app[STATE_KEY]
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    try:
        # Case 1: Existing Studio tab polls /api/summary while _open_browser_when_idle is waiting -> 0 tabs opened
        opened_urls: list[str] = []
        stop_ev = threading.Event()
        result_box: list[bool] = []

        t = threading.Thread(
            target=lambda: result_box.append(
                _open_browser_when_idle(url, state, stop_ev, wait_s=1.0, poll_s=0.05, open_fn=opened_urls.append)
            )
        )
        t.start()
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{url}/api/summary")
            assert resp.status_code == 200
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert result_box == [False]
        assert opened_urls == []

        # Case 2: Fresh state with no connected tab -> opens exactly 1 tab after wait_s
        state._ui_client_seen = False
        opened_urls2: list[str] = []
        assert _open_browser_when_idle(
            url, state, threading.Event(), wait_s=0.1, poll_s=0.02, open_fn=opened_urls2.append
        ) is True
        assert opened_urls2 == [url]

        # Case 3: Server stops before wait expires -> never opens a tab
        state._ui_client_seen = False
        stopped = threading.Event()
        stopped.set()
        opened_urls3: list[str] = []
        assert _open_browser_when_idle(
            url, state, stopped, wait_s=0.5, poll_s=0.02, open_fn=opened_urls3.append
        ) is False
        assert opened_urls3 == []
    finally:
        await runner.cleanup()
        store.close()


def test_qa67_port_in_use_prints_clean_one_line_error_no_traceback(tmp_path: Path, capsys):
    """QA-67: Starting QuantServe on an already-bound port exits 1 with a single clean message and no Python traceback."""
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]

    cfg_path = tmp_path / "quantserve.yaml"
    db_path = tmp_path / "busy.db"
    save_shadow_config(ShadowConfig(db_path=str(db_path)), cfg_path)

    try:
        # 1. Direct cmd_ui call returns exit code 1 with friendly one-line error and zero browser launch
        with patch("quantserve.cli.commands.webbrowser.open") as mock_open:
            rc = cmd_ui(
                Namespace(
                    config=str(cfg_path),
                    host="127.0.0.1",
                    port=busy_port,
                    db=str(db_path),
                    demo=False,
                    no_open=False,
                )
            )
            mock_open.assert_not_called()
        assert rc == 1
        captured = capsys.readouterr()
        err_lines = [ln for ln in captured.err.strip().splitlines() if ln.strip()]
        assert len(err_lines) == 1
        assert f"Port {busy_port} is already in use." in err_lines[0]
        assert f"http://127.0.0.1:{busy_port}" in err_lines[0]
        assert "--port" in err_lines[0]
        assert "Traceback" not in captured.err

        # 2. Subprocess CLI invocation verifies real exit code 1 and no traceback end-to-end
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "quantserve.cli.main",
                "--host",
                "127.0.0.1",
                "--port",
                str(busy_port),
                "--config",
                str(cfg_path),
                "--db",
                str(db_path),
                "--no-open",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        assert f"Port {busy_port} is already in use." in proc.stderr
    finally:
        blocker.close()
