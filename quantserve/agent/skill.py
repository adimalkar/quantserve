"""Installer for the progressive-disclosure QuantServe SKILL.md across coding agents."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

SKILL_SOURCE = Path(__file__).resolve().parent / "SKILL.md"

TARGET_PATHS: Dict[str, Path] = {
    "claude": Path(".claude/skills/quantserve/SKILL.md"),
    "cursor": Path(".cursor/skills/quantserve/SKILL.md"),
    "gemini": Path(".gemini/skills/quantserve/SKILL.md"),
    "codex": Path(".codex/skills/quantserve/SKILL.md"),
    "opencode": Path(".opencode/skills/quantserve/SKILL.md"),
    "global-claude": Path.home() / ".claude/skills/quantserve/SKILL.md",
    "global-gemini": Path.home() / ".gemini/skills/quantserve/SKILL.md",
    "global-opencode": Path.home() / ".config/opencode/skills/quantserve/SKILL.md",
    "hermes": Path.home() / ".hermes/skills/quantserve/SKILL.md",
}


def install_skill(target: str = "claude", dest_root: Path | None = None) -> Path:
    """Install QuantServe's compact SKILL.md for Claude Code, Cursor, Gemini/Antigravity, or Codex."""
    key = target.strip().lower()
    if key not in TARGET_PATHS:
        valid = ", ".join(sorted(TARGET_PATHS))
        raise ValueError(f"Unknown skill target '{target}'. Valid targets: {valid}")
    rel_or_abs = TARGET_PATHS[key]
    dest = rel_or_abs if rel_or_abs.is_absolute() else ((dest_root or Path.cwd()) / rel_or_abs)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(SKILL_SOURCE.read_text(encoding="utf-8"), encoding="utf-8")
    return dest
