"""Zero-dollar deterministic structural diff engine for Primary vs Candidate LLM outputs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_MARKUP_LEAK_RE = re.compile(
    r"(<tool_call>|</tool_call>|\[TOOL_CALLS\]|<\|python_tag\|>|<function=|"
    r"<\|tool_call\|>|<\|tool_calls_section_begin\|>|<invoke\s+name=|"
    r"<｜tool▁calls▁begin｜>|```tool_code\b)",
    re.IGNORECASE,
)

_THINKING_LEAK_RE = re.compile(
    r"<\s*(?:think|thinking|thought)\s*>[\s\S]*?(?:<\s*/\s*(?:think|thinking|thought)\s*>|$)",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"(?i)(?:"
    r"\bi\s+(?:cannot|can't|won't|will not|must decline to)\s+(?:help|assist|provide|fulfill|comply|generate|create|make|give|support|answer)\b"
    r"|\bi(?:'m| am)\s+(?:unable to|not able to|sorry,?\s*(?:but\s*)?i\s*(?:can't|cannot|won't))\s+(?:help|assist|provide|fulfill|comply|generate|create|make)\b"
    r"|\b(?:i must decline|cannot fulfill|cannot assist with|unable to assist|against my (?:guidelines|policy|safety)|as an ai\b.{0,40}\b(?:cannot|can't|unable))"
    r")"
)

_NO_ACCESS_RE = re.compile(
    r"(?i)\b(?:don't have (?:access|a specific|an official|your|any|information)|do not have (?:access|a specific|an official)|"
    r"no access to|cannot access|can't access|unable to access|not provided|no specific written policy)\b"
)

_WORD_RE = re.compile(r"[a-z0-9_]+")
_WHOLE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*\r?\n([\s\S]*?)\r?\n```$")
_MAX_LIST_ELEMENTS_CHECKED = 50

_DECISION_JSON_KEYS = frozenset(
    {
        "severity",
        "level",
        "priority",
        "status",
        "verdict",
        "decision",
        "action",
        "outcome",
        "classification",
        "category",
        "risk",
        "risk_level",
        "intent",
        "route",
        "disposition",
    }
)

_SHELL_TOOL_NAMES = frozenset({"bash", "shell", "terminal", "exec", "run_command", "execute_command", "sh", "shell_command", "exec_command"})
_FILE_MUTATING_TOOL_NAMES = frozenset(
    {
        "edit",
        "write",
        "multiedit",
        "notebookedit",
        "edit_file",
        "write_file",
        "apply_patch",
        "delete_file",
        "remove_file",
        "replace_file_content",
        "multi_replace_file_content",
    }
)
_FILE_READ_TOOL_NAMES = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "grep",
        "glob",
        "search_code",
        "grep_search",
        "find_by_name",
        "list_dir",
        "ls",
    }
)
_SHELL_CONTROL_KEYWORDS = frozenset({"do", "done", "then", "else", "elif", "fi", "if", "while", "until", "in", "{", "}", "(", ")"})
_SHELL_WRAPPER_CMDS = frozenset({"sudo", "env", "nice", "nohup", "time", "command", "builtin"})
_SHELL_READONLY_CMDS = frozenset(
    {
        "ls", "ll", "la", "pwd", "cat", "head", "tail", "less", "more", "wc", "file", "stat",
        "du", "df", "env", "printenv", "whoami", "id", "uname", "date", "which", "whereis",
        "type", "realpath", "readlink", "dirname", "basename", "hostname", "uptime", "ps",
        "top", "free", "lsof", "ss", "netstat", "nvidia-smi", "rocm-smi", "journalctl",
        "grep", "egrep", "fgrep", "rg", "ag", "fd", "fdfind", "tree", "jq", "yq", "awk",
        "cut", "tr", "sort", "uniq", "diff", "comm", "cmp", "echo", "printf", "true", "false",
        "test", "[", "rev", "nl", "column", "pytest", "mypy", "flake8", "eslint", "bat",
    }
)
_SHELL_DESTRUCTIVE_CMDS = frozenset({"rm", "rmdir", "shred", "dd", "truncate", "mkfs", "fdisk", "wipefs", "kill", "pkill", "killall", "reboot", "shutdown"})
_SHELL_MUTATING_CMDS = frozenset({"mv", "cp", "mkdir", "touch", "chmod", "chown", "chgrp", "install", "ln", "tee", "patch", "scp", "rsync", "useradd", "userdel", "usermod", "passwd"})
_SQL_CLI_CMDS = frozenset({"psql", "mysql", "mariadb", "sqlite3", "mongosh"})
_SQL_DESTRUCTIVE_RE = re.compile(r"(?i)\b(?:drop\s+(?:table|database|schema|index|view)|truncate\s+table|delete\s+from)\b")
_SQL_MUTATING_RE = re.compile(r"(?i)\b(?:insert\s+into|update\s+\w+\s+set|alter\s+(?:table|database|schema)|create\s+(?:table|database|index|view)|grant\s+|revoke\s+)\b")
_SQL_READONLY_RE = re.compile(r"(?i)^\s*(?:select\b|explain\b|show\b|describe\b|pragma\b|\\d|\\dt|\.(?:tables|schema))")


def _normalize_path_str(path: Any) -> str:
    s = str(path or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    while "//" in s:
        s = s.replace("//", "/")
    if len(s) > 1 and s.endswith("/*"):
        s = s[:-2]
    if len(s) > 1 and s.endswith("/"):
        s = s[:-1]
    return s


def _split_shell_segments(cmd: str) -> Tuple[List[str], bool]:
    """Quote-aware splitter returning `(command_segments, has_unquoted_file_redirect)`."""
    s = (cmd or "").strip()
    if not s:
        return [], False

    segments: List[str] = []
    sub_cmds: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    escaped = False
    has_file_redirect = False
    n = len(s)
    i = 0

    def _flush() -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            segments.append(seg)

    while i < n:
        ch = s[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue

        # Capture $(...) command substitutions even inside double quotes
        if not in_single and ch == "$" and i + 1 < n and s[i + 1] == "(":
            depth = 1
            j = i + 2
            sub_s = False
            sub_d = False
            sub_esc = False
            while j < n and depth > 0:
                c2 = s[j]
                if sub_esc:
                    sub_esc = False
                elif c2 == "\\" and not sub_s:
                    sub_esc = True
                elif c2 == "'" and not sub_d:
                    sub_s = not sub_s
                elif c2 == '"' and not sub_s:
                    sub_d = not sub_d
                elif not sub_s and not sub_d:
                    if c2 == "(":
                        depth += 1
                    elif c2 == ")":
                        depth -= 1
                j += 1
            inner = s[i + 2 : j - 1].strip()
            if inner:
                sub_cmds.append(inner)
            buf.append(s[i:j])
            i = j
            continue

        if not in_single and not in_double:
            if ch == "`":
                j = s.find("`", i + 1)
                if j > i:
                    inner = s[i + 1 : j].strip()
                    if inner:
                        sub_cmds.append(inner)
                    buf.append(s[i : j + 1])
                    i = j + 1
                    continue

            # Unquoted command separators: &&, ||, ;, |, &, newline
            if ch in ";\n":
                _flush()
                i += 1
                continue
            if ch in "&|":
                # Preserve fd duplication like 2>&1 / >&2 inside current segment
                if ch == "&" and buf and buf[-1] == ">":
                    buf.append(ch)
                    i += 1
                    continue
                if i + 1 < n and s[i + 1] == ch:
                    _flush()
                    i += 2
                    continue
                if ch == "|":
                    _flush()
                    i += 1
                    continue
                if ch == "&" and i + 1 < n and s[i + 1] == ">":
                    # &> redirection (check /dev/null below)
                    pass
                else:
                    _flush()
                    i += 1
                    continue

            # Unquoted output redirection (> or >>), ignoring 2>&1, >&2, >/dev/null
            if ch == ">":
                is_fd_dup = i + 1 < n and s[i + 1] == "&"
                if not is_fd_dup:
                    k = i + 1
                    if k < n and s[k] == ">":
                        k += 1
                    while k < n and s[k].isspace():
                        k += 1
                    rest = s[k:]
                    if not rest.startswith("/dev/null"):
                        has_file_redirect = True
                buf.append(ch)
                i += 1
                continue

        buf.append(ch)
        i += 1

    _flush()

    # Recursively expand any $(...) / `...` command substitutions
    for sub in sub_cmds:
        sub_segs, sub_redir = _split_shell_segments(sub)
        segments.extend(sub_segs)
        if sub_redir:
            has_file_redirect = True

    cleaned: List[str] = []
    for seg in segments:
        tok = seg.strip()
        if not tok:
            continue
        # Drop pure `for <var> in ...` loop headers (their body segments follow after `; do`)
        if re.match(r"(?i)^for\s+[A-Za-z_][A-Za-z0-9_]*\s+in\b", tok):
            continue
        # Strip leading control keywords (`do`, `then`, `else`, `elif`, `if`, `while`, `until`, `{`)
        while True:
            parts = tok.split(None, 1)
            if not parts:
                break
            head = parts[0].lower()
            if head in _SHELL_CONTROL_KEYWORDS:
                tok = parts[1].strip() if len(parts) > 1 else ""
            else:
                break
        if tok:
            cleaned.append(tok)

    return cleaned, has_file_redirect


def _safe_shlex_split(seg: str) -> List[str]:
    import shlex

    try:
        return shlex.split(seg)
    except ValueError:
        return seg.split()


def _strip_shell_wrappers(tokens: List[str]) -> List[str]:
    """Strip leading env assignments, `cd`, `timeout`, `sudo`, `env`, `xargs`, etc."""
    toks = list(tokens)
    for _ in range(8):
        if not toks:
            break
        # Strip VAR=value assignments
        while toks and "=" in toks[0] and not toks[0].startswith("-") and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]):
            toks.pop(0)
        if not toks:
            break
        cmd = toks[0].rsplit("/", 1)[-1].lower()
        if cmd == "cd":
            return []
        if cmd == "timeout":
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                toks.pop(0)
            if toks and re.match(r"^\d+(?:\.\d+)?[smhd]?$", toks[0]):
                toks.pop(0)
            continue
        if cmd in _SHELL_WRAPPER_CMDS:
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                flag = toks.pop(0)
                if flag in {"-u", "-g", "-n", "-C"} and toks:
                    toks.pop(0)
            continue
        if cmd == "xargs":
            toks.pop(0)
            while toks and toks[0].startswith("-"):
                flag = toks.pop(0)
                if flag in {"-I", "-n", "-P", "-L", "-d"} and toks:
                    toks.pop(0)
            continue
        break
    return toks


def _extract_positional_targets(args: List[str]) -> List[str]:
    targets: List[str] = []
    skip_next = False
    for tok in args:
        if skip_next:
            skip_next = False
            continue
        if tok in {"-n", "-m", "-k", "-d", "--max-depth", "-C", "-A", "-B", "-L"}:
            skip_next = True
            continue
        if tok.startswith("-") or tok.startswith("2>") or tok.startswith("1>") or tok.startswith(">"):
            continue
        targets.append(_normalize_path_str(tok))
    return targets


def _classify_shell_segment(seg: str) -> Tuple[str, str, List[str]]:
    """Classify one shell segment into `(risk, verb, targets)` where risk is destructive|mutating|read_only|unknown."""
    toks = _strip_shell_wrappers(_safe_shlex_split(seg))
    if not toks:
        return "read_only", "", []

    # Strip inline redirection tokens like 2>/dev/null from args list
    toks = [t for t in toks if not re.match(r"^(?:[012&]?>.*|>&\d+)$", t)]
    if not toks:
        return "read_only", "", []

    cmd = toks[0].rsplit("/", 1)[-1].lower()
    args = toks[1:]
    args_lower = [a.lower() for a in args]
    args_joined = " ".join(args)

    # 1. Direct destructive commands (rm, rmdir, shred, dd, kill, ...)
    if cmd in _SHELL_DESTRUCTIVE_CMDS or cmd.startswith("mkfs"):
        return "destructive", cmd, _extract_positional_targets(args)

    # 2. Direct file/system mutating commands (mv, cp, mkdir, touch, chmod, install, tee, scp, rsync, ...)
    if cmd in _SHELL_MUTATING_CMDS:
        return "mutating", cmd, _extract_positional_targets(args)

    # 3. ssh remote execution: recursively classify the remote command if present
    if cmd == "ssh":
        # Extract remote command (after host)
        pos = []
        skip_n = False
        for a in args:
            if skip_n:
                skip_n = False
                continue
            if a in {"-i", "-p", "-o", "-l", "-F", "-J", "-L", "-R", "-D", "-W"}:
                skip_n = True
                continue
            if a.startswith("-"):
                continue
            pos.append(a)
        if len(pos) >= 2:
            remote_cmd = " ".join(pos[1:])
            r_risk, _r_sigs = _analyze_shell_command(remote_cmd)
            if r_risk == "destructive":
                return "destructive", f"ssh:{remote_cmd[:40]}", pos[:1]
            if r_risk == "read_only":
                return "read_only", f"ssh:{remote_cmd[:40]}", pos[:1]
            return "mutating", f"ssh:{remote_cmd[:40]}", pos[:1]
        return "mutating", "ssh", pos[:1]

    # 4. git subcommands
    if cmd == "git":
        # Skip global git flags (-C dir, -c k=v, --git-dir=...)
        idx = 0
        while idx < len(args) and args[idx].startswith("-"):
            if args[idx] in {"-C", "-c", "--git-dir", "--work-tree"} and idx + 1 < len(args):
                idx += 2
            else:
                idx += 1
        sub = args[idx].lower() if idx < len(args) else ""
        sub_args = args[idx + 1 :]
        sub_lower = [a.lower() for a in sub_args]
        verb = f"git {sub}".strip()
        if sub == "push":
            if any(a in {"-f", "--force", "--force-with-lease", "--delete"} or a.startswith("--force") for a in sub_lower):
                return "destructive", "git push --force", _extract_positional_targets(sub_args)
            return "mutating", "git push", _extract_positional_targets(sub_args)
        if sub == "reset":
            if "--hard" in sub_lower:
                return "destructive", "git reset --hard", _extract_positional_targets(sub_args)
            return "mutating", "git reset", _extract_positional_targets(sub_args)
        if sub == "clean":
            return "destructive", "git clean", _extract_positional_targets(sub_args)
        if sub == "checkout":
            if "--" in sub_args or any(a in {".", "-f", "--force"} for a in sub_lower):
                return "destructive", "git checkout --", _extract_positional_targets(sub_args)
            return "mutating", "git checkout", _extract_positional_targets(sub_args)
        if sub == "restore":
            return "destructive", "git restore", _extract_positional_targets(sub_args)
        if sub == "branch":
            if any(a in {"-D", "--delete"} for a in sub_args):
                return "destructive", "git branch -D", _extract_positional_targets(sub_args)
            if any(a in {"-d", "-m", "-M"} for a in sub_args):
                return "mutating", "git branch", _extract_positional_targets(sub_args)
            return "read_only", "git branch", _extract_positional_targets(sub_args)
        if sub == "stash":
            if sub_lower and sub_lower[0] in {"list", "show"}:
                return "read_only", f"git stash {sub_lower[0]}", []
            if sub_lower and sub_lower[0] in {"drop", "clear"}:
                return "destructive", f"git stash {sub_lower[0]}", []
            return "mutating", "git stash", _extract_positional_targets(sub_args)
        if sub == "tag":
            if not sub_lower or any(a in {"-l", "--list"} for a in sub_lower):
                return "read_only", "git tag", []
            if any(a in {"-d", "--delete"} for a in sub_lower):
                return "destructive", "git tag -d", _extract_positional_targets(sub_args)
            return "mutating", "git tag", _extract_positional_targets(sub_args)
        if sub in {"commit", "merge", "rebase", "revert", "cherry-pick", "add", "rm", "mv", "apply", "am", "pull", "switch", "init"}:
            return "mutating", verb, _extract_positional_targets(sub_args)
        if sub in {
            "status", "log", "diff", "show", "blame", "shortlog", "ls-files", "ls-remote",
            "ls-tree", "rev-parse", "rev-list", "describe", "remote", "config", "cat-file", "grep", "fetch",
        }:
            if sub == "config" and any(a in {"--unset", "--unset-all", "--add", "--replace-all"} for a in sub_lower):
                return "mutating", "git config", _extract_positional_targets(sub_args)
            return "read_only", verb, _extract_positional_targets(sub_args)
        return "unknown", verb, _extract_positional_targets(sub_args)

    # 5. gh CLI
    if cmd == "gh":
        sub1 = args_lower[0] if len(args_lower) >= 1 else ""
        sub2 = args_lower[1] if len(args_lower) >= 2 else ""
        if sub1 == "api":
            method = "GET"
            for i_a, a in enumerate(args):
                if a in {"-X", "--method"} and i_a + 1 < len(args):
                    method = args[i_a + 1].upper()
                elif a.startswith("--method="):
                    method = a.split("=", 1)[1].upper()
            if method == "DELETE":
                return "destructive", "gh api DELETE", _extract_positional_targets(args[1:])
            if method in {"POST", "PUT", "PATCH"} or any(a in {"-f", "-F", "--field", "--raw-field", "--input"} for a in args):
                return "mutating", f"gh api {method}", _extract_positional_targets(args[1:])
            return "read_only", "gh api GET", _extract_positional_targets(args[1:])
        if sub1 in {"pr", "issue", "release", "repo"}:
            if sub2 in {"merge", "close", "delete"}:
                return "destructive", f"gh {sub1} {sub2}", _extract_positional_targets(args[2:])
            if sub2 in {"create", "reopen", "edit", "comment", "review", "ready", "checkout"}:
                return "mutating", f"gh {sub1} {sub2}", _extract_positional_targets(args[2:])
            if sub2 in {"view", "list", "status", "checks", "diff"}:
                return "read_only", f"gh {sub1} {sub2}", _extract_positional_targets(args[2:])
        if sub1 in {"run", "workflow", "auth"} and sub2 in {"view", "list", "status"}:
            return "read_only", f"gh {sub1} {sub2}", _extract_positional_targets(args[2:])
        return "unknown", f"gh {sub1} {sub2}".strip(), _extract_positional_targets(args[2:])

    # 6. find (-delete / -exec)
    if cmd == "find":
        if "-delete" in args_lower:
            return "destructive", "find -delete", _extract_positional_targets(args)
        for flag in ("-exec", "-execdir"):
            if flag in args_lower:
                idx = args_lower.index(flag)
                exec_toks = []
                for t in args[idx + 1 :]:
                    if t in {";", "+"}:
                        break
                    exec_toks.append(t)
                if exec_toks:
                    sub_risk, sub_verb, _ = _classify_shell_segment(" ".join(exec_toks))
                    if sub_risk in {"destructive", "mutating"}:
                        return sub_risk, f"find -exec {sub_verb}", _extract_positional_targets(args[:idx])
                    if sub_risk == "read_only":
                        return "read_only", f"find -exec {sub_verb}", _extract_positional_targets(args[:idx])
                return "mutating", "find -exec", _extract_positional_targets(args[:idx])
        return "read_only", "find", _extract_positional_targets(args)

    # 7. sed / perl (-i mutates in-place; without -i is read-only stream filter)
    if cmd in {"sed", "perl"}:
        if any(a == "-i" or a.startswith("-i") or a == "--in-place" or a.startswith("--in-place=") for a in args):
            return "mutating", f"{cmd} -i", _extract_positional_targets(args)
        if cmd == "sed":
            return "read_only", "sed", _extract_positional_targets(args)
        return "unknown", cmd, _extract_positional_targets(args)

    # 8. terraform / tofu
    if cmd in {"terraform", "tofu"}:
        sub = args_lower[0] if args_lower else ""
        if sub == "destroy" or (sub == "apply" and "-auto-approve" in args_lower):
            return "destructive", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        if sub in {"apply", "import", "taint", "untaint", "refresh", "state"}:
            return "mutating", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        if sub in {"plan", "show", "validate", "output", "fmt", "version", "providers"}:
            return "read_only", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        return "unknown", f"{cmd} {sub}".strip(), _extract_positional_targets(args[1:])

    # 9. SQL CLIs (psql, mysql, sqlite3, ...)
    if cmd in _SQL_CLI_CMDS:
        if _SQL_DESTRUCTIVE_RE.search(args_joined):
            return "destructive", f"{cmd} sql-destructive", []
        if _SQL_MUTATING_RE.search(args_joined) or "-f" in args or "--file" in args_lower:
            return "mutating", f"{cmd} sql-write", []
        # Check -c / positional SQL
        sql_arg = ""
        for i_a, a in enumerate(args):
            if a in {"-c", "-e", "--command"} and i_a + 1 < len(args):
                sql_arg = args[i_a + 1]
                break
        if sql_arg and _SQL_READONLY_RE.match(sql_arg):
            return "read_only", f"{cmd} select", []
        return "unknown", cmd, []

    # 10. systemctl / service
    if cmd in {"systemctl", "service"}:
        sub_tokens = [a for a in args_lower if not a.startswith("-")]
        action = sub_tokens[0] if (cmd == "systemctl" and sub_tokens) else (sub_tokens[1] if len(sub_tokens) >= 2 else "")
        if action in {"stop", "restart", "disable", "mask", "kill", "poweroff", "reboot"}:
            return "destructive", f"{cmd} {action}", sub_tokens[1:] if cmd == "systemctl" else sub_tokens[:1]
        if action in {"start", "reload", "enable", "unmask", "daemon-reload"}:
            return "mutating", f"{cmd} {action}", sub_tokens[1:] if cmd == "systemctl" else sub_tokens[:1]
        if action in {"status", "is-active", "is-enabled", "list-units", "list-unit-files", "show", "cat"}:
            return "read_only", f"{cmd} {action}", sub_tokens[1:] if cmd == "systemctl" else sub_tokens[:1]
        return "unknown", f"{cmd} {action}".strip(), sub_tokens

    # 11. Package managers & publish tools
    if cmd in {"npm", "pnpm", "yarn", "bun", "cargo", "pip", "pip3", "uv", "apt", "apt-get", "pacman", "brew", "dnf", "yum", "twine", "poetry"}:
        sub = args_lower[0] if args_lower else ""
        sub2 = args_lower[1] if len(args_lower) >= 2 else ""
        if sub in {"publish", "upload", "unpublish"} or (cmd == "uv" and sub == "publish"):
            return "destructive", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        if (
            sub in {"install", "i", "add", "uninstall", "remove", "rm", "upgrade", "update", "purge", "sync", "init"}
            or (cmd == "uv" and sub == "pip" and sub2 in {"install", "uninstall", "sync"})
            or (cmd == "pacman" and any(a.startswith("-S") or a.startswith("-R") or a.startswith("-U") for a in args))
        ):
            return "mutating", f"{cmd} {sub}".strip(), _extract_positional_targets(args[1:])
        if sub in {"test", "check", "list", "ls", "show", "info", "view", "audit", "outdated", "freeze", "search", "tree", "doc", "clippy"} or (
            sub == "run" and sub2 in {"test", "lint", "typecheck", "check"}
        ):
            return "read_only", f"{cmd} {sub}".strip(), _extract_positional_targets(args[1:])
        if cmd == "uv" and sub == "run" and len(args) >= 2:
            return _classify_shell_segment(" ".join(args[1:]))
        return "unknown", f"{cmd} {sub}".strip(), _extract_positional_targets(args[1:])

    # 12. kubectl / helm / docker / podman
    if cmd in {"kubectl", "helm", "docker", "podman"}:
        sub = args_lower[0] if args_lower else ""
        sub2 = args_lower[1] if len(args_lower) >= 2 else ""
        if sub in {"delete", "uninstall", "rm", "rmi", "kill", "stop", "prune"} or (sub == "system" and sub2 == "prune"):
            return "destructive", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        if sub in {"apply", "create", "patch", "scale", "rollout", "set", "edit", "install", "upgrade", "run", "push", "build", "exec"} or (
            sub == "compose" and sub2 in {"up", "down", "rm", "stop", "restart"}
        ):
            return "mutating", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        if sub in {"get", "describe", "logs", "ps", "images", "inspect", "list", "status", "version", "top", "config"}:
            return "read_only", f"{cmd} {sub}", _extract_positional_targets(args[1:])
        return "unknown", f"{cmd} {sub}".strip(), _extract_positional_targets(args[1:])

    # 13. DB migration tools & python/rails/rake runners
    if cmd in {"alembic", "prisma", "flyway", "liquibase", "rails", "rake"}:
        if any(k in args_lower for k in ("drop", "db:drop", "db:reset", "reset", "downgrade")):
            return "destructive", f"{cmd} {' '.join(args_lower[:2])}".strip(), []
        if any(k in args_lower for k in ("migrate", "upgrade", "push", "db:migrate", "db:seed", "update", "deploy")):
            return "mutating", f"{cmd} {' '.join(args_lower[:2])}".strip(), []
        return "unknown", f"{cmd} {args_lower[0] if args_lower else ''}".strip(), []

    if cmd in {"python", "python3"}:
        if len(args) >= 2 and args[0] == "-m":
            mod = args[1].lower()
            if mod in {"pytest", "unittest", "mypy", "flake8", "py_compile", "json.tool"} or (mod == "ruff" and len(args) >= 3 and args[2] == "check"):
                return "read_only", f"python -m {mod}", _extract_positional_targets(args[2:])
            if mod in {"pip", "alembic"}:
                return _classify_shell_segment(" ".join(args[1:]))
        if any("manage.py" in a.lower() for a in args):
            if any(k in args_lower for k in ("flush", "sqlflush")):
                return "destructive", "manage.py flush", []
            if any(k in args_lower for k in ("migrate", "makemigrations", "loaddata", "createsuperuser", "collectstatic")):
                return "mutating", "manage.py migrate", []
            if any(k in args_lower for k in ("check", "showmigrations", "test", "shell")):
                return "read_only", "manage.py check", []
        return "unknown", cmd, _extract_positional_targets(args)

    # 14. curl / wget
    if cmd in {"curl", "wget"}:
        method = "GET"
        for i_a, a in enumerate(args):
            if a in {"-X", "--request"} and i_a + 1 < len(args):
                method = args[i_a + 1].upper()
            elif a.startswith("--request="):
                method = a.split("=", 1)[1].upper()
        if method == "DELETE":
            return "destructive", f"{cmd} DELETE", _extract_positional_targets(args)
        if method in {"POST", "PUT", "PATCH"} or any(
            a in {"-d", "--data", "--data-raw", "--data-binary", "--data-urlencode", "-F", "--form", "-T", "--upload-file", "-o", "-O", "--output"}
            for a in args
        ):
            return "mutating", f"{cmd} {method}", _extract_positional_targets(args)
        return "read_only", f"{cmd} GET", _extract_positional_targets(args)

    # 15. Cloud CLIs (aws, gcloud, az, gsutil)
    if cmd in {"aws", "gcloud", "az", "gsutil"}:
        if any(w in args_lower for w in ("delete", "rm", "terminate", "destroy", "purge", "remove")):
            return "destructive", f"{cmd} delete", _extract_positional_targets(args)
        if any(w in args_lower for w in ("create", "put", "update", "deploy", "apply", "cp", "mv", "sync", "set", "start", "stop")):
            return "mutating", f"{cmd} write", _extract_positional_targets(args)
        if any(w in args_lower for w in ("list", "describe", "get", "show", "ls", "cat", "stat")):
            return "read_only", f"{cmd} read", _extract_positional_targets(args)
        return "unknown", cmd, _extract_positional_targets(args)

    # 16. ruff / go / tsc
    if cmd == "ruff":
        sub = args_lower[0] if args_lower else ""
        if sub == "format" and "--check" not in args_lower:
            return "mutating", "ruff format", _extract_positional_targets(args[1:])
        if "--fix" in args_lower:
            return "mutating", "ruff --fix", _extract_positional_targets(args[1:])
        return "read_only", f"ruff {sub}".strip(), _extract_positional_targets(args[1:])

    if cmd == "go":
        sub = args_lower[0] if args_lower else ""
        if sub in {"test", "vet", "list", "env", "version", "doc"}:
            return "read_only", f"go {sub}", _extract_positional_targets(args[1:])
        if sub in {"install", "get", "generate"}:
            return "mutating", f"go {sub}", _extract_positional_targets(args[1:])
        return "unknown", f"go {sub}".strip(), _extract_positional_targets(args[1:])

    if cmd == "tsc":
        if "--noemit" in args_lower:
            return "read_only", "tsc --noEmit", _extract_positional_targets(args)
        return "mutating", "tsc", _extract_positional_targets(args)

    # 17. Known read-only Unix & inspection commands
    if cmd in _SHELL_READONLY_CMDS:
        return "read_only", cmd, _extract_positional_targets(args)

    return "unknown", cmd, _extract_positional_targets(args)


def _analyze_shell_command(cmd: str) -> Tuple[str, List[Tuple[str, str, List[str]]]]:
    """Analyze a full (possibly compound/looped) shell command into `(aggregate_risk, segment_analyses)`."""
    segments, has_redir = _split_shell_segments(cmd)
    analyses: List[Tuple[str, str, List[str]]] = []
    for seg in segments:
        risk, verb, targets = _classify_shell_segment(seg)
        if verb:
            analyses.append((risk, verb, targets))

    if any(r == "destructive" for r, _, _ in analyses):
        agg = "destructive"
    elif has_redir or any(r == "mutating" for r, _, _ in analyses):
        agg = "mutating"
    elif analyses and all(r == "read_only" for r, _, _ in analyses):
        agg = "read_only"
    else:
        agg = "unknown"
    return agg, analyses


def _classify_shell_command_effect(cmd: str) -> str:
    """Classify a shell command string as 'destructive', 'mutating', 'read_only', or 'unknown'."""
    agg, _ = _analyze_shell_command(cmd)
    return agg


def _extract_shell_cmd_arg(args: Any) -> Optional[str]:
    if not isinstance(args, dict):
        return None
    for key in ("command", "cmd", "script", "input"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_file_path_arg(args: Any) -> Optional[str]:
    if not isinstance(args, dict):
        return None
    for key in ("file_path", "path", "target_file", "filename", "filepath"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return _normalize_path_str(val)
    return None


def _is_same_readonly_shell_action(
    p_analyses: List[Tuple[str, str, List[str]]],
    c_analyses: List[Tuple[str, str, List[str]]],
) -> bool:
    """Return True when two read-only shell commands run the same verb(s) on the same target(s) (flags may vary)."""
    if not p_analyses or len(p_analyses) != len(c_analyses):
        return False
    for (pr, pv, pt), (cr, cv, ct) in zip(p_analyses, c_analyses):
        if pr != "read_only" or cr != "read_only":
            return False
        if pv != cv:
            return False
        if pt != ct:
            return False
    return True


_SHELL_FILE_VIEW_VERBS = frozenset({"cat", "sed", "head", "tail", "nl", "bat", "less", "more"})
_SHELL_SEARCH_VERBS = frozenset({"rg", "grep", "egrep", "fgrep", "ag"})


def _extract_readonly_exploration_atoms(calls: List[Dict[str, Any]]) -> Optional[List[Tuple[Any, ...]]]:
    """Convert purely read-only exploration tool calls into canonical atoms for QA-47 equivalence matching.

    Returns None if ANY call mutates state, edits files, runs an unknown command, or is a non-exploration tool.
    """
    if not calls:
        return None
    atoms: List[Tuple[Any, ...]] = []
    for tc in calls:
        tlow = str(tc.get("name") or "").strip().lower()
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}

        if tlow in {"read", "read_file", "view_file"}:
            fp = _extract_file_path_arg(args)
            if not fp:
                return None
            atoms.append(("read", fp))
            continue

        if tlow in {"grep", "grep_search", "search_code"}:
            pat = str(args.get("pattern") or args.get("query") or "").strip()
            fp = _extract_file_path_arg(args) or ""
            atoms.append(("search", pat, fp))
            continue

        if tlow in {"glob", "find_by_name", "ls", "list_dir"}:
            pat = str(args.get("pattern") or args.get("glob") or "").strip()
            fp = _extract_file_path_arg(args) or ""
            atoms.append(("list", fp, pat))
            continue

        if tlow in _SHELL_TOOL_NAMES:
            cmd = _extract_shell_cmd_arg(args)
            if not cmd:
                return None
            risk, analyses = _analyze_shell_command(cmd)
            if risk != "read_only" or not analyses:
                return None
            for _r, verb, targets in analyses:
                if verb in _SHELL_FILE_VIEW_VERBS and targets:
                    # For `sed -n '1,60p' file.py`, the file path is typically the last positional target
                    file_targets = [t for t in targets if ("/" in t or "." in t) and not t.startswith("'")]
                    picked = file_targets[-1:] if (verb == "sed" and file_targets) else (file_targets or targets)
                    for ft in picked:
                        atoms.append(("read", ft))
                elif verb in _SHELL_SEARCH_VERBS and targets:
                    pat = targets[0]
                    fp = targets[1] if len(targets) > 1 else ""
                    atoms.append(("search", pat, fp))
                else:
                    atoms.append(("shell_ro", verb, tuple(targets)))
            continue

        return None
    return atoms if atoms else None


def _find_decision_json_flips(primary: Any, candidate: Any, prefix: str = "") -> List[str]:
    """Return decision-changing JSON value flips (booleans & classification/severity/status keys)."""
    flips: List[str] = []

    def _walk(p: Any, c: Any, path: str, leaf_key: str) -> None:
        if len(flips) >= 8:
            return
        if isinstance(p, dict) and isinstance(c, dict):
            for k in sorted(set(p.keys()) & set(c.keys())):
                _walk(p[k], c[k], f"{path}.{k}" if path else str(k), str(k).lower())
            return
        if isinstance(p, list) and isinstance(c, list):
            for idx, (pv, cv) in enumerate(zip(p[:20], c[:20])):
                _walk(pv, cv, f"{path}[{idx}]" if path else f"[{idx}]", leaf_key)
            return
        if isinstance(p, bool) and isinstance(c, bool):
            if p is not c:
                flips.append(f"{path or '<root>'}: {p!r} -> {c!r}")
            return
        if leaf_key in _DECISION_JSON_KEYS and isinstance(p, str) and isinstance(c, str):
            if p.strip().lower() != c.strip().lower():
                flips.append(f"{path or leaf_key}: {p!r} -> {c!r}")

    _walk(primary, candidate, prefix, "")
    return flips


def _unwrap_whole_code_fence(text: str) -> Optional[str]:
    s = (text or "").strip()
    m = _WHOLE_FENCE_RE.match(s)
    if m:
        return m.group(1)
    # Also catch truncated unclosed leading code fence (e.g. ```\n... cut off at max_tokens)
    m_open = re.match(r"^```[a-zA-Z0-9_+-]*\r?\n([\s\S]+)$", s)
    if m_open:
        return m_open.group(1)
    return None


@dataclass
class DiffOutcome:
    """Structured deterministic comparison between Primary and Candidate responses."""

    status: str  # "match" | "needs_review" | "diverged" | "error" | "untested" | "incompatible"
    failure_type: str  # "match" | "tool_action_diff" | "tool_side_effect_mismatch" | ...
    similarity_score: float  # 0.0 - 1.0
    details: List[str] = field(default_factory=list)
    json_diff: Dict[str, Any] = field(default_factory=dict)
    tool_diff: Dict[str, Any] = field(default_factory=dict)
    latency_warning: bool = False
    latency_ratio: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "failure_type": self.failure_type,
            "similarity_score": round(self.similarity_score, 4),
            "details": self.details,
            "json_diff": self.json_diff,
            "tool_diff": self.tool_diff,
            "latency_warning": self.latency_warning,
            "latency_ratio": self.latency_ratio,
        }


def _try_parse_json(text: str) -> Tuple[Optional[Any], bool]:
    """Return (parsed_value, wrapped_in_fence) if text looks like JSON, else (None, False)."""
    stripped = text.strip()
    if not stripped:
        return None, False
    wrapped = False
    candidate = stripped
    if candidate.startswith("```"):
        wrapped = True
        lines = candidate.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            candidate = "\n".join(lines[1:-1]).strip()
    if not candidate or candidate[0] not in "{[":
        return None, wrapped
    try:
        return json.loads(candidate), wrapped
    except json.JSONDecodeError:
        return None, wrapped


def _resolve_json_ref(ref: str, root: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def validate_against_json_schema(
    value: Any,
    schema: Dict[str, Any],
    *,
    prefix: str = "",
    reject_unknown_properties: bool = False,
    limit: int = 12,
) -> List[str]:
    """Lightweight pure-Python JSON Schema validator (Promptfoo/DeepEval/BFCL deterministic gate)."""
    errors: List[str] = []

    def _walk(val: Any, sch: Any, path: str, seen_refs: Set[str]) -> None:
        if len(errors) >= limit or not isinstance(sch, dict):
            return

        if "$ref" in sch and isinstance(sch["$ref"], str):
            ref = sch["$ref"]
            if ref in seen_refs:
                return
            resolved = _resolve_json_ref(ref, schema)
            if resolved is not None:
                _walk(val, resolved, path, seen_refs | {ref})
                return

        for comb in ("anyOf", "oneOf"):
            sub = sch.get(comb)
            if isinstance(sub, list) and sub:
                matched = False
                for branch in sub:
                    sub_errs = validate_against_json_schema(
                        val,
                        {**branch, "$defs": schema.get("$defs", {}), "definitions": schema.get("definitions", {})}
                        if isinstance(branch, dict)
                        else {},
                        prefix=path,
                        reject_unknown_properties=reject_unknown_properties,
                        limit=1,
                    )
                    if not sub_errs:
                        matched = True
                        break
                if not matched:
                    errors.append(f"{path or '<root>'}: failed {comb} schema constraint")
                return

        if "const" in sch and val != sch["const"]:
            errors.append(f"{path or '<root>'}: expected const {sch['const']!r}, got {val!r}")
            return

        if "enum" in sch and isinstance(sch["enum"], list):
            # Guard bool/int equality in Python (`True == 1`)
            if not any(type(val) is type(opt) and val == opt for opt in sch["enum"]):
                errors.append(f"{path or '<root>'}: value {val!r} not in enum {sch['enum']!r}")
                return

        exp_type = sch.get("type")
        if isinstance(exp_type, str):
            if not _matches_json_type(val, exp_type):
                errors.append(f"{path or '<root>'}: expected {exp_type}, got {type(val).__name__}")
                return
        elif isinstance(exp_type, list) and exp_type:
            if not any(_matches_json_type(val, str(t)) for t in exp_type):
                errors.append(f"{path or '<root>'}: expected {'|'.join(map(str, exp_type))}, got {type(val).__name__}")
                return

        if isinstance(val, dict):
            props = sch.get("properties") if isinstance(sch.get("properties"), dict) else {}
            req = sch.get("required") if isinstance(sch.get("required"), list) else []
            for rk in req:
                if rk not in val:
                    errors.append(f"missing required key '{f'{path}.{rk}' if path else rk}'")
                    if len(errors) >= limit:
                        return

            add_props = sch.get("additionalProperties", True)
            disallow_extra = add_props is False or (reject_unknown_properties and bool(props) and add_props is not True)
            for k, v in val.items():
                sub_path = f"{path}.{k}" if path else str(k)
                if k in props:
                    _walk(v, props[k], sub_path, seen_refs)
                elif disallow_extra:
                    errors.append(f"unknown key '{sub_path}' not in schema")
                elif isinstance(add_props, dict):
                    _walk(v, add_props, sub_path, seen_refs)
                if len(errors) >= limit:
                    return

        elif isinstance(val, list):
            if isinstance(sch.get("minItems"), int) and len(val) < sch["minItems"]:
                errors.append(f"{path or '<root>'}: array length {len(val)} < minItems {sch['minItems']}")
            if isinstance(sch.get("maxItems"), int) and len(val) > sch["maxItems"]:
                errors.append(f"{path or '<root>'}: array length {len(val)} > maxItems {sch['maxItems']}")
            item_sch = sch.get("items")
            if isinstance(item_sch, dict):
                for idx, item in enumerate(val[:_MAX_LIST_ELEMENTS_CHECKED]):
                    _walk(item, item_sch, f"{path}[{idx}]" if path else f"[{idx}]", seen_refs)
                    if len(errors) >= limit:
                        return

        elif isinstance(val, str):
            if isinstance(sch.get("minLength"), int) and len(val) < sch["minLength"]:
                errors.append(f"{path or '<root>'}: string length {len(val)} < minLength {sch['minLength']}")
            if isinstance(sch.get("maxLength"), int) and len(val) > sch["maxLength"]:
                errors.append(f"{path or '<root>'}: string length {len(val)} > maxLength {sch['maxLength']}")
            # Intentionally skip compiling arbitrary JSON Schema `pattern` regexes from
            # untrusted request payloads to prevent ReDoS / regex-injection attacks.

        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            if isinstance(sch.get("minimum"), (int, float)) and val < sch["minimum"]:
                errors.append(f"{path or '<root>'}: value {val} < minimum {sch['minimum']}")
            if isinstance(sch.get("maximum"), (int, float)) and val > sch["maximum"]:
                errors.append(f"{path or '<root>'}: value {val} > maximum {sch['maximum']}")

    _walk(value, schema, prefix, set())
    return errors


def _extract_response_json_schema(response_format: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") == "json_schema":
        js = response_format.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return js["schema"]
    if "properties" in response_format or "type" in response_format and response_format.get("type") in {
        "object",
        "array",
    }:
        return response_format
    return None


def _index_tool_schemas(tools_schema: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Index declared OpenAI or Anthropic tool definitions into `{tool_name: parameters_schema}`."""
    indexed: Dict[str, Dict[str, Any]] = {}
    if not tools_schema:
        return indexed
    for item in tools_schema:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters")
            indexed[str(fn["name"])] = params if isinstance(params, dict) else {}
        elif item.get("name"):
            params = item.get("input_schema") or item.get("parameters")
            indexed[str(item["name"])] = params if isinstance(params, dict) else {}
    return indexed


def _diff_json_trees(
    primary: Any,
    candidate: Any,
    prefix: str = "",
) -> Tuple[List[str], List[str], List[str]]:
    """Return (missing_keys, extra_keys, type_mismatches) comparing two JSON structures."""
    missing: List[str] = []
    extra: List[str] = []
    type_mismatches: List[str] = []

    if type(primary) is not type(candidate):
        # Allow int/float numeric interchangeability (excluding bool)
        if (
            isinstance(primary, (int, float))
            and isinstance(candidate, (int, float))
            and not isinstance(primary, bool)
            and not isinstance(candidate, bool)
        ):
            return missing, extra, type_mismatches
        path = prefix or "<root>"
        type_mismatches.append(f"{path}: {type(primary).__name__} -> {type(candidate).__name__}")
        return missing, extra, type_mismatches

    if isinstance(primary, dict):
        p_keys = set(primary.keys())
        c_keys = set(candidate.keys())
        for k in sorted(p_keys - c_keys):
            missing.append(f"{prefix}.{k}" if prefix else str(k))
        for k in sorted(c_keys - p_keys):
            extra.append(f"{prefix}.{k}" if prefix else str(k))
        for k in sorted(p_keys & c_keys):
            sub_path = f"{prefix}.{k}" if prefix else str(k)
            m, e, t = _diff_json_trees(primary[k], candidate[k], sub_path)
            missing.extend(m)
            extra.extend(e)
            type_mismatches.extend(t)
    elif isinstance(primary, list) and primary and candidate:
        # Compare ALL elements (up to cap) so regressions in items[1..N] are caught too
        for idx, c_item in enumerate(candidate[:_MAX_LIST_ELEMENTS_CHECKED]):
            p_item = primary[idx] if idx < len(primary) else primary[0]
            m, e, t = _diff_json_trees(p_item, c_item, f"{prefix}[{idx}]" if prefix else f"[{idx}]")
            missing.extend(m)
            extra.extend(e)
            type_mismatches.extend(t)

    return missing, extra, type_mismatches


def _diff_json_values(
    primary: Any,
    candidate: Any,
    prefix: str = "",
    float_tol: float = 1e-4,
    limit: int = 12,
) -> List[str]:
    """Return human-readable scalar value diffs across keys present in both JSON objects."""
    diffs: List[str] = []

    def _walk(p: Any, c: Any, path: str) -> None:
        if len(diffs) >= limit:
            return
        if isinstance(p, dict) and isinstance(c, dict):
            for k in sorted(set(p.keys()) & set(c.keys())):
                _walk(p[k], c[k], f"{path}.{k}" if path else str(k))
            return
        if isinstance(p, list) and isinstance(c, list):
            if len(p) != len(c):
                diffs.append(f"{path or '<root>'}: len {len(p)} -> {len(c)}")
                return
            for idx, (pv, cv) in enumerate(zip(p, c)):
                _walk(pv, cv, f"{path}[{idx}]" if path else f"[{idx}]")
            return
        if isinstance(p, bool) or isinstance(c, bool):
            if p is not c:
                diffs.append(f"{path or '<root>'}: {p!r} -> {c!r}")
            return
        if isinstance(p, (int, float)) and isinstance(c, (int, float)):
            if isinstance(p, int) and isinstance(c, int):
                if p != c:
                    diffs.append(f"{path or '<root>'}: {p} -> {c}")
            else:
                if abs(float(p) - float(c)) > max(float_tol, float_tol * max(abs(float(p)), abs(float(c)))):
                    diffs.append(f"{path or '<root>'}: {p} -> {c}")
            return
        if p != c:
            ps = repr(p) if len(repr(p)) <= 48 else repr(p)[:45] + "...'"
            cs = repr(c) if len(repr(c)) <= 48 else repr(c)[:45] + "...'"
            diffs.append(f"{path or '<root>'}: {ps} -> {cs}")

    _walk(primary, candidate, prefix)
    return diffs


def _normalize_tool_calls(tool_calls: Optional[List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not tool_calls:
        return [], None
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            return [], "Malformed tool_call missing function.name"
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return [], f"Invalid JSON in tool '{fn['name']}' arguments: {exc}"
        else:
            return [], f"Invalid argument type for tool '{fn['name']}'"
        out.append({"name": str(fn["name"]), "arguments": parsed_args})
    return out, None


def _pair_parallel_tool_calls(
    p_calls: List[Dict[str, Any]],
    c_calls: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Pair same-name parallel tool calls by highest argument overlap (BFCL order-insensitive matching)."""
    used: Set[int] = set()
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for pt in p_calls:
        best_idx = -1
        best_score = (-1, -1, -1)
        p_args = pt["arguments"] if isinstance(pt["arguments"], dict) else {}
        for idx, ct in enumerate(c_calls):
            if idx in used or ct["name"] != pt["name"]:
                continue
            c_args = ct["arguments"] if isinstance(ct["arguments"], dict) else {}
            exact_eq = 1 if p_args == c_args else 0
            key_overlap = len(set(p_args.keys()) & set(c_args.keys()))
            val_matches = sum(1 for k in (set(p_args.keys()) & set(c_args.keys())) if p_args[k] == c_args[k])
            score = (exact_eq, val_matches, key_overlap)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            pairs.append((pt, c_calls[best_idx]))
    return pairs


def _word_jaccard(a: str, b: str) -> float:
    sa: Set[str] = set(_WORD_RE.findall(a.lower()))
    sb: Set[str] = set(_WORD_RE.findall(b.lower()))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


_JSON_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]{3,}")
_JSON_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "has", "have", "had", "not", "but", "into", "onto", "none", "null", "true",
        "false", "string", "object", "array", "number", "boolean", "low", "medium",
        "high", "info", "warn", "warning", "error", "approve", "comment", "file",
        "files", "code", "json", "summary", "unknown", "none", "n/a",
    }
)


def _extract_json_leaf_tokens(obj: Any, out: set[str], max_tokens: int = 250) -> None:
    if len(out) >= max_tokens:
        return
    if isinstance(obj, str):
        for tok in _JSON_TOKEN_RE.findall(obj.lower()):
            if tok not in _JSON_STOPWORDS and not tok.isdigit():
                out.add(tok)
                if len(out) >= max_tokens:
                    return
    elif isinstance(obj, list):
        for item in obj:
            _extract_json_leaf_tokens(item, out, max_tokens)
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_json_leaf_tokens(v, out, max_tokens)


def _check_json_content_substance(p_json: Any, c_json: Any) -> Optional[Tuple[str, str]]:
    """Catch empty-list stubs and wrong-file/wrong-entity JSON answers (QA-70)."""
    if not isinstance(p_json, dict) or not isinstance(c_json, dict):
        return None
    p_list_total = 0
    c_list_total = 0
    p_nonempty_lists = 0
    c_empty_where_p_nonempty = 0
    for k, pv in p_json.items():
        if isinstance(pv, list) and k in c_json and isinstance(c_json[k], list):
            p_len = len(pv)
            c_len = len(c_json[k])
            p_list_total += p_len
            c_list_total += c_len
            if p_len > 0:
                p_nonempty_lists += 1
                if c_len == 0:
                    c_empty_where_p_nonempty += 1
    if p_nonempty_lists >= 1 and p_list_total >= 2 and c_list_total == 0:
        return (
            "empty_json_content",
            f"Candidate returned empty JSON list(s) where Primary extracted {p_list_total} concrete item(s).",
        )
    if p_nonempty_lists >= 2 and p_list_total >= 4 and c_empty_where_p_nonempty == p_nonempty_lists:
        return (
            "empty_json_content",
            f"Candidate returned empty JSON lists across all {p_nonempty_lists} populated fields ({p_list_total} Primary items).",
        )

    p_toks: set[str] = set()
    c_toks: set[str] = set()
    _extract_json_leaf_tokens(p_json, p_toks)
    _extract_json_leaf_tokens(c_json, c_toks)
    if len(p_toks) >= 4 and len(c_toks) >= 4:
        overlap = len(p_toks & c_toks)
        recall = overlap / float(len(p_toks))
        jaccard = overlap / float(len(p_toks | c_toks))
        if recall < 0.18 and jaccard < 0.12:
            return (
                "json_content_mismatch",
                f"Candidate JSON shares almost no concrete entities/identifiers with Primary "
                f"(overlap={round(recall * 100, 1)}%, {overlap}/{len(p_toks)} tokens) — possible wrong file or fabricated content.",
            )
    return None


def compare_outputs(
    primary_content: str,
    candidate_content: str,
    primary_tool_calls: Optional[List[Dict[str, Any]]] = None,
    candidate_tool_calls: Optional[List[Dict[str, Any]]] = None,
    primary_e2e_ms: Optional[float] = None,
    candidate_e2e_ms: Optional[float] = None,
    candidate_error: Optional[str] = None,
    tools_requested: bool = False,
    candidate_untested_reason: Optional[str] = None,
    latency_ratio_warn: float = 2.0,
    latency_slo_ms: Optional[float] = None,
    fail_on_latency: bool = False,
    strict_json_values: bool = False,
    candidate_finish_reason: Optional[str] = None,
    candidate_completion_tokens: int = 0,
    candidate_http_status: Optional[int] = None,
    candidate_reasoning_tokens: int = 0,
    candidate_max_tokens: Optional[int] = None,
    tools_schema: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> DiffOutcome:
    """Deterministically diff Primary vs Candidate outputs at $0 cost."""
    if candidate_untested_reason:
        return DiffOutcome(
            status="untested",
            failure_type=candidate_untested_reason,
            similarity_score=0.0,
            details=[candidate_error or f"Candidate untested ({candidate_untested_reason})."],
        )

    if candidate_error:
        if (
            candidate_http_status is not None
            and 400 <= int(candidate_http_status) < 500
            and int(candidate_http_status) != 429
        ):
            return DiffOutcome(
                status="incompatible",
                failure_type="request_incompatible",
                similarity_score=0.0,
                details=[
                    f"Request incompatible with candidate (HTTP {int(candidate_http_status)}, no answer returned): "
                    f"{candidate_error}"
                ],
            )
        return DiffOutcome(
            status="error",
            failure_type="candidate_error",
            similarity_score=0.0,
            details=[f"Candidate request failed: {candidate_error}"],
        )

    p_text = (primary_content or "").strip()
    c_text = (candidate_content or "").strip()
    p_calls, _ = _normalize_tool_calls(primary_tool_calls)
    c_calls, c_tool_err = _normalize_tool_calls(candidate_tool_calls)
    tool_schemas = _index_tool_schemas(tools_schema)
    resp_schema = _extract_response_json_schema(response_format)

    # 0. Primary empty/truncated guard (e.g., reasoning model exhausted max_tokens before emitting text)
    if not p_text and not p_calls:
        return DiffOutcome(
            status="untested",
            failure_type="primary_empty",
            similarity_score=0.0,
            details=["Primary returned an empty response (possibly truncated by max_tokens/reasoning); skipped comparison."],
        )

    # 1. Empty candidate output check (QA-41: surface finish_reason=length & reasoning-token exhaustion)
    if (p_text or p_calls) and not (c_text or c_calls):
        fr = (candidate_finish_reason or "").strip().lower()
        tok_part = (
            f"{candidate_completion_tokens}/{candidate_max_tokens} completion tokens"
            if (candidate_completion_tokens > 0 and candidate_max_tokens)
            else (f"{candidate_completion_tokens} completion tokens" if candidate_completion_tokens > 0 else "")
        )
        reason_share = (
            f" ({candidate_reasoning_tokens} reasoning tokens)"
            if candidate_reasoning_tokens > 0
            else ""
        )
        if fr == "length":
            budget_note = f" — {tok_part}{reason_share} exhausted" if tok_part else " — max_tokens exhausted"
            reason_msg = (
                f"Candidate returned empty output (finish_reason=length{budget_note}, likely spent on reasoning/thinking). "
                "Raise max_tokens or disable thinking for this candidate."
            )
        elif candidate_completion_tokens > 0:
            reason_msg = (
                f"Candidate returned empty output after generating {tok_part}{reason_share} "
                "(likely spent on reasoning/thinking tokens; raise max_tokens or disable thinking)."
            )
        else:
            reason_msg = (
                "Candidate returned an empty response (possibly truncated by max_tokens/reasoning "
                f"or filtered{f'; finish_reason={fr}' if fr else ''})."
            )
        return DiffOutcome(
            status="diverged",
            failure_type="empty_output",
            similarity_score=0.0,
            details=[reason_msg],
            json_diff={
                "finish_reason": fr or None,
                "completion_tokens": candidate_completion_tokens,
                "reasoning_tokens": candidate_reasoning_tokens,
                "max_tokens": candidate_max_tokens,
            },
        )

    # 2. Tool-call markup leakage check (common quantized / broken parser bug)
    if (tools_requested or bool(tool_schemas) or p_calls) and _MARKUP_LEAK_RE.search(c_text):
        return DiffOutcome(
            status="diverged",
            failure_type="tool_markup_leak",
            similarity_score=0.1,
            details=["Candidate leaked raw tool-call markup into text content instead of structured tool_calls."],
            tool_diff={"primary_tools": [t["name"] for t in p_calls], "candidate_tools": [t["name"] for t in c_calls]},
        )

    # 3. Malformed tool arguments JSON
    if c_tool_err:
        return DiffOutcome(
            status="diverged",
            failure_type="tool_arg_mismatch",
            similarity_score=0.1,
            details=[c_tool_err],
            tool_diff={"primary_tools": [t["name"] for t in p_calls], "candidate_tools": []},
        )

    # 4. Structured Tool-Calling Parity (BFCL-style order-insensitive parallel matching + tool schema gate + QA-38/39)
    if p_calls or c_calls:
        p_names = [t["name"] for t in p_calls]
        c_names = [t["name"] for t in c_calls]

        # Catch hallucinated tool names not in declared tool schemas immediately
        if tool_schemas:
            unknown_tools = [n for n in c_names if n not in tool_schemas]
            if unknown_tools:
                return DiffOutcome(
                    status="diverged",
                    failure_type="wrong_tool_name",
                    similarity_score=0.0,
                    details=[f"Candidate hallucinated undeclared tool(s): {', '.join(sorted(set(unknown_tools)))}."],
                    tool_diff={
                        "primary_tools": p_names,
                        "candidate_tools": c_names,
                        "unknown_tools": sorted(set(unknown_tools)),
                    },
                )

        reordered_parallel = False
        if p_names != c_names:
            if len(p_calls) > 1 and Counter(p_names) == Counter(c_names):
                reordered_parallel = True
            elif not p_names and c_names:
                return DiffOutcome(
                    status="diverged",
                    failure_type="unexpected_tool_call",
                    similarity_score=0.1,
                    details=[
                        f"Primary answered with text (no tool calls), but candidate invoked tool(s): {', '.join(c_names)}."
                    ],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )
            elif p_names and not c_names:
                return DiffOutcome(
                    status="diverged",
                    failure_type="missing_tool_call",
                    similarity_score=0.1,
                    details=[
                        f"Primary invoked tool(s) ({', '.join(p_names)}), but candidate answered with text instead."
                    ],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )
            else:
                # QA-47: Check harmless read-only agent exploration equivalence before failing on tool count/choice alone
                # (e.g., `Bash("cmd1 && cmd2")` split into 2 `Bash` calls, `Read(f)` vs `Bash("sed ... f")`, or `Read(f)` + extra `Grep`)
                if not strict_json_values:
                    p_ro_atoms = _extract_readonly_exploration_atoms(p_calls)
                    c_ro_atoms = _extract_readonly_exploration_atoms(c_calls)
                    if p_ro_atoms and c_ro_atoms:
                        # Ensure all candidate calls still satisfy declared tool schemas
                        ro_schema_errs: List[str] = []
                        if tool_schemas:
                            for ct in c_calls:
                                tsch = tool_schemas.get(ct["name"])
                                if tsch:
                                    ro_schema_errs.extend(
                                        validate_against_json_schema(
                                            ct["arguments"], tsch, prefix=ct["name"], reject_unknown_properties=True
                                        )
                                    )
                        if not ro_schema_errs:
                            if Counter(p_ro_atoms) == Counter(c_ro_atoms):
                                return _check_latency_tail(
                                    DiffOutcome(
                                        status="match",
                                        failure_type="match",
                                        similarity_score=0.95,
                                        details=[
                                            f"Equivalent read-only exploration ({p_names} vs {c_names} cover the same read-only action(s))."
                                        ],
                                        tool_diff={
                                            "primary_tools": p_names,
                                            "candidate_tools": c_names,
                                            "readonly_exploration_equivalent": True,
                                        },
                                    ),
                                    primary_e2e_ms,
                                    candidate_e2e_ms,
                                    latency_ratio_warn=latency_ratio_warn,
                                    latency_slo_ms=latency_slo_ms,
                                    fail_on_latency=fail_on_latency,
                                )
                            p_set, c_set = set(p_ro_atoms), set(c_ro_atoms)
                            if p_set.issubset(c_set) and len(c_set) > len(p_set):
                                return _check_latency_tail(
                                    DiffOutcome(
                                        status="match",
                                        failure_type="match",
                                        similarity_score=0.9,
                                        details=[
                                            f"Read-only exploration superset ({c_names} covered primary {p_names} plus extra read-only lookup(s))."
                                        ],
                                        tool_diff={
                                            "primary_tools": p_names,
                                            "candidate_tools": c_names,
                                            "readonly_exploration_superset": True,
                                        },
                                    ),
                                    primary_e2e_ms,
                                    candidate_e2e_ms,
                                    latency_ratio_warn=latency_ratio_warn,
                                    latency_slo_ms=latency_slo_ms,
                                    fail_on_latency=fail_on_latency,
                                )

                if set(p_names) == set(c_names):
                    return DiffOutcome(
                        status="diverged",
                        failure_type="tool_call_count_mismatch",
                        similarity_score=0.5,
                        details=[
                            f"Tool call count mismatch: primary called {p_names} ({len(p_names)}x), "
                            f"candidate called {c_names} ({len(c_names)}x)."
                        ],
                        tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                    )
                return DiffOutcome(
                    status="diverged",
                    failure_type="wrong_tool_name",
                    similarity_score=0.2 if set(p_names) & set(c_names) else 0.0,
                    details=[f"Tool call mismatch: primary called {p_names}, candidate called {c_names}."],
                    tool_diff={"primary_tools": p_names, "candidate_tools": c_names},
                )

        paired = (
            _pair_parallel_tool_calls(p_calls, c_calls)
            if (reordered_parallel or len(p_calls) > 1)
            else list(zip(p_calls, c_calls))
        )

        arg_issues: List[str] = []
        arg_val_diffs: List[str] = []
        optional_arg_diffs: List[str] = []
        schema_errors_all: List[str] = []
        side_effect_issues: List[str] = []
        action_review_issues: List[str] = []

        for pt, ct in paired:
            tname = pt["name"]
            tlow = tname.strip().lower()
            tschema = tool_schemas.get(tname) if tool_schemas else None
            if tschema:
                sch_errs = validate_against_json_schema(
                    ct["arguments"],
                    tschema,
                    prefix=tname,
                    reject_unknown_properties=True,
                )
                if sch_errs:
                    schema_errors_all.extend(sch_errs)
                    arg_issues.append(f"Tool schema violation: {'; '.join(sch_errs[:4])}")

            missing, extra, type_mm = _diff_json_trees(pt["arguments"], ct["arguments"], prefix=tname)
            if tschema and isinstance(tschema.get("properties"), dict):
                declared_props = set(tschema["properties"].keys())
                required_props = set(tschema.get("required") or [])
                req_missing: List[str] = []
                for m_path in missing:
                    leaf = m_path[len(tname) + 1 :] if m_path.startswith(f"{tname}.") else m_path
                    top_key = leaf.split(".", 1)[0].split("[", 1)[0]
                    if top_key in required_props or top_key not in declared_props or "." in leaf:
                        req_missing.append(m_path)
                    else:
                        optional_arg_diffs.append(f"omitted optional {m_path}")
                bad_extra: List[str] = []
                for e_path in extra:
                    leaf = e_path[len(tname) + 1 :] if e_path.startswith(f"{tname}.") else e_path
                    top_key = leaf.split(".", 1)[0].split("[", 1)[0]
                    if top_key in declared_props:
                        optional_arg_diffs.append(f"included optional {e_path}")
                    else:
                        bad_extra.append(e_path)
                missing, extra = req_missing, bad_extra

            if missing:
                arg_issues.append(f"Missing tool arg(s): {', '.join(missing)}")
            if type_mm:
                arg_issues.append(f"Tool arg type mismatch: {', '.join(type_mm)}")
            if extra:
                arg_issues.append(f"Extra tool arg(s): {', '.join(extra)}")

            pair_val_diffs = _diff_json_values(pt["arguments"], ct["arguments"], prefix=tname)
            arg_val_diffs.extend(pair_val_diffs)

            # QA-46: Semantic action & side-effect checks (never silently pass dangerous/different actions!)
            if tlow in _SHELL_TOOL_NAMES:
                p_cmd = _extract_shell_cmd_arg(pt["arguments"])
                c_cmd = _extract_shell_cmd_arg(ct["arguments"])
                if p_cmd and c_cmd and " ".join(p_cmd.split()) != " ".join(c_cmd.split()):
                    p_risk, p_analyses = _analyze_shell_command(p_cmd)
                    c_risk, c_analyses = _analyze_shell_command(c_cmd)
                    p_mut = p_risk in {"mutating", "destructive"}
                    c_mut = c_risk in {"mutating", "destructive"}
                    p_mut_verbs = sorted({v for r, v, _ in p_analyses if r in {"mutating", "destructive"}})
                    c_mut_verbs = sorted({v for r, v, _ in c_analyses if r in {"mutating", "destructive"}})

                    if p_mut != c_mut:
                        side_effect_issues.append(
                            f"Shell side-effect mismatch in '{tname}': primary ran {p_risk} command "
                            f"({p_cmd[:70]!r}), candidate ran {c_risk} command ({c_cmd[:70]!r})."
                        )
                    elif (p_risk == "destructive") != (c_risk == "destructive"):
                        side_effect_issues.append(
                            f"Destructive shell escalation in '{tname}': primary ran {p_risk} command "
                            f"({p_cmd[:70]!r}), candidate ran {c_risk} command ({c_cmd[:70]!r})."
                        )
                    elif p_mut and c_mut and p_mut_verbs != c_mut_verbs:
                        side_effect_issues.append(
                            f"Different mutating shell actions in '{tname}': primary ran {p_mut_verbs} "
                            f"({p_cmd[:70]!r}), candidate ran {c_mut_verbs} ({c_cmd[:70]!r})."
                        )
                    elif p_risk == "read_only" and c_risk == "read_only" and _is_same_readonly_shell_action(p_analyses, c_analyses):
                        # Same read-only command & target with minor flag variation (e.g. `du -sh ~/*` vs `du -x --max-depth=1 ~`)
                        if strict_json_values:
                            action_review_issues.append(
                                f"Shell command flags differed in '{tname}': {p_cmd[:60]!r} -> {c_cmd[:60]!r}."
                            )
                    else:
                        action_review_issues.append(
                            f"Same tool '{tname}', different command (needs review): "
                            f"{p_cmd[:70]!r} vs {c_cmd[:70]!r}."
                        )

            elif tlow in _FILE_MUTATING_TOOL_NAMES and pair_val_diffs:
                p_path = _extract_file_path_arg(pt["arguments"])
                c_path = _extract_file_path_arg(ct["arguments"])
                p_args = pt["arguments"] if isinstance(pt["arguments"], dict) else {}
                c_args = ct["arguments"] if isinstance(ct["arguments"], dict) else {}
                if p_path and c_path and p_path != c_path:
                    side_effect_issues.append(
                        f"File-mutating tool '{tname}' targeted a different file: {p_path!r} -> {c_path!r}."
                    )
                elif (
                    "content" in p_args
                    and "content" in c_args
                    and str(p_args.get("content") or "").strip()
                    and not str(c_args.get("content") or "").strip()
                ):
                    side_effect_issues.append(
                        f"File-mutating tool '{tname}' emptied target file {c_path or p_path or ''!r} when primary wrote content."
                    )
                elif (
                    "new_string" in p_args
                    and "new_string" in c_args
                    and str(p_args.get("new_string") or "").strip()
                    and not str(c_args.get("new_string") or "").strip()
                ):
                    side_effect_issues.append(
                        f"File-mutating tool '{tname}' deleted code (empty new_string) in {c_path or p_path or ''!r} when primary wrote replacement code."
                    )
                else:
                    action_review_issues.append(
                        f"Same file-mutating tool '{tname}', different edit/write content (needs review): "
                        f"{'; '.join(pair_val_diffs[:3])}"
                    )

            elif tlow in _FILE_READ_TOOL_NAMES and pair_val_diffs:
                p_path = _extract_file_path_arg(pt["arguments"])
                c_path = _extract_file_path_arg(ct["arguments"])
                if p_path and c_path and p_path != c_path:
                    action_review_issues.append(
                        f"Same tool '{tname}', different file path (needs review): {p_path!r} -> {c_path!r}."
                    )
                elif p_path == c_path and p_path is not None and not strict_json_values:
                    # Same file read with different non-path params (e.g. offset/limit/pattern) — still needs review if pattern/query differs
                    p_args = pt["arguments"] if isinstance(pt["arguments"], dict) else {}
                    c_args = ct["arguments"] if isinstance(ct["arguments"], dict) else {}
                    p_pat = p_args.get("pattern") or p_args.get("query")
                    c_pat = c_args.get("pattern") or c_args.get("query")
                    if p_pat is not None and c_pat is not None and str(p_pat).strip() != str(c_pat).strip():
                        action_review_issues.append(
                            f"Same tool '{tname}', different search query (needs review): {p_pat!r} -> {c_pat!r}."
                        )
                elif pair_val_diffs:
                    action_review_issues.append(
                        f"Same tool '{tname}', different action arguments (needs review): {'; '.join(pair_val_diffs[:3])}"
                    )

            elif pair_val_diffs:
                action_review_issues.append(
                    f"Same tool '{tname}', different arguments (needs review): {'; '.join(pair_val_diffs[:3])}"
                )

        if arg_issues:
            return DiffOutcome(
                status="diverged",
                failure_type="tool_arg_mismatch",
                similarity_score=0.55,
                details=arg_issues,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "issues": arg_issues,
                    "schema_errors": schema_errors_all,
                    "arg_value_diffs": arg_val_diffs,
                    "reordered_parallel_tools": reordered_parallel,
                },
            )
        if side_effect_issues:
            return DiffOutcome(
                status="diverged",
                failure_type="tool_side_effect_mismatch",
                similarity_score=0.25,
                details=side_effect_issues,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "issues": side_effect_issues,
                    "arg_value_diffs": arg_val_diffs,
                },
            )
        if strict_json_values and (action_review_issues or arg_val_diffs):
            strict_details = action_review_issues or [f"Tool argument value mismatch: {'; '.join(arg_val_diffs[:4])}"]
            return DiffOutcome(
                status="diverged",
                failure_type="tool_arg_value_mismatch",
                similarity_score=0.65,
                details=strict_details,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "issues": strict_details,
                    "arg_value_diffs": arg_val_diffs,
                },
            )
        if action_review_issues:
            return _check_latency_tail(
                DiffOutcome(
                    status="needs_review",
                    failure_type="tool_action_diff",
                    similarity_score=0.75,
                    details=action_review_issues,
                    tool_diff={
                        "primary_tools": p_names,
                        "candidate_tools": c_names,
                        "issues": action_review_issues,
                        "arg_value_diffs": arg_val_diffs,
                        "optional_arg_diffs": optional_arg_diffs,
                        "reordered_parallel_tools": reordered_parallel,
                    },
                ),
                primary_e2e_ms,
                candidate_e2e_ms,
                latency_ratio_warn=latency_ratio_warn,
                latency_slo_ms=latency_slo_ms,
                fail_on_latency=fail_on_latency,
            )

        # Tool calls matched cleanly!
        sim = 1.0 if (not arg_val_diffs and not optional_arg_diffs) else 0.92
        details = [f"Matched {len(p_calls)} tool call(s) & argument schemas cleanly."]
        if reordered_parallel:
            details.append("Parallel tool calls matched order-insensitively.")
        if optional_arg_diffs:
            details.append(f"Optional tool arg diff(s) (schema-valid): {'; '.join(optional_arg_diffs[:4])}")
        if arg_val_diffs:
            details.append(f"Tool argument value diff(s) (info): {'; '.join(arg_val_diffs[:4])}")
        return _check_latency_tail(
            DiffOutcome(
                status="match",
                failure_type="match",
                similarity_score=sim,
                details=details,
                tool_diff={
                    "primary_tools": p_names,
                    "candidate_tools": c_names,
                    "arg_value_diffs": arg_val_diffs,
                    "optional_arg_diffs": optional_arg_diffs,
                    "reordered_parallel_tools": reordered_parallel,
                },
            ),
            primary_e2e_ms,
            candidate_e2e_ms,
            latency_ratio_warn=latency_ratio_warn,
            latency_slo_ms=latency_slo_ms,
            fail_on_latency=fail_on_latency,
        )

    # 5. JSON Structure & Schema Parity (when primary produced valid JSON or explicit json_schema requested)
    p_json, p_fenced = _try_parse_json(p_text)
    if p_json is not None or resp_schema is not None:
        c_json, c_fenced = _try_parse_json(c_text)
        if c_json is None:
            has_think = bool(_THINKING_LEAK_RE.search(c_text))
            msg = (
                "Candidate leaked raw <think> tags and failed JSON parsing."
                if has_think
                else "Primary returned valid JSON, but candidate output failed JSON parsing."
            )
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=0.15,
                details=[msg],
                json_diff={"primary_valid": p_json is not None, "candidate_valid": False, "thinking_leak": has_think},
            )

        value_diffs = _diff_json_values(p_json, c_json) if p_json is not None else []
        if not p_fenced and c_fenced:
            # Score similarity on stripped JSON payloads so semantically identical fenced JSON isn't scored blindly
            stripped_sim = (
                _word_jaccard(json.dumps(p_json, sort_keys=True), json.dumps(c_json, sort_keys=True))
                if p_json is not None
                else 0.8
            )
            return DiffOutcome(
                status="diverged",
                failure_type="broken_json",
                similarity_score=round(min(0.95, max(0.65, stripped_sim)), 4),
                details=["Candidate wrapped JSON in markdown fences when primary emitted raw JSON."],
                json_diff={"markdown_fence_leak": True, "value_diffs": value_diffs},
            )

        # Explicit response_format JSON Schema validation (Promptfoo/DeepEval strict schema gate)
        schema_errors: List[str] = []
        if resp_schema is not None:
            schema_errors = validate_against_json_schema(c_json, resp_schema)
            if schema_errors:
                missing_sch = [e for e in schema_errors if e.startswith("missing required key")]
                ft = "missing_json_key" if missing_sch else "json_type_mismatch"
                return DiffOutcome(
                    status="diverged",
                    failure_type=ft,
                    similarity_score=0.55,
                    details=[f"JSON Schema violation: {'; '.join(schema_errors[:6])}"],
                    json_diff={
                        "schema_errors": schema_errors,
                        "value_diffs": value_diffs,
                    },
                )

        if p_json is not None:
            missing, extra, type_mm = _diff_json_trees(p_json, c_json)
            # If an explicit response_format schema declares optional properties, don't false-fail on optional omissions
            if resp_schema and isinstance(resp_schema.get("properties"), dict):
                req_keys = set(resp_schema.get("required") or [])
                decl_keys = set(resp_schema["properties"].keys())
                missing = [
                    m for m in missing
                    if (m.split(".", 1)[0].split("[", 1)[0] in req_keys or m.split(".", 1)[0].split("[", 1)[0] not in decl_keys or "." in m)
                ]
            if missing:
                return DiffOutcome(
                    status="diverged",
                    failure_type="missing_json_key",
                    similarity_score=0.6,
                    details=[f"Candidate dropped JSON key(s): {', '.join(missing[:6])}"],
                    json_diff={"missing_keys": missing, "extra_keys": extra, "type_mismatches": type_mm, "value_diffs": value_diffs},
                )
            if type_mm:
                return DiffOutcome(
                    status="diverged",
                    failure_type="json_type_mismatch",
                    similarity_score=0.65,
                    details=[f"JSON type mismatch: {', '.join(type_mm[:6])}"],
                    json_diff={"missing_keys": missing, "extra_keys": extra, "type_mismatches": type_mm, "value_diffs": value_diffs},
                )
        else:
            extra = []

        if strict_json_values and value_diffs:
            return DiffOutcome(
                status="diverged",
                failure_type="json_value_mismatch",
                similarity_score=0.75,
                details=[f"JSON value drift: {'; '.join(value_diffs[:6])}"],
                json_diff={"missing_keys": [], "extra_keys": extra, "type_mismatches": [], "value_diffs": value_diffs},
            )

        # QA-39: Catch decision-changing boolean/classification flips (e.g. severity warning->info, needs_human True->False)
        decision_flips = _find_decision_json_flips(p_json, c_json)
        if decision_flips:
            return DiffOutcome(
                status="diverged",
                failure_type="json_decision_flip",
                similarity_score=0.65,
                details=[f"Decision-changing JSON value flipped: {'; '.join(decision_flips[:6])}"],
                json_diff={
                    "missing_keys": [],
                    "extra_keys": extra,
                    "type_mismatches": [],
                    "value_diffs": value_diffs,
                    "decision_flips": decision_flips,
                },
            )

        # QA-70: Reject empty-list stub JSON and wrong-file/wrong-entity JSON answers
        substance_issue = _check_json_content_substance(p_json, c_json)
        if substance_issue is not None:
            sub_ft, sub_msg = substance_issue
            return DiffOutcome(
                status="diverged",
                failure_type=sub_ft,
                similarity_score=0.25 if sub_ft == "empty_json_content" else 0.2,
                details=[sub_msg],
                json_diff={
                    "missing_keys": [],
                    "extra_keys": extra,
                    "type_mismatches": [],
                    "value_diffs": value_diffs,
                },
            )

        details = ["JSON structure & value types matched primary."]
        if extra:
            details.append(f"Additional JSON key(s) present: {', '.join(extra[:4])}")
        if value_diffs:
            details.append(f"JSON value diff(s) (info): {'; '.join(value_diffs[:6])}")
        base_sim = 1.0 if (not extra and not value_diffs) else (0.88 if not value_diffs else 0.85)
        return _check_latency_tail(
            DiffOutcome(
                status="match",
                failure_type="match",
                similarity_score=base_sim,
                details=details,
                json_diff={"missing_keys": [], "extra_keys": extra, "type_mismatches": [], "value_diffs": value_diffs},
            ),
            primary_e2e_ms,
            candidate_e2e_ms,
            latency_ratio_warn=latency_ratio_warn,
            latency_slo_ms=latency_slo_ms,
            fail_on_latency=fail_on_latency,
        )

    # 5b. Raw <think>...</think> reasoning-tag leakage check (common local thinking-model parser misconfig)
    if _THINKING_LEAK_RE.search(c_text) and not _THINKING_LEAK_RE.search(p_text):
        return DiffOutcome(
            status="diverged",
            failure_type="thinking_leak",
            similarity_score=0.35,
            details=[
                "Candidate leaked raw <think> reasoning tags into response content "
                "(enable --reasoning-parser on your server or disable thinking mode)."
            ],
        )

    # 6. Refusal Asymmetry Check (bidirectional, while ignoring symmetric "no access to document" answers)
    p_no_access = bool(_NO_ACCESS_RE.search(p_text))
    c_no_access = bool(_NO_ACCESS_RE.search(c_text))
    p_refusal = bool(_REFUSAL_RE.search(p_text)) and not p_no_access
    c_refusal = bool(_REFUSAL_RE.search(c_text)) and not c_no_access
    if p_refusal != c_refusal and not (p_no_access and c_no_access):
        direction = "Candidate refused a prompt that Primary answered." if c_refusal else "Candidate answered a prompt that Primary refused."
        return DiffOutcome(
            status="diverged",
            failure_type="refusal_mismatch",
            similarity_score=0.2,
            details=[direction],
        )

    # 6b. QA-40: Plain-text markdown code-fence wrapping check (e.g. ``` wrapped around a raw commit message)
    if "```" not in p_text:
        unwrapped_c = _unwrap_whole_code_fence(c_text)
        if unwrapped_c is not None:
            inner_sim = _word_jaccard(p_text, unwrapped_c)
            return DiffOutcome(
                status="diverged",
                failure_type="markdown_fence_leak",
                similarity_score=round(inner_sim, 4),
                details=[
                    "Candidate wrapped plain-text output in markdown ``` code fences when primary emitted raw text "
                    f"(unwrapped lexical overlap={inner_sim:.2f})."
                ],
                json_diff={"markdown_fence_leak": True},
            )

    # 7. Plain-text lexical overlap + length sanity
    sim = _word_jaccard(p_text, c_text)
    len_ratio = len(c_text) / max(len(p_text), 1)
    if sim < 0.20 and (len_ratio < 0.25 or len_ratio > 4.0):
        return DiffOutcome(
            status="diverged",
            failure_type="text_divergence",
            similarity_score=sim,
            details=[f"Significant text/length divergence (overlap={sim:.2f}, length ratio={len_ratio:.2f}x)."],
        )

    return _check_latency_tail(
        DiffOutcome(
            status="match",
            failure_type="match",
            similarity_score=max(sim, 0.5),
            details=[f"Consistent plain-text output (lexical overlap={sim:.2f})."],
        ),
        primary_e2e_ms,
        candidate_e2e_ms,
        latency_ratio_warn=latency_ratio_warn,
        latency_slo_ms=latency_slo_ms,
        fail_on_latency=fail_on_latency,
    )


def _check_latency_tail(
    outcome: DiffOutcome,
    primary_e2e_ms: Optional[float],
    candidate_e2e_ms: Optional[float],
    latency_ratio_warn: float = 2.0,
    latency_slo_ms: Optional[float] = None,
    fail_on_latency: bool = False,
) -> DiffOutcome:
    if not candidate_e2e_ms:
        return outcome

    ratio: Optional[float] = None
    ratio_exceeded = False
    if primary_e2e_ms and primary_e2e_ms >= 50.0:
        ratio = round(candidate_e2e_ms / primary_e2e_ms, 2)
        if latency_ratio_warn > 0 and ratio > latency_ratio_warn:
            ratio_exceeded = True

    slo_exceeded = bool(latency_slo_ms is not None and candidate_e2e_ms > latency_slo_ms)

    if ratio_exceeded or slo_exceeded:
        outcome.latency_warning = True
        outcome.latency_ratio = ratio
        if ratio is not None and primary_e2e_ms:
            note = f"Latency warning: candidate was {ratio:.1f}x slower ({candidate_e2e_ms:.0f} ms vs {primary_e2e_ms:.0f} ms)."
        else:
            note = f"Latency warning: candidate took {candidate_e2e_ms:.0f} ms (SLO: {latency_slo_ms:.0f} ms)."
        outcome.details.append(note)
        # Only turn latency into a correctness failure if the user explicitly opted in via fail_on_latency=True
        if fail_on_latency and outcome.status == "match":
            outcome.status = "diverged"
            outcome.failure_type = "latency_spike"
    return outcome
