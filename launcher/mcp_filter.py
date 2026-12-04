"""Tool filter for one stdio MCP server (stdlib only).

Why: an MCP server's tool definitions go into every request the agent sends,
and a local model has no tool search to keep them out. comfy-gateway alone is
about 77K tokens (113 tools, measured 2026-12-03). --mcp-tools keeps only the
tools a session needs.

How: claude-local / codex-local replace the server's command with

    python3 -I mcp_filter.py --keep 'queue_run,get_run,run_edit_image_qwen*' -- CMD ARGS…

It starts CMD ARGS… with the same environment and passes every JSON-RPC
message through unchanged, except:

* the answer to each tools/list request keeps only the tools whose names
  match a --keep pattern (shell wildcards: * ? [..], case-sensitive);
* a tools/call for any other tool is answered with an error here, without
  reaching the server.

Messages are newline-delimited JSON (the MCP stdio transport). A line that
isn't JSON passes through as is. The first filtered list notes on stderr any
pattern that matched no tool (a typo would otherwise drop a tool silently).
It exits with the server's exit code.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import signal
import subprocess
import sys
import threading
from typing import Any, Iterable, List, Optional, Set


def parse_patterns(text: str) -> List[str]:
    return [p.strip() for p in text.split(",") if p.strip()]


def allowed(name: Any, patterns: Iterable[str]) -> bool:
    return isinstance(name, str) and any(fnmatch.fnmatchcase(name, p) for p in patterns)


class Filter:
    def __init__(self, patterns: List[str]):
        self.patterns = patterns
        self.pending: Set[str] = set()   # ids of tools/list requests from the client
        self.lock = threading.Lock()
        self.reported = False

    @staticmethod
    def _key(msg_id: Any) -> str:
        return json.dumps(msg_id, sort_keys=True)

    def from_client(self, msg: Any) -> Optional[dict]:
        """Note tools/list requests. Returns an error reply for a tools/call
        of a hidden tool (that message is then not forwarded), else None."""
        if not isinstance(msg, dict):
            return None
        method = msg.get("method")
        if method == "tools/list" and "id" in msg:
            with self.lock:
                self.pending.add(self._key(msg["id"]))
        elif method == "tools/call" and "id" in msg:
            name = (msg.get("params") or {}).get("name")
            if not allowed(name, self.patterns):
                return {"jsonrpc": "2.0", "id": msg["id"],
                        "error": {"code": -32602,
                                  "message": f"Tool '{name}' is not available in this "
                                             f"session (left out by --mcp-tools)."}}
        return None

    def from_server(self, msg: Any) -> bool:
        """Filter a tools/list answer in place. True when msg was changed."""
        if not isinstance(msg, dict) or "method" in msg or "id" not in msg:
            return False
        key = self._key(msg["id"])
        with self.lock:
            if key not in self.pending:
                return False
            self.pending.discard(key)
        result = msg.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            return False
        tools = result["tools"]
        kept = [t for t in tools if isinstance(t, dict) and allowed(t.get("name"), self.patterns)]
        result["tools"] = kept
        if not self.reported and "nextCursor" not in result:
            self.reported = True
            names = [t.get("name") for t in tools if isinstance(t, dict)]
            unused = [p for p in self.patterns if not any(allowed(n, [p]) for n in names)]
            if unused:
                sys.stderr.write("mcp_filter: no tool matches " + ", ".join(unused) + "\n")
                sys.stderr.flush()
        return True


def _decode(line: bytes) -> Any:
    try:
        return json.loads(line)
    except ValueError:
        return None


def _encode(msg: Any) -> bytes:
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _messages(msg: Any) -> List[Any]:
    return msg if isinstance(msg, list) else [msg]


def run(patterns: List[str], command: List[str]) -> int:
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as e:
        sys.stderr.write(f"mcp_filter: could not start {command[0]}: {e}\n")
        return 127
    assert proc.stdin is not None and proc.stdout is not None
    flt = Filter(patterns)
    out = sys.stdout.buffer
    out_lock = threading.Lock()

    def to_client(data: bytes) -> None:
        with out_lock:
            out.write(data)
            out.flush()

    def pump_client() -> None:
        try:
            for line in sys.stdin.buffer:
                msg = _decode(line)
                if msg is None:
                    proc.stdin.write(line)
                    proc.stdin.flush()
                    continue
                replies = [r for r in (flt.from_client(m) for m in _messages(msg)) if r]
                if replies and not isinstance(msg, list):
                    to_client(_encode(replies[0]))
                    continue
                if replies:  # a batch: answer the hidden calls, forward the rest
                    blocked = {Filter._key(r["id"]) for r in replies}
                    rest = [m for m in msg if not (isinstance(m, dict) and m.get("method") == "tools/call"
                                                   and Filter._key(m.get("id")) in blocked)]
                    to_client(_encode(replies))
                    if not rest:
                        continue
                    line = _encode(rest)
                proc.stdin.write(line)
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    threading.Thread(target=pump_client, daemon=True).start()

    def forward_signal(signum, _frame):
        try:
            proc.send_signal(signum)
        except OSError:
            pass

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward_signal)

    try:
        for line in proc.stdout:
            msg = _decode(line)
            if msg is not None and any([flt.from_server(m) for m in _messages(msg)]):
                line = _encode(msg)
            to_client(line)
    except (BrokenPipeError, OSError):
        pass
    return proc.wait()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Keep only some tools of a stdio MCP server.")
    ap.add_argument("--keep", required=True,
                    help="comma-separated tool names or shell wildcards")
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="-- then the server's command and arguments")
    args = ap.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    patterns = parse_patterns(args.keep)
    if not command or not patterns:
        ap.error("needs --keep PATTERNS and -- COMMAND")
    return run(patterns, command)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
