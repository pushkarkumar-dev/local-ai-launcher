"""Compatibility shim between the agent CLIs and a local server (stdlib only).

Why: many local chat templates (Qwen, Gemma, ...) accept exactly one system
message, at the very start, and raise "System message must be at the
beginning" otherwise. Both agents send more than that:

* Claude Code 2.1.x sends "mid-conversation system" messages (role "system"
  inside `messages`, after the first user turn). It ignores capability
  overrides for this when ANTHROPIC_BASE_URL is a custom server.
* Codex 0.166 starts the Responses `input` with two role "developer"
  messages, and LM Studio turns each into its own system message.

What it does, for one session, on 127.0.0.1 and a random port:

* POST …/v1/messages: each system message inside `messages` becomes a
  <system-reminder> text block in the neighbouring user turn.
* POST …/v1/responses: leading developer/system input messages are merged
  into one (or into `instructions` when that is set); later ones become
  <system-reminder> user messages.
* GET …/v1/models?client_version=… (Codex's model-catalog request, a format
  LM Studio doesn't serve): answered with an empty catalog.
* With --resolve-tool-refs, POST …/v1/messages also does the server's part
  of Claude Code's tool search (see resolve_tool_references).
* Everything else, and every response, passes through unchanged (streaming
  included). It exits when the watched session process ends.

Run by claude-local / codex-local as:
    python3 -I compat_shim.py --upstream http://HOST:1234 --watch-pid PID
It prints "PORT <n>" on stdout once it is listening.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
              "accept-encoding"}

UPSTREAM_TIMEOUT = 3600  # local generation can be slow; never cut a stream short


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def _as_blocks(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, list):
        return list(content)
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return [{"type": "text", "text": str(content)}]


def fold_system_messages(body: Dict[str, Any]) -> int:
    """Rewrite body["messages"] in place so no message has role "system".
    Each one becomes a <system-reminder> text block appended to the previous
    user message, or to the next one if the previous message isn't a user turn.
    Returns how many messages were folded."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return 0
    out: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    folded = 0
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        if msg.get("role") == "system":
            folded += 1
            block = {"type": "text",
                     "text": "<system-reminder>\n" + _text_of(msg.get("content")) +
                             "\n</system-reminder>"}
            if out and isinstance(out[-1], dict) and out[-1].get("role") == "user":
                prev = dict(out[-1])
                prev["content"] = _as_blocks(prev.get("content")) + [block]
                out[-1] = prev
            else:
                pending.append(block)
            continue
        if pending and msg.get("role") == "user":
            msg = dict(msg)
            msg["content"] = _as_blocks(msg.get("content")) + pending
            pending = []
        out.append(msg)
    if pending:  # system message(s) at the very end with no user turn after them
        if out and isinstance(out[-1], dict) and out[-1].get("role") == "user":
            last = dict(out[-1])
            last["content"] = _as_blocks(last.get("content")) + pending
            out[-1] = last
        else:
            out.append({"role": "user", "content": pending})
    body["messages"] = out
    return folded


def _resp_blocks(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, list):
        return list(content)
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}] if content else []
    return [{"type": "input_text", "text": str(content)}]


def _resp_text(item: Dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def _is_system_item(item: Any) -> bool:
    return (isinstance(item, dict) and item.get("type", "message") == "message"
            and item.get("role") in ("system", "developer"))


def fold_responses_input(body: Dict[str, Any]) -> int:
    """Make a Responses request carry at most one system-level message, first.
    Returns how many input items were changed or merged."""
    items = body.get("input")
    if not isinstance(items, list):
        return 0
    i = 0
    while i < len(items) and _is_system_item(items[i]):
        i += 1
    leading, rest = items[:i], items[i:]
    changed = 0
    new: List[Any] = []
    if leading:
        if body.get("instructions"):
            body["instructions"] = "\n\n".join(
                [str(body["instructions"])] + [_resp_text(it) for it in leading])
            changed += len(leading)
        elif len(leading) > 1:
            blocks: List[Dict[str, Any]] = []
            for it in leading:
                blocks += _resp_blocks(it.get("content"))
            new.append({"type": "message", "role": leading[0].get("role", "developer"),
                        "content": blocks})
            changed += len(leading)
        else:
            new.append(leading[0])
    for it in rest:
        if _is_system_item(it):
            new.append({"type": "message", "role": "user", "content": [
                {"type": "input_text",
                 "text": "<system-reminder>\n" + _resp_text(it) + "\n</system-reminder>"}]})
            changed += 1
        else:
            new.append(it)
    if changed:
        body["input"] = new
    return changed


def resolve_tool_references(body: Dict[str, Any]) -> int:
    """Do the server's part of Claude Code's tool search, for servers that
    don't (LM Studio 2026-12-08 refuses a tool_reference block inside a
    tool_result: "content.0.type: Invalid literal value, expected text", and
    Claude Code then sends every tool in full for the rest of the session).

    Claude Code marks MCP tools "defer_loading": true; its ToolSearch tool
    answers with tool_reference blocks naming the tools the model asked for.
    Here each tool_reference becomes a text block, the referenced tools lose
    "defer_loading" (so the server shows them to the model), and deferred
    tools nobody referenced are left out of "tools" altogether, which also
    covers servers that ignore defer_loading. Returns how many blocks and
    tools were changed."""
    tools = body.get("tools")
    if not isinstance(tools, list) or not any(
            isinstance(t, dict) and t.get("defer_loading") for t in tools):
        return 0
    loaded: List[str] = []
    changed = 0
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if not (isinstance(block, dict) and block.get("type") == "tool_result"
                    and isinstance(block.get("content"), list)):
                continue
            new_content = []
            for inner in block["content"]:
                if isinstance(inner, dict) and inner.get("type") == "tool_reference":
                    name = str(inner.get("tool_name", ""))
                    if name and name not in loaded:
                        loaded.append(name)
                    new_content.append({"type": "text", "text":
                                        f"Tool loaded: {name}. It is in your tool list now; "
                                        f"call it directly."})
                    changed += 1
                else:
                    new_content.append(inner)
            block["content"] = new_content
    kept = []
    for t in tools:
        if isinstance(t, dict) and t.get("defer_loading"):
            changed += 1
            if t.get("name") in loaded:
                t = {k: v for k, v in t.items() if k != "defer_loading"}
                kept.append(t)
            continue
        kept.append(t)
    body["tools"] = kept
    return changed


def rewrite_request(path: str, body: bytes, resolve_refs: bool = False) -> bytes:
    """Apply the fixes above to a request body; unknown bodies pass unchanged."""
    route = path.split("?")[0].rstrip("/")
    if route.endswith("/v1/messages"):
        def fold(d: Dict[str, Any]) -> int:
            n = fold_system_messages(d)
            return n + (resolve_tool_references(d) if resolve_refs else 0)
    elif route.endswith("/v1/responses"):
        fold = fold_responses_input
    else:
        return body
    try:
        data = json.loads(body)
    except ValueError:
        return body
    if isinstance(data, dict) and fold(data):
        return json.dumps(data).encode()
    return body


class ShimHandler(BaseHTTPRequestHandler):
    upstream: urllib.parse.ParseResult  # set on the class by serve()
    resolve_refs = False                # --resolve-tool-refs
    protocol_version = "HTTP/1.0"       # the body ends when the connection closes

    def log_message(self, *args) -> None:  # stay silent; Claude owns the terminal
        pass

    def _error(self, status: int, message: str) -> None:
        payload = json.dumps({"type": "error", "error": {
            "type": "api_error", "message": f"local-ai-launcher shim: {message}"}}).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except OSError:
            pass

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        path = self.path
        if self.command == "GET" and path.split("?")[0].rstrip("/").endswith("/v1/models") \
                and "client_version=" in path:
            payload = b'{"models": []}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if body and self.command == "POST":
            body = rewrite_request(path, body, self.resolve_refs)

        up = self.upstream
        base_path = up.path.rstrip("/")
        conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        try:
            conn = conn_cls(up.hostname, up.port, timeout=UPSTREAM_TIMEOUT)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
            headers["Content-Length"] = str(len(body))
            conn.request(self.command, base_path + path, body=body or None, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            self._error(502, f"cannot reach {up.geturl()}: {e}")
            return

        try:
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass  # client went away (e.g. the user interrupted the turn)
        finally:
            conn.close()

    do_GET = _forward
    do_POST = _forward
    do_PUT = _forward
    do_DELETE = _forward


def _watch(pid: int, server: ThreadingHTTPServer) -> None:
    """Stop when the Claude process (which replaced the launcher) is gone."""
    while True:
        time.sleep(1.0)
        gone = os.getppid() == 1
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            gone = True
        except PermissionError:
            pass
        if gone:
            server.shutdown()
            return


def serve(upstream: str, watch_pid: int, port: int = 0, resolve_refs: bool = False) -> None:
    parsed = urllib.parse.urlparse(upstream)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        sys.stderr.write(f"invalid upstream URL: {upstream}\n")
        sys.exit(2)
    ShimHandler.upstream = parsed
    ShimHandler.resolve_refs = resolve_refs
    server = ThreadingHTTPServer(("127.0.0.1", port), ShimHandler)
    server.daemon_threads = True
    sys.stdout.write(f"PORT {server.server_address[1]}\n")
    sys.stdout.flush()
    # Detach stdio so nothing can ever write into Claude's terminal.
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    if watch_pid:
        threading.Thread(target=_watch, args=(watch_pid, server), daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C belongs to Claude Code
    signal.signal(signal.SIGHUP, signal.SIG_IGN)   # the watcher decides when to stop
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--watch-pid", type=int, default=0)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--resolve-tool-refs", action="store_true")
    args = ap.parse_args()
    serve(args.upstream, args.watch_pid, args.port, args.resolve_tool_refs)


if __name__ == "__main__":
    main()
