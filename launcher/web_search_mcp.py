"""web_search MCP server: web search for local models through headless Claude Code.

Why: Claude Code's built-in WebSearch is a server tool that runs on
Anthropic's API. A local model (LM Studio, vLLM, Basalt…) can't run it, so it
comes back empty without an error and the model concludes the web has
nothing. WebFetch is fine: Claude Code fetches the page itself.

How: this stdio MCP server (stdlib only) offers one tool, web_search. Each
call runs

    claude -p "<search task>" --model haiku --tools WebSearch …

with the user's own Claude Code login (their subscription; no API key), in
an empty folder, without MCP servers or settings files, and with every
ANTHROPIC_* / CLAUDE_CODE_* variable removed so it can't follow the local
session's routing. It returns Claude's list of results (title, URL, one
line each); the local model then reads pages with WebFetch.

Settings come from the environment the launcher writes into the server
entry: LAL_WEB_SEARCH_CLAUDE (claude binary), LAL_WEB_SEARCH_MODEL
(default haiku), LAL_WEB_SEARCH_TIMEOUT (seconds, default 120).

Messages are newline-delimited JSON-RPC (the MCP stdio transport). Calls run
in threads, so parallel searches don't wait for each other.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional

SERVER_NAME = "web-search"
TOOL_NAME = "web_search"
VERSION = "1.0.0"
DEFAULT_MODEL = "haiku"
DEFAULT_TIMEOUT = 120.0
MAX_RESULTS = 10

TOOL = {
    "name": TOOL_NAME,
    "description": (
        "Search the web. Returns the best matching pages, each with title, URL and a one-line "
        "summary. Use it for anything current or not in the code: versions, docs, errors, "
        "news. Then open the useful URLs with WebFetch to read them. Takes about 10 seconds; "
        "several searches can run in parallel."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for, as you would type it into a search engine."},
            "max_results": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS,
                            "description": "How many results to return (default 5)."},
            "allowed_domains": {"type": "array", "items": {"type": "string"},
                                "description": "Only return results from these sites, e.g. [\"docs.python.org\"]."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT = (
    "You are a web search helper for another AI agent. Use the WebSearch tool (more than once "
    "if the first results are poor), then reply with the results only, no preamble. Never answer "
    "from memory and never invent URLs: list only pages WebSearch returned.")

# Removed from the search process's environment: the local session's routing
# (ANTHROPIC_BASE_URL, model names, the placeholder token…) and Claude Code's
# own markers, so the search uses the user's normal login.
STRIPPED_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_", "LAL_WEB_SEARCH_")
STRIPPED_NAMES = ("CLAUDECODE",)


def search_prompt(query: str, max_results: int, domains: List[str]) -> str:
    where = f" Only use results from: {', '.join(domains)}." if domains else ""
    return (f"Search the web for: {query}\n{where}\n"
            f"Reply with up to {max_results} results, most useful first, as a numbered list. "
            f"Each item: the page title in bold, the URL, then one line on what the page says that "
            f"is relevant to the search (facts, numbers, dates). If nothing relevant was found, "
            f"say so in one line.")


def child_env(base: Dict[str, str]) -> Dict[str, str]:
    return {k: v for k, v in base.items()
            if not k.startswith(STRIPPED_PREFIXES) and k not in STRIPPED_NAMES}


class Searcher:
    def __init__(self, claude: str, model: str, timeout: float):
        self.claude = claude
        self.model = model
        self.timeout = timeout
        # An empty folder: no project CLAUDE.md, .mcp.json or settings get loaded.
        self.workdir = tempfile.mkdtemp(prefix="lal-web-search-")

    def argv(self, prompt: str) -> List[str]:
        return [self.claude, "-p", prompt, "--model", self.model,
                "--tools", "WebSearch", "--allowedTools", "WebSearch",
                "--strict-mcp-config", "--setting-sources", "",
                "--no-session-persistence", "--system-prompt", SYSTEM_PROMPT,
                "--output-format", "json"]

    def search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return error_result("web_search needs a non-empty 'query'.")
        try:
            n = int(args.get("max_results") or 5)
        except (TypeError, ValueError):
            n = 5
        n = max(1, min(MAX_RESULTS, n))
        domains = [d for d in (args.get("allowed_domains") or []) if isinstance(d, str) and d.strip()]
        try:
            out = subprocess.run(self.argv(search_prompt(query.strip(), n, domains)),
                                 capture_output=True, text=True, timeout=self.timeout,
                                 cwd=self.workdir, env=child_env(dict(os.environ)),
                                 stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return error_result(f"The search took longer than {self.timeout:.0f} s and was stopped. "
                                f"Try again, or a shorter query.")
        except OSError as e:
            return error_result(f"Could not start Claude Code ({self.claude}): {e}")
        return parse_output(out.returncode, out.stdout, out.stderr)

    def close(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


def parse_output(code: int, stdout: str, stderr: str) -> Dict[str, Any]:
    data: Optional[Dict[str, Any]] = None
    for line in reversed(stdout.strip().splitlines()):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("type") == "result":
            data = d
            break
    if data is None:
        detail = (stderr.strip() or stdout.strip())[-400:] or f"exit code {code}"
        return error_result(f"Claude Code gave no result: {detail}")
    text = str(data.get("result") or "").strip()
    if data.get("is_error") or not text:
        hint = ""
        low = text.lower()
        if "login" in low or "auth" in low or "credit" in low:
            hint = " Run `claude` once in a terminal and sign in (/login), then try again."
        return error_result(f"The search failed: {text or data.get('subtype') or 'no text'}.{hint}")
    return {"content": [{"type": "text", "text": text}], "isError": False}


def error_result(message: str) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


class Server:
    def __init__(self, searcher: Searcher, out=None):
        self.searcher = searcher
        self.out = out or sys.stdout
        self.lock = threading.Lock()
        self.threads: List[threading.Thread] = []

    def send(self, msg: Dict[str, Any]) -> None:
        line = json.dumps(msg, separators=(",", ":")) + "\n"
        with self.lock:
            self.out.write(line)
            self.out.flush()

    def reply(self, msg_id: Any, result: Any = None, error: Optional[Dict[str, Any]] = None) -> None:
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id}
        if error is not None:
            msg["error"] = error
        else:
            msg["result"] = result
        self.send(msg)

    def handle(self, msg: Any) -> None:
        if not isinstance(msg, dict) or "method" not in msg:
            return  # a response or junk: nothing to answer
        method, msg_id = msg["method"], msg.get("id")
        if msg_id is None:
            return  # notifications (initialized, cancelled…) need no answer
        params = msg.get("params") or {}
        if method == "initialize":
            self.reply(msg_id, {
                "protocolVersion": params.get("protocolVersion") or "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": VERSION},
                "instructions": ("web_search finds pages on the web; read them with WebFetch."),
            })
        elif method == "ping":
            self.reply(msg_id, {})
        elif method == "tools/list":
            self.reply(msg_id, {"tools": [TOOL]})
        elif method == "tools/call":
            name = params.get("name")
            if name != TOOL_NAME:
                self.reply(msg_id, error={"code": -32602, "message": f"Unknown tool '{name}'."})
                return
            args = params.get("arguments") or {}
            t = threading.Thread(target=lambda: self.reply(msg_id, self.searcher.search(args)),
                                 daemon=True)
            self.threads.append(t)
            t.start()
        else:
            self.reply(msg_id, error={"code": -32601, "message": f"Method not found: {method}"})

    def serve(self, inp=None) -> None:
        for line in (inp or sys.stdin):
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            self.handle(msg)
        for t in self.threads:
            t.join(timeout=self.searcher.timeout + 5)


def main() -> int:
    claude = os.environ.get("LAL_WEB_SEARCH_CLAUDE") or shutil.which("claude") or "claude"
    model = os.environ.get("LAL_WEB_SEARCH_MODEL") or DEFAULT_MODEL
    try:
        timeout = float(os.environ.get("LAL_WEB_SEARCH_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    searcher = Searcher(claude, model, timeout)
    try:
        Server(searcher).serve()
    finally:
        searcher.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
