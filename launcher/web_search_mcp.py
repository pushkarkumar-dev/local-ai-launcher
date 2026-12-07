"""web_search MCP server: web search for local models, through Exa, Tavily or headless Claude Code.

Why: Claude Code's built-in WebSearch is a server tool that runs on
Anthropic's API. A local model (LM Studio, vLLM, Basalt…) can't run it, so it
comes back empty without an error and the model concludes the web has
nothing. WebFetch is fine: Claude Code fetches the page itself.

How: this stdio MCP server (stdlib only) offers one tool, web_search. Each
call tries the backends in LAL_WEB_SEARCH_ORDER (default exa,tavily,claude)
until one gives results; a result from a later backend says why the earlier
ones failed.

- exa: one request to Exa's hosted MCP endpoint (https://mcp.exa.ai/mcp,
  tool web_search_exa). Free without a key, within Exa's rate limit; with
  the key in the variable LAL_WEB_SEARCH_EXA_KEY_ENV names (default
  EXA_API_KEY), on that account. Returns highlights of each page.
- tavily: one request to Tavily's search API (https://api.tavily.com/search,
  1 credit a basic search, 2 an advanced one) with the key from the variable
  LAL_WEB_SEARCH_TAVILY_KEY_ENV names (default TAVILY_API_KEY).
- claude: claude -p "<search task>" --model haiku --tools WebSearch … with
  the user's own Claude Code login (their subscription; no API key), in an
  empty folder, without MCP servers or settings files, and with every
  ANTHROPIC_* / CLAUDE_CODE_* variable removed so it can't follow the local
  session's routing.

Keys are never in the server entry: the server inherits them from the
session's environment. Other settings: LAL_WEB_SEARCH_CLAUDE (claude
binary), LAL_WEB_SEARCH_MODEL (default haiku), LAL_WEB_SEARCH_TIMEOUT
(seconds, default 120; Exa and Tavily get at most 30 each),
LAL_WEB_SEARCH_TAVILY_DEPTH (basic or advanced).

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
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

SERVER_NAME = "web-search"
TOOL_NAME = "web_search"
VERSION = "1.0.0"
DEFAULT_MODEL = "haiku"
DEFAULT_TIMEOUT = 120.0
MAX_RESULTS = 10
TAVILY_URL = "https://api.tavily.com/search"
TAVILY_SNIPPET = 500  # characters of each result's content passed on
EXA_URL = "https://mcp.exa.ai/mcp"
EXA_BLOCK = 1500      # characters of each Exa result (title, URL, highlights) passed on
HTTP_TIMEOUT = 30.0   # at most, for one Exa or Tavily request
USER_AGENT = "local-ai-launcher-web-search/1.0"  # Exa refuses Python's default (403)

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
STRIPPED_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_", "LAL_WEB_SEARCH_", "TAVILY_", "EXA_")
STRIPPED_NAMES = ("CLAUDECODE",)


def search_prompt(query: str, max_results: int, domains: List[str]) -> str:
    where = f" Only use results from: {', '.join(domains)}." if domains else ""
    return (f"Search the web for: {query}\n{where}\n"
            f"Reply with up to {max_results} results, most useful first, as a numbered list. "
            f"Each item: the page title in bold, the URL, then one line on what the page says that "
            f"is relevant to the search (facts, numbers, dates). If nothing relevant was found, "
            f"say so in one line.")


def parse_args(args: Dict[str, Any]):
    """(query, max_results, domains) or an error result."""
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return error_result("web_search needs a non-empty 'query'.")
    try:
        n = int(args.get("max_results") or 5)
    except (TypeError, ValueError):
        n = 5
    n = max(1, min(MAX_RESULTS, n))
    domains = [d.strip() for d in (args.get("allowed_domains") or [])
               if isinstance(d, str) and d.strip()]
    return query.strip(), n, domains


def child_env(base: Dict[str, str]) -> Dict[str, str]:
    return {k: v for k, v in base.items()
            if not k.startswith(STRIPPED_PREFIXES) and k not in STRIPPED_NAMES}


class Searcher:
    """The claude backend: a short headless Claude Code search."""
    name = "Claude's web search"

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

    def run(self, query: str, n: int, domains: List[str]) -> Dict[str, Any]:
        try:
            out = subprocess.run(self.argv(search_prompt(query, n, domains)),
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


class TavilySearcher:
    """The tavily backend: one POST to Tavily's search API per call."""
    name = "Tavily"

    def __init__(self, key_env: str, depth: str, timeout: float, url: str = TAVILY_URL):
        self.key_env = key_env
        self.depth = depth
        self.timeout = min(timeout, HTTP_TIMEOUT)
        self.url = url

    def run(self, query: str, n: int, domains: List[str]) -> Dict[str, Any]:
        key = os.environ.get(self.key_env, "").strip()
        if not key:
            return error_result(f"Tavily search: ${self.key_env} is not set in this session.")
        body: Dict[str, Any] = {"query": query, "max_results": n, "search_depth": self.depth}
        if domains:
            body["include_domains"] = domains
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {key}",
                                              "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            return error_result(tavily_http_error(e.code, e.read().decode("utf-8", "replace")))
        except (urllib.error.URLError, OSError, ValueError) as e:
            return error_result(f"Tavily search failed: {getattr(e, 'reason', e)}")
        return format_tavily(data)


class ExaSearcher:
    """The exa backend: one tools/call of web_search_exa on Exa's hosted MCP
    endpoint, which answers without a session (checked 2026-12-07, Exa MCP
    3.7.0). No key: Exa's free rate limit. A key goes in the URL, as Exa
    documents."""
    name = "Exa"

    def __init__(self, key_env: str, timeout: float, url: str = EXA_URL):
        self.key_env = key_env
        self.timeout = min(timeout, HTTP_TIMEOUT)
        self.url = url

    def endpoint(self) -> str:
        key = os.environ.get(self.key_env, "").strip()
        if not key:
            return self.url
        sep = "&" if "?" in self.url else "?"
        return f"{self.url}{sep}exaApiKey={urllib.parse.quote(key, safe="")}"

    def run(self, query: str, n: int, domains: List[str]) -> Dict[str, Any]:
        objective = (f"Find pages that answer: {query}. Prefer official documentation, release "
                     f"pages and primary sources.")
        if domains:
            objective += f" Only pages from: {', '.join(domains)}."
        # Asked for more when filtering by site, since the filter is applied here.
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "web_search_exa", "arguments": {
                    "query": query, "objective": objective,
                    "numResults": min(MAX_RESULTS, n * 2) if domains else n}}}
        req = urllib.request.Request(self.endpoint(), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Accept": "application/json, text/event-stream",
                                              "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            what = {429: "Exa's free rate limit is reached (an EXA_API_KEY lifts it)",
                    401: "the Exa API key was rejected", 403: "Exa refused the request"
                    }.get(e.code, f"HTTP {e.code}")
            return error_result(f"Exa search failed: {what}.")
        except (urllib.error.URLError, OSError) as e:
            return error_result(f"Exa search failed: {getattr(e, 'reason', e)}")
        return format_exa(raw, n, domains)


def format_exa(raw: str, n: int, domains: List[str]) -> Dict[str, Any]:
    data: Any = None
    for line in [raw] + [ln[5:] for ln in raw.splitlines() if ln.startswith("data:")]:
        try:
            data = json.loads(line)
            break
        except ValueError:
            continue
    if not isinstance(data, dict):
        return error_result("Exa search returned no readable answer.")
    if "error" in data:
        return error_result(f"Exa search failed: {str(data['error'].get('message', data['error']))[:300]}")
    res = data.get("result") or {}
    text = "".join(c.get("text", "") for c in res.get("content") or [] if isinstance(c, dict))
    if res.get("isError"):
        return error_result(f"Exa search failed: {text.strip()[:300] or 'error'}")
    blocks = [b.strip() for b in text.split("\n---\n") if "URL:" in b]
    if domains:
        def host_ok(block: str) -> bool:
            url = next((ln[4:].strip() for ln in block.splitlines() if ln.startswith("URL:")), "")
            host = (urllib.parse.urlparse(url).hostname or "").lower()
            return any(host == d.lower() or host.endswith("." + d.lower()) for d in domains)
        blocks = [b for b in blocks if host_ok(b)]
    if not blocks:
        return error_result("Exa found no results" + (" on those sites." if domains else "."))
    out = []
    for b in blocks[:n]:
        lines = [ln for ln in b.splitlines()
                 if not ln.startswith(("Published: N/A", "Author: N/A"))]
        b = "\n".join(lines).strip()
        if len(b) > EXA_BLOCK:
            b = b[:EXA_BLOCK].rstrip() + " …"
        out.append(f"{len(out) + 1}. {b}")
    return {"content": [{"type": "text", "text": "\n\n".join(out)}], "isError": False}


class Chain:
    """Tries each backend in order until one gives results."""

    def __init__(self, backends: List[Any]):
        self.backends = backends
        self.timeout = sum(b.timeout for b in backends)

    def search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        parsed = parse_args(args)
        if isinstance(parsed, dict):
            return parsed
        failed: List[str] = []
        res: Dict[str, Any] = error_result("No search backend is set up.")
        for b in self.backends:
            res = b.run(*parsed)
            if not res["isError"]:
                if failed:
                    res["content"][0]["text"] = (f"(From {b.name}; " + " ".join(failed) + ")\n\n"
                                                 + res["content"][0]["text"])
                return res
            failed.append(res["content"][0]["text"])
        if len(failed) > 1:
            res["content"][0]["text"] = "Every search backend failed. " + " ".join(failed)
        return res

    def close(self) -> None:
        for b in self.backends:
            if hasattr(b, "close"):
                b.close()


def tavily_http_error(code: int, body: str) -> str:
    detail = body.strip()[:300]
    try:
        d = json.loads(body).get("detail")
        detail = (d.get("error") if isinstance(d, dict) else d) or detail
    except (ValueError, AttributeError):
        pass
    what = {401: "the API key was rejected", 429: "too many requests, try again shortly",
            432: "the plan's credits are used up", 433: "the pay-as-you-go limit is reached"
            }.get(code, f"HTTP {code}")
    return f"Tavily search failed: {what} ({detail})."


def format_tavily(data: Any) -> Dict[str, Any]:
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return error_result("Tavily search returned no result list.")
    lines = []
    for r in results:
        if not isinstance(r, dict) or not r.get("url"):
            continue
        snippet = " ".join(str(r.get("content") or "").split())
        if len(snippet) > TAVILY_SNIPPET:
            snippet = snippet[:TAVILY_SNIPPET].rstrip() + "…"
        lines.append(f"{len(lines) + 1}. **{str(r.get('title') or r['url']).strip()}**\n"
                     f"   {r['url']}\n   {snippet}".rstrip())
    if not lines:
        return {"content": [{"type": "text", "text": "No results found."}], "isError": False}
    return {"content": [{"type": "text", "text": "\n".join(lines)}], "isError": False}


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
    def __init__(self, searcher: Any, out=None):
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
            t.join(timeout=self.searcher.timeout + 5)  # every backend in turn


def main() -> int:
    claude = os.environ.get("LAL_WEB_SEARCH_CLAUDE") or shutil.which("claude") or "claude"
    model = os.environ.get("LAL_WEB_SEARCH_MODEL") or DEFAULT_MODEL
    try:
        timeout = float(os.environ.get("LAL_WEB_SEARCH_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    backends: List[Any] = []
    for name in (os.environ.get("LAL_WEB_SEARCH_ORDER") or "exa,tavily,claude").split(","):
        name = name.strip()
        if name == "exa":
            backends.append(ExaSearcher(os.environ.get("LAL_WEB_SEARCH_EXA_KEY_ENV") or "EXA_API_KEY",
                                        timeout, os.environ.get("LAL_WEB_SEARCH_EXA_URL") or EXA_URL))
        elif name == "tavily":
            backends.append(TavilySearcher(
                os.environ.get("LAL_WEB_SEARCH_TAVILY_KEY_ENV") or "TAVILY_API_KEY",
                os.environ.get("LAL_WEB_SEARCH_TAVILY_DEPTH") or "basic", timeout,
                os.environ.get("LAL_WEB_SEARCH_TAVILY_URL") or TAVILY_URL))
        elif name == "claude":
            backends.append(Searcher(claude, model, timeout))
    chain = Chain(backends)
    try:
        Server(chain).serve()
    finally:
        chain.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
