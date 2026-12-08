"""Shared helpers: errors, coloured output, secret redaction, URL checks, HTTP."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Tuple

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_CANCELLED = 130


class LauncherError(Exception):
    """An error with a user-facing message and an optional hint."""

    def __init__(self, message: str, hint: str = "", exit_code: int = EXIT_ERROR):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.exit_code = exit_code


class Cancelled(Exception):
    """The user cancelled an interactive prompt."""


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def _colour_enabled(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return stream.isatty()
    except Exception:
        return False


class Style:
    """ANSI styling that switches itself off when output isn't a terminal."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.enabled = _colour_enabled(self.stream)

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, t: str) -> str:
        return self._wrap("1", t)

    def dim(self, t: str) -> str:
        return self._wrap("2", t)

    def green(self, t: str) -> str:
        return self._wrap("32", t)

    def red(self, t: str) -> str:
        return self._wrap("31", t)

    def yellow(self, t: str) -> str:
        return self._wrap("33", t)

    def cyan(self, t: str) -> str:
        return self._wrap("36", t)

    def magenta(self, t: str) -> str:
        return self._wrap("35", t)


STYLE = Style(sys.stderr)


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)


def print_error(err: LauncherError) -> None:
    eprint(STYLE.red("Error: ") + err.message)
    if err.hint:
        for line in err.hint.splitlines():
            eprint(STYLE.dim("  " + line))


def print_warning(text: str) -> None:
    eprint(STYLE.yellow("Warning: ") + text)


# --------------------------------------------------------------------------
# Secrets
# --------------------------------------------------------------------------

REDACTED = "<redacted>"


def redact(text: str, secrets: Iterable[Optional[str]]) -> str:
    """Replace every secret value in text. Short placeholder tokens are kept."""
    for s in secrets:
        if s and len(s) >= 8 and s in text:
            text = text.replace(s, REDACTED)
    return text


# --------------------------------------------------------------------------
# URLs
# --------------------------------------------------------------------------

def normalize_base_url(url: str) -> str:
    """Validate a server URL and return it without a trailing slash or /v1.

    Raises LauncherError for anything that isn't an http(s) URL with a host.
    """
    raw = (url or "").strip()
    if not raw:
        raise LauncherError("Empty server URL.")
    if "://" not in raw:
        raise LauncherError(
            f"Invalid server URL '{raw}': the scheme is missing.",
            hint=f"Use a full URL such as http://{raw}",
        )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise LauncherError(
            f"Invalid server URL '{raw}': only http:// and https:// are supported."
        )
    if not parsed.hostname:
        raise LauncherError(f"Invalid server URL '{raw}': no host name.")
    try:
        port = parsed.port  # raises ValueError for junk ports
    except ValueError:
        raise LauncherError(f"Invalid server URL '{raw}': the port is not a number.")
    if parsed.query or parsed.fragment:
        raise LauncherError(f"Invalid server URL '{raw}': remove the ?query or #fragment.")
    if parsed.username or parsed.password:
        raise LauncherError(
            f"Invalid server URL: credentials in the URL are not allowed.",
            hint="Put the API token in an environment variable instead (see README).",
        )
    path = parsed.path.rstrip("/")
    for suffix in ("/api/v1", "/v1", "/api"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    netloc = parsed.hostname
    if ":" in netloc:  # IPv6 literal
        netloc = f"[{netloc}]"
    if port is not None:
        netloc = f"{netloc}:{port}"
    return f"{parsed.scheme}://{netloc}{path}"


def url_host(url: str) -> str:
    return urllib.parse.urlparse(url).hostname or ""


def is_loopback_host(host: str) -> bool:
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_public_ip_literal(host: str) -> bool:
    """True only for literal IPs that are routable on the public internet."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    # 100.64.0.0/10 (CGNAT, used by Tailscale) counts as private here.
    if ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10"):
        return False
    return ip.is_global


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

class HttpError(Exception):
    """A failed HTTP call. kind is one of:
    refused, timeout, dns, unreachable, http, invalid_json, other."""

    def __init__(self, kind: str, detail: str, status: Optional[int] = None,
                 body: Optional[str] = None):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.status = status
        self.body = body


# Talk to LAN servers directly, never through an HTTP(S)_PROXY.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _classify_url_error(err: urllib.error.URLError) -> HttpError:
    reason = err.reason
    if isinstance(reason, socket.timeout) or "timed out" in str(reason):
        return HttpError("timeout", "connection timed out")
    if isinstance(reason, ConnectionRefusedError):
        return HttpError("refused", "connection refused (nothing is listening on that port)")
    if isinstance(reason, socket.gaierror):
        return HttpError("dns", f"host name could not be resolved ({reason})")
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in (51, 65, 64, 113):
        return HttpError("unreachable", f"host unreachable ({reason})")
    return HttpError("other", str(reason))


def http_request(method: str, url: str, body: Optional[Dict[str, Any]] = None,
                 headers: Optional[Dict[str, str]] = None,
                 timeout: float = 3.0) -> Tuple[int, str]:
    """Send a request and return (status, text). HTTP error statuses are
    returned, not raised; network failures raise HttpError."""
    data = None
    hdrs = {"Accept": "application/json", "User-Agent": "local-ai-launcher"}
    if headers:
        hdrs.update(headers)
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            text = e.read().decode("utf-8", "replace")
        except Exception:
            text = ""
        return e.code, text
    except urllib.error.URLError as e:
        raise _classify_url_error(e)
    except socket.timeout:
        raise HttpError("timeout", "connection timed out")
    except ConnectionResetError:
        raise HttpError("other", "connection reset by the server")
    except ValueError as e:  # malformed URL that slipped through
        raise HttpError("other", f"invalid URL ({e})")


def http_json(method: str, url: str, body: Optional[Dict[str, Any]] = None,
              headers: Optional[Dict[str, str]] = None,
              timeout: float = 3.0) -> Tuple[int, Any]:
    """Like http_request but parses JSON. Raises HttpError(kind='http') for
    non-2xx statuses and HttpError(kind='invalid_json') for non-JSON bodies."""
    status, text = http_request(method, url, body=body, headers=headers, timeout=timeout)
    if status < 200 or status >= 300:
        raise HttpError("http", f"HTTP {status}", status=status, body=text[:500])
    try:
        return status, json.loads(text)
    except ValueError:
        raise HttpError("invalid_json", "the server did not return JSON", status=status,
                        body=text[:200])


def which(cmd: str, extra_dirs: Iterable[str] = ()) -> Optional[str]:
    import shutil

    found = shutil.which(cmd)
    if found:
        return found
    for d in extra_dirs:
        p = os.path.join(os.path.expanduser(d), cmd)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def cli_version(path: str) -> Tuple[str, Optional[Tuple[int, ...]]]:
    """Run `<cli> --version` and return (text, parsed version tuple)."""
    import re
    import subprocess

    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15,
                             stdin=subprocess.DEVNULL)
        text = (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr) else ""
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unknown ({e})", None
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return text, (tuple(int(x) for x in m.groups()) if m else None)


def shell_quote_cmd(argv: List[str]) -> str:
    import shlex

    return " ".join(shlex.quote(a) for a in argv)


SHIM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compat_shim.py")


def start_compat_shim(upstream: str, timeout: float = 10.0, resolve_tool_refs: bool = False) -> int:
    """Start launcher/compat_shim.py in its own session and return its port.

    It listens on 127.0.0.1 only and watches this process ID, which the agent
    CLI inherits through exec(), so it exits when the agent session ends."""
    import select
    import subprocess

    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", SHIM_PATH, "--upstream", upstream,
             "--watch-pid", str(os.getpid())]
            + (["--resolve-tool-refs"] if resolve_tool_refs else []),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True)
    except OSError as e:
        raise LauncherError(f"Could not start the compatibility shim: {e}",
                            hint="Retry with --no-shim to talk to the server directly.")
    assert proc.stdout is not None
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    line = proc.stdout.readline().decode("ascii", "replace").strip() if ready else ""
    proc.stdout.close()
    if not line.startswith("PORT "):
        proc.kill()
        raise LauncherError("The compatibility shim did not start.",
                            hint="Retry with --no-shim to talk to the server directly.")
    return int(line.split()[1])
