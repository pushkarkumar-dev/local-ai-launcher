"""Terminal menus: arrow keys on a real terminal, numbered prompts otherwise.

Input is read from /dev/tty, so the agent's own stdin (for example a piped
prompt for `claude -p`) is left alone. Output goes to stderr, so stdout
belongs to the launched CLI.
"""

from __future__ import annotations

import os
import re
import select
import shutil
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from .common import Cancelled, LauncherError, Style

try:  # POSIX only; the launcher targets macOS / Linux
    import termios
    import tty as _tty
except ImportError:  # pragma: no cover
    termios = None
    _tty = None

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@dataclass
class MenuItem:
    label: str
    details: List[str] = field(default_factory=list)
    tag: str = ""          # short status shown after the label, e.g. [RUNNING]
    tag_style: str = ""    # green | red | yellow | dim


def visible_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def truncate(s: str, width: int) -> str:
    """Truncate a plain (unstyled) string to width columns."""
    if width <= 1 or len(s) <= width:
        return s
    return s[: width - 1] + "…"


def _parse_numbers(raw: str, n: int) -> Optional[List[int]]:
    """'1,3 5-7' → [0, 2, 4, 5, 6] (0-based, sorted). None if anything is invalid."""
    picked = set()
    for part in raw.replace(",", " ").split():
        lo, dash, hi = part.partition("-")
        if not lo.isdigit() or (dash and not hi.isdigit()):
            return None
        a, b = int(lo), int(hi) if dash else int(lo)
        if not (1 <= a <= b <= n):
            return None
        picked.update(range(a - 1, b))
    return sorted(picked)


class TerminalUI:
    def __init__(self) -> None:
        self.tty_fd: Optional[int] = None
        if os.environ.get("LOCAL_AI_LAUNCHER_NO_TTY") != "1":
            try:
                self.tty_fd = os.open("/dev/tty", os.O_RDWR)
            except OSError:
                self.tty_fd = None
        self.interactive = self.tty_fd is not None
        self.out = sys.stderr
        self._out_is_tty = False
        try:
            self._out_is_tty = sys.stderr.isatty()
        except Exception:
            pass
        if not self._out_is_tty and self.interactive:
            self.out = os.fdopen(os.dup(self.tty_fd), "w", buffering=1, encoding="utf-8")
            self._out_is_tty = True
        self.arrow = (
            self.interactive
            and self._out_is_tty
            and termios is not None
            and os.environ.get("TERM", "") != "dumb"
            and os.environ.get("LOCAL_AI_LAUNCHER_PLAIN_MENU") != "1"
        )
        self.style = Style(self.out)

    # ------------------------------------------------------------------ io
    def write(self, text: str = "") -> None:
        self.out.write(text)
        self.out.flush()

    def line(self, text: str = "") -> None:
        self.write(text + "\n")

    def _size(self):
        # Python 3.9 returns 0 (not the fallback) for terminals that report 0x0.
        size = shutil.get_terminal_size((100, 30))
        if (not size.columns or not size.lines) and self.tty_fd is not None:
            try:
                size = os.get_terminal_size(self.tty_fd)
            except OSError:
                pass
        return (size.columns or 100), (size.lines or 30)

    def width(self) -> int:
        return max(40, self._size()[0])

    def height(self) -> int:
        return max(10, self._size()[1])

    def _read_key(self) -> bytes:
        assert self.tty_fd is not None
        ch = os.read(self.tty_fd, 1)
        if ch == b"\x1b":
            seq = b""
            while True:
                r, _, _ = select.select([self.tty_fd], [], [], 0.05)
                if not r:
                    break
                seq += os.read(self.tty_fd, 1)
                if len(seq) >= 2 and (seq[-1:].isalpha() or seq[-1:] == b"~"):
                    break
            return b"\x1b" + seq
        return ch

    def _read_line(self, prompt: str) -> str:
        self.write(prompt)
        assert self.tty_fd is not None
        buf = b""
        while True:
            ch = os.read(self.tty_fd, 1)
            if not ch or ch == b"\x04":
                raise Cancelled()
            if ch in (b"\n", b"\r"):
                return buf.decode("utf-8", "replace").strip()
            buf += ch

    # --------------------------------------------------------------- banner
    def banner(self, subtitle: str) -> None:
        s = self.style
        bar = "=" * 44
        self.line(s.cyan(bar))
        self.line(s.bold("        LOCAL AI CODING AGENTS"))
        self.line(s.dim(f"        {subtitle}"))
        self.line(s.cyan(bar))
        self.line()

    def _tag(self, item: MenuItem) -> str:
        if not item.tag:
            return ""
        fn = {"green": self.style.green, "red": self.style.red,
              "yellow": self.style.yellow, "dim": self.style.dim}.get(item.tag_style)
        return fn(item.tag) if fn else item.tag

    # ---------------------------------------------------------------- select
    def select(self, prompt: str, items: List[MenuItem], default: int = 0) -> int:
        if not items:
            raise ValueError("select() needs at least one item")
        if self.arrow:
            return self._select_arrow(prompt, items, default)
        if self.interactive:
            return self._select_numeric(prompt, items, default)
        raise LauncherError(
            f"{prompt} needs an interactive terminal, and none is available.",
            hint="Pass the choice on the command line instead: --provider, --url and --model.",
        )

    def _item_lines(self, items: List[MenuItem], cursor: Optional[int],
                    details_for_all: bool) -> List[str]:
        s = self.style
        width = self.width()
        num_w = len(str(len(items)))
        lines: List[str] = []
        for i, it in enumerate(items):
            selected = cursor == i
            marker = "❯" if selected else " "
            num = f"{i + 1}.".rjust(num_w + 1)
            tag = f"  {it.tag}" if it.tag else ""
            head = truncate(f"{marker} {num} {it.label}", width - visible_len(tag) - 1)
            if selected:
                head = s.cyan(s.bold(head))
            lines.append(head + (f"  {self._tag(it)}" if it.tag else ""))
            if details_for_all or selected or cursor is None:
                indent = " " * (num_w + 4)
                for d in it.details:
                    lines.append(s.dim(truncate(indent + d, width - 1)))
            if details_for_all or cursor is None:
                if it.details and i != len(items) - 1:
                    lines.append("")
        return lines

    def _select_arrow(self, prompt: str, items: List[MenuItem], default: int) -> int:
        s = self.style
        assert self.tty_fd is not None
        fd = self.tty_fd
        cursor = max(0, min(default, len(items) - 1))
        digits = ""
        hint = s.dim("↑/↓ or j/k move · Enter select · number jump · q/Esc cancel")

        full = self._item_lines(items, cursor, details_for_all=True)
        details_for_all = len(full) + 4 < self.height()

        old_attrs = termios.tcgetattr(fd)
        drawn = 0

        def render() -> None:
            nonlocal drawn
            body = [s.bold(prompt), ""] + self._item_lines(items, cursor, details_for_all)
            body += ["", hint + (s.yellow(f"   typed: {digits}") if digits else "")]
            out = ""
            if drawn:
                out += f"\033[{drawn}F"
            out += "\033[J" + "\n".join(body) + "\n"
            self.write(out)
            drawn = len(body)

        def finish(text: str) -> None:
            self.write(f"\033[{drawn}F\033[J" + text + "\n")

        try:
            _tty.setcbreak(fd)
            self.write("\033[?25l")
            render()
            while True:
                key = self._read_key()
                if key in (b"\x1b[A", b"\x1bOA", b"k"):
                    cursor = (cursor - 1) % len(items)
                    digits = ""
                elif key in (b"\x1b[B", b"\x1bOB", b"j", b"\t"):
                    cursor = (cursor + 1) % len(items)
                    digits = ""
                elif key in (b"\x1b[H", b"\x1bOH", b"g"):
                    cursor, digits = 0, ""
                elif key in (b"\x1b[F", b"\x1bOF", b"G"):
                    cursor, digits = len(items) - 1, ""
                elif key in (b"\r", b"\n"):
                    break
                elif key in (b"q", b"Q", b"\x1b", b"\x04", b"\x03"):
                    raise Cancelled()
                elif key in (b"\x7f", b"\x08"):
                    digits = digits[:-1]
                elif key.isdigit():
                    cand = digits + key.decode()
                    n = int(cand)
                    if 1 <= n <= len(items):
                        digits = cand
                        cursor = n - 1
                        if n * 10 > len(items):  # no longer number can start with this
                            break
                    else:
                        digits = ""
                else:
                    continue
                render()
        except KeyboardInterrupt:
            raise Cancelled()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            self.write("\033[?25h")
        if drawn:
            finish(s.green("✔ ") + s.bold(prompt) + " " + items[cursor].label)
        return cursor

    def _select_numeric(self, prompt: str, items: List[MenuItem], default: int) -> int:
        s = self.style
        self.line(s.bold(prompt))
        self.line()
        for ln in self._item_lines(items, None, details_for_all=True):
            self.line(ln)
        self.line()
        n = len(items)
        try:
            while True:
                raw = self._read_line(f"Select [1-{n}, Enter = {default + 1}, q = cancel]: ")
                if raw.lower() in ("q", "quit", "exit"):
                    raise Cancelled()
                if raw == "":
                    choice = default
                elif raw.isdigit() and 1 <= int(raw) <= n:
                    choice = int(raw) - 1
                else:
                    self.line(s.yellow(f"Please enter a number between 1 and {n}."))
                    continue
                self.line(s.green("✔ ") + items[choice].label)
                return choice
        except KeyboardInterrupt:
            raise Cancelled()

    # ----------------------------------------------------------- multiselect
    def multiselect(self, prompt: str, items: List[MenuItem], checked: List[bool],
                    hint: str = "") -> List[int]:
        """Checklist. Returns the indices of the ticked items (may be empty)."""
        if not items:
            return []
        checked = list(checked) + [False] * (len(items) - len(checked))
        if self.arrow:
            return self._multi_arrow(prompt, items, checked)
        if self.interactive:
            return self._multi_numeric(prompt, items, checked)
        raise LauncherError(f"{prompt} needs an interactive terminal, and none is available.",
                            hint=hint)

    def _multi_lines(self, items: List[MenuItem], checked: List[bool],
                     cursor: Optional[int]) -> List[str]:
        s = self.style
        width = self.width()
        num_w = len(str(len(items)))
        lines: List[str] = []
        for i, it in enumerate(items):
            here = cursor == i
            marker = "❯" if here else " "
            box = "[x]" if checked[i] else "[ ]"
            num = f"{i + 1}.".rjust(num_w + 1)
            tag = f"  {it.tag}" if it.tag else ""
            head = truncate(f"{marker} {num} {box} {it.label}", width - visible_len(tag) - 1)
            if here:
                head = s.cyan(s.bold(head))
            elif checked[i]:
                head = s.green(head)
            lines.append(head + (f"  {self._tag(it)}" if it.tag else ""))
            if here or cursor is None:
                indent = " " * (num_w + 8)
                for d in it.details:
                    lines.append(s.dim(truncate(indent + d, width - 1)))
        return lines

    def _multi_arrow(self, prompt: str, items: List[MenuItem], checked: List[bool]) -> List[int]:
        s = self.style
        assert self.tty_fd is not None
        fd = self.tty_fd
        cursor = 0
        hint = s.dim("↑/↓ move · Space tick · a all/none · Enter done · q/Esc cancel")
        old_attrs = termios.tcgetattr(fd)
        drawn = 0

        def render() -> None:
            nonlocal drawn
            n = sum(checked)
            body = [s.bold(prompt), ""] + self._multi_lines(items, checked, cursor)
            body += ["", hint + "   " + s.yellow(f"{n} of {len(items)} ticked")]
            out = f"\033[{drawn}F" if drawn else ""
            out += "\033[J" + "\n".join(body) + "\n"
            self.write(out)
            drawn = len(body)

        try:
            _tty.setcbreak(fd)
            self.write("\033[?25l")
            render()
            while True:
                key = self._read_key()
                if key in (b"\x1b[A", b"\x1bOA", b"k"):
                    cursor = (cursor - 1) % len(items)
                elif key in (b"\x1b[B", b"\x1bOB", b"j", b"\t"):
                    cursor = (cursor + 1) % len(items)
                elif key in (b"\x1b[H", b"\x1bOH", b"g"):
                    cursor = 0
                elif key in (b"\x1b[F", b"\x1bOF", b"G"):
                    cursor = len(items) - 1
                elif key in (b" ", b"x"):
                    checked[cursor] = not checked[cursor]
                elif key in (b"a", b"A"):
                    value = not all(checked)
                    checked[:] = [value] * len(items)
                elif key.isdigit() and 1 <= int(key) <= min(9, len(items)):
                    cursor = int(key) - 1
                    checked[cursor] = not checked[cursor]
                elif key in (b"\r", b"\n"):
                    break
                elif key in (b"q", b"Q", b"\x1b", b"\x04", b"\x03"):
                    raise Cancelled()
                else:
                    continue
                render()
        except KeyboardInterrupt:
            raise Cancelled()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            self.write("\033[?25h")
        picked = [i for i, c in enumerate(checked) if c]
        names = ", ".join(items[i].label for i in picked) or "none"
        self.write(f"\033[{drawn}F\033[J" + s.green("✔ ") + s.bold(prompt) + " " + names + "\n")
        return picked

    def _multi_numeric(self, prompt: str, items: List[MenuItem],
                       checked: List[bool]) -> List[int]:
        s = self.style
        self.line(s.bold(prompt))
        self.line()
        for ln in self._multi_lines(items, checked, None):
            self.line(ln)
        self.line()
        n = len(items)
        try:
            while True:
                raw = self._read_line(f"Numbers to load, e.g. 1,3,5-7 [Enter = the ticked ones, "
                                      f"0 = none, q = cancel]: ")
                if raw.lower() in ("q", "quit", "exit"):
                    raise Cancelled()
                if raw == "":
                    picked = [i for i, c in enumerate(checked) if c]
                elif raw == "0":
                    picked = []
                else:
                    picked = _parse_numbers(raw, n)
                    if picked is None:
                        self.line(s.yellow(f"Please enter numbers between 1 and {n}, "
                                           f"like 1,3 or 2-4."))
                        continue
                names = ", ".join(items[i].label for i in picked) or "none"
                self.line(s.green("✔ ") + names)
                return picked
        except KeyboardInterrupt:
            raise Cancelled()

    # --------------------------------------------------------------- confirm
    def confirm(self, prompt: str, default: bool = True) -> bool:
        s = self.style
        suffix = " [Y/n] " if default else " [y/N] "
        if not self.interactive:
            raise LauncherError(
                "Cannot ask for confirmation without an interactive terminal.",
                hint="Pass --yes to launch without the final confirmation.",
            )
        if not self.arrow:
            try:
                raw = self._read_line(s.bold(prompt) + suffix).lower()
            except KeyboardInterrupt:
                raise Cancelled()
            if raw in ("q", "quit"):
                raise Cancelled()
            if raw == "":
                return default
            return raw in ("y", "yes")

        assert self.tty_fd is not None
        fd = self.tty_fd
        old_attrs = termios.tcgetattr(fd)
        self.write(s.bold(prompt) + suffix)
        try:
            _tty.setcbreak(fd)
            while True:
                key = self._read_key()
                if key in (b"y", b"Y"):
                    answer = True
                elif key in (b"n", b"N"):
                    answer = False
                elif key in (b"\r", b"\n"):
                    answer = default
                elif key in (b"q", b"Q", b"\x1b", b"\x04", b"\x03"):
                    self.line()
                    raise Cancelled()
                else:
                    continue
                self.line(s.green("yes") if answer else s.red("no"))
                return answer
        except KeyboardInterrupt:
            self.line()
            raise Cancelled()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
