"""Tests for the compatibility shim used by claude-local and codex-local."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import FakeLMStudio  # noqa: E402
from launcher.compat_shim import fold_responses_input, fold_system_messages  # noqa: E402

SHIM = ROOT / "launcher" / "compat_shim.py"


class FoldTests(unittest.TestCase):
    def test_system_after_user_is_appended_to_it(self):
        body = {"messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "system", "content": "# Environment\ncwd: /x"},
        ]}
        self.assertEqual(fold_system_messages(body), 1)
        self.assertEqual([m["role"] for m in body["messages"]], ["user"])
        blocks = body["messages"][0]["content"]
        self.assertEqual(blocks[0], {"type": "text", "text": "hi"})
        self.assertEqual(blocks[1]["text"],
                         "<system-reminder>\n# Environment\ncwd: /x\n</system-reminder>")

    def test_system_after_assistant_goes_to_next_user_after_tool_results(self):
        tool_result = {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
        body = {"messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                                               "input": {}}]},
            {"role": "system", "content": [{"type": "text", "text": "note"}]},
            {"role": "user", "content": [tool_result]},
        ]}
        self.assertEqual(fold_system_messages(body), 1)
        roles = [m["role"] for m in body["messages"]]
        self.assertEqual(roles, ["user", "assistant", "user"])
        last = body["messages"][2]["content"]
        self.assertEqual(last[0], tool_result)  # tool_result stays first
        self.assertIn("note", last[1]["text"])

    def test_trailing_system_without_user(self):
        body = {"messages": [{"role": "assistant", "content": "a"},
                             {"role": "system", "content": "s"}]}
        fold_system_messages(body)
        self.assertEqual([m["role"] for m in body["messages"]], ["assistant", "user"])

    def test_untouched_without_system_messages(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "system": "top"}
        before = json.dumps(body)
        self.assertEqual(fold_system_messages(body), 0)
        self.assertEqual(json.dumps(body), before)


class ResponsesFoldTests(unittest.TestCase):
    """Codex 0.166 starts `input` with two developer messages."""

    def codex_body(self):
        return {"model": "m", "input": [
            {"type": "message", "role": "developer",
             "content": [{"type": "input_text", "text": "perms"}]},
            {"type": "message", "role": "developer",
             "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]},
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "agents.md"}]},
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "Reply OK"}]},
        ]}

    def test_leading_developer_messages_merge_into_one(self):
        body = self.codex_body()
        self.assertEqual(fold_responses_input(body), 2)
        roles = [it["role"] for it in body["input"]]
        self.assertEqual(roles, ["developer", "user", "user"])
        self.assertEqual([b["text"] for b in body["input"][0]["content"]], ["perms", "a", "b"])

    def test_leading_developer_messages_go_into_instructions(self):
        body = self.codex_body()
        body["instructions"] = "base"
        fold_responses_input(body)
        self.assertEqual(body["instructions"], "base\n\nperms\n\na\nb")
        self.assertEqual([it["role"] for it in body["input"]], ["user", "user"])

    def test_later_developer_message_becomes_user_reminder(self):
        body = {"input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "ok"},
            {"type": "message", "role": "developer", "content": "env changed"},
        ]}
        self.assertEqual(fold_responses_input(body), 1)
        last = body["input"][-1]
        self.assertEqual(last["role"], "user")
        self.assertIn("<system-reminder>\nenv changed\n</system-reminder>",
                      last["content"][0]["text"])
        self.assertEqual(body["input"][1]["type"], "function_call")

    def test_single_leading_developer_untouched(self):
        body = {"input": [{"type": "message", "role": "developer", "content": "x"},
                          {"type": "message", "role": "user", "content": "y"}]}
        before = json.dumps(body)
        self.assertEqual(fold_responses_input(body), 0)
        self.assertEqual(json.dumps(body), before)


class ShimProcessTests(unittest.TestCase):
    def start(self, upstream: str, watch_pid: int):
        proc = subprocess.Popen([sys.executable, "-I", str(SHIM), "--upstream", upstream,
                                 "--watch-pid", str(watch_pid)],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        line = proc.stdout.readline().decode().strip()
        proc.stdout.close()
        self.assertTrue(line.startswith("PORT "), line)
        return proc, int(line.split()[1])

    def test_forwards_folds_streams_and_exits_with_session(self):
        session = subprocess.Popen(["sleep", "60"])
        with FakeLMStudio() as srv:
            shim, port = self.start(srv.url, session.pid)
            try:
                # 1. non-streaming request: folded body arrives upstream, reply passes back
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                req = {"model": "m", "max_tokens": 5, "messages": [
                    {"role": "user", "content": "hi"}, {"role": "system", "content": "env"}]}
                conn.request("POST", "/v1/messages", body=json.dumps(req),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer lmstudio",
                                      "anthropic-version": "2023-06-01"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read()), {"ok": True})
                method, path, body, auth = srv.requests[-1]
                self.assertEqual(path, "/v1/messages")
                self.assertEqual(auth, "Bearer lmstudio")
                self.assertEqual([m["role"] for m in body["messages"]], ["user"])

                # 2. streaming: the first event arrives before the server finishes
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                t0 = time.time()
                conn.request("POST", "/v1/messages",
                             body=json.dumps(dict(req, stream=True)),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                first = resp.read1(100) if hasattr(resp, "read1") else resp.read(10)
                t_first = time.time() - t0
                rest = resp.read()
                self.assertIn(b"event: one", first)
                self.assertLess(t_first, 0.6)
                self.assertIn(b"event: two", first + rest)

                # 3. GET passes through
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", "/v1/models")
                self.assertEqual(conn.getresponse().status, 200)

                # 4. Codex's Responses request is folded too
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", "/v1/responses", body=json.dumps(
                    ResponsesFoldTests().codex_body()),
                    headers={"Content-Type": "application/json"})
                self.assertEqual(conn.getresponse().status, 200)
                _, path, body, _ = srv.requests[-1]
                self.assertEqual(path, "/v1/responses")
                self.assertEqual([it["role"] for it in body["input"]],
                                 ["developer", "user", "user"])

                # 5. Codex's model-catalog request gets an empty catalog, not LM Studio's list
                n_before = len(srv.requests)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", "/v1/models?client_version=0.166.0")
                resp = conn.getresponse()
                self.assertEqual(json.loads(resp.read()), {"models": []})
                self.assertEqual(len(srv.requests), n_before)
            finally:
                session.kill()
                session.wait()
            # 6. the shim exits once the watched session is gone
            try:
                shim.wait(timeout=5)
            except subprocess.TimeoutExpired:
                shim.kill()
                self.fail("shim did not exit after the session ended")

    def test_upstream_down_gives_clear_error(self):
        session = subprocess.Popen(["sleep", "60"])
        shim, port = self.start("http://127.0.0.1:9", session.pid)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages", body=b"{}",
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 502)
            self.assertIn("local-ai-launcher shim", resp.read().decode())
        finally:
            session.kill()
            session.wait()
            shim.wait(timeout=5)

    def test_listens_on_loopback_only(self):
        session = subprocess.Popen(["sleep", "60"])
        shim, port = self.start("http://127.0.0.1:9", session.pid)
        try:
            out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
                                 capture_output=True, text=True).stdout
            self.assertIn(f"127.0.0.1:{port}", out)
            self.assertNotIn(f"*:{port}", out)
        finally:
            session.kill()
            session.wait()
            shim.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
