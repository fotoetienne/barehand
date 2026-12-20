#!/usr/bin/env python3
"""Tests for the cache scoring rules: python3 bench/test_bench.py

A replay that passes means little unless the scorer notices a broken prefix, so most of these
feed it a deliberate mistake.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
import cache_replay  # noqa: E402
import harness  # noqa: E402

MARK = {"cache_control": {"type": "ephemeral"}}
BIG = "x" * 6000  # 1,500 tokens


def text(t, **extra):
    return {"type": "text", "text": t, **extra}


def messages_request(*messages, **extra):
    return {"model": "m", "system": "s", "tools": [], "messages": [
        {"role": role, "content": content} for role, content in messages], **extra}


class Replay:
    """Scores request bodies the way the mock server does."""

    def __init__(self, provider):
        self.provider = provider
        self.cache = harness.AnthropicCache() if provider == "anthropic" else harness.OpenAICache()
        self.requests = []

    def send(self, body):
        units, images = harness.split_units(self.provider, body)
        cached, written = self.cache.score(body, units)
        self.requests.append(harness.Request(self.provider, body, units, images, cached, written))
        return self.requests[-1]


class AnthropicTest(unittest.TestCase):
    def setUp(self):
        self.replay = Replay("anthropic")

    def test_appending_reads_the_whole_previous_request(self):
        first = self.replay.send(messages_request(("user", [text(BIG)]), **MARK))
        second = self.replay.send(messages_request(("user", [text(BIG)]), ("assistant", [text("ok")]), **MARK))
        self.assertEqual((first.cached, first.written), (0, first.tokens))
        self.assertEqual((second.cached, second.written), (first.tokens, second.tokens - first.tokens))
        self.assertEqual(cache_replay.check_prefix(self.replay.requests), [])

    def test_a_role_flip_is_a_miss(self):
        self.replay.send(messages_request(("user", [text(BIG)]), ("system", [text("status")]), **MARK))
        flipped = self.replay.send(messages_request(
            ("user", [text(BIG)]), ("user", [text("status")]), ("user", [text("next")]), **MARK))
        self.assertEqual(flipped.cached, 0)
        self.assertEqual(len(cache_replay.check_prefix(self.replay.requests)), 2)

    def test_lookback_ends_after_20_blocks(self):
        self.replay.send(messages_request(("user", [text(BIG)]), **MARK))
        for new, hits in ((19, True), (20, False)):
            with self.subTest(new=new):
                replay = Replay("anthropic")
                first = replay.send(messages_request(("user", [text(BIG)]), **MARK))
                blocks = [text(str(i)) for i in range(new)]
                second = replay.send(messages_request(("user", [text(BIG)]), ("assistant", blocks), **MARK))
                self.assertEqual(second.cached, first.tokens if hits else 0)
                self.assertEqual(not cache_replay.check_prefix(replay.requests), hits)

    def test_request_settings_take_no_lookback_position(self):
        for new, hits in ((19, True), (20, False)):  # the system block is one position itself
            with self.subTest(new=new):
                replay = Replay("anthropic")
                first = replay.send(messages_request(("user", [text("hi")]), system=[text(BIG, **MARK)]))
                blocks = [text(str(i)) for i in range(new)]
                second = replay.send(messages_request(("user", blocks), system=[text(BIG)], **MARK))
                self.assertGreater(first.written, 0)
                self.assertEqual(second.cached, first.written if hits else 0)

    def test_a_run_of_tool_calls_is_one_lookback_position(self):
        first = self.replay.send(messages_request(("user", [text(BIG)]), **MARK))
        calls = [{"type": "tool_use", "id": str(i), "name": "bash", "input": {}} for i in range(30)]
        results = [{"type": "tool_result", "tool_use_id": str(i), "content": "ok"} for i in range(30)]
        second = self.replay.send(messages_request(
            ("user", [text(BIG)]), ("assistant", calls), ("user", results), **MARK))
        self.assertEqual(second.cached, first.tokens)

    def test_the_first_image_drops_the_messages_and_later_ones_do_not(self):
        def image(data):
            return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}

        blocks = [text(BIG)]
        hits = []
        for new in (text("a"), image("AAAA"), image("BBBB")):
            blocks = [*blocks, new]
            hits.append(self.replay.send(messages_request(("user", blocks), **MARK)).cached)
        self.assertEqual(hits, [0, 0, self.replay.requests[1].tokens])
        self.assertEqual(cache_replay.check_prefix(self.replay.requests), [])

    def test_an_explicit_breakpoint_reaches_past_the_lookback(self):
        first = self.replay.send(messages_request(("user", [text(BIG)]), **MARK))
        blocks = [text(str(i)) for i in range(30)]
        second = self.replay.send(messages_request(("user", [text(BIG, **MARK)]), ("assistant", blocks), **MARK))
        self.assertEqual(second.cached, first.tokens)

    def test_nothing_is_cached_without_a_breakpoint_or_below_the_minimum(self):
        for body in (messages_request(("user", [text(BIG)])), messages_request(("user", [text("hi")]), **MARK)):
            replay = Replay("anthropic")
            replay.send(body)
            self.assertEqual((replay.send(body).cached, replay.requests[0].written), (0, 0))

    def test_changed_thinking_drops_the_messages(self):
        self.replay.send(messages_request(("user", [text(BIG)]), **MARK))
        changed = messages_request(("user", [text(BIG)]), thinking={"type": "adaptive"}, **MARK)
        self.assertEqual(self.replay.send(changed).cached, 0)

    def test_five_breakpoints_are_rejected(self):
        blocks = [text(str(i), **MARK) for i in range(4)] + [text("last")]
        with self.assertRaisesRegex(ValueError, "5 cache breakpoints"):
            self.replay.send(messages_request(("user", blocks), **MARK))


class OpenAITest(unittest.TestCase):
    def send(self, replay, *items, key="k"):
        return replay.send({"model": "m", "instructions": "s", "tools": [], "input": list(items),
                            "prompt_cache_key": key})

    def test_hits_come_in_steps_and_need_the_minimum(self):
        replay = Replay("openai-responses")
        first = self.send(replay, text(BIG))
        second = self.send(replay, text(BIG), text("more"))
        self.assertEqual(second.cached, first.tokens // 128 * 128)
        short = Replay("openai-responses")
        self.send(short, text("x" * 3000))
        self.assertEqual(self.send(short, text("x" * 3000)).cached, 0)

    def test_another_cache_key_is_a_miss(self):
        replay = Replay("openai-responses")
        self.send(replay, text(BIG))
        self.assertEqual(self.send(replay, text(BIG), key="other").cached, 0)

    def test_reordered_keys_and_changed_images_break_the_prefix(self):
        image = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        for before, after in ((text(BIG), {"text": BIG, "type": "text"}),
                              (image, {**image, "image_url": "data:image/png;base64,BBBB"})):
            replay = Replay("openai-responses")
            self.send(replay, text(BIG), before)
            self.send(replay, text(BIG), after, text("more"))
            self.assertIn("changed item 2", cache_replay.check_prefix(replay.requests)[0])


class MeasureTest(unittest.TestCase):
    def peak(self, *command):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report"
            subprocess.run(harness.launcher(report) + list(command), check=True, stdout=subprocess.DEVNULL)
            return harness.read_report(report)

    def test_the_peak_is_the_commands_own(self):
        ballast = bytearray(b"x" * (100 << 20))  # this process must not count
        code, peak = self.peak("/bin/echo")
        self.assertEqual(code, 0)
        self.assertLess(peak, 40)
        del ballast

    def test_a_late_peak_and_the_exit_code_are_reported(self):
        code, peak = self.peak(sys.executable, "-c", "import sys; b = b'x' * (90 << 20); sys.exit(3)")
        self.assertEqual(code, 3)
        self.assertGreater(peak, 90)


class ElapsedTest(unittest.TestCase):
    def test_interpreter_startup_is_not_counted(self):
        # An interpreter that takes 300 ms to start, timing a command that takes next to nothing.
        code = "import sys, time; time.sleep(0.3); sys.path.insert(0, sys.argv[1]); " \
               "import harness; print(harness.elapsed_ms(['/bin/echo', 'hi']))"
        samples = [eval(subprocess.run([sys.executable, "-B", "-c", code, str(harness.REPO / "bench")], check=True,
                                       capture_output=True, text=True).stdout) for _ in range(3)]
        self.assertEqual(samples[0][1], "hi")
        self.assertLess(min(ms for ms, _ in samples), 200)


class ReplyTest(unittest.TestCase):
    def test_a_request_that_does_not_stream_gets_one_json_object(self):
        for provider in harness.MODELS:
            for body, kind in (({"stream": True}, "text/event-stream"), ({"stream": False}, "application/json"),
                               ({}, "application/json")):
                with self.subTest(provider=provider, body=body):
                    req = harness.Request(provider, body, [], [], 0, 0)
                    got, out = harness.render_reply(req, 0, harness.Reply(commands=["true"]))
                    self.assertEqual(got, kind)
                    if kind == "application/json":
                        self.assertIn("usage", json.loads(out))


BINARY = Path(os.environ.get("BAREHAND_BIN") or harness.REPO / "target/release/barehand").resolve()
FAKE_DOCKER = """#!/bin/sh
case "$1 $3 $4" in
  "$FAIL"*) echo "fake failure" >&2; exit 1 ;;
  "exec uname -m") echo x86_64 ;;
  "exec /barehand --version") echo barehand 1.2.3 ;;
  "exec sh -c") exit 1 ;;
esac
"""


@unittest.skipUnless(os.access(BINARY, os.X_OK), "needs target/release/barehand")
class OverheadTest(unittest.TestCase):
    def run_script(self, fail):
        """Runs overhead.sh with a `docker` whose command that starts with `fail` fails."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("docker", FAKE_DOCKER), ("python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')):
                (Path(tmp) / name).write_text(text)
                (Path(tmp) / name).chmod(0o755)
            # A short PATH, so that no real competitor is timed.
            env = {"PATH": f"{tmp}:/usr/bin:/bin", "FAIL": fail, "BENCH_RUNS": "1", "BENCH_TURNS": "2",
                   "BAREHAND_MUSL_BIN": str(BINARY)}
            return subprocess.run(["bash", str(harness.REPO / "bench/overhead.sh"), str(BINARY)], env=env,
                                  capture_output=True, text=True, timeout=120)

    def test_a_container_failure_is_named_and_memory_is_still_measured(self):
        for fail, message in (("cp", "cannot copy"), ("exec /barehand", "does not run in the container")):
            with self.subTest(fail=fail):
                r = self.run_script(fail)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertRegex(r.stdout, f"FAILED .*{message}")
                self.assertRegex(r.stdout, r"MB over 2 turns")

    def test_a_working_container_is_a_success(self):
        r = self.run_script("nothing")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("run barehand 1.2.3", r.stdout)


if __name__ == "__main__":
    unittest.main()
