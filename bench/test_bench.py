#!/usr/bin/env python3
"""Tests for the cache scoring rules: python3 bench/test_bench.py

A replay that passes means little unless the scorer notices a broken prefix, so most of these
feed it a deliberate mistake.
"""

from __future__ import annotations

import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
