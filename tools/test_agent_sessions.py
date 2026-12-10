#!/usr/bin/env python3
"""Unit tests for tools/agent_sessions.py, the session set of bench_serve.py's
agent mode (run: python3 tools/test_agent_sessions.py)."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_sessions as A  # noqa: E402

# The default set (8 sessions, 4 turns, 10k-40k tokens, seed 7). A change to
# the generator changes every result measured on it: bump this on purpose,
# and say so where the results are reported.
DEFAULT_SHA256 = "f86bf6e288d9669e4dd87a495454d51d4734bc0308e9a13255a88ba5b1df8bf8"


class SessionSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sessions = A.build_sessions(8, 4, 10000, 40000, 7)

    def test_default_set_is_pinned(self):
        self.assertEqual(A.digest(self.sessions), DEFAULT_SHA256)

    def test_canonical_reply_scores_ok(self):
        # The replayed reply is what a correct model would send.
        for s in self.sessions:
            for t in s["turns"]:
                fn = t["reply"]["tool_calls"][0]["function"]
                verdict = A.score_call(t["expect"], [(fn["name"], fn["arguments"])],
                                       t["reply"]["content"])
                self.assertEqual(verdict, "ok", (s["id"], t["expect"]))

    def test_each_turn_extends_the_previous_request(self):
        # Every turn is a returning turn: a prefix cache can reuse the whole
        # previous request.
        for s in self.sessions:
            for k in range(1, len(s["turns"])):
                prev, cur = A.request_messages(s, k - 1), A.request_messages(s, k)
                self.assertEqual(cur[:len(prev)], prev, (s["id"], k))
                self.assertEqual(len(cur), len(prev) + 3)

    def test_requests_fit_davros_message_cap(self):
        for s in self.sessions:
            last = A.request_messages(s, len(s["turns"]) - 1)
            self.assertLessEqual(len(last), A.MAX_MESSAGES, s["id"])

    def test_history_follows_the_target_size(self):
        # Larger targets get longer histories: the set spans the range asked for.
        sizes = sorted((s["prefix_tokens_target"], len(json.dumps(s["messages"])))
                       for s in self.sessions)
        self.assertGreater(sizes[-1][1], 2 * sizes[0][1])
        for target, chars in sizes:
            self.assertGreater(chars / A.CHARS_PER_TOKEN, 0.8 * target)

    def test_seed_and_tag_change_the_set(self):
        other = A.build_sessions(8, 4, 10000, 40000, 8)
        tagged = A.build_sessions(8, 4, 10000, 40000, 7, "r0c1-")
        self.assertNotEqual(A.digest(other), DEFAULT_SHA256)
        self.assertNotEqual(A.digest(tagged), DEFAULT_SHA256)


class ScoreCall(unittest.TestCase):
    expect = {"name": "read_file", "args": {"path": "billing/rate.py"}}

    def score(self, calls, content=""):
        return A.score_call(self.expect, calls, content)

    def test_verdicts(self):
        self.assertEqual(self.score([("read_file", '{"path": "billing/rate.py"}')]), "ok")
        extra = '{"path": "billing/rate.py", "start_line": 1}'
        self.assertEqual(self.score([("read_file", extra)]), "ok")
        self.assertEqual(self.score([("search", '{"path": "billing/rate.py"}')]), "wrong_call")
        self.assertEqual(self.score([("read_file", '{"path": "billing/other.py"}')]), "wrong_call")
        self.assertEqual(self.score([("read_file", '{"path": ')]), "bad_args")
        self.assertEqual(self.score([("read_file", '["billing/rate.py"]')]), "bad_args")
        self.assertEqual(self.score([], "I'll read it."), "no_call")
        self.assertEqual(self.score([], '<tool_call>\n{"name": "read_file"'), "unparsed")

    def test_any_needs_a_non_empty_string(self):
        expect = {"name": "write_file", "args": {"path": "a.py", "content": A.ANY}}
        good = '{"path": "a.py", "content": "x"}'
        self.assertEqual(A.score_call(expect, [("write_file", good)], ""), "ok")
        for bad in ('{"path": "a.py", "content": " "}', '{"path": "a.py", "content": 3}',
                    '{"path": "a.py"}'):
            self.assertEqual(A.score_call(expect, [("write_file", bad)], ""), "wrong_call", bad)


class MergeToolDeltas(unittest.TestCase):
    def test_pieces_and_whole_calls(self):
        calls = {}
        A.merge_tool_deltas(calls, [{"index": 0, "id": "c", "function": {"name": "search",
                                                                        "arguments": ""}}])
        A.merge_tool_deltas(calls, [{"index": 0, "function": {"arguments": '{"pattern"'}}])
        A.merge_tool_deltas(calls, [{"index": 0, "function": {"arguments": ': "x"}'}}])
        A.merge_tool_deltas(calls, [{"index": 1, "function": {"name": "read_file",
                                                             "arguments": '{"path": "a"}'}}])
        A.merge_tool_deltas(calls, None)
        self.assertEqual(calls, {0: ["search", '{"pattern": "x"}'],
                                 1: ["read_file", '{"path": "a"}']})


if __name__ == "__main__":
    unittest.main()
