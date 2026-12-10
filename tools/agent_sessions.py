#!/usr/bin/env python3
"""A fixed, seeded set of agent-shaped chat sessions for bench_serve.py.

Each session is the traffic of an editor agent: one system prompt and four
tool definitions shared by every session (the agent harness), then a
history of earlier tool calls and their results (files read, searches,
command output) that brings each session's prompt to a seeded size between
the two bounds (10k to 40k tokens by default), then a few returning turns.
Each turn is a user instruction whose correct answer is one tool call; the
session records that call, a canonical assistant reply (a short sentence and
the call) and the tool's result.

bench_serve.py --prompt-set agent sends each turn with the conversation so
far and then appends the canonical reply and result, not the model's own
reply, so every engine sees byte-identical requests whatever it answered.
A consequence: an engine can reuse its KV only up to the end of the previous
request, not through the reply it generated.

The repository, its code and its command output are synthetic: generated
from word lists below, with no private data. The set depends only on the
arguments; test_agent_sessions.py pins its hash.

Usage: agent_sessions.py --dump sessions.json [--sessions 8] [--turns 4]
       [--prefix 10000:40000] [--seed 7]
"""
import argparse
import hashlib
import json
import random

# Characters per token of this text under Qwen2.5's tokenizer, measured with
# davros's /tokenize on the default set (tools/test_agent_sessions.py
# documents the figure); used only to size the history, and the bench
# reports the token counts the server saw.
CHARS_PER_TOKEN = 3.3

# davros reads at most 64 messages of a request (CHAT_MAX_MESSAGES); every
# request of the set stays under it, so the history holds at most this many
# earlier calls (a call and its result are two messages).
MAX_MESSAGES = 64
HISTORY_CALLS = 24

# Marks an argument whose value may be any non-empty string.
ANY = "<any non-empty string>"

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file from the repository and return its text with line numbers. "
                       "Use it before editing a file, and whenever the user asks to open, show "
                       "or look at one. Paths are relative to the repository root.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string",
                     "description": "File path relative to the repository root."},
            "start_line": {"type": "integer", "description": "First line to return (1-based)."},
            "end_line": {"type": "integer", "description": "Last line to return (inclusive)."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create or overwrite a file with the given content. Write the whole "
                       "file; the previous content is replaced. Create missing parent "
                       "directories.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string",
                     "description": "File path relative to the repository root."},
            "content": {"type": "string",
                        "description": "The complete new content of the file."}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_command",
        "description": "Run a shell command in the repository root and return its exit "
                       "status, standard output and standard error. Use it for tests, linters "
                       "and git. Commands time out after 120 seconds.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The command line to run."},
            "timeout": {"type": "integer",
                        "description": "Seconds before the command is stopped."}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the repository for a regular expression and return matching "
                       "lines as path:line: text. Use it to find where a name is defined or used.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Regular expression to search for."},
            "path": {"type": "string",
                     "description": "Directory or file to search; default the root."}},
            "required": ["pattern"]}}},
]

RULES = [
    "Read a file before you change it, and change only what the task needs.",
    "Before every tool call, write one short sentence that says what you are about to do.",
    "Call one tool at a time and wait for its result before you decide the next step.",
    "Keep the existing style of the file you edit: its naming, its imports and its layout.",
    "Never invent a path: search for a name when you do not know where it lives.",
    "Run the tests for a module after you change it, with the exact command the user gives.",
    "Do not reformat code you did not change.",
    "Prefer the standard library to a new dependency.",
    "When a test fails, read the failure before you edit anything.",
    "Write complete files with write_file; it replaces the whole file.",
    "Do not delete files unless the user asks you to.",
    "Keep functions short and give each one a docstring.",
    "Money is kept in integer cents; never use floating point for it.",
    "Dates are timezone-aware and stored in UTC.",
    "Validate input at the API boundary and nowhere else.",
    "Log with the module's logger, never with print.",
    "Every public function has a test in tests/ named after its module.",
    "Errors raised to callers are subclasses of AppError from util/errors.py.",
    "Do not catch an exception only to ignore it.",
    "When the user names a tool or a command, use exactly that tool or command.",
]

VERBS = ("compute load save parse validate render apply merge find update build check round split "
         "collect format resolve refresh export import").split()
NOUNS = ("invoice total discount item order customer line rate period report record batch "
         "payment refund balance ledger account tax stock shipment warehouse price quote").split()
PACKAGES = ("billing inventory orders api reports storage util payments shipping customers").split()


def _name(rng):
    return f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}"


def _function(rng, name):
    """One function of a synthetic module: a signature, a docstring and a body."""
    args = sorted({rng.choice(NOUNS) for _ in range(rng.randrange(1, 4))})
    lines = [f"def {name}({', '.join(args)}):",
             f'    """{name.split("_")[0].capitalize()} the {name.split("_")[1]} from '
             f'{", ".join(args)}."""']
    for _ in range(rng.randrange(6, 14)):
        a, b = rng.choice(args), rng.choice(NOUNS)
        lines.append(rng.choice([
            f"    {b} = {a}.get({b!r}, 0)",
            f"    if {a} is None:\n        raise AppError({f'missing {a}'!r})",
            f"    {b}_cents = int(round({a} * 100))",
            f"    for {b} in {a}:\n        logger.debug('{name}: %s', {b})",
            f"    {b} = [{a} for {a} in {b}s if {a}.active]",
            f"    result[{b!r}] = {a}",
        ]))
    lines.append(f"    return {rng.choice(args)}")
    return "\n".join(lines)


def _module(rng, path):
    """The text of one synthetic Python module, and the names it defines."""
    names = sorted({_name(rng) for _ in range(rng.randrange(8, 16))})
    head = [f'"""{path}: {rng.choice(NOUNS)} handling for the {path.split("/")[0]} package."""',
            "import logging", "", "from util.errors import AppError", "",
            "logger = logging.getLogger(__name__)", f"DEFAULT_{rng.choice(NOUNS).upper()} = "
            f"{rng.randrange(1, 500)}", ""]
    body = "\n\n\n".join(_function(rng, n) for n in names)
    return "\n".join(head) + "\n\n" + body + "\n", names


def _numbered(text):
    return "\n".join(f"{i:>5}\t{line}" for i, line in enumerate(text.split("\n"), 1))


def _pytest(rng, mod):
    n = rng.randrange(3, 14)
    return (f"exit status 0\n============ test session starts ============\ncollected {n} items\n\n"
            f"tests/test_{mod}.py {'.' * n}  [100%]\n\n"
            f"============ {n} passed in {rng.randrange(8, 90) / 100:.2f}s ============")


def _search(repo, name):
    hits = [f"{path}:{i}: {line.strip()}" for path, (text, _) in sorted(repo.items())
            for i, line in enumerate(text.split("\n"), 1) if name in line]
    return "\n".join(hits) if hits else "no matches"


def _call(content, cid, name, args):
    """A canonical assistant message: one sentence, then one tool call."""
    return {"role": "assistant", "content": content, "tool_calls": [{
        "id": cid, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)}}]}


def _result(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


def system_prompt():
    """The system prompt every session shares: the rules, then the layout of
    the package tree the synthetic repositories use."""
    rng = random.Random("agent/system")
    layout = []
    for pkg in PACKAGES:
        for _ in range(6):
            noun = rng.choice(NOUNS)
            layout.append(f"- {pkg}/{noun}.py: the {noun} model of {pkg}; it owns "
                          f"{_name(rng)}(), {_name(rng)}() and {_name(rng)}(), and its tests are "
                          f"tests/test_{noun}.py.")
    return ("You are a coding agent working in a Python repository on the user's behalf. You can "
            "read and write files, search the code and run commands through the tools you are "
            "given. Follow these rules:\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(RULES, 1))
            + "\n\nProject layout and ownership:\n" + "\n".join(layout))


def _turn(rng, repo, kind, sid, k):
    """One returning turn of the given kind: the user's instruction, the call
    it asks for, the canonical reply and the tool's result."""
    path = rng.choice(sorted(repo))
    text, names = repo[path]
    mod = path.rsplit("/", 1)[1][:-3]
    cid = f"call_{sid}_t{k}"
    if kind == "read_file":
        user = f"Open {path} so we can look at {rng.choice(names)}()."
        args, say, out = {"path": path}, f"I'll read {path}.", _numbered(text)
        sent = args
    elif kind == "search":
        name = rng.choice(names)
        user = f"Find every place that uses {name}."
        args, say, out = {"pattern": name}, f"I'll search for {name}.", _search(repo, name)
        sent = args
    elif kind == "run_command":
        cmd = f"pytest -q tests/test_{mod}.py"
        user = f"Run `{cmd}` and tell me if it passes."
        args, say, out = {"command": cmd}, "I'll run the tests.", _pytest(rng, mod)
        sent = args
    else:
        new = f"{path.split('/')[0]}/{rng.choice(NOUNS)}_helpers.py"
        fn = _name(rng)
        user = f"Create {new} with a function {fn}() that returns 0, and nothing else."
        args = {"path": new, "content": ANY}
        say, out = f"I'll create {new}.", f"Wrote 3 lines to {new}."
        sent = {"path": new, "content": f"def {fn}():\n    return 0\n"}
    return {"user": {"role": "user", "content": user}, "expect": {"name": kind, "args": args},
            "reply": _call(say, cid, kind, sent), "result": _result(cid, out)}


def _history(rng, repo, sid, target_chars):
    """Earlier exchanges (read, search, test runs) until the history holds
    about target_chars characters."""
    msgs, size, n = [], 0, 0
    paths = sorted(repo)
    while size < target_chars and len(msgs) < 2 * HISTORY_CALLS:
        cid = f"call_{sid}_h{n}"
        path = paths[n % len(paths)]
        text, names = repo[path]
        mod = path.rsplit("/", 1)[1][:-3]
        if n % 3 == 2:
            name = rng.choice(names)
            call = _call(f"I'll search for {name}.", cid, "search", {"pattern": name})
            out = _search(repo, name)
        elif n % 5 == 4:
            cmd = f"pytest -q tests/test_{mod}.py"
            call = _call("I'll run the tests.", cid, "run_command", {"command": cmd})
            out = _pytest(rng, mod)
        else:
            call = _call(f"I'll read {path}.", cid, "read_file", {"path": path})
            out = _numbered(text)
        msgs += [call, _result(cid, out)]
        size += len(json.dumps(call)) + len(out)
        n += 1
    return msgs


def build_sessions(n, turns, lo, hi, seed, tag=""):
    """n sessions of `turns` returning turns each, every session's history
    sized so its first request holds about lo to hi tokens (drawn per
    session). The same arguments always give the same sessions."""
    shared = len(system_prompt()) + len(json.dumps(TOOLS))
    kinds = ("read_file", "search", "run_command", "write_file")
    out = []
    for i in range(n):
        sid = f"{tag}s{i}"
        rng = random.Random(f"agent/{seed}/{sid}")
        target = rng.randrange(lo, hi + 1)
        repo = {}
        while len(repo) < 24:
            path = f"{rng.choice(PACKAGES)}/{rng.choice(NOUNS)}.py"
            repo.setdefault(path, _module(rng, path))
        task = {"role": "user", "content": f"We are fixing a bug in the {rng.choice(PACKAGES)} "
                f"package: totals are off by one cent for some {rng.choice(NOUNS)}s. Look around "
                f"first; I will tell you what to do next."}
        hist = _history(rng, repo, sid, max(0, int(target * CHARS_PER_TOKEN) - shared))
        order = [kinds[(k + i) % len(kinds)] for k in range(turns)]
        ts = [_turn(rng, repo, kind, sid, k) for k, kind in enumerate(order)]
        sess = {"id": sid, "prefix_tokens_target": target,
                "messages": [{"role": "system", "content": system_prompt()}, task] + hist,
                "turns": ts}
        if len(sess["messages"]) + 3 * turns - 2 > MAX_MESSAGES:
            raise ValueError(f"session {sid} needs more than {MAX_MESSAGES} messages")
        out.append(sess)
    return out


def request_messages(sess, k):
    """The messages of turn k's request: the history, every earlier turn with
    its canonical reply and result, then turn k's instruction."""
    msgs = list(sess["messages"])
    for t in sess["turns"][:k]:
        msgs += [t["user"], t["reply"], t["result"]]
    return msgs + [sess["turns"][k]["user"]]


def merge_tool_deltas(calls, deltas):
    """Folds one stream chunk's delta.tool_calls into calls ({index: [name,
    arguments text]}): the name arrives once, the arguments in pieces (or
    whole, from a server that streams a call only when it is complete)."""
    for d in deltas or []:
        slot = calls.setdefault(d.get("index", len(calls)), ["", ""])
        fn = d.get("function") or {}
        slot[0] += fn.get("name") or ""
        slot[1] += fn.get("arguments") or ""
    return calls


def score_call(expect, calls, content):
    """How a reply's tool calls compare with the expected call.

    calls: [(name, arguments text)] as parsed from the stream; content: the
    reply's text. Returns "ok" (the first call has the expected name, and
    each expected argument has its value, or any non-empty string for ANY;
    other arguments are allowed), "wrong_call" (a call, but not that one),
    "bad_args" (arguments that are not a JSON object), "unparsed" (no call,
    but the text holds call markup the server did not parse) or "no_call".
    """
    if not calls:
        markers = ("<tool_call>", '"arguments"', "<function=", "[TOOL_CALLS]", "<|python_tag|>")
        return "unparsed" if any(m in (content or "") for m in markers) else "no_call"
    name, text = calls[0]
    try:
        args = json.loads(text or "")
    except ValueError:
        return "bad_args"
    if not isinstance(args, dict):
        return "bad_args"
    if name != expect["name"]:
        return "wrong_call"
    for key, want in expect["args"].items():
        got = args.get(key)
        good = isinstance(got, str) and got.strip() != "" if want == ANY else got == want
        if not good:
            return "wrong_call"
    return "ok"


def digest(sessions):
    """sha256 of the sessions and the tools, canonically serialised."""
    blob = json.dumps({"tools": TOOLS, "sessions": sessions}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dump", required=True, help="write the set as JSON to this file")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--prefix", default="10000:40000", help="lo:hi tokens of each first request")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.prefix.split(":"))
    sessions = build_sessions(a.sessions, a.turns, lo, hi, a.seed)
    with open(a.dump, "w") as f:
        json.dump({"tools": TOOLS, "sessions": sessions, "sha256": digest(sessions)}, f, indent=1)
    print(f"{len(sessions)} sessions, sha256 {digest(sessions)}")


if __name__ == "__main__":
    main()
