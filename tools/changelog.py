#!/usr/bin/env python3
"""
changelog.py — lint CHANGELOG.md (Keep a Changelog 1.1.0 + SemVer) and extract
one version's section as release notes.

  python3 tools/changelog.py check [--file CHANGELOG.md] [--require-unreleased]
  python3 tools/changelog.py notes <version|vX.Y.Z|Unreleased> [--file CHANGELOG.md]

Rules: docs/ai/changelog-guidance.md.
check: exactly one "## [Unreleased]" and it comes first; releases are
"## [X.Y.Z] - YYYY-MM-DD" (optionally " [YANKED]"), newest first, no
duplicates; only the six standard subsections, each at most once, in the order
Changed, Deprecated, Removed, Added, Fixed, Security; every version heading has
a link reference at the bottom; no two entries of one version start with the
same 60 characters (an older and a newer text of one change, both kept by a
merge) unless each ends with a different "<!-- id: name -->" comment.
notes: prints a release's notes: docs/release-notes/<version>.md beside the
changelog when it exists (a candidate X.Y.Z-rcN without one takes X.Y.Z.md), else
the body of the version's section, then links to the full diff and to the
changelog at the tag.  Exits 1 if the section is missing or empty, so a tag cannot
be released without a changelog entry, and if the notes are longer than GitHub
accepts.
"""
import argparse
import os
import re
import sys

# Keep a Changelog types, ordered breaking-first (docs/ai/changelog-guidance.md §3).
SECTIONS = ("Changed", "Deprecated", "Removed", "Added", "Fixed", "Security")
SEMVER = r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?"
RELEASE_RE = re.compile(r"^## \[(" + SEMVER + r")\] - (\d{4}-\d{2}-\d{2})( \[YANKED\])?$")
LINK_RE = re.compile(r"^\[([^\]]+)\]: (\S+)$")
# Entries of one version that share this many leading characters are taken for two texts of
# one change.  60 catches every copy the merges have left so far but one; the distinct changes
# that share as much (one sentence pattern per GPU or ISA) carry different ids.
DUP_PREFIX = 60
ID_RE = re.compile(r"<!-- id: (\S+) -->")
REPO = "https://codeberg.org/gregburd/davros"
# GitHub refuses a release whose body has more characters.
NOTES_MAX = 125000


def parse(text):
    """-> (entries [(name, date|None, line_no, body_lines)], links {name: url}, errors)."""
    entries, links, errors = [], {}, []
    cur = None
    for n, line in enumerate(text.splitlines(), 1):
        m = LINK_RE.match(line)
        if m:
            links[m.group(1)] = m.group(2)
            continue
        if line.startswith("## "):
            if line == "## [Unreleased]":
                cur = ["Unreleased", None, n, []]
            else:
                r = RELEASE_RE.match(line)
                if not r:
                    errors.append(f"line {n}: bad version heading {line!r} "
                                  "(want '## [X.Y.Z] - YYYY-MM-DD[ [YANKED]]' or '## [Unreleased]')")
                    cur = None
                    continue
                cur = [r.group(1), r.group(5), n, []]
            entries.append(cur)
            continue
        if line.startswith("### ") and cur is not None:
            name = line[4:].strip()
            if name not in SECTIONS:
                errors.append(f"line {n}: subsection {name!r} not one of {', '.join(SECTIONS)}")
            else:
                done = [l[4:].strip() for l in cur[3] if l.startswith("### ")]
                if name in done:
                    errors.append(f"line {n}: subsection {name!r} repeated in {cur[0]}")
                elif any(SECTIONS.index(d) > SECTIONS.index(name) for d in done if d in SECTIONS):
                    errors.append(f"line {n}: subsection {name!r} out of order "
                                  f"(order: {', '.join(SECTIONS)})")
        if cur is not None:
            cur[3].append(line)
    return entries, links, errors


def _key(v):
    core = v.split("-", 1)[0]
    pre = v.split("-", 1)[1] if "-" in v else None
    # A pre-release sorts below its release.
    return tuple(int(x) for x in core.split(".")) + ((0, pre) if pre else (1, ""),)


def check(text, require_unreleased=False):
    entries, links, errors = parse(text)
    names = [e[0] for e in entries]
    if names.count("Unreleased") > 1:
        errors.append("more than one [Unreleased] section")
    if "Unreleased" in names and names[0] != "Unreleased":
        errors.append("[Unreleased] must be the first section")
    if require_unreleased and "Unreleased" not in names:
        errors.append("no [Unreleased] section")
    rel = [e for e in entries if e[0] != "Unreleased"]
    seen = set()
    for e in rel:
        if e[0] in seen:
            errors.append(f"line {e[2]}: duplicate version {e[0]}")
        seen.add(e[0])
    for a, b in zip(rel, rel[1:]):
        if _key(a[0]) <= _key(b[0]):
            errors.append(f"line {b[2]}: {b[0]} listed after {a[0]} (newest first)")
        if a[1] < b[1]:
            errors.append(f"line {b[2]}: date {b[1]} is later than {a[0]}'s {a[1]}")
    for e in entries:
        if e[0] not in links:
            errors.append(f"line {e[2]}: no link reference '[{e[0]}]: <url>' at the bottom")
        errors.extend(_repeated_entries(e))
    return errors


def _repeated_entries(entry):
    """Report each pair of a version's entries that look like two texts of one change.

    Two entries pair up when they start with the same DUP_PREFIX characters, unless both carry
    an id comment and the ids differ.  A copy made by a merge keeps its id, so a pair with the
    same id is reported too.
    """
    errors, first = [], {}
    items = []
    for k, line in enumerate(entry[3]):
        if line.startswith("- "):
            items.append([entry[2] + 1 + k, line])
        elif line.startswith(" ") and items:
            items[-1][1] += line
    for n, text in items:
        m = ID_RE.search(text)
        ident = m.group(1) if m else None
        key = text[2:2 + DUP_PREFIX]
        for n0, id0 in first.get(key, []):
            if ident is None or id0 is None or ident == id0:
                errors.append(f"line {n}: entry starts like line {n0} ({key!r}): merge them, or "
                              "end each with a different '<!-- id: name -->' if they are "
                              "different changes")
        first.setdefault(key, []).append((n, ident))
    return errors


def _notes_file(notes_dir, v):
    """The hand-written notes of version v, or None; a candidate falls back to its release's."""
    for name in (v, v.split("-", 1)[0]):
        path = os.path.join(notes_dir, name + ".md")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return f.read().strip()
    return None


def notes(text, version, notes_dir=None):
    """A release's notes, or None when the changelog has no non-empty section for it."""
    v = version[1:] if version[:1] in "vV" and version[1:2].isdigit() else version
    entries, links, _ = parse(text)
    for name, _date, _n, body in entries:
        if name.lower() == v.lower():
            out = "\n".join(body).strip()
            if not out:
                return None
            if notes_dir:
                out = _notes_file(notes_dir, name) or out
            if name in links:
                out += f"\n\n**Full changes:** {links[name]}"
            if name != "Unreleased":
                out += f"\n\n**Changelog:** {REPO}/src/tag/v{name}/CHANGELOG.md"
            return out + "\n"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--file", default="CHANGELOG.md")
    c.add_argument("--require-unreleased", action="store_true")
    nt = sub.add_parser("notes")
    nt.add_argument("version")
    nt.add_argument("--file", default="CHANGELOG.md")
    a = ap.parse_args(argv)
    with open(a.file, encoding="utf-8") as f:
        text = f.read()
    if a.cmd == "check":
        errs = check(text, a.require_unreleased)
        for e in errs:
            print(f"{a.file}: {e}", file=sys.stderr)
        if not errs:
            print(f"{a.file}: ok")
        return 1 if errs else 0
    out = notes(text, a.version, os.path.join(os.path.dirname(a.file), "docs", "release-notes"))
    if out is None:
        print(f"{a.file}: no non-empty section for {a.version!r} — add release notes first",
              file=sys.stderr)
        return 1
    if len(out) > NOTES_MAX:
        print(f"{a.file}: the notes of {a.version!r} have {len(out)} characters, over "
              f"{NOTES_MAX}: write a short docs/release-notes/<version>.md", file=sys.stderr)
        return 1
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
