#!/usr/bin/env python3
"""Unit tests for tools/changelog.py (run: python3 tools/test_changelog.py)."""
import contextlib
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changelog  # noqa: E402

GOOD = """# Changelog

## [Unreleased]

### Added

- new thing

## [0.2.0] - 2026-11-01

### Changed

- renamed

## [0.1.0] - 2026-06-20

### Fixed

- bug

[Unreleased]: https://x/compare/v0.2.0...HEAD
[0.2.0]: https://x/compare/v0.1.0...v0.2.0
[0.1.0]: https://x/releases/tag/v0.1.0
"""


class Check(unittest.TestCase):
    def test_good(self):
        self.assertEqual(changelog.check(GOOD, require_unreleased=True), [])

    def test_repo_changelog_is_valid(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "CHANGELOG.md")
        with open(root, encoding="utf-8") as f:
            self.assertEqual(changelog.check(f.read(), require_unreleased=True), [])

    def test_unreleased_must_be_first_and_unique(self):
        t = GOOD.replace("## [Unreleased]\n", "", 1).replace(
            "## [0.1.0]", "## [Unreleased]\n\n## [0.1.0]")
        self.assertTrue(any("first" in e for e in changelog.check(t)))
        t2 = GOOD.replace("## [0.2.0] - 2026-11-01", "## [Unreleased]")
        self.assertTrue(any("more than one" in e for e in changelog.check(t2)))

    def test_order_dates_duplicates(self):
        t = GOOD.replace("[0.2.0] - 2026-11-01", "[0.0.9] - 2026-11-01").replace(
            "[0.2.0]: ", "[0.0.9]: ")
        self.assertTrue(any("newest first" in e for e in changelog.check(t)))
        t = GOOD.replace("[0.1.0] - 2026-06-20", "[0.1.0] - 2026-12-20")
        self.assertTrue(any("later than" in e for e in changelog.check(t)))
        t = GOOD.replace("[0.1.0] - 2026-06-20", "[0.2.0] - 2026-06-20")
        self.assertTrue(any("duplicate" in e for e in changelog.check(t)))

    def test_bad_heading_subsection_link(self):
        self.assertTrue(changelog.check(GOOD.replace("[0.1.0] - 2026-06-20", "0.1.0 (June)")))
        self.assertTrue(any("subsection" in e for e in
                            changelog.check(GOOD.replace("### Fixed", "### Bugs"))))
        self.assertTrue(any("link reference" in e for e in
                            changelog.check(GOOD.replace("[0.1.0]: https://x/releases/tag/v0.1.0\n", ""))))

    def test_prerelease_sorts_below_release(self):
        t = GOOD.replace("[0.2.0] - 2026-11-01", "[0.2.0-rc.1] - 2026-11-01").replace(
            "[0.2.0]: ", "[0.2.0-rc.1]: ")
        self.assertEqual(changelog.check(t), [])


class SectionsAndYanked(unittest.TestCase):
    def test_section_order_and_repeat(self):
        t = GOOD.replace("### Added\n\n- new thing\n",
                         "### Added\n\n- new thing\n\n### Changed\n\n- x\n")
        self.assertTrue(any("out of order" in e for e in changelog.check(t)))
        t = GOOD.replace("### Added\n\n- new thing\n",
                         "### Added\n\n- a\n\n### Added\n\n- b\n")
        self.assertTrue(any("repeated" in e for e in changelog.check(t)))

    def test_yanked_heading(self):
        t = GOOD.replace("[0.1.0] - 2026-06-20", "[0.1.0] - 2026-06-20 [YANKED]")
        self.assertEqual(changelog.check(t), [])
        self.assertIn("- bug", changelog.notes(t, "0.1.0"))


class RepeatedEntries(unittest.TestCase):
    LONG = "With `--device vulkan`, mixture-of-experts models with Q5_0 experts run"

    def entries(self, *tails):
        lines = "".join(f"- {self.LONG}{t}\n" for t in tails)
        return GOOD.replace("- new thing\n", "- new thing\n" + lines)

    def test_two_texts_of_one_change(self):
        errs = changelog.check(self.entries(" on the GPU.", " there, and faster."))
        self.assertEqual(len(errs), 1)
        self.assertIn("line 9: entry starts like line 8", errs[0])
        # A copy keeps its id, and one id alone does not tell two entries apart.
        same_id = self.entries(" a <!-- id: x -->", " b <!-- id: x -->")
        self.assertEqual(len(changelog.check(same_id)), 1)
        self.assertEqual(len(changelog.check(self.entries(" a <!-- id: x -->", " b"))), 1)
        self.assertEqual(len(changelog.check(self.entries(" a", " b", " c"))), 3)

    def test_distinct_changes(self):
        two_ids = self.entries(" a <!-- id: x -->", " b <!-- id: y -->")
        self.assertEqual(changelog.check(two_ids), [])
        # Same opening words, but they part before DUP_PREFIX characters.
        self.assertEqual(changelog.check(self.entries("", "").replace("Q5_0", "Q4_K", 1)), [])
        # The same text in two versions is not a repeat.
        t = GOOD.replace("- new thing", "- " + self.LONG).replace("- renamed", "- " + self.LONG)
        self.assertEqual(changelog.check(t), [])


class Notes(unittest.TestCase):
    def test_extract_with_v_prefix_and_link(self):
        out = changelog.notes(GOOD, "v0.2.0")
        self.assertIn("### Changed", out)
        self.assertIn("- renamed", out)
        self.assertNotIn("## [0.2.0]", out)
        self.assertNotIn("0.1.0", out.split("**Full changes:**")[0])
        self.assertIn("https://x/compare/v0.1.0...v0.2.0", out)

    def test_unreleased_and_missing(self):
        self.assertIn("new thing", changelog.notes(GOOD, "Unreleased"))
        self.assertIsNone(changelog.notes(GOOD, "9.9.9"))
        empty = GOOD.replace("### Changed\n\n- renamed\n", "")
        self.assertIsNone(changelog.notes(empty, "0.2.0"))


class NotesFile(unittest.TestCase):
    """The notes command on a tree of its own: a changelog and docs/release-notes/."""

    def run_notes(self, version, files, text=GOOD):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "docs", "release-notes"))
            for name, body in files.items():
                with open(os.path.join(d, "docs", "release-notes", name), "w",
                          encoding="utf-8") as f:
                    f.write(body)
            path = os.path.join(d, "CHANGELOG.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = changelog.main(["notes", version, "--file", path])
            return rc, out.getvalue(), err.getvalue()

    def test_file_replaces_the_section(self):
        rc, out, _ = self.run_notes("v0.2.0", {"0.2.0.md": "short words\n"})
        self.assertEqual(rc, 0)
        self.assertTrue(out.startswith("short words\n\n**Full changes:** https://x/compare/"))
        self.assertIn("/src/tag/v0.2.0/CHANGELOG.md", out)
        self.assertNotIn("- renamed", out)

    def test_without_a_file_the_section(self):
        rc, out, _ = self.run_notes("v0.2.0", {"0.1.0.md": "other"})
        self.assertEqual(rc, 0)
        self.assertIn("- renamed", out)
        self.assertNotIn("other", out)

    def test_a_file_does_not_stand_in_for_the_section(self):
        rc, _, err = self.run_notes("v0.3.0", {"0.3.0.md": "short words"})
        self.assertEqual(rc, 1)
        self.assertIn("no non-empty section", err)

    def test_candidate(self):
        t = GOOD.replace("[0.2.0]", "[0.2.0-rc1]")
        rc, out, _ = self.run_notes("v0.2.0-rc1", {"0.2.0.md": "the release's"}, t)
        self.assertEqual((rc, out.split("\n")[0]), (0, "the release's"))
        self.assertIn("/src/tag/v0.2.0-rc1/CHANGELOG.md", out)
        both = {"0.2.0.md": "the release's", "0.2.0-rc1.md": "its own"}
        self.assertTrue(self.run_notes("v0.2.0-rc1", both, t)[1].startswith("its own"))

    def test_too_long(self):
        rc, out, err = self.run_notes("v0.2.0", {"0.2.0.md": "x" * changelog.NOTES_MAX})
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("docs/release-notes/<version>.md", err)
        long_section = GOOD.replace("- renamed", "- " + "x" * changelog.NOTES_MAX)
        self.assertEqual(self.run_notes("v0.2.0", {}, long_section)[0], 1)
        self.assertEqual(self.run_notes("v0.2.0", {"0.2.0.md": "short"}, long_section)[0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
