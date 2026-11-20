"""Test unitari delle abbreviazioni dei comandi (cerberus.cli): alias fissi e prefissi univoci."""

import contextlib
import io
import unittest

from cerberus.cli import build_parser, expand_abbrev


def parse(*argv):
    p = build_parser()
    return p.parse_args(expand_abbrev(p, list(argv)))


class AbbrevTest(unittest.TestCase):
    def assertFails(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            parse(*argv)
        self.assertEqual(cm.exception.code, 2)
        return err.getvalue()

    def test_full_names_unchanged(self):
        a = parse("batch", "monitor", "d1", "d2", "-n", "5")
        self.assertEqual(a.func.__name__, "cmd_batch_monitor")
        self.assertEqual(a.batch_dirs, ["d1", "d2"])
        self.assertEqual(a.interval, 5.0)

    def test_fixed_aliases(self):
        cases = {
            ("b", "m"): "cmd_batch_monitor",
            ("b", "s", "--batch-dir", "D"): "cmd_batch_status",
            ("b", "mg", "--batch-dir", "D"): "cmd_batch_merge",
            ("b", "r", "--batch-dir", "D"): "cmd_batch_run",
            ("b", "sub", "-i", "x.jsonl"): "cmd_batch_submit",
            ("b", "v", "-i", "x.jsonl"): "cmd_batch_validate",
            ("dl",): "cmd_download",
            ("v",): "cmd_validate",
            ("st",): "cmd_status",
        }
        for argv, func in cases.items():
            with self.subTest(argv=argv):
                self.assertEqual(parse(*argv).func.__name__, func)

    def test_unique_prefixes(self):
        cases = {
            ("bat", "mon"): "cmd_batch_monitor",
            ("b", "me", "--batch-dir", "D"): "cmd_batch_merge",
            ("b", "su", "-i", "x.jsonl"): "cmd_batch_submit",
            ("b", "sta", "--batch-dir", "D"): "cmd_batch_status",
            ("u",): "cmd_up",
            ("down",): "cmd_down",       # exact name wins over the prefix of download
            ("downl",): "cmd_download",
            ("val", "--schema-only"): "cmd_validate",
        }
        for argv, func in cases.items():
            with self.subTest(argv=argv):
                self.assertEqual(parse(*argv).func.__name__, func)

    def test_ambiguous_prefix_lists_options(self):
        err = self.assertFails("d")
        self.assertIn("ambiguous command 'd'", err)
        self.assertIn("down", err)
        self.assertIn("download", err)

    def test_arguments_are_not_expanded(self):
        # a batch dir named like a prefix stays as it is
        a = parse("b", "m", "me", "st")
        self.assertEqual(a.batch_dirs, ["me", "st"])
        a = parse("b", "s", "--batch-dir", "mo")
        self.assertEqual(a.batch_dir, "mo")

    def test_unknown_command_still_rejected(self):
        self.assertIn("invalid choice", self.assertFails("b", "xyz"))
        self.assertIn("invalid choice", self.assertFails("zzz"))


if __name__ == "__main__":
    unittest.main()
