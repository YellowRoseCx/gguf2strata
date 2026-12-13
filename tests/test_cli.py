"""Unit tests for gguf2strata CLI help, argument scopes, and conflict validation."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr

from gguf2strata.cli import _validate_serve_args, build_parser


class TestCli(unittest.TestCase):
    def test_top_level_help_shows_all_commands_and_options(self) -> None:
        parser = build_parser()
        text = parser.format_help()
        for expected in (
            "doctor",
            "inspect",
            "list",
            "serve",
            "import",
            "apply-lora",
            "merge-lora",
            "pack-dflash2",
            "remove",
            "--no-vision",
            "--vision-min-tokens",
            "--vision-max-tokens",
            "--vram-reserve-mib",
            "--mtp-dir",
            "--mtp-min-p",
            "--dflash2-pack",
            "--dflash2-tap",
            "--dflash2-conf",
            "--dflash2-vocab",
            "--loop-passes",
            "--weights {q4_0,q8_0}",
            "--selector {q4_0,bf16}",
            "--allow-partial-lora",
            "--plan",
        ):
            self.assertIn(expected, text, f"Missing {expected!r} in top-level --help")

    def test_serve_conflicts_raise_parser_error(self) -> None:
        parser = build_parser()
        bad_cases = [
            ["serve", "m", "--vision", "--no-vision"],
            ["serve", "m", "--no-vision", "--vision-min-tokens", "2048"],
            ["serve", "m", "--mtp", "--no-mtp"],
            ["serve", "m", "--dflash2", "--no-dflash2"],
            ["serve", "m", "--loop", "--no-loop"],
            ["serve", "m", "--mtp", "--dflash2"],
            ["serve", "m", "--dflash2", "--loop"],
            ["serve", "m", "--mtp-min-p", "0.5", "--dflash2-conf", "0.8"],
            ["serve", "m", "--dflash2-conf", "0.5", "--loop-passes", "2"],
        ]
        for argv in bad_cases:
            args, _ = parser.parse_known_args(argv)
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit, msg=f"Expected conflict error for {argv}") as cm:
                    _validate_serve_args(args, parser)
            self.assertEqual(cm.exception.code, 2)

    def test_serve_valid_modes_pass_validation(self) -> None:
        parser = build_parser()
        good_cases = [
            ["serve", "m", "--dflash2", "--no-vision", "--spec", "8", "--dflash2-conf", "0.5", "--vram-reserve-mib", "256"],
            ["serve", "m", "--mtp", "--spec", "3", "--mtp-min-p", "0.5", "--vision-min-tokens", "2048"],
            ["serve", "m", "--loop", "--loop-passes", "2", "--no-vision"],
            ["serve", "m", "--no-mtp", "--no-dflash2", "--no-loop"],
        ]
        for argv in good_cases:
            args, _ = parser.parse_known_args(argv)
            _validate_serve_args(args, parser)

    def test_pack_dflash2_independent_weights_and_selector(self) -> None:
        parser = build_parser()
        for w in ("q4_0", "q8_0"):
            for s in ("q4_0", "bf16"):
                args = parser.parse_args(["pack-dflash2", "/tmp/src", "--out", "/tmp/out", "--weights", w, "--selector", s])
                self.assertEqual(args.weights, w)
                self.assertEqual(args.selector, s)


if __name__ == "__main__":
    unittest.main()
