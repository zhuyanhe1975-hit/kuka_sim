import unittest

from kr300_cli import build_parser


class TestKr300Cli(unittest.TestCase):
    def test_cli_subcommands_exist(self):
        parser = build_parser()
        ns = parser.parse_args(["fit_params"])
        self.assertEqual(ns.command, "fit_params")
        ns = parser.parse_args(["run_id"])
        self.assertEqual(ns.command, "run_id")
        ns = parser.parse_args(["eval_model"])
        self.assertEqual(ns.command, "eval_model")
        ns = parser.parse_args(["train_residual"])
        self.assertEqual(ns.command, "train_residual")
        ns = parser.parse_args(["eval_residual"])
        self.assertEqual(ns.command, "eval_residual")


if __name__ == "__main__":
    unittest.main()
