"""Supervise existing routes without replacing Runtime/Server owners."""

import json
import plistlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import routes


class RouteTests(unittest.TestCase):
    def row(self):
        return {
            "host": "fixture",
            "command": [
                "/usr/bin/ssh",
                "-N",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ExitOnForwardFailure=yes",
                "fixture",
            ],
            "probeCommand": ["fixture-probe"],
        }

    def test_exact_argv_restart_bound_and_private_logs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "routes.json"
            row = self.row()
            path.write_text(json.dumps({"routes": [{**row, "pid": 123}]}))
            selected = routes.route_config(path)
            self.assertEqual(selected, [row])
            routes.prepare(selected, root)
            file = root / (routes.label("fixture") + ".plist")
            spec = plistlib.loads(file.read_bytes())
            self.assertEqual(spec["ProgramArguments"], row["command"])
            self.assertTrue(spec["KeepAlive"])
            self.assertEqual(spec["ThrottleInterval"], 10)
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertTrue(spec["StandardErrorPath"].startswith(d))
            path.write_text(json.dumps({"routes": [{**row, "pid": 456}]}))
            self.assertEqual(
                routes.route_pin(selected), routes.route_pin(routes.route_config(path))
            )
            with self.assertRaises(ValueError):
                path.write_text(json.dumps({"routes": [row] * 5}))
                routes.route_config(path)

    def test_service_and_real_probe_required_with_joined_timeout(self):
        for outcomes, expected, count in [
            ([0, 0], True, 2),
            ([1], False, 1),
            ([0, 1], False, 2),
            ([0, subprocess.TimeoutExpired("fixture", 30)], False, 2),
        ]:
            with self.subTest(outcomes=outcomes):
                values = [
                    SimpleNamespace(returncode=v) if isinstance(v, int) else v for v in outcomes
                ]
                with patch("routes.subprocess.run", side_effect=values) as run:
                    self.assertEqual(routes.check([self.row()]), expected)
                    self.assertEqual(run.call_count, count)
                    self.assertEqual(run.call_args_list[0].kwargs["timeout"], 2)
                    if count == 2:
                        self.assertEqual(run.call_args_list[1].kwargs["timeout"], 30)
                    for call in run.call_args_list:
                        self.assertEqual(call.kwargs["stderr"], subprocess.DEVNULL)

    def test_ssh_setup_and_endpoint_latency_share_bounded_probe_budget(self):
        def run(argv, **kwargs):
            if argv[0] == "fixture-probe" and kwargs["timeout"] < 11:
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
            return SimpleNamespace(returncode=0)

        with patch("routes.subprocess.run", side_effect=run):
            self.assertTrue(routes.check([self.row()]))

    def test_real_probe_exit_controls_health(self):
        original = subprocess.run

        def run(argv, **kwargs):
            if argv[0] == "launchctl":
                return SimpleNamespace(returncode=0)
            return original(argv, **kwargs)

        for code in (0, 1):
            row = {
                **self.row(),
                "probeCommand": [sys.executable, "-c", f"raise SystemExit({code})"],
            }
            with (
                self.subTest(code=code),
                patch("routes.subprocess.run", side_effect=run),
            ):
                self.assertEqual(routes.check([row]), code == 0)
