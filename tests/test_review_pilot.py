"""The rehearsal uses isolated files and a controlled clock, never real participant records."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tools.review_pilot import ROOT, ReviewPilot, create_server, evidence_pages, pilot_summary


def answer(step, exp):
    first = exp == "exp_001"
    return {
        "action": "submit", "step": step, "decision": "KEEP" if first else "REJECT",
        "reason": "both" if first else "neither", "variable": "objective" if first else "negatives",
        "delta": "+0.002402" if first else "-0.000611",
        "evaluation_commit": "44fd36a" if first else "a5bd90a",
    }


class ReviewPilotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name)
        pages = patch("tools.review_pilot.evidence_pages", side_effect=lambda _, order: evidence_pages(ROOT, order))
        pages.start()
        self.addCleanup(pages.stop)

    def test_timing_is_idempotent_excludes_breaks_and_separates_owner(self):
        pilot = ReviewPilot(self.repo, "P01", owner=True)
        self.assertNotIn("experiment", pilot.state())
        self.assertNotIn("exp_002", pilot.pages[0])
        self.assertIn("Control Tower", pilot.pages[1])
        with patch("tools.review_pilot.time.monotonic", return_value=10) as clock:
            pilot.advance({"action": "start", "step": 0})
            clock.return_value = 30
            self.assertEqual(pilot.advance({"action": "start", "step": 0})["elapsed_ms"], 20000)
            after = pilot.advance(answer(0, "exp_001"))
            self.assertNotIn("tasks", after)
            self.assertNotIn("solutions", after)
            self.assertEqual(after, pilot.advance(answer(0, "exp_001")))
            self.assertFalse(pilot.path.exists())
            clock.return_value = 500
            pilot.advance({"action": "start", "step": 1})
            clock.return_value = 560
            done = pilot.advance(answer(1, "exp_002"))
            self.assertEqual([r["decision"] for r in done["solutions"]], ["KEEP", "REJECT"])
            self.assertEqual([r["elapsed_ms"] for r in done["tasks"]], [20000, 60000])
            self.assertEqual(done, pilot.advance(answer(1, "exp_002")))
        self.assertEqual(done, ReviewPilot(self.repo, "P01").state())
        summary = pilot_summary(self.repo)
        self.assertEqual(summary["owner"]["both_correct_within_5_min"], 1)
        self.assertEqual(summary["owner"]["tower"]["median_correct_seconds"], 60)
        self.assertEqual(summary["participants"]["completed"], 0)

    def test_invalid_input_does_not_end_task_and_wrong_sha_is_not_a_correct_time(self):
        pilot = ReviewPilot(self.repo, "P02")
        self.assertEqual(pilot.order[0], "exp_002")
        with self.assertRaises(ValueError):
            pilot.advance(answer(0, "exp_002"))
        pilot.advance({"action": "start", "step": 0})
        for field, value in (("delta", "NaN"), ("delta", "inf"), ("evaluation_commit", "abcd")):
            with self.assertRaises(ValueError):
                pilot.advance({**answer(0, "exp_002"), field: value})
        self.assertEqual(pilot.state()["step"], 0)
        pilot.advance({**answer(0, "exp_002"), "evaluation_commit": "fced9a7", "help_requested": True})
        pilot.advance({"action": "start", "step": 1})
        pilot.advance(answer(1, "exp_001"))
        group = pilot_summary(self.repo)["participants"]
        self.assertEqual(group["both_correct_within_5_min"], 0)
        self.assertEqual(group["documents"]["errors"], 1)
        self.assertEqual(group["documents"]["help_requested"], 1)
        self.assertIsNone(group["documents"]["median_correct_seconds"])
        self.assertEqual(group["tower"]["correct"], 1)

    def test_incomplete_or_inconsistent_saves_never_count_as_success(self):
        pilot = ReviewPilot(self.repo, "P04")
        for i, exp in enumerate(pilot.order):
            pilot.advance({"action": "start", "step": i})
            pilot.advance(answer(i, exp))
        record = json.loads(pilot.path.read_text())
        record["tasks"][0]["correct"] = False
        for tasks in (record["tasks"], [], record["tasks"][:1]):
            pilot.path.write_text(json.dumps({**record, "tasks": tasks}))
            with self.assertRaisesRegex(ValueError, "Invalid review record"):
                pilot_summary(self.repo)

    def test_evidence_requires_start_and_only_same_origin_can_start_timer(self):
        with self.assertRaises(ValueError):
            ReviewPilot(self.repo, "../P01")
        pilot = ReviewPilot(self.repo, "P03")
        with create_server(pilot, 0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                with self.assertRaises(HTTPError) as failure:
                    urlopen(url + "/evidence", timeout=3)
                self.assertEqual(failure.exception.code, 404)
                data = json.dumps({"step": 0, "action": "start"}).encode()
                with self.assertRaises(HTTPError) as failure:
                    urlopen(Request(url + "/task", data=data, headers={"Origin": "https://other.invalid"}), timeout=3)
                self.assertEqual(failure.exception.code, 403)
                self.assertIsNone(pilot.started)
                with urlopen(Request(url + "/task", data=data, headers={"Origin": url}), timeout=3) as reply:
                    self.assertEqual(json.load(reply)["experiment"], "exp_001")
                with urlopen(url + "/evidence", timeout=3) as reply:
                    self.assertIn("README.md", reply.read().decode())
            finally:
                server.shutdown()
                thread.join(timeout=3)
