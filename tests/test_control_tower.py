"""Tests for the BOB-Agent Control Tower UI overview collector and static exporter."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.control_tower import (
    collect_overview,
    export_static_dashboard,
    render_dashboard_html,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class ControlTowerTests(unittest.TestCase):
    def test_collect_overview_verifies_protected_starter_and_history(self):
        overview = collect_overview(REPO_ROOT, live_server=False)
        self.assertFalse(overview["meta"]["test_access"])
        self.assertTrue(overview["protected_files"]["all_ok"])
        self.assertEqual(overview["protected_files"]["verified_count"], 7)
        self.assertEqual(overview["state"]["champion_experiment_id"], "exp_001")
        self.assertEqual(overview["state"]["epsilon"], 0.002)
        exp_ids = [item["experiment_id"] for item in overview["experiments"]]
        self.assertEqual(exp_ids, ["exp_001", "exp_002"])
        self.assertGreaterEqual(len(overview["interventions"]), 1)
        self.assertIn("exp_001", overview["state"]["state_archives"])

    def test_export_static_dashboard_produces_standalone_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "control_tower.html"
            written = export_static_dashboard(REPO_ROOT, out_path)
            self.assertEqual(written, out_path)
            html = out_path.read_text(encoding="utf-8")
            self.assertIn("BOB-Agent Control Tower", html)
            self.assertNotIn("__CONTROL_TOWER_DATA__", html)
            self.assertIn("exp_001", html)
            self.assertIn("exp_002", html)

    def test_render_escapes_script_closing_sequences(self):
        overview = collect_overview(REPO_ROOT, live_server=False)
        overview["experiments"].append({"experiment_id": "exp_999", "hypothesis": "</script><script>alert(1)</script>"})
        html = render_dashboard_html(overview)
        self.assertNotIn("</script><script>alert(1)</script>", html)
        self.assertIn("<\\/script>", html)

    def test_collect_overview_detects_tampered_protected_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            for rel in ("coordination", "governance", "reports", "starter"):
                shutil.copytree(REPO_ROOT / rel, fake_repo / rel)
            # Tamper with starter/evaluate.py
            (fake_repo / "starter" / "evaluate.py").write_text("# tampered\n", encoding="utf-8")
            overview = collect_overview(fake_repo, live_server=False)
            self.assertFalse(overview["protected_files"]["all_ok"])
            self.assertEqual(overview["protected_files"]["verified_count"], 6)


if __name__ == "__main__":
    unittest.main()
