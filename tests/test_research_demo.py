"""Public research replay, reproducible without any local artifacts or ML packages."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from tools import research_demo as demo
from tools.control_tower import create_control_tower_server


class DemoTests(unittest.TestCase):
    def test_reviewed_agent_scores_and_undefined_contrast(self):
        a = demo.collect_demo(demo.ROOT)["agent"]
        self.assertEqual(a["reliability"][0], ["0/6", "6/6"])
        self.assertEqual(a["ablations"][0], ["0/6", "0/6", None])
        self.assertEqual(a["ablations"][2][-1], a["scores"][0][-1])
        self.assertEqual(sum(a["calls"]), 90)
        self.assertEqual(sum(a["tokens"]), 119327)
        for scores in a["scores"]:
            self.assertAlmostEqual(scores[3] - scores[2], scores[4], delta=0.000002)

    def test_quant_and_ranking_come_from_distinct_evidence(self):
        data = demo.collect_demo(demo.ROOT)
        q = data["quant"]
        self.assertAlmostEqual(sum(q["split"]), q["grid"][-1][0] - q["grid"][0][0])
        self.assertEqual(len(q["curve"]), 373)
        self.assertEqual(q["curve"][-1][0], "2024-06-28")
        self.assertEqual([r["keep"] for r in data["reviews"]], [True, False])
        for r in data["reviews"]:
            self.assertEqual(r["keep"], r["delta"] > r["gain"] and r["scores"][1][2] > r["floor"])
            self.assertEqual(r["rows"], 124909)
        self.assertTrue(all(len(digest) == 64 for digest in data["sources"].values()))

    def test_refuse_unreviewed_captions_or_conflicting_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / demo.STRUCTURED
            p.parent.mkdir()
            p.write_text("unreviewed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                demo.collect_demo(Path(tmp))
        campaign = json.loads((demo.ROOT / demo.CAMPAIGN).read_text(encoding="utf-8"))
        study = json.loads((demo.ROOT / demo.ATTRIBUTION).read_text(encoding="utf-8"))
        for field, value in (("test_access", True), ("data_hash", "different"), ("transaction_cost_bps", 0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                demo._quant(campaign, dict(study, **{field: value}))
        study["cells"]["S0_P0"]["net_sharpe"] = 99
        with self.assertRaisesRegex(ValueError, "disagree"):
            demo._quant(campaign, study)

    def test_no_dependencies_no_machine_paths_or_private_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "replay.html"
            subprocess.run([sys.executable, "-S", demo.__file__, "--output", str(dest)],
                           cwd=tmp, stdout=subprocess.PIPE, check=True)
            html = dest.read_text(encoding="utf-8")
        self.assertEqual(html, demo.render_demo(demo.ROOT))
        for private in (str(demo.ROOT), "prediction_hash", "candidate_config", "/api/",
                        "__RESEARCH_DATA__", "file://", "fetch(", "artifacts/"):
            self.assertNotIn(private, html)
        self.assertIn("default-src 'none'", html)
        self.assertIn("2024-06-28", html)

    def test_json_values_cannot_close_the_script(self):
        with patch.object(demo, "collect_demo", return_value={"text": "</script><script>attack()"}):
            html = demo.render_demo(demo.ROOT)
        self.assertNotIn("</script><script>attack()", html)
        self.assertIn("\\u003c/script>", html)

    def test_live_route_and_failure_do_not_expose_local_paths(self):
        with create_control_tower_server(demo.ROOT, port=0) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            url = f"http://127.0.0.1:{server.server_port}/demo"
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    self.assertEqual(response.read().decode(), demo.render_demo(demo.ROOT))
                with patch.object(demo, "collect_demo", side_effect=ValueError("PRIVATE_PATH")):
                    with self.assertRaises(urllib.error.HTTPError) as exc:
                        urllib.request.urlopen(url, timeout=5)
                    self.assertEqual(exc.exception.code, 409)
                    self.assertNotIn(b"PRIVATE_PATH", exc.exception.read())
            finally:
                server.shutdown()
                worker.join(timeout=5)
