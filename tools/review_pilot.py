#!/usr/bin/env python3
"""Local, timed comparison of repository evidence and the Control Tower review view."""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from statistics import median
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.control_tower import collect_overview, render_dashboard_html
from tools.orchestrator.io_utils import utc_now

ROOT = Path(__file__).resolve().parents[1]
PILOT_HTML = Path(__file__).with_name("ui") / "review_pilot.html"
VARIABLES = {"exp_001": "objective", "exp_002": "negatives"}


def evidence_pages(repo: Path, order: list[str]) -> tuple[dict, list[str]]:
    overview = collect_overview(repo)
    reviews = overview["reviews"]
    if any("error" in reviews[key] for key in order):
        raise ValueError("Both adjudicated cases require intact evidence")
    section = (repo / "README.md").read_text(encoding="utf-8").split("## Verified experiment trajectory\n", 1)[1]
    lines = section.split("\n\nThe trajectory", 1)[0].strip().splitlines()
    excerpt = "\n".join(
        line for line in lines if not line.startswith("| `exp_") or line.startswith(f"| `{order[0]}` |")
    )
    sources = {"README.md · Verified experiment trajectory": excerpt, **reviews[order[0]]["sources"]}
    files = "".join(
        f'<details {"open" if i == 0 else ""}><summary>{html.escape(name)}</summary>'
        f'<pre>{html.escape(text)}</pre></details>' for i, (name, text) in enumerate(sources.items())
    )
    documents = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <style>body{font:14px/1.6 system-ui;color:#182331;margin:18px}details{border-bottom:1px solid #dfe4ea;
    padding:12px 0;overflow-wrap:anywhere}summary{cursor:pointer;color:#155a86}pre{white-space:pre-wrap;
    font:13px/1.65 monospace;background:#f4f7fa;padding:14px}</style>""" + files + "</html>"
    # Render the actual review UI, restricted to the assigned case in this frame.
    overview["reviews"] = {order[1]: reviews[order[1]]}
    dashboard = render_dashboard_html(overview).replace(
        "</head>", "<style>header,.tower-nav,#case-nav,#overview-view,#export-case{display:none!important}"
        "#review-view{margin:0 auto}.wrap{padding:14px}</style></head>",
    )
    return reviews, [documents, dashboard]


class ReviewPilot:
    def __init__(self, repo: Path, participant: str, *, owner: bool = False):
        if not re.fullmatch(r"P[0-9]{2}", participant):
            raise ValueError("Use a participant code such as P01")
        self.participant = participant
        self.owner = owner
        self.order = list(VARIABLES)
        if int(participant[1:]) % 2 == 0:
            self.order.reverse()
        self.reviews, self.pages = evidence_pages(repo, self.order)
        self.path = repo / "artifacts" / "review_pilot" / f"{participant}.json"
        self.rows = []
        self.started = None
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.rows = saved["tasks"]
            self.owner = saved["owner"]

    def state(self) -> dict[str, Any]:
        step = len(self.rows)
        data = {"participant": self.participant, "step": step, "owner": self.owner}
        if step == 2:
            return {**data, "tasks": self.rows, "solutions": [self.solution(exp) for exp in self.order]}
        if self.started is not None:
            data.update(experiment=self.order[step], elapsed_ms=self.elapsed())
        return data

    def solution(self, exp: str) -> dict:
        review = self.reviews[exp]
        return {
            "variable": VARIABLES[exp], "decision": review["decision"], "delta": review["delta"],
            "evaluation_commit": review["evaluation_commit"], "primary": review["candidate"]["primary"],
            "minimum_gain": review["minimum_gain"], "absolute_floor": review["absolute_floor"],
        }

    def elapsed(self) -> int:
        return max(1, round((time.monotonic() - self.started) * 1000))

    def advance(self, payload: dict[str, Any]) -> dict[str, Any]:
        step = len(self.rows)
        if payload.get("step") != step or step >= 2:
            return self.state()
        if payload.get("action") == "start":
            if self.started is None:
                self.started = time.monotonic()
            return self.state()
        if payload.get("action") != "submit" or self.started is None:
            raise ValueError("请先开始本题。")
        elapsed = self.elapsed()
        exp = self.order[step]
        review = self.reviews[exp]
        variable = payload.get("variable")
        decision = payload.get("decision")
        reason = payload.get("reason")
        sha = str(payload.get("evaluation_commit", "")).lower().strip()
        if (variable not in ("objective", "negatives", "model", "seed")
                or decision not in ("KEEP", "REJECT") or reason not in ("both", "neither", "gain", "floor")
                or not re.fullmatch(r"[a-f0-9]{7,40}", sha)):
            raise ValueError("请完成所有问题，提交号至少填写前 7 位。")
        try:
            delta = float(payload.get("delta"))
        except (TypeError, ValueError) as exc:
            raise ValueError("请输入主指标变化的数值。") from exc
        if not math.isfinite(delta):
            raise ValueError("请输入有限数值。")
        passed_gain = review["delta"] > review["minimum_gain"]
        passed_floor = review["candidate"]["primary"] > review["absolute_floor"]
        threshold = {(True, True): "both", (True, False): "gain", (False, True): "floor",
                     (False, False): "neither"}[passed_gain, passed_floor]
        checks = {
            "variable": variable == VARIABLES[exp], "decision": decision == review["decision"],
            "threshold": reason == threshold, "evaluation_commit": review["evaluation_commit"].startswith(sha),
            "delta": abs(delta - review["delta"]) <= 0.0000005,
        }
        row = {
            "experiment_id": exp, "interface": ("documents", "tower")[step],
            "elapsed_ms": elapsed, "checks": checks, "correct": all(checks.values()),
            "help_requested": payload.get("help_requested") is True,
            "answers": {"variable": variable, "decision": decision, "reason": reason,
                        "evaluation_commit": sha, "delta": delta},
        }
        if step == 1:
            self._publish([*self.rows, row])
        self.rows.append(row)
        self.started = None
        return self.state()

    def _publish(self, tasks: list[dict]) -> None:
        result = {"schema_version": 1, "participant": self.participant, "owner": self.owner,
                  "completed_at_utc": utc_now(), "tasks": tasks, "test_access": False}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as temp:
            staged = Path(temp) / "result.json"
            staged.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.link(staged, self.path)


def pilot_summary(repo: Path) -> dict:
    files = sorted((repo / "artifacts/review_pilot").glob("P[0-9][0-9].json"))
    results = []
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        tasks = record["tasks"]
        if (record["participant"] != path.stem or record["schema_version"] != 1
                or type(record["owner"]) is not bool or record["test_access"] is not False
                or [t["interface"] for t in tasks] != ["documents", "tower"]
                or {t["experiment_id"] for t in tasks} != set(VARIABLES)
                or any(type(t["elapsed_ms"]) is not int or t["elapsed_ms"] < 1
                       or type(t["help_requested"]) is not bool
                       or set(t["checks"]) != {"variable", "decision", "threshold", "evaluation_commit", "delta"}
                       or t["correct"] is not all(v is True for v in t["checks"].values()) for t in tasks)):
            raise ValueError(f"Invalid review record: {path.name}")
        results.append(record)
    groups = {}
    for label, owner in (("owner", True), ("participants", False)):
        selected = [r["tasks"] for r in results if r["owner"] is owner]
        group = {"completed": len(selected), "both_correct_within_5_min": sum(
            all(t["correct"] for t in pair) and sum(t["elapsed_ms"] for t in pair) <= 300000
            for pair in selected
        )}
        for interface in ("documents", "tower"):
            tasks = [t for pair in selected for t in pair if t["interface"] == interface]
            times = [t["elapsed_ms"] for t in tasks if t["correct"]]
            group[interface] = {"correct": len(times), "errors": len(tasks) - len(times),
                                "help_requested": sum(t["help_requested"] for t in tasks),
                                "median_correct_seconds": median(times) / 1000 if times else None}
        groups[label] = group
    return groups


def create_server(pilot: ReviewPilot, port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def send_body(self, data: Any, status: int = 200) -> None:
            is_html = isinstance(data, str)
            body = (data if is_html else json.dumps(data, ensure_ascii=False)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if is_html else "application/json") + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self) -> bool:
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.valid_host():
                self.send_error(403)
            elif self.path == "/":
                self.send_body(PILOT_HTML.read_text(encoding="utf-8"))
            elif self.path == "/state":
                self.send_body(pilot.state())
            elif self.path == "/evidence" and pilot.started is not None:
                self.send_body(pilot.pages[len(pilot.rows)])
            else:
                self.send_error(404)

        def do_POST(self):
            if (not self.valid_host() or self.path != "/task"
                    or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("请求大小无效。")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("请求无效。")
                self.send_body(pilot.advance(payload))
            except ValueError as exc:
                self.send_body({"error": str(exc)}, 400)
            except OSError:
                self.send_body({"error": "本地保存失败，请检查参与者编号或存储权限。"}, 409)

        def log_message(self, fmt, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", default="P01")
    parser.add_argument("--owner", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(pilot_summary(ROOT), indent=2))
        return
    with create_server(ReviewPilot(ROOT, args.participant, owner=args.owner), args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
