#!/usr/bin/env python3
"""Local, stateless MLX transport for the frozen HTTP planner, using pinned Qwen weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.proposal_format import FORMAT
from tools.quant_decoder import QuantDecoder

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit@4f83f8f146fdf28b512a06562b671d7af4fab457"
MODEL_FILES = {
    "added_tokens.json": "58b54bbe36fc752f79a24a271ef66a0a0830054b4dfad94bde757d851968060b",
    "config.json": "ceb97c46fe17f523ac42c0f0254fd18d9589f8725f0bbbe0bef541f8ef84547a",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors": "f212cf6fb9923281a09c135e05d43a052ee5ef7121f5b1dc0b0fb2de80f97cfd",
    "model.safetensors.index.json": "7edb73f1af3c860b1344ece4abe04b258246afdfeba4cb39d3b84a0459890bee",
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "tokenizer.json": "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf",
    "tokenizer_config.json": "f7c61e32b7a17d19bf8e7037dcb74079a833e53ea9801f24008cac68458f03b7",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def verify_model_files(model_dir: Path) -> None:
    """Pin the actual tokenizer, prompt template and weights before importing MLX."""
    files = {p.name for p in model_dir.iterdir() if not p.name.startswith(".") and p.name != "README.md"}
    if files != set(MODEL_FILES):
        raise ValueError("Unexpected model directory contents")
    for name, expected in MODEL_FILES.items():
        digest = hashlib.sha256()
        with (model_dir / name).open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {name}")


def serve(model_dir: Path, port: int) -> None:
    verify_model_files(model_dir)
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(model_dir.resolve()))
    decoder = QuantDecoder(tokenizer)

    def respond(request: dict) -> dict:
        if request["model"] != MODEL or not 1 <= request["max_tokens"] <= 2048:
            raise ValueError("Invalid model or generation limit")
        messages = request["messages"]
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("Expected one stateless planner request")
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        mx.random.seed(request["seed"])
        constraint = request.get("bob_quant")
        processors = [decoder.processor(constraint)] if constraint is not None else None
        chunks = []
        for response in stream_generate(
            model, tokenizer, prompt=tokens, max_tokens=request["max_tokens"],
            sampler=make_sampler(temp=request["temperature"]), logits_processors=processors,
        ):
            chunks.append(response.text)
        usage = {
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.generation_tokens,
            "total_tokens": response.prompt_tokens + response.generation_tokens,
        }
        result = {"choices": [{"message": {"role": "assistant", "content": "".join(chunks)}}], "usage": usage}
        if processors:
            result["proposal_format"] = FORMAT
        return result

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if (self.path != "/v1/chat/completions" or self.headers.get("Origin")
                    or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"):
                self.send_error(403)
                return
            start = time.monotonic()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 131072:
                    raise ValueError("Invalid request size")
                raw = self.rfile.read(length)
                request = json.loads(raw)
                answer = respond(request)
            except (ValueError, TypeError, KeyError) as exc:
                self.send_error(400, type(exc).__name__)
                return
            data = json.dumps(answer).encode("utf-8")
            print(json.dumps({
                "seed": request["seed"], "request_sha256": hashlib.sha256(raw).hexdigest(),
                "response_sha256": hashlib.sha256(data).hexdigest(), **answer["usage"],
                "seconds": round(time.monotonic() - start, 3),
            }), flush=True)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Ready http://127.0.0.1:{server.server_port}/v1 {MODEL}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    serve(args.model_dir, args.port)
