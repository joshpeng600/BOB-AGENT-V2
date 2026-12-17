"""Verify the transport pins without requiring MLX or a downloaded checkpoint."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.quant_local_inference import verify_model_files


class LocalInferenceTests(unittest.TestCase):
    def test_refuse_modified_tokenizer_and_unexpected_template(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            pins = {}
            for filename in ("model.safetensors", "tokenizer_config.json"):
                payload = filename.encode()
                (model / filename).write_bytes(payload)
                pins[filename] = hashlib.sha256(payload).hexdigest()
            with patch("tools.quant_local_inference.MODEL_FILES", pins):
                verify_model_files(model)
                (model / "tokenizer_config.json").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "tokenizer_config"):
                    verify_model_files(model)
                (model / "chat_template.jinja").write_text("override")
                with self.assertRaisesRegex(ValueError, "directory contents"):
                    verify_model_files(model)
