import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from intake import ROOT, sha256
from tokenizer_oracle import (
    cases, check_vocabulary, encode_prompt, fetch_vocabulary, generate, load_pins,
    load_tokenizer, published_ids, validate_prompt,
)

GOLDEN = ROOT / "tests/fixtures/qwen4/tokenizer-golden.json"
INPUTS = os.getenv("CANDLE_QWEN4_TOKENIZER_INPUTS")
VOCAB = os.getenv("CANDLE_QWEN4_TOKENIZER_VOCAB")


class Admission(unittest.TestCase):
    def test_vocabulary_digest_and_size(self):
        data = b"byte ranks"
        expected = {"bytes": len(data), "sha256": sha256(data)}
        self.assertEqual(check_vocabulary(data, expected), data)
        for bad in (data[:-1], b"x" + data[1:]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "size or SHA-256"):
                check_vocabulary(bad, expected)
        model, tokenizer = load_pins()
        self.assertEqual(model["model_revision"], tokenizer["model_revision"])

    def test_existing_vocabulary_is_verified_before_any_fetch(self):
        data = b"byte ranks"
        pins = {"vocabulary": {"bytes": len(data), "sha256": sha256(data)}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiktoken.model"
            path.write_bytes(data)
            with patch("tokenizer_oracle.load_pins", return_value=({}, pins)), patch(
                    "urllib.request.urlopen", side_effect=AssertionError("unexpected fetch")):
                fetch_vocabulary(path)
                path.write_bytes(b"x" + data[1:])
                with self.assertRaisesRegex(ValueError, "size or SHA-256"):
                    fetch_vocabulary(path)
                self.assertEqual(path.read_bytes(), b"x" + data[1:])

    def test_rejects_batch_media_and_unspecified_options(self):
        for prompt in (
            {"messages": []},
            {"messages": [[{"role": "user", "content": "hello"}]]},
            {"messages": [{"role": "user", "content": [{"type": "image", "url": "example"}]}]},
            {"messages": [{"role": "user", "content": "hello"}], "tokenize": False},
        ):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                validate_prompt(prompt)


@unittest.skipUnless(INPUTS or VOCAB, "Set both Qwen4 tokenizer inputs to replay the pinned publisher")
class ReferenceReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not INPUTS or not VOCAB:
            raise ValueError("Both CANDLE_QWEN4_TOKENIZER_INPUTS and CANDLE_QWEN4_TOKENIZER_VOCAB are required")
        for operation in ("socket.create_connection", "socket.socket.connect", "socket.socket.connect_ex"):
            deny_network = patch(operation, side_effect=AssertionError("offline replay"))
            deny_network.start()
            cls.addClassCleanup(deny_network.stop)
        cls.tokenizer, cls.encoder, cls.identity, cls.readme = load_tokenizer(Path(INPUTS), Path(VOCAB))
        cls.golden = json.loads(GOLDEN.read_bytes())

    def test_every_official_prompt_reproduces_the_checked_in_ids(self):
        got = generate(self.tokenizer, self.encoder, self.identity, self.readme)
        self.assertEqual(got, self.golden)
        self.assertEqual(len(got["cases"]), 10)
        witness = got["cases"]["publisher_readme"]["input_ids"]
        self.assertEqual(witness, published_ids(self.readme))
        self.assertEqual(len(witness), 36)

    def test_literal_protocol_text_stays_ordinary_in_user_and_tool_spans(self):
        base = self.identity["base_token_count"]
        for case, tag in (("literal_protocol", "user/content"), ("tool_roundtrip", "tool/content")):
            prompt = cases()[case]
            segments = self.encoder.encode(**{"add_generation_prompt": True, **prompt})
            parts = [p for p in segments if p.tag == tag]
            self.assertEqual(len(parts), 1)
            part = parts[0]
            ids = self.tokenizer.tokenize_segment(part.text, allow_special=part.allow_special)
            self.assertFalse(part.allow_special)
            self.assertEqual(self.tokenizer.decode(ids), part.text)
            self.assertTrue(all(token < base for token in ids))
            self.assertIn("<|im_end|>", part.text)
            rendered = "".join(p.text for p in segments)
            self.assertNotEqual(self.tokenizer.model.encode(rendered, allowed_special="all"),
                                self.golden["cases"][case]["input_ids"])

    def test_tool_call_and_result_have_distinct_protocol_spans(self):
        ids = self.golden["cases"]["tool_roundtrip"]["input_ids"]
        text = self.tokenizer.decode(ids)
        self.assertIn("<tool_call>", text)
        self.assertIn("<|im_start|>tool\n東京 🗼", text)
        self.assertIn("lookup", text)
        self.assertNotIn("city-1", text)

    def test_thinking_modes_and_history_are_distinct(self):
        records = self.golden["cases"]
        text = lambda name: self.tokenizer.decode(records[name]["input_ids"])
        self.assertIn("<think>one then two</think>", text("thinking_high_retained"))
        self.assertNotIn("one then two", text("thinking_high_cleared"))
        for effort in ("low", "xhigh", "off"):
            self.assertIn(f"Reasoning effort is set to {effort}.", text(f"thinking_{effort}"))
        think = self.tokenizer.special_tokens["<think>"]
        close = self.tokenizer.special_tokens["</think>"]
        self.assertEqual(records["thinking_off"]["input_ids"][-2:], [think, close])
        self.assertEqual(records["thinking_high_cleared"]["input_ids"][-1], think)
        with self.assertRaisesRegex(ValueError, "conflict thinking"):
            encode_prompt(self.tokenizer, {**cases()["thinking_off"], "reasoning_effort": "high"})

    def test_unicode_roundtrip_does_not_normalize(self):
        records = self.golden["cases"]
        composed = records["unicode_composed"]
        decomposed = records["unicode_decomposed"]
        self.assertNotEqual(composed["input_ids"], decomposed["input_ids"])
        for item in (composed, decomposed):
            self.assertIn(item["prompt"]["messages"][0]["content"], self.tokenizer.decode(item["input_ids"]))

    def test_hash_eos_and_generation_stops_are_separate(self):
        self.assertEqual(self.identity["base_token_count"], 248044)
        self.assertEqual(self.identity["vocabulary_size"], 248320)
        self.assertEqual(self.tokenizer.special_tokens["<|endoftext|>"], self.identity["ple_hash_eos_id"])
        self.assertEqual(self.identity["generation_stop_ids"], [self.tokenizer.special_tokens["<|im_end|>"],
                                                               self.identity["ple_hash_eos_id"]])
        self.assertNotIn(self.identity["ple_hash_eos_id"], self.golden["cases"]["literal_protocol"]["input_ids"])


if __name__ == "__main__":
    unittest.main()
