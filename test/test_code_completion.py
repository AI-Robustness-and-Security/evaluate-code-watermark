# Copyright 2024–2025 evaluate-code-watermark.

from __future__ import annotations

import unittest

from evaluation.tools.code_completion import (
    first_block,
    format_generation_prompt,
    postprocess_completion,
    stop_at_stop_token,
    stop_words_for,
)
from experiments.generation_cache import (
    build_cache_path,
    prompt_mode_filename_suffix,
    strip_prompt,
)


class TestCodeCompletion(unittest.TestCase):
    def test_humaneval_stops_before_next_def(self):
        body = (
            "\n    return True\n"
            "\n"
            "def other():\n"
            "    return 0\n"
        )
        out = postprocess_completion(body, "humaneval")
        self.assertEqual(out, "\n    return True\n")
        self.assertNotIn("def other", out)

    def test_humaneval_truncates_column0_after_body(self):
        body = (
            "\n    return False\n"
            "from typing import List\n"
            "\n"
            "\n"
            "def unique_words_count(arr):\n"
            "    return 0\n"
        )
        out = postprocess_completion(body, "humaneval")
        self.assertEqual(out.strip(), "return False")
        self.assertNotIn("from typing", out)

    def test_humaneval_keeps_blank_line_before_return(self):
        # Must not use naive split("\\n\\n")[0] (would drop final return).
        body = (
            "\n    for x in xs:\n"
            "        if x:\n"
            "            return True\n"
            "\n"
            "    return False\n"
        )
        out = postprocess_completion(body, "humaneval")
        self.assertIn("return False", out)

    def test_mbpp_stops_at_docstring(self):
        body = (
            "def add(a, b):\n"
            "    return a + b\n"
            '"""\n'
            "Write another problem...\n"
            '"""\n'
            "def extra():\n"
            "    pass\n"
        )
        out = postprocess_completion(body, "mbpp")
        self.assertIn("return a + b", out)
        self.assertNotIn("Write another", out)
        self.assertNotIn("def extra", out)

    def test_stop_helpers_match_code_watermark(self):
        he = stop_words_for("humaneval")
        self.assertIn("\ndef", he)
        mb = stop_words_for("mbpp")
        self.assertIn('\n"""', mb)
        self.assertEqual(
            stop_at_stop_token("foo\ndef bar", ["\ndef"]),
            "foo",
        )
        self.assertEqual(first_block('x\n"""\ny', ['\n"""']), "x")

    def test_unknown_dataset_passthrough(self):
        text = "keep me\ndef other():\n    pass\n"
        self.assertEqual(postprocess_completion(text, "ds1000"), text)


class _FakeChatTokenizer:
    chat_template = "dummy"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        user = messages[0]["content"]
        text = f"<|im_start|>user\n{user}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids, skip_special_tokens=True):
        return "user\nCODE\nassistant\n"


class _NoTemplateTokenizer:
    chat_template = None


class TestPromptMode(unittest.TestCase):
    def test_completion_passthrough(self):
        prompt = "def foo():\n"
        self.assertEqual(format_generation_prompt(None, prompt, "completion"), prompt)

    def test_instruct_uses_chat_template(self):
        tok = _FakeChatTokenizer()
        wrapped = format_generation_prompt(tok, "def foo():\n", "instruct")
        self.assertIn("def foo():", wrapped)
        self.assertTrue(wrapped.startswith("<|im_start|>user"))
        self.assertTrue(wrapped.endswith("<|im_start|>assistant\n"))

    def test_instruct_requires_chat_template(self):
        with self.assertRaises(ValueError):
            format_generation_prompt(_NoTemplateTokenizer(), "x", "instruct")

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            format_generation_prompt(None, "x", "chat")

    def test_strip_exact_prefix(self):
        self.assertEqual(strip_prompt("abcDEF", "abc"), "DEF")

    def test_strip_decoded_chat_prefix(self):
        raw = "user\nCODE\nassistant\n    return 1\n"
        wrapped = "<|im_start|>user\nCODE<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(
            strip_prompt(raw, wrapped, tokenizer=_FakeChatTokenizer()),
            "    return 1\n",
        )

    def test_instruct_cache_suffix(self):
        self.assertEqual(prompt_mode_filename_suffix("completion"), "")
        self.assertEqual(prompt_mode_filename_suffix("instruct"), "_instruct")
        path = build_cache_path("outputs", "SynthID", "humaneval", "Qwen", 20, prompt_mode="instruct")
        self.assertTrue(str(path).endswith("SynthID_humaneval_Qwen_n20_instruct.json"))


if __name__ == "__main__":
    unittest.main()
