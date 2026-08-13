# Copyright 2024–2025 evaluate-code-watermark.

from __future__ import annotations

import unittest

from evaluation.tools.code_completion import (
    first_block,
    postprocess_completion,
    stop_at_stop_token,
    stop_words_for,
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


if __name__ == "__main__":
    unittest.main()
