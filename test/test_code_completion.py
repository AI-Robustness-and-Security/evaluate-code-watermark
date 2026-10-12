# Copyright 2024–2025 evaluate-code-watermark.

from __future__ import annotations

import unittest

from evaluation.tools.code_completion import (
    first_block,
    format_generation_prompt,
    postprocess_completion,
    remove_last_block,
    stop_at_stop_token,
    stop_words_for,
)
from experiments.generation_cache import (
    build_cache_path,
    dataset_filename_slug,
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
        self.assertEqual(postprocess_completion(text, "otherbench"), text)

    def test_humanevalpack_cpp_does_not_use_python_stops(self):
        body = (
            "    int x = 1;\n"
            "#include <vector>\n"
            "    return x;\n"
            "}\n"
            "int extra() { return 0; }\n"
        )
        out = postprocess_completion(body, "humanevalpack", language="cpp")
        self.assertIn("#include", out)
        self.assertNotIn("int extra", out)

    def test_remove_last_block_cpp_closes_function(self):
        body = "    return a + b;\n}\nint unused() { return 0; }\n"
        out = remove_last_block(body, "cpp")
        self.assertEqual(out, "    return a + b;\n}")
        self.assertNotIn("unused", out)

    def test_remove_last_block_js_stops_at_comment_only_closer(self):
        # Arrow functions close with "};". The semicolon is not a second body.
        body = (
            "  // Your code here\n"
            "};\n"
            "  const sum = numbers.reduce((a, b) => a + b, 0);\n"
            "  return [sum, 1];\n"
            "}\n"
        )
        out = remove_last_block(body, "js")
        self.assertEqual(out, "  // Your code here\n}")

    def test_remove_last_block_js_keeps_comment_before_real_body(self):
        body = (
            "  // sum the numbers\n"
            "  const sum = 1;\n"
            "  return sum;\n"
            "}\n"
            "function extra() { return 0; }\n"
        )
        out = postprocess_completion(body, "humanevalpack", language="js")
        self.assertIn("// sum the numbers", out)
        self.assertIn("return sum", out)
        self.assertNotIn("function extra", out)

    def test_remove_last_block_java_class_and_method(self):
        # open_brackets starts at 2 (class + method); two closers finish the unit.
        body = "        return a + b;\n    }\n}\nclass Extra {}\n"
        out = remove_last_block(body, "java")
        self.assertIn("return a + b", out)
        self.assertNotIn("class Extra", out)

    def test_remove_last_block_java_main_fallback(self):
        body = "        return 1;\n    public static void main(String[] args) {}\n"
        out = remove_last_block(body, "java")
        self.assertNotIn("public static void main", out)
        self.assertTrue(out.rstrip().endswith("}"))

    def test_java_strips_main_when_class_already_closes(self):
        # KGW/SynthID watermarked pattern: demo main between method and class.
        body = (
            "        return false;\n"
            "    }\n"
            "\n"
            "    public static void main(String[] args) {\n"
            "        System.out.println(hasCloseElements(list, 0.3));\n"
            "    }\n"
            "}"
        )
        out = postprocess_completion(body, "humanevalpack", language="java")
        self.assertNotIn("public static void main", out)
        self.assertNotIn("System.out.println", out)
        self.assertIn("return false", out)
        self.assertTrue(out.rstrip().endswith("}"))
        self.assertEqual(out.rstrip(), "        return false;\n    }\n}")

    def test_java_strips_public_class_main(self):
        body = (
            "        return 0.5;\n"
            "    }\n"
            "\n"
            "public class Main {\n"
            "    public static void main(String[] args) {}\n"
            "}\n"
        )
        out = remove_last_block(body, "java")
        self.assertNotIn("public class Main", out)
        self.assertNotIn("public static void main", out)
        self.assertEqual(out.rstrip(), "        return 0.5;\n    }\n}")

    def test_java_stop_words_include_harness(self):
        stops = stop_words_for("humanevalpack", language="java")
        self.assertIn("public static void main", stops)
        self.assertIn("public class Main", stops)
        self.assertEqual(stop_words_for("humanevalpack", language="cpp"), [])
        self.assertEqual(stop_words_for("humanevalpack", language="js"), [])

    def test_ds1000_strips_prefix_and_stop(self):
        body = (
            "BEGIN SOLUTION\n<code>\n"
            "ans = 1\n"
            "</code>\n"
            "print('nope')\n"
        )
        out = postprocess_completion(body, "ds1000")
        self.assertEqual(out, "ans = 1")
        self.assertNotIn("print", out)

    def test_cache_slug_includes_language_and_library(self):
        self.assertEqual(
            dataset_filename_slug("humanevalpack", language="cpp"),
            "humanevalpack-cpp",
        )
        self.assertEqual(
            dataset_filename_slug("ds1000", library="numpy"),
            "ds1000-numpy",
        )
        path = build_cache_path(
            "outputs",
            "SynthID",
            "humanevalpack",
            "starcoder2-7b",
            20,
            language="cpp",
        )
        self.assertTrue(
            str(path).endswith("SynthID_humanevalpack-cpp_starcoder2-7b_n20.json")
        )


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


class _RaisingTokenizer:
    pad_token_id = 0
    vocab_size = 10

    def batch_decode(self, ids):
        for row in ids:
            for token_id in row.tolist():
                if token_id >= self.vocab_size:
                    raise IndexError("OUT_OF_RANGE: piece id is out of range.")
        return ["\ndef"] * len(ids)


class TestEndOfFunctionCriteria(unittest.TestCase):
    def test_padded_token_ids_do_not_crash_decode(self):
        import torch
        from evaluation.tools.code_completion import EndOfFunctionCriteria

        criteria = EndOfFunctionCriteria(0, ["\ndef"], _RaisingTokenizer())
        input_ids = torch.tensor([[1, 2, 99, 100]])
        self.assertTrue(bool(criteria(input_ids, None)))


if __name__ == "__main__":
    unittest.main()
