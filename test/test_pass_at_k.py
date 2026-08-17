# Copyright 2024–2025 evaluate-code-watermark.

from __future__ import annotations

import unittest

from evaluation.tools.pass_at_k import (
    assemble_program,
    code_eval_reference_string,
    full_program_from_completion,
    mean_pass_at_k,
    pass_at_k,
    pass_at_k_comb,
)


class TestPassAtK(unittest.TestCase):
    def test_matches_comb_for_small_n(self):
        for n in range(1, 15):
            for c in range(0, n + 1):
                for k in range(1, n + 1):
                    self.assertAlmostEqual(
                        pass_at_k(n, c, k),
                        pass_at_k_comb(n, c, k),
                        places=10,
                        msg=f"n={n}, c={c}, k={k}",
                    )

    def test_known_values(self):
        # All correct → 1.0 for any k
        self.assertEqual(pass_at_k(10, 10, 1), 1.0)
        self.assertEqual(pass_at_k(10, 10, 5), 1.0)
        # None correct → 0.0
        self.assertEqual(pass_at_k(10, 0, 1), 0.0)
        self.assertEqual(pass_at_k(10, 0, 5), 0.0)
        # pass@1 equals c/n
        self.assertAlmostEqual(pass_at_k(10, 4, 1), 0.4)
        # If incorrect count < k, every k-subset has a pass → 1.0
        self.assertEqual(pass_at_k(100, 90, 25), 1.0)

    def test_mean_over_problems(self):
        # Two problems: (n=10,c=4) and (n=10,c=0) → mean pass@1 = 0.2
        self.assertAlmostEqual(mean_pass_at_k([10, 10], [4, 0], 1), 0.2)

    def test_code_eval_reference_humaneval(self):
        ref = {
            "eval_mode": "humaneval_check",
            "test": "\ndef check(candidate):\n    assert candidate(1)==1\n",
            "entry_point": "foo",
            "task": "def foo():\n",
        }
        s = code_eval_reference_string(ref)
        self.assertTrue(s.startswith("\n"))
        self.assertIn("check(foo)", s)

    def test_code_eval_reference_mbpp(self):
        ref = {
            "eval_mode": "mbpp_asserts",
            "test": "assert add(1,2)==3\nassert add(0,0)==0",
            "task": '"""\n...\n"""\n',
        }
        self.assertEqual(code_eval_reference_string(ref), ref["test"])

    def test_code_eval_reference_humanevalpack(self):
        ref = {
            "eval_mode": "humanevalpack",
            "test": "assert add(1,2)==3",
            "entry_point": "add",
        }
        self.assertEqual(code_eval_reference_string(ref), "\nassert add(1,2)==3")

    def test_full_program(self):
        ref = {"task": "def foo():\n"}
        self.assertEqual(full_program_from_completion(ref, "    return 1\n"), "def foo():\n    return 1\n")
        self.assertEqual(
            full_program_from_completion(ref, "def foo():\n    return 1\n"),
            "def foo():\n    return 1\n",
        )

    def test_full_program_inserts_newline_after_docstring(self):
        # HumanEval prompts often end at """ with no trailing newline; body may
        # also have had a leading \\n stripped by CodeGenerationTextEditor.
        ref = {
            "task": 'def foo():\n    """doc"""',
        }
        prog = full_program_from_completion(ref, "    return 1\n")
        self.assertEqual(prog, 'def foo():\n    """doc"""\n    return 1\n')
        compile(prog, "<test>", "exec")

    def test_assemble_humanevalpack_rstrip_concat(self):
        ref = {
            "eval_mode": "humanevalpack",
            "task": "int add(int a, int b) {\n",
        }
        self.assertEqual(
            assemble_program(ref, "    return a + b;\n}"),
            "int add(int a, int b) {    return a + b;\n}",
        )

    def test_assemble_ds1000_prompt_plus_body(self):
        ref = {"eval_mode": "ds1000_harness", "task": "PRE\n"}
        self.assertEqual(assemble_program(ref, "  ans = 1  "), "PRE\nans = 1")

    def test_code_generation_editor_keeps_blank_lines_in_body(self):
        from evaluation.tools.text_editor import CodeGenerationTextEditor

        body = (
            "    for x in xs:\n"
            "        if x:\n"
            "            return True\n"
            "\n"
            "    return False\n"
            "\n"
            "\n"
            "def main():\n"
            "    pass\n"
        )
        edited = CodeGenerationTextEditor().edit(body, None)
        self.assertIn("return False", edited)
        self.assertNotIn("def main", edited)


if __name__ == "__main__":
    unittest.main()
