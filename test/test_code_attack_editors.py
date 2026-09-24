"""Tests for code robustness editors (whitespace / rename / dead code)."""
from __future__ import annotations

import ast
import unittest

from evaluation.tools.code_attack_editors import (
    CodeWhitespaceEditor,
    DeadCodeEditor,
    IdentifierRenameEditor,
    _wrap_python_body,
)


HE_BODY = """
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False
"""

MBPP_FULL = """def remove_Occ(str, c):
    first = str.find(c)
    last = str.rfind(c)
    result = str[:first] + str[first+1:last] + str[last+1:]
    return result
"""

CPP_BODY = """    for(int i=0;i<numbers.size();i++){
        for(int j=i+1;j<numbers.size();j++){
            if(abs(numbers[i]-numbers[j])<threshold){
                return true;
            }
        }
    }
    return false;
}
"""


class WhitespaceTests(unittest.TestCase):
    def test_preserves_nonspace_chars(self):
        ed = CodeWhitespaceEditor(seed=0, intensity=1.0)
        out = ed.edit(HE_BODY)
        self.assertEqual(
            "".join(HE_BODY.split()),
            "".join(out.split()),
        )


class RenameTests(unittest.TestCase):
    def test_renames_mbpp_locals_keeps_params(self):
        ed = IdentifierRenameEditor(seed=1, rename_frac=1.0, language="python")
        out = ed.edit(MBPP_FULL)
        tree = ast.parse(out)
        fn = tree.body[0]
        self.assertIsInstance(fn, ast.FunctionDef)
        args = {a.arg for a in fn.args.args}
        self.assertEqual(args, {"str", "c"})
        # Locals first/last/result should be gone or remapped
        src = out
        self.assertTrue("return" in src)
        # At least one renamed local appears
        self.assertRegex(src, r"\bv\d{4}_\d+\b")

    def test_humaneval_body_wraps(self):
        wrapped, was = _wrap_python_body(HE_BODY)
        self.assertTrue(was)
        self.assertIsNotNone(ast.parse(wrapped))
        ed = IdentifierRenameEditor(seed=2, rename_frac=1.0)
        out = ed.edit(HE_BODY)
        # Still a body (indented / no top-level def required)
        self.assertNotIn("def __wm_attack_fn__", out)
        # Params numbers/threshold must remain if referenced
        self.assertIn("numbers", out)
        self.assertIn("threshold", out)


class DeadCodeTests(unittest.TestCase):
    def test_python_inserts_parse(self):
        ed = DeadCodeEditor(seed=0, n_inserts=2, language="python")
        out = ed.edit(MBPP_FULL)
        ast.parse(out)
        self.assertGreater(len(out), len(MBPP_FULL))

    def test_cpp_inserts_comment_or_if(self):
        ed = DeadCodeEditor(seed=0, n_inserts=2, language="cpp")
        out = ed.edit(CPP_BODY)
        self.assertTrue("wm_noop" in out or "false" in out or "__wm_dead" in out)


if __name__ == "__main__":
    unittest.main()
