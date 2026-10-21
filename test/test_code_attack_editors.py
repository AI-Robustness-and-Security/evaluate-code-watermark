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


PY_TRICKY = '''
    """Docstring with  spaces,a+b and

    a blank line."""
    total = n==1 or a**b // 2 >= -1e-5
    s = f"{x+y}, {z}" + 'a,b;c' + r"\\d+"
    total += x[-1] if x else 0  # note: a+b
    return lambda *args, **kw: (total, args, kw)
'''

CPP_TRICKY = """#include<vector>
    vector<vector<int>> grid = {{1,-2},{3,4}};
    for(int i=0;i<n;i++){ p->next = q; x>>=1; y = a&&b||!c; }
    string s = "a+b,c;d"; char c = '-';
    return {min, index};
}
"""

JAVA_TRICKY = """        List<List<Integer>> out = new ArrayList<>();
        for (int i=0;i<n;i++) { x >>>= 1; out.add(Arrays.asList(i,-i)); }
        String s = "a+b, c;d";
        return out.stream().map(String::valueOf).count() > 0;
    }
}
"""

JS_TRICKY = """  const re = /a+b\\/c,d/g;
  let t = `sum ${a+b}, ${f(`x+y`)}`;
  if (a===b && c!==d) { i++; x = y ?? z; o?.p; }
  return [...arr].map(v => v**2);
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

    def test_python_ast_unchanged(self):
        wrapped, _ = _wrap_python_body(PY_TRICKY)
        before = ast.dump(ast.parse(wrapped))
        for seed in range(20):
            out = CodeWhitespaceEditor(seed=seed, intensity=1.0, language="python").edit(PY_TRICKY)
            after_src, _ = _wrap_python_body(out)
            self.assertEqual(before, ast.dump(ast.parse(after_src)), out)

    def test_multichar_operators_are_never_split(self):
        cases = {
            "python": (PY_TRICKY, ["==", "**", "//", ">=", "+="]),
            "cpp": (CPP_TRICKY, ["++", "->", ">>=", "&&", "||", ">>"]),
            "java": (JAVA_TRICKY, ["++", ">>>=", "::", ">>"]),
            "js": (JS_TRICKY, ["===", "!==", "++", "??", "?.", "...", "=>", "**"]),
        }
        for lang, (src, ops) in cases.items():
            out = CodeWhitespaceEditor(seed=3, intensity=1.0, language=lang).edit(src)
            for op in ops:
                with self.subTest(lang=lang, op=op):
                    self.assertEqual(src.count(op), out.count(op))

    def test_literals_comments_and_preprocessor_untouched(self):
        cases = {
            "python": (PY_TRICKY, ['"""Docstring with  spaces,a+b and\n\n    a blank line."""',
                                   'f"{x+y}, {z}"', "'a,b;c'", "# note: a+b"]),
            "cpp": (CPP_TRICKY, ["#include<vector>", '"a+b,c;d"', "'-'"]),
            "java": (JAVA_TRICKY, ['"a+b, c;d"']),
            "js": (JS_TRICKY, ["/a+b\\/c,d/g", "`sum ${a+b}, ${f(`x+y`)}`"]),
        }
        for lang, (src, literals) in cases.items():
            out = CodeWhitespaceEditor(seed=1, intensity=1.0, language=lang).edit(src)
            for lit in literals:
                with self.subTest(lang=lang, literal=lit):
                    self.assertIn(lit, out)

    def test_indentation_is_kept(self):
        out = CodeWhitespaceEditor(seed=5, intensity=1.0, language="python").edit(HE_BODY)
        indents = {len(l) - len(l.lstrip()) for l in out.splitlines() if l.strip()}
        self.assertEqual(indents, {4, 8, 12, 16})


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
        self.assertTrue("wm_noop" in out or "false" in out or "wm_dead" in out)

    def test_java_snippets_are_java(self):
        for seed in range(30):
            out = DeadCodeEditor(seed=seed, n_inserts=3, language="java").edit(JAVA_TRICKY)
            self.assertNotIn("(void)", out)

    def test_nothing_is_inserted_after_the_function_closes(self):
        body = "    int x = 1;\n    return x;\n}\n"
        for lang in ("cpp", "java", "js"):
            for seed in range(30):
                out = DeadCodeEditor(seed=seed, n_inserts=3, language=lang).edit(body)
                with self.subTest(lang=lang, seed=seed):
                    self.assertTrue(out.rstrip().endswith("return x;\n}"), out)

    def test_never_inside_object_literal_or_before_else(self):
        body = (
            "  const m = {\n    a: 1,\n    b: 2\n  };\n"
            "  if (x) {\n    y = 1;\n  }\n  else {\n    y = 2;\n  }\n  return m;\n}\n"
        )
        for seed in range(40):
            out = DeadCodeEditor(seed=seed, n_inserts=3, language="js").edit(body)
            with self.subTest(seed=seed):
                self.assertIn("  const m = {\n    a: 1,\n    b: 2\n  };", out)
                self.assertRegex(out, r"\}\n  else \{")


if __name__ == "__main__":
    unittest.main()
