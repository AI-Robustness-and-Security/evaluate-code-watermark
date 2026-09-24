# Copyright 2024–2025 evaluate-code-watermark.
#
# Code-oriented robustness editors for RQ2. Operate on prompt-stripped
# completions (function bodies for HumanEval / HumanEvalPack; often full
# ``def`` for MBPP). Prefer semantics-preserving local transforms.

from __future__ import annotations

import ast
import builtins
import random
import re
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from evaluation.tools.text_editor import TextEditor

_BUILTIN_NAMES = set(dir(builtins))
_PYTHON_KEYWORDS = {
    "False",
    "None",
    "True",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
}


def _infer_language(language: Optional[str], reference=None) -> str:
    if language:
        return str(language).strip().lower()
    if isinstance(reference, dict):
        lang = reference.get("language")
        if lang:
            return str(lang).strip().lower()
    return "python"


def _is_python(lang: str) -> bool:
    return lang in ("", "python", "py", "python3")


def _try_parse_python(src: str) -> Optional[ast.AST]:
    try:
        return ast.parse(src)
    except SyntaxError:
        return None


def _wrap_python_body(body: str) -> Tuple[str, bool]:
    """Return ``(source, was_wrapped)``.

    HumanEval completions are indented bodies; MBPP often ships a full ``def``.
    """
    text = body if body.endswith("\n") else body + "\n"
    if _try_parse_python(text) is not None:
        return text, False
    # Deduce indent from first non-empty line; default 4 spaces.
    for line in text.splitlines():
        if line.strip():
            leading = len(line) - len(line.lstrip(" \t"))
            break
    else:
        leading = 4
    pad = " " * max(leading, 4)
    # If body lines are already indented, keep them; else indent.
    lines = []
    for line in text.splitlines():
        if not line.strip():
            lines.append("")
            continue
        if line.startswith(" ") or line.startswith("\t"):
            lines.append(line)
        else:
            lines.append(pad + line)
    wrapped = "def __wm_attack_fn__():\n" + "\n".join(lines) + "\n"
    if _try_parse_python(wrapped) is None:
        return text, False
    return wrapped, True


def _unwrap_python_body(src: str, was_wrapped: bool) -> str:
    if not was_wrapped:
        return src
    tree = _try_parse_python(src)
    if tree is None or not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
        return src
    fn = tree.body[0]
    # Reconstruct body from original source lines by lineno when possible.
    lines = src.splitlines()
    # Function body statements start at fn.body[0].lineno (1-indexed).
    if not fn.body:
        return "\n"
    start = fn.body[0].lineno - 1
    # Drop trailing empty lines after last stmt end.
    end = getattr(fn.body[-1], "end_lineno", None) or fn.body[-1].lineno
    chunk = lines[start:end]
    return "\n".join(chunk) + ("\n" if chunk else "")


def _python_arg_names(tree: ast.AST) -> Set[str]:
    names: Set[str] = set()

    class Collector(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                names.add(arg.arg)
            if node.args.vararg:
                names.add(node.args.vararg.arg)
            if node.args.kwarg:
                names.add(node.args.kwarg.arg)
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.visit_FunctionDef(node)  # type: ignore[arg-type]

    Collector().visit(tree)
    return names


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_+-]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    return t


class CodeWhitespaceEditor(TextEditor):
    """Perturb whitespace / light formatting without changing tokens' letters.

    Language-agnostic string edits: blank lines, spaces around operators and
    punctuation. Preserves non-space characters in order (watermark-relevant
    identifier spelling stays intact; alignment / n-grams still shift).
    """

    def __init__(self, seed: int = 0, intensity: float = 0.5) -> None:
        self.rng = random.Random(seed)
        self.intensity = max(0.0, min(1.0, float(intensity)))

    def edit(self, text: str, reference=None) -> str:
        if not text or self.intensity <= 0:
            return text
        out = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse runs of blank lines, then maybe re-insert one.
        out = re.sub(r"\n{3,}", "\n\n", out)
        if self.rng.random() < self.intensity:
            out = re.sub(r"\n{2}", "\n", out, count=self.rng.randint(1, 3))
        if self.rng.random() < self.intensity:
            # Insert a blank line after a random non-empty line.
            lines = out.split("\n")
            idxs = [i for i, ln in enumerate(lines[:-1]) if ln.strip()]
            if idxs:
                i = self.rng.choice(idxs)
                if lines[i + 1].strip():
                    lines.insert(i + 1, "")
                out = "\n".join(lines)
        # Spaces around common operators / punctuation (skip if already spaced).
        if self.rng.random() < self.intensity:
            out = re.sub(r"([^\s])([=+\-*/%<>!&|^])([^\s=])", r"\1 \2 \3", out)
        if self.rng.random() < self.intensity * 0.7:
            out = re.sub(r",(\S)", r", \1", out)
        if self.rng.random() < self.intensity * 0.5:
            out = re.sub(r";(\S)", r"; \1", out)
        return out


class IdentifierRenameEditor(TextEditor):
    """Rename local identifiers (Python via ``ast``; brace langs: conservative).

    Skips builtins, keywords, and function parameters so HumanEval / HEP
    entry-points and signature names stay intact for Pass@k.
    """

    def __init__(
        self,
        seed: int = 0,
        rename_frac: float = 0.8,
        language: Optional[str] = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.rename_frac = max(0.0, min(1.0, float(rename_frac)))
        self.language = language

    def edit(self, text: str, reference=None) -> str:
        lang = _infer_language(self.language, reference)
        if _is_python(lang):
            return self._edit_python(text)
        return self._edit_brace_heuristic(text, lang)

    def _edit_python(self, text: str) -> str:
        src, wrapped = _wrap_python_body(text)
        tree = _try_parse_python(src)
        if tree is None:
            return text
        protected = _python_arg_names(tree) | _BUILTIN_NAMES | _PYTHON_KEYWORDS
        if wrapped:
            protected.add("__wm_attack_fn__")

        assigned: Set[str] = set()

        class FindStores(ast.NodeVisitor):
            def visit_Name(self, node: ast.Name) -> None:
                if isinstance(node.ctx, ast.Store) and node.id not in protected:
                    assigned.add(node.id)

            def visit_arg(self, node: ast.arg) -> None:
                # params already protected
                pass

        FindStores().visit(tree)
        candidates = sorted(n for n in assigned if not n.startswith("__"))
        if not candidates:
            return text
        k = max(1, int(round(len(candidates) * self.rename_frac)))
        chosen = set(self.rng.sample(candidates, min(k, len(candidates))))
        mapping = {n: f"v{self.rng.randint(1000, 9999)}_{i}" for i, n in enumerate(sorted(chosen))}

        class Renamer(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.Name:
                if node.id in mapping:
                    return ast.copy_location(
                        ast.Name(id=mapping[node.id], ctx=node.ctx), node
                    )
                return node

        new_tree = Renamer().visit(tree)
        ast.fix_missing_locations(new_tree)
        try:
            new_src = ast.unparse(new_tree) + "\n"
        except Exception:
            return text
        return _unwrap_python_body(new_src, wrapped)

    def _edit_brace_heuristic(self, text: str, lang: str) -> str:
        """Rename simple local declarations only (int x = … / let x = …)."""
        patterns = [
            re.compile(
                r"\b((?:auto|bool|char|double|float|int|long|short|size_t|string|"
                r"unsigned|void)\s+)([A-Za-z_]\w*)\b"
            ),
            re.compile(r"\b((?:var|let|const)\s+)([A-Za-z_]\w*)\b"),
        ]
        # Collect declaration names.
        names: List[str] = []
        for pat in patterns:
            for m in pat.finditer(text):
                names.append(m.group(2))
        # Unique, skip trivial / short / keywords
        skip = {
            "i",
            "j",
            "k",
            "n",
            "t",
            "true",
            "false",
            "null",
            "this",
            "super",
            "return",
        }
        uniq = []
        seen = set()
        for n in names:
            if n in skip or n in seen or len(n) < 2:
                continue
            seen.add(n)
            uniq.append(n)
        if not uniq:
            return text
        k = max(1, int(round(len(uniq) * self.rename_frac)))
        chosen = self.rng.sample(uniq, min(k, len(uniq)))
        out = text
        for i, n in enumerate(chosen):
            new = f"w{self.rng.randint(100, 999)}_{i}"
            out = re.sub(rf"\b{re.escape(n)}\b", new, out)
        return out


class DeadCodeEditor(TextEditor):
    """Insert no-op / dead statements to lengthen and disrupt n-grams.

    Python: ``pass``, unused locals, ``if False:`` blocks via ``ast``.
    Brace languages: line comments / empty ``if (false)`` / no-op expressions.
    """

    def __init__(
        self,
        seed: int = 0,
        n_inserts: int = 2,
        language: Optional[str] = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.n_inserts = max(1, int(n_inserts))
        self.language = language

    def edit(self, text: str, reference=None) -> str:
        lang = _infer_language(self.language, reference)
        if _is_python(lang):
            return self._edit_python(text)
        return self._edit_brace(text, lang)

    def _dead_python_stmts(self) -> List[ast.stmt]:
        choices = [
            ast.Pass(),
            ast.Assign(
                targets=[ast.Name(id=f"_wm_dead_{self.rng.randint(0, 99)}", ctx=ast.Store())],
                value=ast.Constant(value=0),
            ),
            ast.If(
                test=ast.Constant(value=False),
                body=[ast.Pass()],
                orelse=[],
            ),
            ast.Expr(value=ast.Constant(value=None)),
        ]
        return [ast.fix_missing_locations(self.rng.choice(choices)) for _ in range(self.n_inserts)]

    def _edit_python(self, text: str) -> str:
        src, wrapped = _wrap_python_body(text)
        tree = _try_parse_python(src)
        if tree is None:
            return text

        inserts = self._dead_python_stmts()
        rng = self.rng

        class Inserter(ast.NodeTransformer):
            def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
                self.generic_visit(node)
                body = list(node.body)
                start = 0
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(getattr(body[0], "value", None), ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    start = 1
                for stmt in inserts:
                    pos = rng.randint(start, max(start, len(body)))
                    body.insert(pos, stmt)
                node.body = body
                return node

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
                return self.visit_FunctionDef(node)  # type: ignore[arg-type]

        new_tree = Inserter().visit(tree)
        ast.fix_missing_locations(new_tree)
        try:
            new_src = ast.unparse(new_tree) + "\n"
        except Exception:
            return text
        return _unwrap_python_body(new_src, wrapped)

    def _edit_brace(self, text: str, lang: str) -> str:
        lines = text.split("\n")
        if not lines:
            return text
        # Prefer inserting after lines that look like block openers or early body.
        candidates = [
            i
            for i, ln in enumerate(lines)
            if ln.strip().endswith("{") or (ln.strip() and not ln.strip().startswith("//"))
        ]
        if not candidates:
            candidates = list(range(len(lines)))
        snippets_cpp_java = [
            "    /* wm_noop */",
            "    if (false) { }",
            "    { int __wm_dead = 0; (void)__wm_dead; }",
        ]
        snippets_js = [
            "  /* wm_noop */",
            "  if (false) { }",
            "  { let __wm_dead = 0; }",
        ]
        pool = snippets_js if lang in ("js", "javascript") else snippets_cpp_java
        out = list(lines)
        for _ in range(self.n_inserts):
            i = self.rng.choice(candidates)
            # Insert after chosen line; shift subsequent candidate indices lightly.
            snip = self.rng.choice(pool)
            # Match indentation of next real line when possible.
            indent = re.match(r"^(\s*)", out[min(i + 1, len(out) - 1)]).group(1)
            snip = indent + snip.lstrip()
            out.insert(i + 1, snip)
            candidates = [c + 1 if c > i else c for c in candidates]
        return "\n".join(out)


class LLMCodeRefactorEditor(TextEditor):
    """LLM refactor of a completion (preserve I/O and public names).

    Uses OpenAI chat models via :class:`utils.openai_utils.OpenAIAPI`. Requires
    ``OPENAI_API_KEY``. On API / parse failure, returns the original text.
    Cost scales with #samples — prefer a small pilot grid first.
    """

    def __init__(
        self,
        openai_model: str = "gpt-3.5-turbo",
        language: Optional[str] = None,
        temperature: float = 0.2,
    ) -> None:
        self.openai_model = openai_model
        self.language = language
        self.temperature = temperature

    def edit(self, text: str, reference=None) -> str:
        if not text.strip():
            return text
        lang = _infer_language(self.language, reference)
        prompt = (
            f"Refactor the following {lang} code completion for clarity. "
            "Preserve behavior, public/entry names, and parameters. "
            "Do not add explanations or markdown fences. "
            "Return ONLY the refactored completion body (same role as the input).\n\n"
            f"{text}"
        )
        try:
            from utils.openai_utils import OpenAIAPI

            api = OpenAIAPI(
                model=self.openai_model,
                temperature=self.temperature,
                system_content=(
                    "You refactor code while preserving semantics. "
                    "Output only code."
                ),
            )
            result = api.get_result(prompt)
        except Exception:
            return text
        out = _strip_fence(result)
        if not out.strip():
            return text
        if _is_python(lang):
            src, _ = _wrap_python_body(out)
            if _try_parse_python(src) is None:
                return text
        return out if out.endswith("\n") else out + "\n"
