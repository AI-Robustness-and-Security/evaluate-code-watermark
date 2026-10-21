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


# ---------------------------------------------------------------------------
# Lightweight lexer shared by the whitespace and brace-language dead-code
# editors. It only has to be right about token *boundaries*: string, char,
# template and regex literals, comments and preprocessor lines are opaque, and
# multi-character operators are matched longest-first so that spacing is only
# ever added *between* tokens.
#
# Token kinds: "nl" (one newline), "ws" (spaces/tabs), "comment", "lit"
# (opaque literal or preprocessor line), "op" (operator that may be spaced),
# "punct" (any other punctuation), "word" (identifier, keyword or number).
# ---------------------------------------------------------------------------

_SPACEABLE_OPS = {
    "python": [
        "**=", "//=", ">>=", "<<=", "->", ":=", "==", "!=", "<=", ">=", "<<", ">>",
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@=", "**", "//",
        "+", "-", "*", "/", "%", "<", ">", "=", "&", "|", "^", "~",
    ],
    "cpp": [
        "<<=", ">>=", "<=>", "->", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--",
        "+", "-", "*", "/", "%", "<", ">", "=", "&", "|", "^", "!", "~",
    ],
    "java": [
        ">>>=", "<<=", ">>=", ">>>", "->", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--",
        "+", "-", "*", "/", "%", "<", ">", "=", "&", "|", "^", "!", "~",
    ],
    "js": [
        ">>>=", "**=", "&&=", "||=", "===", "!==", "<<=", ">>=", ">>>", "=>", "==", "!=",
        "<=", ">=", "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
        "^=", "**", "++", "--",
        "+", "-", "*", "/", "%", "<", ">", "=", "&", "|", "^", "!", "~",
    ],
}
# Matched before the operators above so they are never split or spaced.
_ATOMS = {
    "python": ["..."],
    "cpp": ["->*", "...", "::", ".*"],
    "java": ["...", "::"],
    "js": ["??=", "...", "?.", "??"],
}
_JS_REGEX_AFTER_WORDS = {
    "return", "typeof", "instanceof", "in", "of", "new", "delete", "void",
    "throw", "case", "do", "else", "yield", "await",
}
_PY_STRING_PREFIXES = {"r", "u", "b", "f", "t", "br", "rb", "fr", "rf", "tr", "rt"}
_CPP_STRING_PREFIXES = {"L", "u", "U", "u8"}
_CPP_RAW_PREFIXES = {"R", "LR", "uR", "UR", "u8R"}
_WORD_RE = re.compile(r"[^\W\d]\w*|\$[\w$]*", re.UNICODE)


def _lexer_language(lang: str) -> str:
    if _is_python(lang):
        return "python"
    if lang in ("js", "javascript"):
        return "js"
    if lang in ("cpp", "c++", "c"):
        return "cpp"
    if lang == "java":
        return "java"
    return "cpp"


def _scan_quoted(text: str, i: int, quote: str) -> int:
    """End index of a quoted literal starting at ``i`` (on the opening quote).

    Stops before an unescaped newline when the literal is unterminated, so a
    truncated completion never swallows the rest of the text.
    """
    n = len(text)
    j = i + len(quote)
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if text.startswith(quote, j):
            return j + len(quote)
        if c == "\n" and len(quote) == 1:
            return j
        j += 1
    return n


def _scan_template(text: str, i: int) -> int:
    """End of a JS template literal; ``${ ... }`` may nest further templates."""
    n = len(text)
    j = i + 1
    depth = 0
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if depth == 0 and c == "`":
            return j + 1
        if c == "$" and j + 1 < n and text[j + 1] == "{":
            depth += 1
            j += 2
            continue
        if depth > 0 and c == "}":
            depth -= 1
        j += 1
    return n


def _scan_number(text: str, i: int) -> int:
    n = len(text)
    j = i
    is_hex = text.startswith(("0x", "0X"), i)
    exp_chars = "pP" if is_hex else "eE"
    while j < n:
        c = text[j]
        if c.isalnum() or c in "_.":
            j += 1
        elif c == "'" and j + 1 < n and text[j + 1].isalnum():
            j += 1  # C++14 digit separator
        elif c in "+-" and text[j - 1] in exp_chars:
            j += 1
        else:
            break
    return j


def _scan_js_regex(text: str, i: int) -> Optional[int]:
    """End of a regex literal starting at ``/``, or None if it is not one."""
    n = len(text)
    j = i + 1
    in_class = False
    while j < n:
        c = text[j]
        if c == "\n":
            return None
        if c == "\\":
            j += 2
            continue
        if c == "[":
            in_class = True
        elif c == "]":
            in_class = False
        elif c == "/" and not in_class:
            j += 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            return j
        j += 1
    return None


def _lex_code(text: str, lang: str) -> List[Tuple[str, str]]:
    lex = _lexer_language(lang)
    ops = sorted(_SPACEABLE_OPS[lex], key=len, reverse=True)
    atoms = sorted(_ATOMS[lex], key=len, reverse=True)
    toks: List[Tuple[str, str]] = []
    n = len(text)
    i = 0
    at_line_start = True
    last_sig: Optional[Tuple[str, str]] = None

    def emit(kind: str, value: str) -> None:
        nonlocal last_sig
        toks.append((kind, value))
        if kind not in ("ws", "nl", "comment"):
            last_sig = (kind, value)

    while i < n:
        c = text[i]
        if c == "\n":
            emit("nl", c)
            i += 1
            at_line_start = True
            continue
        if c in " \t\f\v":
            j = i
            while j < n and text[j] in " \t\f\v":
                j += 1
            emit("ws", text[i:j])
            i = j
            continue
        line_start, at_line_start = at_line_start, False

        # Comments
        if lex == "python" and c == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            emit("comment", text[i:j])
            i = j
            continue
        if lex != "python" and text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            emit("comment", text[i:j])
            i = j
            continue
        if lex != "python" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            emit("comment", text[i:j])
            i = j
            continue
        # C/C++ preprocessor line, including backslash continuations
        if lex == "cpp" and c == "#" and line_start:
            j = i
            while True:
                k = text.find("\n", j)
                if k < 0:
                    j = n
                    break
                if text[k - 1] == "\\":
                    j = k + 1
                    continue
                j = k
                break
            emit("lit", text[i:j])
            i = j
            continue

        # Words, possibly a string prefix
        m = _WORD_RE.match(text, i)
        if m:
            word = m.group(0)
            j = m.end()
            nxt = text[j] if j < n else ""
            if nxt in "\"'":
                if lex == "python" and word.lower() in _PY_STRING_PREFIXES:
                    quote = nxt * 3 if text.startswith(nxt * 3, j) else nxt
                    end = _scan_quoted(text, j, quote)
                    emit("lit", text[i:end])
                    i = end
                    continue
                if lex == "cpp" and word in _CPP_RAW_PREFIXES and nxt == '"':
                    k = text.find("(", j)
                    delim = text[j + 1:k] if k >= 0 else ""
                    end = text.find(")" + delim + '"', k) if k >= 0 else -1
                    end = n if end < 0 else end + len(delim) + 2
                    emit("lit", text[i:end])
                    i = end
                    continue
                if lex == "cpp" and word in _CPP_STRING_PREFIXES:
                    end = _scan_quoted(text, j, nxt)
                    emit("lit", text[i:end])
                    i = end
                    continue
            emit("word", word)
            i = j
            continue
        if c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit()):
            j = _scan_number(text, i)
            emit("word", text[i:j])
            i = j
            continue

        # Strings, chars, templates
        if c in "\"'":
            triple = c * 3
            quote = triple if lex in ("python", "java") and text.startswith(triple, i) else c
            end = _scan_quoted(text, i, quote)
            emit("lit", text[i:end])
            i = end
            continue
        if lex == "js" and c == "`":
            end = _scan_template(text, i)
            emit("lit", text[i:end])
            i = end
            continue
        if lex == "js" and c == "/":
            prev = last_sig
            regex_ok = (
                prev is None
                or (prev[0] in ("op", "punct") and prev[1] not in (")", "]", "}"))
                or (prev[0] == "word" and prev[1] in _JS_REGEX_AFTER_WORDS)
            )
            if regex_ok:
                end = _scan_js_regex(text, i)
                if end is not None:
                    emit("lit", text[i:end])
                    i = end
                    continue

        atom = next((a for a in atoms if text.startswith(a, i)), None)
        if atom:
            emit("punct", atom)
            i += len(atom)
            continue
        op = next((o for o in ops if text.startswith(o, i)), None)
        if op:
            emit("op", op)
            i += len(op)
            continue
        emit("punct", c)
        i += 1
    return toks


def _join(toks: Sequence[Tuple[str, str]]) -> str:
    return "".join(value for _, value in toks)


class CodeWhitespaceEditor(TextEditor):
    """Perturb insignificant whitespace without changing the token sequence.

    Edits blank lines and adds spaces around whole operators and after commas
    and semicolons. String, char, template and regex literals, comments,
    preprocessor lines, indentation and line continuations are never touched,
    and multi-character operators (``**``, ``++``, ``->``, ``>>=``, ...) are
    never split, so the program parses to the same tokens. The watermark sees
    different tokenizer pieces and shifted n-grams.
    """

    def __init__(
        self,
        seed: int = 0,
        intensity: float = 0.5,
        language: Optional[str] = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.intensity = max(0.0, min(1.0, float(intensity)))
        self.language = language

    def edit(self, text: str, reference=None) -> str:
        if not text or self.intensity <= 0:
            return text
        lang = _infer_language(self.language, reference)
        toks = _lex_code(text.replace("\r\n", "\n").replace("\r", "\n"), lang)
        toks = self._collapse_blank_runs(toks, max_newlines=2)
        if self.rng.random() < self.intensity:
            toks = self._drop_blank_lines(toks, self.rng.randint(1, 3))
        if self.rng.random() < self.intensity:
            toks = self._insert_blank_line(toks)
        if self.rng.random() < self.intensity:
            toks = self._space_around(toks, lambda k, v: k == "op", before=True)
        if self.rng.random() < self.intensity * 0.7:
            toks = self._space_around(toks, lambda k, v: k == "punct" and v == ",", before=False)
        if self.rng.random() < self.intensity * 0.5:
            toks = self._space_around(toks, lambda k, v: k == "punct" and v == ";", before=False)
        return _join(toks)

    @staticmethod
    def _blank_run_end(toks, i: int) -> Tuple[int, int]:
        """From a newline at ``i``, the end of the run of blank lines and its newline count."""
        j, count = i, 0
        while j < len(toks):
            kind = toks[j][0]
            if kind == "nl":
                count += 1
                j += 1
            elif kind == "ws" and j + 1 < len(toks) and toks[j + 1][0] == "nl":
                j += 1
            else:
                break
        return j, count

    def _collapse_blank_runs(self, toks, max_newlines: int):
        out, i = [], 0
        while i < len(toks):
            if toks[i][0] != "nl":
                out.append(toks[i])
                i += 1
                continue
            j, count = self._blank_run_end(toks, i)
            if count > max_newlines:
                out.extend([("nl", "\n")] * max_newlines)
            else:
                out.extend(toks[i:j])
            i = j
        return out

    def _drop_blank_lines(self, toks, limit: int):
        out, i, dropped = [], 0, 0
        while i < len(toks):
            if toks[i][0] != "nl":
                out.append(toks[i])
                i += 1
                continue
            j, count = self._blank_run_end(toks, i)
            if count >= 2 and dropped < limit:
                out.extend([("nl", "\n")] * (count - 1))
                dropped += 1
            else:
                out.extend(toks[i:j])
            i = j
        return out

    def _insert_blank_line(self, toks):
        """Add an empty line between two non-empty code lines."""

        def neighbour(i: int, step: int):
            j = i + step
            while 0 <= j < len(toks) and toks[j][0] == "ws":
                j += step
            return toks[j] if 0 <= j < len(toks) else None

        spots = []
        for i, (kind, _) in enumerate(toks):
            if kind != "nl":
                continue
            prev, nxt = neighbour(i, -1), neighbour(i, 1)
            if prev is None or nxt is None or prev[0] == "nl" or nxt[0] == "nl":
                continue
            if prev == ("punct", "\\"):
                continue  # explicit line continuation
            spots.append(i)
        if not spots:
            return toks
        i = self.rng.choice(spots)
        return toks[: i + 1] + [("nl", "\n")] + toks[i + 1:]

    @staticmethod
    def _space_around(toks, match, before: bool):
        out = []
        for i, (kind, value) in enumerate(toks):
            if match(kind, value):
                if before and out and out[-1][0] not in ("ws", "nl"):
                    out.append(("ws", " "))
                out.append((kind, value))
                if i + 1 < len(toks) and toks[i + 1][0] not in ("ws", "nl"):
                    out.append(("ws", " "))
            else:
                out.append((kind, value))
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

    _BRACE_SNIPPETS = {
        "cpp": ["/* wm_noop */", "if (false) { }", "{ int wm_dead = 0; (void)wm_dead; }"],
        "java": ["/* wm_noop */", "if (false) { }", "{ int wm_dead = 0; }"],
        "js": ["/* wm_noop */", "if (false) { }", "{ let wm_dead = 0; }"],
    }
    # Words that make a following ``{`` a statement block rather than an
    # initializer, object literal or class/struct body.
    _BLOCK_OPENER_WORDS = {"else", "do", "try", "finally"}
    # A dead statement must not separate these from what precedes them.
    _CONTINUATION_WORDS = {"else", "catch", "finally", "while", "case", "default"}

    def _edit_brace(self, text: str, lang: str) -> str:
        lex = _lexer_language(lang)
        toks = _lex_code(text, lex)
        spots = self._statement_boundaries(toks)
        if not spots:
            return text
        pool = self._BRACE_SNIPPETS[lex]
        inserts: dict = {}
        for _ in range(self.n_inserts):
            inserts.setdefault(self.rng.choice(spots), []).append(self.rng.choice(pool))
        out: List[Tuple[str, str]] = []
        for i, tok in enumerate(toks):
            out.append(tok)
            for snip in inserts.get(i, []):
                indent = toks[i + 1][1] if i + 1 < len(toks) and toks[i + 1][0] == "ws" else ""
                out.extend([("ws", indent), ("lit", snip), ("nl", "\n")])
        return _join(out)

    def _statement_boundaries(self, toks) -> List[int]:
        """Newline indices that sit between two statements of a statement block.

        The completion starts inside the function body. Inserting only between
        two statements keeps the snippet out of initializers, object literals,
        class bodies and ``for`` headers, never puts it after the function's
        closing brace, and never splits ``} else``/``} while``. Because the next
        statement was reachable in the original, the snippet is reachable too,
        which Java requires.
        """
        stack = ["block"]  # brace kinds; the function body is a statement block
        parens = 0
        prev_sig: Optional[Tuple[str, str]] = None
        line_last: Optional[Tuple[str, str]] = None
        line_has_new = False
        spots: List[int] = []
        pending: Optional[int] = None  # newline index awaiting the next line's first token

        for i, (kind, value) in enumerate(toks):
            if kind in ("ws", "comment"):
                continue
            if kind == "nl":
                ok = (
                    line_last is not None
                    and parens == 0
                    and stack
                    and stack[-1] == "block"
                    and line_last[0] == "punct"
                    and line_last[1] in (";", "{", "}")
                )
                if line_last is not None:
                    pending = i if ok else None
                line_last = None
                line_has_new = False
                continue
            if pending is not None:
                starts_statement = (kind == "word" and value not in self._CONTINUATION_WORDS) or kind == "lit"
                if starts_statement and stack and stack[-1] == "block":
                    spots.append(pending)
                pending = None
            if kind == "word" and value == "new":
                line_has_new = True
            if kind == "punct" and value in "([":
                parens += 1
            elif kind == "punct" and value in ")]":
                parens = max(0, parens - 1)
            elif kind == "punct" and value == "{":
                is_block = prev_sig is None or (
                    (prev_sig == ("punct", ")") and not line_has_new)
                    or (prev_sig[0] == "word" and prev_sig[1] in self._BLOCK_OPENER_WORDS)
                    or prev_sig in (("op", "=>"), ("op", "->"), ("punct", ";"), ("punct", "{"), ("punct", "}"))
                )
                stack.append("block" if is_block and parens == 0 else "data")
            elif kind == "punct" and value == "}":
                if stack:
                    stack.pop()
                if not stack:
                    break  # closed the function body; nothing after it is ours
            prev_sig = (kind, value)
            line_last = (kind, value)
        return spots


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
