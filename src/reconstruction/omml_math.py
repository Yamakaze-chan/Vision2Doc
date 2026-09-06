from __future__ import annotations

"""
LaTeX -> OMML helpers for Microsoft Word.

Preferred conversion path
-------------------------
1. latex2mathml converts LaTeX to MathML.
2. Microsoft Office's MML2OMML.XSL converts MathML to native Word OMML.

If either dependency is unavailable, a built-in lightweight parser is used as a
safe fallback so document generation never fails only because formula conversion
is unavailable.
"""

import os
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

try:
    from lxml import etree
except Exception:  # pragma: no cover - python-docx normally already depends on lxml
    etree = None

try:
    from latex2mathml.converter import convert as _latex2mathml_convert
except Exception:  # Optional dependency. Fallback parser remains available.
    _latex2mathml_convert = None


# ---------------------------------------------------------------------------
# Common LaTeX normalization
# ---------------------------------------------------------------------------

COMMAND_MAP = {
    r"\cdot": "·",
    r"\times": "×",
    r"\pm": "±",
    r"\mp": "∓",
    r"\div": "÷",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\leq": "≤",
    r"\le": "≤",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\equiv": "≡",
    r"\infty": "∞",
    r"\therefore": "∴",
    r"\because": "∵",
    r"\mid": "|",
    r"\angle": "∠",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\in": "∈",
    r"\notin": "∉",
    r"\subset": "⊂",
    r"\subseteq": "⊆",
    r"\supset": "⊃",
    r"\supseteq": "⊇",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\emptyset": "∅",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\leftarrow": "←",
    r"\Rightarrow": "⇒",
    r"\Leftrightarrow": "⇔",
    r"\pi": "π",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\theta": "θ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\omega": "ω",
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Sigma": "Σ",
    r"\Phi": "Φ",
    r"\Omega": "Ω",
}

SPACE_COMMANDS = {
    r"\,", r"\;", r"\:", r"\quad", r"\qquad", r"\ "
}

STYLE_COMMANDS = (
    r"\mathrm", r"\mathbf", r"\mathit", r"\mathsf", r"\mathtt",
    r"\operatorname", r"\textstyle", r"\displaystyle",
)

FUNCTION_COMMANDS = {
    r"\sin": "sin",
    r"\cos": "cos",
    r"\tan": "tan",
    r"\cot": "cot",
    r"\sec": "sec",
    r"\csc": "csc",
    r"\log": "log",
    r"\ln": "ln",
    r"\exp": "exp",
    r"\lim": "lim",
    r"\max": "max",
    r"\min": "min",
}


def _normalize_latex(latex: str) -> str:
    text = (latex or "").strip()
    if not text:
        return ""

    # Strip common display-math wrappers produced by OCR models.
    wrappers = (
        (r"\[", r"\]"),
        ("$$", "$$"),
        ("$", "$"),
        (r"\(", r"\)"),
    )
    for left, right in wrappers:
        if text.startswith(left) and text.endswith(right) and len(text) >= len(left) + len(right):
            text = text[len(left): len(text) - len(right)].strip()
            break

    # OCR occasionally doubles slashes when strings have been serialized more
    # than once. Collapse only when a double slash is immediately followed by a
    # LaTeX command name or delimiter command; preserve row separators in arrays.
    text = re.sub(r"\\\\(?=[A-Za-z]+\b)", r"\\", text)

    text = re.sub(r"^[:;]+", "", text)
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\!", "")
    text = text.replace("\u2212", "-")  # Unicode minus -> normal math minus.
    return text.strip()


# ---------------------------------------------------------------------------
# Preferred backend: latex2mathml + Office MML2OMML.XSL
# ---------------------------------------------------------------------------


def _office_xslt_candidates() -> list[Path]:
    candidates: list[Path] = []

    explicit = os.environ.get("MML2OMML_XSL")
    if explicit:
        candidates.append(Path(explicit))

    # Typical Microsoft 365 / Office locations on Windows.
    for env_name in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.environ.get(env_name)
        if not root:
            continue
        base = Path(root) / "Microsoft Office"
        candidates.extend([
            base / "root" / "Office16" / "MML2OMML.XSL",
            base / "Office16" / "MML2OMML.XSL",
            base / "Office15" / "MML2OMML.XSL",
            base / "Office14" / "MML2OMML.XSL",
        ])

    # Allow shipping a user-provided XSL next to this module without requiring it.
    module_dir = Path(__file__).resolve().parent
    candidates.extend([
        module_dir / "MML2OMML.XSL",
        module_dir / "MML2OMML.xsl",
    ])

    # De-duplicate while preserving order.
    result: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


@lru_cache(maxsize=1)
def find_mml2omml_xsl() -> Optional[Path]:
    for path in _office_xslt_candidates():
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


@lru_cache(maxsize=1)
def _load_office_transform():
    if etree is None:
        return None
    path = find_mml2omml_xsl()
    if path is None:
        return None
    try:
        return etree.XSLT(etree.parse(str(path)))
    except Exception:
        return None


def _extract_omath_element(result_tree):
    """Return a detached <m:oMath> element from an XSLT result."""
    if etree is None or result_tree is None:
        return None

    root = result_tree.getroot()
    if root is None:
        return None

    math_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    omath_tag = f"{{{math_ns}}}oMath"

    if root.tag == omath_tag:
        return deepcopy(root)

    found = root.find(f".//{omath_tag}")
    return deepcopy(found) if found is not None else None


def _latex_to_omml_office(latex: str):
    if _latex2mathml_convert is None or etree is None:
        return None

    transform = _load_office_transform()
    if transform is None:
        return None

    normalized = _normalize_latex(latex)
    if not normalized:
        return None

    try:
        mathml_text = _latex2mathml_convert(normalized)
        mathml_root = etree.fromstring(mathml_text.encode("utf-8"))
        result = transform(mathml_root)
        return _extract_omath_element(result)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Built-in fallback OMML parser
# ---------------------------------------------------------------------------


def _m(tag: str):
    return OxmlElement(f"m:{tag}")


def _mr(text: str):
    run = _m("r")
    t = _m("t")
    t.text = text
    run.append(t)
    return run


def _container(tag: str, nodes: Iterable):
    el = _m(tag)
    for node in nodes:
        el.append(node)
    return el


def _fraction(num_nodes, den_nodes):
    f = _m("f")
    f.append(_container("num", num_nodes))
    f.append(_container("den", den_nodes))
    return f


def _radical(body_nodes, degree_nodes=None):
    rad = _m("rad")
    pr = _m("radPr")
    if not degree_nodes:
        hide = _m("degHide")
        hide.set(qn("m:val"), "1")
        pr.append(hide)
    rad.append(pr)
    # OMML requires <m:deg> even for a normal square root. Word may repair a
    # missing degree node, but LibreOffice renders it as an empty radical box.
    rad.append(_container("deg", degree_nodes or []))
    rad.append(_container("e", body_nodes))
    return rad


def _script(base, script_nodes, kind: str):
    tag = "sSup" if kind == "sup" else "sSub"
    script_tag = "sup" if kind == "sup" else "sub"
    root = _m(tag)
    root.append(_container("e", [base]))
    root.append(_container(script_tag, script_nodes))
    return root


def _subsup(base, sub_nodes, sup_nodes):
    root = _m("sSubSup")
    root.append(_container("e", [base]))
    root.append(_container("sub", sub_nodes))
    root.append(_container("sup", sup_nodes))
    return root


def _delimiter(body_nodes, begin_char="(", end_char=")"):
    d = _m("d")
    dpr = _m("dPr")
    beg = _m("begChr")
    beg.set(qn("m:val"), begin_char)
    end = _m("endChr")
    end.set(qn("m:val"), end_char)
    dpr.append(beg)
    dpr.append(end)
    d.append(dpr)
    d.append(_container("e", body_nodes))
    return d


def _accent(body_nodes, char: str):
    acc = _m("acc")
    pr = _m("accPr")
    chr_el = _m("chr")
    chr_el.set(qn("m:val"), char)
    pr.append(chr_el)
    acc.append(pr)
    acc.append(_container("e", body_nodes))
    return acc


def _bar(body_nodes, position: str = "top"):
    bar = _m("bar")
    pr = _m("barPr")
    pos = _m("pos")
    pos.set(qn("m:val"), position)
    pr.append(pos)
    bar.append(pr)
    bar.append(_container("e", body_nodes))
    return bar


def _nary(symbol: str, body_nodes, sub_nodes=None, sup_nodes=None):
    nary = _m("nary")
    pr = _m("naryPr")
    chr_el = _m("chr")
    chr_el.set(qn("m:val"), symbol)
    pr.append(chr_el)
    nary.append(pr)
    nary.append(_container("sub", sub_nodes or []))
    nary.append(_container("sup", sup_nodes or []))
    nary.append(_container("e", body_nodes or [_mr("")]))
    return nary


def _matrix(rows: list[list[list]]):
    """rows -> row -> cell -> nodes."""
    mtx = _m("m")
    for row_cells in rows:
        mr = _m("mr")
        for cell_nodes in row_cells:
            mr.append(_container("e", cell_nodes))
        mtx.append(mr)
    return mtx


def _read_group(text: str, pos: int, open_char="{", close_char="}"):
    if pos >= len(text) or text[pos] != open_char:
        return "", pos
    depth = 1
    i = pos + 1
    start = i
    while i < len(text):
        ch = text[i]
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return text[start:], len(text)


def _read_script_arg(text: str, pos: int):
    if pos >= len(text):
        return "", pos
    if text[pos] == "{":
        return _read_group(text, pos)
    if text[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+", text[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    return text[pos], pos + 1


def _split_top_level(text: str, token: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        if depth == 0 and text.startswith(token, i):
            parts.append("".join(buf))
            buf = []
            i += len(token)
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _split_matrix_body(body: str) -> list[list[str]]:
    row_texts = [r.strip() for r in _split_top_level(body, r"\\") if r.strip()]
    return [[c.strip() for c in _split_top_level(row, "&")] for row in row_texts]


class _Parser:
    def __init__(self, text: str):
        self.text = _normalize_latex(text)
        self.i = 0

    def _read_required_group(self) -> str:
        while self.i < len(self.text) and self.text[self.i].isspace():
            self.i += 1
        if self.i < len(self.text) and self.text[self.i] == "{":
            group, self.i = _read_group(self.text, self.i)
            return group
        value, self.i = _read_script_arg(self.text, self.i)
        return value

    def _consume_optional_scripts(self, base):
        sub_nodes = None
        sup_nodes = None
        saved = self.i

        while self.i < len(self.text):
            while self.i < len(self.text) and self.text[self.i].isspace():
                self.i += 1
            if self.i >= len(self.text) or self.text[self.i] not in "_^":
                break
            kind = self.text[self.i]
            self.i += 1
            arg, self.i = _read_script_arg(self.text, self.i)
            nodes = _Parser(arg).parse()
            if kind == "_":
                sub_nodes = nodes
            else:
                sup_nodes = nodes

        if sub_nodes is not None and sup_nodes is not None:
            return _subsup(base, sub_nodes, sup_nodes)
        if sub_nodes is not None:
            return _script(base, sub_nodes, "sub")
        if sup_nodes is not None:
            return _script(base, sup_nodes, "sup")

        self.i = max(self.i, saved)
        return base

    def parse(self):
        nodes = []
        text_buffer: list[str] = []

        def flush():
            if text_buffer:
                value = "".join(text_buffer)
                if value:
                    nodes.append(_mr(value))
                text_buffer.clear()

        while self.i < len(self.text):
            ch = self.text[self.i]

            if ch == "{":
                flush()
                group, self.i = _read_group(self.text, self.i)
                nodes.extend(_Parser(group).parse())
                continue

            if ch in "^_":
                flush()
                kind = "sup" if ch == "^" else "sub"
                self.i += 1
                group, self.i = _read_script_arg(self.text, self.i)
                script_nodes = _Parser(group).parse()
                base = nodes.pop() if nodes else _mr("")

                # Combine x_i^2 / x^2_i into one sSubSup object when possible.
                save = self.i
                while self.i < len(self.text) and self.text[self.i].isspace():
                    self.i += 1
                opposite = "_" if ch == "^" else "^"
                if self.i < len(self.text) and self.text[self.i] == opposite:
                    self.i += 1
                    group2, self.i = _read_script_arg(self.text, self.i)
                    script2 = _Parser(group2).parse()
                    if kind == "sup":
                        nodes.append(_subsup(base, script2, script_nodes))
                    else:
                        nodes.append(_subsup(base, script_nodes, script2))
                else:
                    self.i = save
                    nodes.append(_script(base, script_nodes, kind))
                continue

            if ch == "\\":
                flush()

                # Fractions.
                if self.text.startswith(r"\dfrac", self.i) or self.text.startswith(r"\tfrac", self.i) or self.text.startswith(r"\frac", self.i):
                    for token in (r"\dfrac", r"\tfrac", r"\frac"):
                        if self.text.startswith(token, self.i):
                            self.i += len(token)
                            break
                    num = self._read_required_group()
                    den = self._read_required_group()
                    nodes.append(_fraction(_Parser(num).parse(), _Parser(den).parse()))
                    continue

                # Roots, including \sqrt[n]{...}.
                if self.text.startswith(r"\sqrt", self.i):
                    self.i += len(r"\sqrt")
                    while self.i < len(self.text) and self.text[self.i].isspace():
                        self.i += 1
                    degree_nodes = None
                    if self.i < len(self.text) and self.text[self.i] == "[":
                        degree, self.i = _read_group(self.text, self.i, "[", "]")
                        degree_nodes = _Parser(degree).parse()
                    body = self._read_required_group()
                    nodes.append(_radical(_Parser(body).parse(), degree_nodes))
                    continue

                # Accents / bars.
                unary_commands = {
                    r"\overline": ("bar", "top"),
                    r"\bar": ("bar", "top"),
                    r"\underline": ("bar", "bottom"),
                    r"\vec": ("acc", "⃗"),
                    r"\hat": ("acc", "̂"),
                    r"\tilde": ("acc", "̃"),
                }
                unary_matched = False
                for token, (kind, value) in unary_commands.items():
                    if self.text.startswith(token, self.i):
                        self.i += len(token)
                        body = self._read_required_group()
                        body_nodes = _Parser(body).parse()
                        nodes.append(_bar(body_nodes, value) if kind == "bar" else _accent(body_nodes, value))
                        unary_matched = True
                        break
                if unary_matched:
                    continue

                # N-ary operators. Limits are attached to the operator itself.
                nary_commands = {
                    r"\sum": "∑",
                    r"\prod": "∏",
                    r"\int": "∫",
                    r"\iint": "∬",
                    r"\iiint": "∭",
                    r"\oint": "∮",
                }
                nary_matched = False
                for token, symbol in sorted(nary_commands.items(), key=lambda kv: -len(kv[0])):
                    if self.text.startswith(token, self.i):
                        self.i += len(token)
                        base = _mr(symbol)
                        scripted = self._consume_optional_scripts(base)
                        # For a lightweight parser, keeping the operator as a scripted
                        # base is more predictable than guessing expression boundaries.
                        nodes.append(scripted)
                        nary_matched = True
                        break
                if nary_matched:
                    continue

                # Matrices / cases.
                begin_match = re.match(r"\\begin\{(cases|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix)\}", self.text[self.i:])
                if begin_match:
                    env = begin_match.group(1)
                    self.i += len(begin_match.group(0))
                    end_token = rf"\end{{{env}}}"
                    end = self.text.find(end_token, self.i)
                    if end < 0:
                        body = self.text[self.i:]
                        self.i = len(self.text)
                    else:
                        body = self.text[self.i:end]
                        self.i = end + len(end_token)
                    rows = [
                        [_Parser(cell).parse() for cell in row]
                        for row in _split_matrix_body(body)
                    ]
                    matrix_node = _matrix(rows)
                    delimiters = {
                        "cases": ("{", ""),
                        "pmatrix": ("(", ")"),
                        "bmatrix": ("[", "]"),
                        "Bmatrix": ("{", "}"),
                        "vmatrix": ("|", "|"),
                        "Vmatrix": ("‖", "‖"),
                    }
                    if env in delimiters:
                        beg, end_chr = delimiters[env]
                        nodes.append(_delimiter([matrix_node], beg, end_chr))
                    else:
                        nodes.append(matrix_node)
                    continue

                # Style wrappers: keep their content, ignore styling instruction.
                style_matched = False
                for token in STYLE_COMMANDS:
                    if self.text.startswith(token, self.i):
                        self.i += len(token)
                        body = self._read_required_group()
                        nodes.extend(_Parser(body).parse())
                        style_matched = True
                        break
                if style_matched:
                    continue

                # \text{...} should remain readable inside an equation.
                if self.text.startswith(r"\text", self.i):
                    self.i += len(r"\text")
                    body = self._read_required_group()
                    nodes.append(_mr(body))
                    continue

                matched = False
                for command, symbol in sorted(COMMAND_MAP.items(), key=lambda kv: -len(kv[0])):
                    if self.text.startswith(command, self.i):
                        nodes.append(_mr(symbol))
                        self.i += len(command)
                        matched = True
                        break
                if matched:
                    continue

                for command, name in sorted(FUNCTION_COMMANDS.items(), key=lambda kv: -len(kv[0])):
                    if self.text.startswith(command, self.i):
                        nodes.append(_mr(name))
                        self.i += len(command)
                        matched = True
                        break
                if matched:
                    continue

                for command in sorted(SPACE_COMMANDS, key=len, reverse=True):
                    if self.text.startswith(command, self.i):
                        nodes.append(_mr(" "))
                        self.i += len(command)
                        matched = True
                        break
                if matched:
                    continue

                # Escaped punctuation such as \{, \}, \%, \_.
                if self.i + 1 < len(self.text) and self.text[self.i + 1] in "{}[]()|%#&_":
                    nodes.append(_mr(self.text[self.i + 1]))
                    self.i += 2
                    continue

                # Unknown command: consume it but keep the readable command name.
                m = re.match(r"\\[A-Za-z]+", self.text[self.i:])
                if m:
                    cmd = m.group(0)
                    self.i += len(cmd)
                    readable = cmd[1:]
                    if readable:
                        nodes.append(_mr(readable))
                    continue

                # Row separator / lone slash.
                if self.text.startswith(r"\\", self.i):
                    nodes.append(_mr(" "))
                    self.i += 2
                else:
                    self.i += 1
                continue

            if ch == "}":
                break

            if ch.isspace():
                if not text_buffer or text_buffer[-1] != " ":
                    text_buffer.append(" ")
            else:
                text_buffer.append(ch)
            self.i += 1

        flush()
        return nodes


def _latex_to_omml_fallback(latex: str):
    nodes = _Parser(latex).parse()
    if not nodes:
        return None
    root = _m("oMath")
    for node in nodes:
        root.append(node)
    return root


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def latex_to_omml(latex: str, prefer_office: bool = True):
    """
    Convert LaTeX to a native inline Word <m:oMath> element.

    The preferred path is latex2mathml + Microsoft's MML2OMML.XSL. If that
    backend is unavailable or rejects a formula, the built-in parser is used.
    """
    normalized = _normalize_latex(latex)
    if not normalized:
        return None

    if prefer_office:
        node = _latex_to_omml_office(normalized)
        if node is not None:
            return node

    return _latex_to_omml_fallback(normalized)


def formula_backend_status() -> dict:
    """Small debug helper used by main/rebuilder logs."""
    xsl = find_mml2omml_xsl()
    return {
        "latex2mathml": _latex2mathml_convert is not None,
        "mml2omml_xsl": str(xsl) if xsl else None,
        "preferred_backend_ready": _latex2mathml_convert is not None and xsl is not None,
        "fallback_parser": True,
    }


def latex_to_linear_text(latex: str) -> str:
    """Readable compact fallback; never emits a long raw LaTeX command string."""
    s = _normalize_latex(latex)
    for command, symbol in COMMAND_MAP.items():
        s = s.replace(command, symbol)
    for command, name in FUNCTION_COMMANDS.items():
        s = s.replace(command, name)
    for command in SPACE_COMMANDS:
        s = s.replace(command, " ")
    for command in STYLE_COMMANDS:
        s = s.replace(command, "")

    frac_re = re.compile(r"\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}")
    sqrt_re = re.compile(r"\\sqrt\{([^{}]+)\}")
    for _ in range(8):
        ns = frac_re.sub(r"(\1)/(\2)", s)
        ns = sqrt_re.sub(r"√(\1)", ns)
        if ns == s:
            break
        s = ns

    sub_map = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
    sup_map = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
    s = re.sub(r"_\{([0-9+\-=()]+)\}", lambda m: m.group(1).translate(sub_map), s)
    s = re.sub(r"\^\{([0-9+\-=()]+)\}", lambda m: m.group(1).translate(sup_map), s)
    s = re.sub(r"_([0-9])", lambda m: m.group(1).translate(sub_map), s)
    s = re.sub(r"\^([0-9])", lambda m: m.group(1).translate(sup_map), s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\\[A-Za-z]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
