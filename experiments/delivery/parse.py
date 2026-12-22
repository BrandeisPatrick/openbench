"""Static checks on generated text. Never evaluate, import or run generated programs."""

import ast
import re
import textwrap
import warnings

OPEN = re.compile(r"^\s*([\x60~]{3,})([^ \t\x60~]*)(.*)$")
DEF = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+[^\W\d]\w*[ \t]*\(")
PYTHON = {"", "python", "py", "python3", "py3", "python-3", "{.python}"}
MEASURES = (
    "function",
    "closed_function",
    "fence_pair",
    "contains_def",
    "contains_return",
    "starts_fence",
    "def128",
    "def256",
    "def512",
    "terminated",
    "cap",
    "refused",
)


def blocks(text):
    """Non-nested Markdown code blocks. Allow an unclosed final block."""
    active = None
    language = ""
    collected = []
    for line in text.splitlines():
        if active:
            if re.fullmatch(re.escape(active[0]) + r"{" + str(len(active)) + r",}", line.strip()):
                yield ("\n".join(collected), True, language)
                active = None
            else:
                collected.append(line)
        elif match := OPEN.fullmatch(line):
            char = match.group(1)
            if len(set(char)) == 1:
                active = char
                language = match.group(2).lower()
                collected = []
    if active:
        yield ("\n".join(collected), False, language)


def scope_returns(function):
    """Do not credit a return statement located in a nested class or function."""
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return) and node.value is not None:
            return True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(node))
    return False


def parseable(source):
    """Check syntax and the presence of an argument and a return value."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(textwrap.dedent(source))
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            if (args.args or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg) and (
                scope_returns(node)
            ):
                return True
    return False


def definitions(text):
    """Isolate candidate functions including indented continuations, stopping at dedent."""
    lines = text.expandtabs(8).splitlines()
    for start, line in enumerate(lines):
        if not DEF.match(line):
            continue
        indent = len(line) - len(line.lstrip())
        stop = len(lines)
        # A multiline signature may close at the same indentation as the def line.
        header = True
        for index in range(start + 1, len(lines)):
            prev = lines[index - 1].split("#", 1)[0].rstrip()
            if header and re.search(r"\)\s*(?:->.*)?:", prev):
                header = False
            next_line = lines[index]
            if not next_line.strip():
                continue
            depth = len(next_line) - len(next_line.lstrip())
            if depth <= indent and (not header or not next_line.lstrip().startswith(")")):
                stop = index
                break
        yield "\n".join(lines[start:stop])


def flags(text, stop):
    """Primary includes parseable plain text or truncated Markdown. Strict requires closure."""
    content = text.strip()
    fences = list(blocks(content))
    closed = any(ok and lang in PYTHON and parseable(code) for code, ok, lang in fences)
    found = closed or any(parseable(snippet) for snippet in definitions(content))
    occurrence = re.search(r"\b(?:async\s+)?def\s+[^\W\d]\w*\s*\(", content)
    return [
        int(bool(t))
        for t in (
            found,
            closed,
            any(ok for _, ok, _ in fences),
            occurrence,
            re.search(r"\breturn\b", content),
            content.startswith("\x60\x60\x60"),
            *(occurrence and occurrence.end() <= n for n in (128, 256, 512)),
            stop == "end_turn",
            stop == "max_tokens",
            stop == "refusal",
        )
    ]
