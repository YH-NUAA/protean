"""A parsed Python file, with its text positions and its edits."""

from __future__ import annotations

import ast
import io
import itertools
import re
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")

# The statements whose first line is a header that ends with a colon.
COMPOUND = (
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
    ast.ExceptHandler,
    ast.match_case,
)


@dataclass(frozen=True)
class Edit:
    """Replace the text from character offset ``start`` to ``end`` with ``text``."""

    start: int
    end: int
    text: str


class SourceFile:
    """The text and syntax tree of one ``.py`` file.

    Every offset the class returns counts characters of ``text``. ``ast``
    reports columns in UTF-8 bytes, and the class converts them.
    """

    def __init__(
        self, path: Path, text: str, tree: ast.Module, *, encoding: str = "utf-8"
    ) -> None:
        self.path = path
        # The encoding of the file on disk. ``utf-8-sig`` keeps a byte order mark.
        self.encoding = encoding
        self.text = text
        self.tree = tree
        self._lines: list[str] = _LINE_RE.findall(text)
        self._starts: list[int] = []
        offset = 0
        for line in self._lines:
            self._starts.append(offset)
            offset += len(line)
        self._starts.append(offset)
        self.newline = _first_newline(self._lines)
        self.parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
        self._tokens: list[tokenize.TokenInfo] | None = None

    # --- positions -------------------------------------------------------

    def line_start(self, lineno: int) -> int:
        """Return the offset of the first character of line ``lineno``."""
        index = min(max(lineno - 1, 0), len(self._starts) - 1)
        return self._starts[index]

    def offset(self, lineno: int, col: int) -> int:
        """Return the offset of byte column ``col`` on line ``lineno``."""
        line = self.line(lineno)
        chars = len(line.encode("utf-8")[:col].decode("utf-8", errors="ignore"))
        return self.line_start(lineno) + chars

    def line(self, lineno: int) -> str:
        """Return line ``lineno`` with its line break."""
        if 1 <= lineno <= len(self._lines):
            return self._lines[lineno - 1]
        return ""

    def indent(self, lineno: int) -> str:
        """Return the spaces and tabs that start line ``lineno``."""
        line = self.line(lineno)
        return line[: len(line) - len(line.lstrip(" \t"))]

    def start(self, node: ast.AST) -> int:
        """Return the character offset where ``node`` starts."""
        return self.offset(node.lineno, node.col_offset)  # type: ignore[attr-defined]

    def end(self, node: ast.AST) -> int:
        """Return the character offset where ``node`` ends."""
        return self.offset(node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    def segment(self, node: ast.AST) -> str:
        """Return the source text of ``node``."""
        return self.text[self.start(node) : self.end(node)]

    def lineno_of(self, offset: int) -> int:
        """Return the line number that holds ``offset``."""
        low, high = 0, len(self._starts) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if self._starts[middle] <= offset:
                low = middle
            else:
                high = middle - 1
        return low + 1

    # --- tokens ----------------------------------------------------------

    def tokens(self) -> list[tokenize.TokenInfo]:
        """Return the tokens of the file, read once."""
        if self._tokens is None:
            readline = io.StringIO(self.text).readline
            self._tokens = list(tokenize.generate_tokens(readline))
        return self._tokens

    def token_offset(self, position: tuple[int, int]) -> int:
        """Return the offset of a ``tokenize`` position, whose column counts characters."""
        return self.line_start(position[0]) + position[1]

    def header_start(self, node: ast.AST) -> int:
        """Return the offset where the header of compound statement ``node`` starts."""
        if isinstance(node, ast.match_case):
            pattern_start = self.start(node.pattern)
            keyword = None
            for token in self.tokens():
                if self.token_offset(token.start) >= pattern_start:
                    break
                if token.type == tokenize.NAME and token.string == "case":
                    keyword = token
            return self.token_offset(keyword.start) if keyword else pattern_start
        return self.start(node)

    def header_end(self, node: ast.AST) -> int:
        """Return the offset just after the colon that ends the header of ``node``."""
        start = self.header_start(node)
        depth = 0
        for token in self.tokens():
            if self.token_offset(token.start) < start or token.type != tokenize.OP:
                continue
            if token.string in "([{":
                depth += 1
            elif token.string in ")]}":
                depth -= 1
            elif token.string == ":" and depth == 0:
                return self.token_offset(token.end)
        return self.end(node)

    def class_name_end(self, node: ast.ClassDef) -> int:
        """Return the offset after the class name and its type parameters, if any."""
        start = self.start(node)
        tokens = [t for t in self.tokens() if self.token_offset(t.start) >= start]
        index = next(
            i
            for i, token in enumerate(tokens)
            if token.type == tokenize.NAME and token.string == node.name
        )
        if not getattr(node, "type_params", None):
            return self.token_offset(tokens[index].end)
        return self._bracket_end(tokens[index + 1 :])

    def _bracket_end(self, tokens: list[tokenize.TokenInfo]) -> int:
        """Return the offset after the ``]`` that closes the ``[`` opening ``tokens``."""
        depth = 0
        for token in tokens:
            if token.type == tokenize.OP:
                depth += {"[": 1, "]": -1}.get(token.string, 0)
            if depth == 0:
                return self.token_offset(token.end)
        raise ValueError("unclosed type parameter list")

    def holds_comment(self, start: int, end: int) -> bool:
        """Return whether a comment starts between the offsets ``start`` and ``end``."""
        return any(
            token.type == tokenize.COMMENT
            and start <= self.token_offset(token.start) < end
            for token in self.tokens()
        )

    # --- edits -----------------------------------------------------------

    def fills_lines(self, node: ast.stmt) -> bool:
        """Return whether ``node`` shares its lines with nothing but a trailing comment."""
        line_start, line_end = self.statement_lines(node)
        after = self.text[self.end(node) : line_end].strip()
        before = self.text[line_start : self.start(node)].strip()
        return not before and (not after or after.startswith("#"))

    def delete_lines(self, lineno: int, end_lineno: int) -> Edit:
        """Return the edit that deletes lines ``lineno`` to ``end_lineno``.

        When a blank line or the end of the file follows, the deletion takes the
        blank lines before it too, so the code around it keeps the blank lines
        it had before the deleted lines.
        """
        first = lineno
        if not self.line(end_lineno + 1).strip():
            while first > 1 and not self.line(first - 1).strip():
                first -= 1
        return Edit(self.line_start(first), self.line_start(end_lineno + 1), "")

    def keep_lines_before_insertions(self, edits: list[Edit]) -> list[Edit]:
        """Return ``edits`` with each deletion cut back to start at an insertion inside it.

        Only an insertion of text at the start of a line counts, and only a
        deletion with blank text alone before that insertion is cut back. A
        deletion that holds several insertions is cut back to the first one. The
        blank lines before the insertion then stay.
        """
        inserts = [
            edit.start
            for edit in edits
            if edit.start == edit.end
            and edit.text
            and self.line_start(self.lineno_of(edit.start)) == edit.start
        ]
        kept: list[Edit] = []
        for edit in edits:
            if not edit.text:
                first = min(
                    (i for i in inserts if edit.start < i < edit.end), default=None
                )
                if first is not None and not self.text[edit.start : first].strip():
                    edit = Edit(first, edit.end, "")
            kept.append(edit)
        return kept

    def trim_import_blank_lines(self, edits: list[Edit]) -> list[Edit]:
        """Return ``edits`` with the blank lines around deleted imports tidied.

        The blank lines between deleted imports go with them. A run of deleted
        imports that another import replaces keeps the blank lines around it.
        Otherwise the run keeps one blank line between the import groups around
        it, and the blank lines before code stay; a run that opens the file
        leaves no blank line above what follows.
        """
        imports = [
            statement
            for statement in self.tree.body
            if isinstance(statement, (ast.Import, ast.ImportFrom))
        ]
        deleted = [
            statement
            for statement in imports
            if self._is_deleted_import(statement, edits)
        ]
        if not deleted:
            return edits
        runs: list[list[ast.stmt]] = []
        for statement in deleted:
            if runs and self._only_blank_between(runs[-1][-1], statement):
                runs[-1].append(statement)
            else:
                runs.append([statement])
        total = len(self._lines)
        removed: set[int] = set()
        for run in runs:
            head, tail = run[0], run[-1]
            for before, after in itertools.pairwise(run):
                end = before.end_lineno or before.lineno
                removed.update(range(end + 1, after.lineno))
            above_start = head.lineno
            while above_start > 1 and not self.line(above_start - 1).strip():
                above_start -= 1
            above = set(range(above_start, head.lineno))
            last_line = tail.end_lineno or tail.lineno
            below_end = last_line
            while below_end < total and not self.line(below_end + 1).strip():
                below_end += 1
            below = set(range(last_line + 1, below_end + 1))
            replaced = any(
                edit.start == edit.end == self.line_start(statement.lineno)
                and edit.text
                for statement in run
                for edit in edits
            )
            if replaced:
                continue
            if above_start == 1:
                removed.update(below)
            elif below:
                removed.update(above)
        adjusted = self._trim_import_insertions(edits, deleted, removed)
        covered = [edit for edit in adjusted if edit.start < edit.end]
        lines = sorted(
            lineno
            for lineno in removed
            if not any(
                edit.start <= self.line_start(lineno)
                and self.line_start(lineno + 1) <= edit.end
                for edit in covered
            )
        )
        for first, last in _consecutive_lines(lines):
            adjusted.append(Edit(self.line_start(first), self.line_start(last + 1), ""))
        return adjusted

    def _is_deleted_import(self, statement: ast.stmt, edits: list[Edit]) -> bool:
        start = self.line_start(statement.lineno)
        end = self.line_start((statement.end_lineno or statement.lineno) + 1)
        return any(
            edit.start == start and edit.end == end and not edit.text for edit in edits
        )

    def _only_blank_between(self, before: ast.stmt, after: ast.stmt) -> bool:
        end = before.end_lineno or before.lineno
        return all(
            not self.line(lineno).strip() for lineno in range(end + 1, after.lineno)
        )

    def _trim_import_insertions(
        self, edits: list[Edit], deleted: Sequence[ast.stmt], removed: set[int]
    ) -> list[Edit]:
        starts = {
            self.line_start(statement.lineno): statement.end_lineno or statement.lineno
            for statement in deleted
        }
        deleted_lines: set[int] = set()
        for edit in edits:
            if edit.text or edit.start >= edit.end:
                continue
            first = self.lineno_of(edit.start)
            last = self.lineno_of(edit.end - 1)
            if edit.start == self.line_start(first) and edit.end == self.line_start(
                last + 1
            ):
                deleted_lines.update(range(first, last + 1))
        adjusted: list[Edit] = []
        for edit in edits:
            end = starts.get(edit.start)
            if (
                end is not None
                and edit.start == edit.end
                and edit.text.endswith(self.newline * 2)
                and self._has_kept_blank_after(end, removed, deleted_lines)
            ):
                edit = Edit(edit.start, edit.end, edit.text[: -len(self.newline)])
            adjusted.append(edit)
        return adjusted

    def _has_kept_blank_after(
        self, lineno: int, removed: set[int], deleted_lines: set[int]
    ) -> bool:
        for following in range(lineno + 1, len(self._lines) + 1):
            if following in removed or following in deleted_lines:
                continue
            return not self.line(following).strip()
        return False

    def statement_lines(self, node: ast.stmt) -> tuple[int, int]:
        """Return the offsets of the whole lines that statement ``node`` spans."""
        return self.line_start(node.lineno), self.line_start(node.end_lineno + 1)  # type: ignore[operator]

    def apply(self, edits: list[Edit], start: int = 0, end: int | None = None) -> str:
        """Return ``text[start:end]`` with every edit that lies inside it applied.

        Raises:
            ValueError: When edits overlap.
        """
        end = len(self.text) if end is None else end
        # An insertion sorts before a deletion that starts at the same offset, so
        # the two apply in turn and do not overlap.
        inside = sorted(
            (e for e in edits if start <= e.start and e.end <= end),
            key=lambda e: (e.start, e.end),
        )
        parts = []
        cursor = start
        for edit in inside:
            if edit.start < cursor:
                raise ValueError(f"Edits overlap at offset {edit.start} of {self.path}")
            parts.append(self.text[cursor : edit.start])
            parts.append(edit.text)
            cursor = edit.end
        parts.append(self.text[cursor:end])
        return "".join(parts)


def _first_newline(lines: list[str]) -> str:
    for line in lines:
        for ending in ("\r\n", "\r", "\n"):
            if line.endswith(ending):
                return ending
    return "\n"


def _consecutive_lines(lines: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for lineno in lines:
        if runs and runs[-1][1] + 1 == lineno:
            runs[-1] = (runs[-1][0], lineno)
        else:
            runs.append((lineno, lineno))
    return runs


def read_source(path: Path) -> SourceFile:
    """Read and parse the file at ``path``, in the encoding its first lines declare.

    Raises:
        SyntaxError: When the file does not decode in its encoding or Python
            cannot parse it.
        OSError: When the file cannot be read.
    """
    raw = path.read_bytes()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError as exc:
        raise SyntaxError(f"the file is not {encoding} text: {exc.reason}") from exc
    tree = ast.parse(text, filename=str(path))
    return SourceFile(path, text, tree, encoding=encoding)


def write_source(source: SourceFile, text: str) -> None:
    """Write ``text`` over the file of ``source``, in the encoding it was read in."""
    source.path.write_bytes(text.encode(source.encoding))
