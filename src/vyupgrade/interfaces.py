from __future__ import annotations

import ast
import re
import tokenize
from dataclasses import dataclass
from io import StringIO
from itertools import pairwise
from pathlib import Path

from .models import Fix, GeneratedFile
from .rule_helpers import insert_import
from .source import (
    DELIMITER_CLOSERS,
    TextEdit,
    apply_edits,
    code_mask,
    find_matching,
    line_number,
    line_offsets,
    lone_cr_as_lf,
    scan_source,
    source_lines,
    span_is_code,
)


_METHOD_DECLARATION = re.compile(r"def[ \t\f]+")
_METHOD_SUFFIX = re.compile(
    r":(?:[ \t\f]*(view|pure|payable|nonpayable))?([ \t\f]*#[^\r\n]*)?[ \t\f]*"
)
_MUTABILITY = {"view", "pure", "payable", "nonpayable"}
_FILE_PRAGMA = re.compile(r"#[^\S\r\n]*(?:pragma |@version)")
_STUB_ANNOTATION_NAMES = {
    "address", "bool", "decimal", "Bytes", "String", "DynArray", "min_value", "max_value",
    *(f"int{width}" for width in range(8, 257, 8)),
    *(f"uint{width}" for width in range(8, 257, 8)),
    *(f"bytes{width}" for width in range(1, 33)),
}
_STUB_DEFAULT_ENVIRONMENTS = {"msg", "block", "tx", "chain"}
_STUB_DEFAULT_NAMES = _STUB_ANNOTATION_NAMES | _STUB_DEFAULT_ENVIRONMENTS | {"empty"}
_STUB_IMPLICIT_MEMBERS = {
    "balance", "code", "codehash", "codesize", "is_contract", "__at__", "__interface__",
}
_CALL_KEYWORDS = {"gas", "value", "skip_contract_check", "default_return_value"}


@dataclass(frozen=True)
class InterfaceSplitResult:
    source: str
    generated: tuple[GeneratedFile, ...]
    fixes: tuple[Fix, ...]


def split_interfaces_to_vyi(source: str, path: Path) -> InterfaceSplitResult:
    blocks = _top_level_interface_blocks(source, path.stem)
    if not blocks:
        return InterfaceSplitResult(source, (), ())

    edits: list[TextEdit] = []
    generated: list[GeneratedFile] = []
    fixes: list[Fix] = []
    import_lines: list[str] = []
    existing_imports = _existing_imports(source)

    for block in blocks:
        vyi_source = block.stub
        vyi_path = path.with_name(f"{block.name}.vyi")
        fix = Fix(
            "VY120",
            line_number(source, block.start),
            f"moved interface {block.name} to {vyi_path.name}",
            source[block.start : block.end].rstrip("\r\n"),
            vyi_source.rstrip("\n"),
        )
        generated.append(GeneratedFile(vyi_path, vyi_source, fix))
        fixes.append(fix)
        edits.append(TextEdit(block.start, block.end, ""))
        if block.name not in existing_imports:
            import_lines.append(f"import {block.name}\n")
            existing_imports.add(block.name)

    rewritten = apply_edits(source, edits)
    if import_lines:
        rewritten = _insert_imports(rewritten, import_lines)
    rewritten = _collapse_blank_lines(rewritten)
    return InterfaceSplitResult(rewritten, tuple(generated), tuple(fixes))


def _collapse_blank_lines(source: str) -> str:
    mask = code_mask(source)
    return re.sub(
        r"\n{3,}",
        lambda match: "\n\n" if span_is_code(mask, match.start(), match.end()) else match.group(),
        source,
    )


@dataclass(frozen=True)
class _InterfaceBlock:
    name: str
    start: int
    end: int
    stub: str


@dataclass(frozen=True)
class _InterfaceBodyEnd:
    block_end_row: int | None
    next_code_row: int


@dataclass(frozen=True)
class _LogicalLine:
    end_row: int
    continuations: list[TextEdit]

    def joined_text(self, source: str, start: int, end: int) -> str:
        return apply_edits(
            source[start:end],
            [
                TextEdit(edit.start - start, edit.end - start, edit.replacement)
                for edit in self.continuations
                if edit.start >= start
            ],
        ).rstrip("\r\n")


@dataclass(frozen=True)
class _SourceRows:
    source: str
    lines: list[str]
    offsets: list[int]
    mask: list[bool]

    def starts_in_string(self, row: int) -> bool:
        offset = self.offsets[row]
        return row < len(self.lines) and offset > 0 and not self.mask[offset - 1]

    def continues(self, row: int, line: str) -> bool:
        end = self.offsets[row] + len(line)
        return line.endswith("\\") and end < self.offsets[row + 1] and self.mask[end - 1]

    def logical_line(self, start: int) -> _LogicalLine | None:
        stack: list[str] = []
        closing_delimiters = DELIMITER_CLOSERS.values()
        continuations: list[TextEdit] = []
        for row in range(start, len(self.lines)):
            offset = self.offsets[row]
            row_end = self.offsets[row + 1]
            line = self.lines[row].rstrip("\r\n")
            for index, char in enumerate(line, start=offset):
                if not self.mask[index]:
                    continue
                if char in DELIMITER_CLOSERS:
                    stack.append(DELIMITER_CLOSERS[char])
                elif char in closing_delimiters and (not stack or char != stack.pop()):
                    return None
            if self.continues(row, line):
                continuations.append(TextEdit(offset + len(line) - 1, row_end, " "))
                continue
            if not stack and not self.starts_in_string(row + 1):
                return _LogicalLine(row + 1, continuations)
        return None


def _top_level_interface_blocks(source: str, source_stem: str) -> list[_InterfaceBlock]:
    scan = scan_source(source)
    if not scan.complete:
        return []
    pragmas = [offset for offset in scan.comment_offsets if _FILE_PRAGMA.match(source, offset)]
    offsets = line_offsets(source)
    lines = source_lines(source)
    if len(offsets) == len(lines):
        offsets.append(len(source))
    rows = _SourceRows(source, lines, offsets, scan.mask)
    blocks: list[_InterfaceBlock] = []
    index = 0
    pending_decorator = False
    continued = False
    while index < len(lines):
        line = lines[index].rstrip("\r\n")
        start = offsets[index]
        match = re.match(
            r"interface[ \t]+([A-Za-z_][A-Za-z0-9_]*)(?:[ \t]*\([^)]*\))?[ \t]*:[ \t]*(?:#.*)?$",
            line,
        )
        if match is None or not span_is_code(scan.mask, start, start + match.end(1)):
            content = line.lstrip(" \t\f")
            content_start = start + len(line) - len(content)
            if content.startswith("@") and scan.mask[content_start]:
                decorator = rows.logical_line(index)
                if decorator is None:
                    break
                pending_decorator = True
                continued = False
                index = decorator.end_row
                continue
            continued = rows.continues(index, line)
            if content and not content.startswith("#") and not (content == "\\" and continued):
                pending_decorator = False
            index += 1
            continue
        has_prefix = pending_decorator or continued
        pending_decorator = continued = False
        body_start_index = index + 1
        body_end = _interface_body_end(rows, body_start_index)
        if body_end is None:
            break
        index = body_end.next_code_row
        end_row = body_end.block_end_row
        if end_row is None or has_prefix:
            continue
        end = offsets[end_row]
        if any(start <= offset < end for offset in pragmas):
            continue
        if index < len(lines) and re.match(r"[ \t]*\f", lines[index]):
            # Vyper can reject the dedent if the indented block preceding it is removed.
            continue
        name = match.group(1)
        # A bare import can select the original file or Vyper's math module.
        if name == source_stem or name.startswith("math"):
            continue
        stub = _interface_body_to_vyi(rows, body_start_index, end_row)
        if stub is not None and _is_complete_interface(rows, start, end, name, stub.mutabilities):
            blocks.append(_InterfaceBlock(name, start, end, stub.source))
    return blocks


def _indent_prefix(line: str) -> str:
    prefix = line[: len(line) - len(line.lstrip(" \t\f"))]
    return prefix.rpartition("\f")[2]


def _interface_body_end(rows: _SourceRows, start: int) -> _InterfaceBodyEnd | None:
    trailing_comment = None
    index = start
    while index < len(rows.lines):
        line = rows.lines[index].rstrip("\r\n")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if stripped and not _indent_prefix(line) and trailing_comment is None:
                trailing_comment = index
            index += 1
            continue
        if line.lstrip(" \t\f") == "\\" and rows.continues(index, line):
            return _InterfaceBodyEnd(None, index)
        if not _indent_prefix(line):
            break
        trailing_comment = None
        logical = rows.logical_line(index)
        if logical is None:
            return None
        index = logical.end_row
    end_row = trailing_comment if trailing_comment is not None else index
    return _InterfaceBodyEnd(end_row, index)


def _existing_imports(source: str) -> set[str]:
    names: set[str] = set()
    mask = code_mask(source)
    for match in re.finditer(r"^[ \t]*import[ \t]+(.+)$", lone_cr_as_lf(source), re.MULTILINE):
        if not span_is_code(mask, match.start(), match.start(1)):
            continue
        imports = match.group(1).partition("#")[0]
        for part in imports.split(","):
            module, _sep, alias = part.strip().partition(" as ")
            bound_name = alias.strip() if alias else module.split(".", 1)[0].strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", bound_name):
                names.add(bound_name)
    return names


def _insert_imports(source: str, imports: list[str]) -> str:
    for line in imports:
        source = insert_import(source, line)
    return source


@dataclass(frozen=True)
class _InterfaceMethod:
    colon: int
    next_row: int
    mutability: str
    header_comment: str
    mutability_comment: str


@dataclass(frozen=True)
class _InterfaceStub:
    source: str
    mutabilities: list[str]


def _interface_body_to_vyi(rows: _SourceRows, start: int, end: int) -> _InterfaceStub | None:
    first = next(
        (
            line for line in rows.lines[start:end]
            if line.strip() and not line.lstrip().startswith("#")
        ),
        "",
    )
    indent = _indent_prefix(first)
    if not indent:
        return None
    dedent = re.compile(rf"^(?:[ \t\f]*\f)?[ \t]{{0,{len(indent)}}}")
    output: list[str] = []
    mutabilities: list[str] = []
    index = start
    while index < end:
        line = rows.lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            output.append(dedent.sub("", line))
            index += 1
            continue
        if not _METHOD_DECLARATION.match(stripped) or _indent_prefix(line) != indent:
            return None
        method = _interface_method(rows, index, end)
        if method is None:
            return None
        mutabilities.append(method.mutability)
        signature = []
        for row in range(index, method.next_row):
            offset = rows.offsets[row]
            if offset >= method.colon:
                break
            part = rows.source[offset : min(rows.offsets[row + 1], method.colon)]
            signature.append(part if rows.starts_in_string(row) else dedent.sub("", part))
        stub = f"{''.join(signature)}: ...{method.header_comment}"
        output.extend(_interface_stub_lines(stub, method.mutability))
        if method.mutability_comment:
            output.append(method.mutability_comment + "\n")
        index = method.next_row
    return _InterfaceStub("".join(output).strip() + "\n", mutabilities)


def _interface_method(rows: _SourceRows, start: int, end: int) -> _InterfaceMethod | None:
    logical = rows.logical_line(start)
    if logical is None or logical.end_row > end:
        return None
    offset = rows.offsets[start]
    header_end = rows.offsets[logical.end_row]
    header = rows.source[offset:header_end]
    close_index = find_matching(header, header.find("("))
    if close_index is None:
        return None
    colon = next(
        (
            i for i in range(offset + close_index + 1, header_end)
            if rows.source[i] == ":" and rows.mask[i]
        ),
        None,
    )
    if colon is None:
        return None
    suffix = _METHOD_SUFFIX.fullmatch(logical.joined_text(rows.source, colon, header_end))
    if suffix is None:
        return None
    mutability, header_comment = suffix.groups()
    if mutability is not None:
        return _InterfaceMethod(colon, logical.end_row, mutability, header_comment or "", "")
    if logical.end_row == end:
        return None

    separate = rows.logical_line(logical.end_row)
    if separate is None or separate.end_row > end:
        return None
    separate_text = separate.joined_text(rows.source, header_end, rows.offsets[separate.end_row])
    mode, marker, comment = separate_text.partition("#")
    mode = mode.strip()
    if mode not in _MUTABILITY or not rows.lines[logical.end_row].lstrip(" \t\f").startswith(mode):
        return None
    return _InterfaceMethod(colon, separate.end_row, mode, header_comment or "", marker + comment)


def _is_complete_interface(
    rows: _SourceRows, start: int, end: int, name: str, mutabilities: list[str]
) -> bool:
    scratch = "class    " + rows.source[start + len("interface") : end]
    try:
        tree = ast.parse(_blank_hex_prefixes(scratch), feature_version=(3, 11))
    except (tokenize.TokenError, SyntaxError, ValueError, RecursionError):
        return False
    match tree.body:
        case [ast.ClassDef(name=parsed_name, body=methods, decorator_list=[])]:
            return (
                parsed_name == name
                and len(methods) == len(mutabilities)
                and all(
                    _is_interface_method(method, mutability)
                    for method, mutability in zip(methods, mutabilities, strict=True)
                )
            )
    return False


def _blank_hex_prefixes(scratch: str) -> str:
    # Let ast.parse reject null bytes. The Python 3.12 tokenizer can raise SystemError.
    if "\x00" in scratch:
        return scratch
    scratch = lone_cr_as_lf(scratch)
    offsets = line_offsets(scratch)
    tokens = tokenize.generate_tokens(StringIO(scratch).readline)
    edits: list[TextEdit] = []
    for prefix, literal in pairwise(tokens):
        if (
            prefix.type == tokenize.NAME
            and prefix.string == "x"
            and literal.type == tokenize.STRING
            and literal.string.lstrip("rRuU").startswith(("'", '"'))
        ):
            row, column = prefix.start
            offset = offsets[row - 1] + column
            edits.append(TextEdit(offset, offset + 1, " "))
    return apply_edits(scratch, edits)


def _is_interface_method(method: ast.stmt, mutability: str) -> bool:
    match method:
        case ast.FunctionDef(
            name=name, args=args, returns=returns,
            body=[ast.Expr(value=ast.Name(id=label))], decorator_list=[]
        ):
            return (
                label == mutability
                and name not in _STUB_IMPLICIT_MEMBERS
                and not (args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg)
                and all(
                    arg.arg not in _CALL_KEYWORDS
                    and arg.annotation is not None
                    and _uses_stub_namespace(arg.annotation, default=False)
                    for arg in args.args
                )
                and (returns is None or _uses_stub_namespace(returns, default=False))
                and all(_uses_stub_namespace(expr, default=True) for expr in args.defaults)
            )
    return False


def _uses_stub_namespace(expression: ast.expr, *, default: bool) -> bool:
    allowed_names = _STUB_DEFAULT_NAMES if default else _STUB_ANNOTATION_NAMES
    for node in ast.walk(expression):
        match node:
            case ast.Name(id=name) if name not in allowed_names:
                return False
            case ast.Attribute(value=ast.Name(id=base)) if default and base in _STUB_DEFAULT_ENVIRONMENTS:
                continue
            case ast.Attribute():
                return False
    return True


def _interface_stub_lines(stub: str, mutability: str) -> list[str]:
    decorators = []
    if mutability in {"view", "pure", "payable"}:
        decorators.append(f"@{mutability}\n")
    decorators.append("@external\n")
    return [*decorators, stub + "\n"]
