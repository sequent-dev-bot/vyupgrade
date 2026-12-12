from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .models import Fix, GeneratedFile
from .rule_helpers import insert_import
from .source import (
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
    r":(?:(?:[ \t\f]*\\(?:\r\n|\r|\n))*[ \t\f]*(view|pure|payable|nonpayable))?"
    r"([ \t\f]*#[^\r\n]*)?[ \t\f]*$"
)
_FILE_PRAGMA = re.compile(r"#[^\S\r\n]*(?:pragma |@version)")


@dataclass(frozen=True)
class InterfaceSplitResult:
    source: str
    generated: tuple[GeneratedFile, ...]
    fixes: tuple[Fix, ...]


def split_interfaces_to_vyi(source: str, path: Path) -> InterfaceSplitResult:
    blocks = _top_level_interface_blocks(source)
    if not blocks:
        return InterfaceSplitResult(source, (), ())

    edits: list[TextEdit] = []
    generated: list[GeneratedFile] = []
    fixes: list[Fix] = []
    import_lines: list[str] = []
    existing_imports = _existing_imports(source)

    for block in blocks:
        vyi_source = _interface_body_to_vyi(block.body)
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
    body: str


@dataclass(frozen=True)
class _InterfaceBodyEnd:
    block_end_row: int
    next_code_row: int


def _top_level_interface_blocks(source: str) -> list[_InterfaceBlock]:
    scan = scan_source(source)
    mask = scan.mask
    pragmas = [offset for offset in scan.comment_offsets if _FILE_PRAGMA.match(source, offset)]
    offsets = line_offsets(source)
    lines = source_lines(source)
    blocks: list[_InterfaceBlock] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        start = offsets[index]
        match = re.match(
            r"interface[ \t]+([A-Za-z_][A-Za-z0-9_]*)(?:[ \t]*\([^)]*\))?[ \t]*:[ \t]*(?:#.*)?$",
            line.rstrip("\r\n"),
        )
        if match is None or not span_is_code(mask, start, start + match.end(1)):
            index += 1
            continue
        body_start_index = index + 1
        body_end = _interface_body_end(lines, offsets, mask, body_start_index)
        index = body_end.next_code_row
        end_row = body_end.block_end_row
        end = offsets[end_row] if end_row < len(offsets) else len(source)
        if any(start <= offset < end for offset in pragmas):
            continue
        if index < len(lines) and re.match(r"[ \t]*\f", lines[index]):
            # Vyper can reject the dedent if the indented block preceding it is removed.
            continue
        body_start = offsets[body_start_index] if body_start_index < len(offsets) else end
        blocks.append(_InterfaceBlock(match.group(1), start, end, source[body_start:end]))
    return blocks


def _indent_width(line: str) -> int:
    prefix = line[: len(line) - len(line.lstrip(" \t\f"))]
    return len(prefix.rpartition("\f")[2])


def _interface_body_end(
    lines: list[str], offsets: list[int], mask: list[bool], start: int
) -> _InterfaceBodyEnd:
    depth = 0
    continued = False
    trailing_comment = None
    next_code_row = len(lines)
    for row in range(start, len(lines)):
        line = lines[row]
        if not (depth or continued):
            stripped = line.strip()
            if not stripped:
                continue
            outdented = _indent_width(line) == 0
            if stripped.startswith("#"):
                if outdented and trailing_comment is None:
                    trailing_comment = row
                continue
            if outdented:
                next_code_row = row
                break
            trailing_comment = None
        offset = offsets[row]
        code = "".join(char for col, char in enumerate(line) if mask[offset + col])
        depth += sum(code.count(char) for char in "([{")
        depth -= sum(code.count(char) for char in ")]}")
        continued = code.rstrip().endswith("\\")
    end_row = trailing_comment if trailing_comment is not None else next_code_row
    return _InterfaceBodyEnd(end_row, next_code_row)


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


def _interface_body_to_vyi(body: str) -> str:
    lines = _dedented_interface_lines(body)
    output: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            output.append(line)
            index += 1
            continue
        if not _METHOD_DECLARATION.match(stripped):
            output.append(line)
            index += 1
            continue

        header = ""
        suffix = None
        while suffix is None and index < len(lines):
            header += lines[index]
            suffix = _interface_def_suffix(header)
            index += 1

        if suffix is None:
            output.extend(_interface_stub_lines(header.rstrip("\r\n"), None))
            continue

        mutability, header_comment = suffix.groups()
        mutability_comment = ""
        if mutability is None and index < len(lines):
            mode, marker, comment = lines[index].rstrip("\r\n").partition("#")
            mode = mode.strip()
            if mode in {"view", "pure", "payable", "nonpayable"}:
                mutability = mode
                mutability_comment = marker + comment
                index += 1

        stub = f"{header[: suffix.start()]}: ...{header_comment or ''}"
        output.extend(_interface_stub_lines(stub, mutability))
        if mutability_comment:
            output.append(mutability_comment + "\n")
    return "".join(output).strip() + "\n"


def _dedented_interface_lines(body: str) -> list[str]:
    lines = source_lines(body)
    for line in lines:
        if _METHOD_DECLARATION.match(line.lstrip(" \t\f")):
            width = _indent_width(line)
            break
    else:
        return lines
    if not width:
        return lines
    indent = re.compile(rf"^(?:[ \t\f]*\f)?[ \t]{{0,{width}}}")
    mask = code_mask(body)
    return [
        indent.sub("", line) if offset == 0 or mask[offset - 1] else line
        for line, offset in zip(lines, line_offsets(body), strict=False)
    ]


def _interface_def_suffix(header: str) -> re.Match[str] | None:
    close_index = find_matching(header, header.find("("))
    if close_index is None:
        return None
    suffix = _METHOD_SUFFIX.search(header, close_index + 1, len(header.rstrip("\r\n")))
    if suffix is not None and code_mask(header)[suffix.start()]:
        return suffix
    return None


def _interface_stub_lines(stub: str, mutability: str | None) -> list[str]:
    decorators = []
    if mutability in {"view", "pure", "payable"}:
        decorators.append(f"@{mutability}\n")
    decorators.append("@external\n")
    return [*decorators, stub + "\n"]
