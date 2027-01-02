from __future__ import annotations

import io
import re
import tokenize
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
    source_lines,
    span_is_code,
)


@dataclass(frozen=True)
class InterfaceSplitResult:
    source: str
    generated: tuple[GeneratedFile, ...]
    fixes: tuple[Fix, ...]


def split_interfaces_to_vyi(source: str, path: Path) -> InterfaceSplitResult:
    original = source
    source = source.removeprefix("\ufeff")
    bom = "\ufeff" if source != original else ""
    blocks = _top_level_interface_blocks(source)
    if not blocks:
        return InterfaceSplitResult(original, (), ())

    edits: list[TextEdit] = []
    generated: list[GeneratedFile] = []
    fixes: list[Fix] = []
    import_lines: list[str] = []
    existing_imports = _existing_imports(source)

    for block in blocks:
        block_source = source[block.start : block.end]
        if _has_module_pragma(block_source):
            continue
        vyi_source = _interface_body_to_vyi(block.body)
        vyi_path = path.with_name(f"{block.name}.vyi")
        fix = Fix(
            "VY120",
            line_number(source, block.start),
            f"moved interface {block.name} to {vyi_path.name}",
            block_source.rstrip("\n"),
            vyi_source.rstrip("\n"),
        )
        generated.append(GeneratedFile(vyi_path, vyi_source, fix))
        fixes.append(fix)
        edits.append(TextEdit(block.start, block.end, ""))
        if block.name not in existing_imports:
            import_lines.append(f"import {block.name}\n")
            existing_imports.add(block.name)

    if not edits:
        return InterfaceSplitResult(original, (), ())
    rewritten = apply_edits(source, edits)
    if import_lines:
        rewritten = _insert_imports(rewritten, import_lines)
    rewritten = _collapse_blank_lines(rewritten)
    return InterfaceSplitResult(bom + rewritten, tuple(generated), tuple(fixes))


def _has_module_pragma(source: str) -> bool:
    try:
        return any(
            token.type == tokenize.COMMENT
            and token.string[1:].strip().startswith(("pragma ", "@version"))
            for token in tokenize.generate_tokens(io.StringIO(lone_cr_as_lf(source)).readline)
        )
    except (IndentationError, tokenize.TokenError):
        return True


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


def _top_level_interface_blocks(source: str) -> list[_InterfaceBlock]:
    mask = code_mask(source)
    offsets = line_offsets(source)
    lines = source_lines(source)
    blocks: list[_InterfaceBlock] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        start = offsets[index]
        match = re.match(
            r"interface[ \t]+([A-Za-z_][A-Za-z0-9_]*)(?:[ \t]*\([^)]*\))?[ \t]*:[ \t]*(?:#.*)?(?:\n)?$",
            line,
        )
        if match is None or not span_is_code(mask, start, start + match.end(1)):
            index += 1
            continue
        body_start_index = index + 1
        end_index = body_start_index
        trailing_comment: int | None = None
        while end_index < len(lines):
            candidate = lines[end_index]
            stripped = candidate.strip()
            if not stripped:
                end_index += 1
                continue
            indent = len(candidate) - len(candidate.lstrip(" \t"))
            if stripped.startswith("#"):
                if indent == 0 and trailing_comment is None:
                    trailing_comment = end_index
                end_index += 1
                continue
            if indent == 0:
                break
            trailing_comment = None
            end_index += 1
        if trailing_comment is not None:
            end_index = trailing_comment
        end = offsets[end_index] if end_index < len(offsets) else len(source)
        body_start = offsets[body_start_index] if body_start_index < len(offsets) else end
        blocks.append(_InterfaceBlock(match.group(1), start, end, source[body_start:end]))
        index = end_index
    return blocks


def _existing_imports(source: str) -> set[str]:
    source = lone_cr_as_lf(source)
    names: set[str] = set()
    mask = code_mask(source)
    for match in re.finditer(r"^[ \t]*import[ \t]+(.+)$", source, re.MULTILINE):
        if not span_is_code(mask, match.start(), match.start(1)):
            continue
        for part in match.group(1).split("#", 1)[0].split(","):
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
    lines = source_lines(_dedent_interface_body(body))
    output: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            output.append(line)
            index += 1
            continue
        if not stripped.startswith("def "):
            output.append(line)
            index += 1
            continue

        header_lines = [line]
        index += 1
        while index < len(lines) and not _interface_def_header_complete("".join(header_lines)):
            header_lines.append(lines[index])
            index += 1
        header = "".join(header_lines)
        inline_mutability = _interface_def_mutability(header)
        mutability = inline_mutability
        if inline_mutability is None:
            body_index = index
            while body_index < len(lines):
                stripped = lines[body_index].strip()
                if stripped and not stripped.startswith("#"):
                    match = re.fullmatch(r"(view|pure|payable|nonpayable)[ \t]*(#.*)?", stripped)
                    if match:
                        mutability = match[1]
                        output.extend(lines[index:body_index])
                        if comment := match[2]:
                            output.append(comment + "\n")
                        index = body_index + 1
                    break
                body_index += 1
        stub = _interface_def_stub(header, inline_mutability)
        output.extend(_interface_stub_lines(stub, mutability))
    return "".join(output).strip() + "\n"


def _dedent_interface_body(body: str) -> str:
    lines = source_lines(body)
    indents = [len(line) - len(line.lstrip(" \t")) for line in lines]
    code_indents = [
        indent for line, indent in zip(lines, indents, strict=True)
        if line.strip() and not line.lstrip().startswith("#")
    ]
    width = min(code_indents, default=0)
    return "".join(line[min(width, indent):] for line, indent in zip(lines, indents, strict=True))


def _interface_def_header_complete(header: str) -> bool:
    stripped = header.strip()
    if not stripped:
        return False
    open_index = header.find("(")
    close_index = find_matching(header, open_index) if open_index != -1 else None
    return close_index is not None and bool(
        re.search(r":[ \t]*(?:view|pure|payable|nonpayable)?[ \t]*(?:#.*)?$", stripped)
    )


def _interface_def_mutability(header: str) -> str | None:
    match = re.search(r":[ \t]*(view|pure|payable|nonpayable)[ \t]*(?:#.*)?$", header.strip())
    return match.group(1) if match else None


def _interface_def_stub(header: str, mutability: str | None) -> str:
    if mutability is not None:
        return re.sub(
            rf":[ \t]*{re.escape(mutability)}([ \t]*(?:#.*)?)$",
            r": ...\1",
            header.rstrip("\r\n"),
        )
    return re.sub(r":([ \t]*(?:#.*)?)$", r": ...\1", header.rstrip("\r\n"))


def _interface_stub_lines(stub: str, mutability: str | None) -> list[str]:
    decorators = []
    if mutability in {"view", "pure", "payable"}:
        decorators.append(f"@{mutability}\n")
    decorators.append("@external\n")
    return [*decorators, stub + "\n"]
