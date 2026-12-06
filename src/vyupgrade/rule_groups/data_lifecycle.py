from __future__ import annotations

import re
import tokenize
import unicodedata
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass

from ..analysis import SourceFacts, parse_source_facts
from ..models import Diagnostic, Fix
from .numeric_casts import cast_integer_arg_to_expected
from ..rule_helpers import (
    has_line_comment as _has_line_comment,
    innermost_non_overlapping as _innermost_non_overlapping,
    line_match_starts_outside_string as _line_match_starts_outside_string,
    remove_constructor_decorators as _remove_constructor_decorators,
    strip_arg_comments as _strip_arg_comments,
)
from ..rule_registry import Rule, RuleContext, crossing
from ..source import (
    LogicalStatement,
    TextEdit,
    apply_edits,
    code_mask,
    find_matching,
    line_number,
    line_offsets,
    logical_statement_tokens,
    logical_statements,
    lone_cr_as_lf,
    replace_identifier,
    split_top_level_arg_spans,
    split_top_level_args,
    span_is_code,
)
from ..versions import PRAGMA_RE


def _constructor_deploy(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    current, fixes, insertions = _remove_constructor_decorators(
        source,
        {"@external", "@internal", "@public", "@private"},
        "VY002",
        "removed invalid constructor decorator",
        add_deploy=True,
    )
    fixes.extend(insertions)
    edits: list[TextEdit] = []
    for match in re.finditer(
        r"^(?P<prefix>[ \t]*def[ \t]+__init__\s*\([^)\n]*\))\s*->\s*(?P<return_type>[^:\n#]+)(?P<suffix>\s*:.*)$",
        current,
        re.MULTILINE,
    ):
        if not _line_match_starts_outside_string(current, code_mask(current), match.start()):
            continue
        before = match.group(0)
        after = f"{match.group('prefix')}{match.group('suffix')}"
        edits.append(TextEdit(match.start(), match.end(), after))
        fixes.append(
            Fix(
                "VY002",
                line_number(current, match.start()),
                "removed constructor return type",
                before,
                after,
            )
        )
    if edits:
        current = apply_edits(current, edits)
    return_edits: list[TextEdit] = []
    for start, end, before, after in _constructor_value_returns(current):
        return_edits.append(TextEdit(start, end, after))
        fixes.append(
            Fix(
                "VY002",
                line_number(current, start),
                "removed constructor return value",
                before,
                after,
            )
        )
    if return_edits:
        current = apply_edits(current, return_edits)
    return current, fixes, []


def _constructor_value_returns(source: str) -> list[tuple[int, int, str, str]]:
    edits: list[tuple[int, int, str, str]] = []
    mask = code_mask(source)
    offset = 0
    in_constructor = False
    constructor_indent = 0
    for raw_line in source.splitlines(keepends=True):
        line = raw_line.rstrip("\n")
        if not _line_match_starts_outside_string(source, mask, offset):
            offset += len(raw_line)
            continue
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" \t"))
        if in_constructor and stripped and not stripped.startswith("#") and indent <= constructor_indent:
            in_constructor = False
        if re.match(r"[ \t]*def[ \t]+__init__\s*\(", line):
            in_constructor = True
            constructor_indent = indent
        elif in_constructor:
            match = re.match(r"(?P<indent>[ \t]*)return[ \t]+(?P<value>[^#\n]+)(?P<comment>[ \t]*(?:#.*)?)$", line)
            if match is not None:
                before = line
                after = f"{match.group('indent')}return{match.group('comment')}"
                edits.append((offset, offset + len(line), before, after))
        offset += len(raw_line)
    return edits


def _abi_builtins(
    rule_context: RuleContext,
) -> tuple[str, list[Fix], list[Diagnostic]]:
    fixes: list[Fix] = []
    source = rule_context.source
    current = source
    for before, after, rule in [
        ("_abi_encode", "abi_encode", "VY010"),
        ("_abi_decode", "abi_decode", "VY011"),
    ]:
        if not rule_context.is_enabled(rule):
            continue
        next_source, edits = replace_identifier(current, before, after)
        for edit in edits:
            fixes.append(
                Fix(
                    rule,
                    line_number(current, edit.start),
                    f"renamed {before} to {after}",
                    before,
                    after,
                )
            )
        current = next_source
    return current, fixes, []


def _enum_to_flag(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    config = rule_context.config
    fixes: list[Fix] = []
    diagnostics: list[Diagnostic] = []
    if re.search(r"\benum\s+\w+:", source) is None:
        return source, fixes, diagnostics

    mask = rule_context.code_mask
    pattern = re.compile(r"^([ \t]*)enum[ \t]+([A-Za-z_][A-Za-z0-9_]*):", re.MULTILINE)
    for match in pattern.finditer(source):
        if not _line_match_starts_outside_string(source, mask, match.start()):
            continue
        diagnostics.append(
            Diagnostic(
                "VY030",
                line_number(source, match.start()),
                f"enum {match.group(2)} should be reviewed for flag compatibility",
            )
        )
    if not config.aggressive:
        return source, fixes, diagnostics

    def repl(match: re.Match[str]) -> str:
        if not _line_match_starts_outside_string(source, mask, match.start()):
            return match.group(0)
        before = match.group(0)
        after = f"{match.group(1)}flag {match.group(2)}:"
        fixes.append(
            Fix("VY030", line_number(source, match.start()), "changed enum to flag", before, after)
        )
        return after

    return pattern.sub(repl, source), fixes, diagnostics


def _max_value_storage_arrays(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    mask = rule_context.code_mask
    diagnostics: list[Diagnostic] = []
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    pattern = re.compile(
        r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<type>[^#\n=]+)(?P<comment>[ \t]*(?:#.*)?)$",
        re.MULTILINE,
    )
    for match in pattern.finditer(source):
        if not span_is_code(mask, match.start("name"), match.end("type")):
            continue
        replacement_type = _max_value_array_type_to_hashmap(match.group("type").strip())
        if replacement_type is None:
            continue
        diagnostics.append(
            Diagnostic(
                "VYD020", line_number(source, match.start()),
                "converting this fixed array to a HashMap changes storage slots and index bounds",
            )
        )
        if not rule_context.config.aggressive or not rule_context.is_enabled("VY091"):
            continue
        before = match.group(0)
        after = f"{match.group('name')}: {replacement_type}{match.group('comment')}"
        edits.append(TextEdit(match.start(), match.end(), after))
        fixes.append(
            Fix(
                "VY091",
                line_number(source, match.start()),
                "lowered max_value-bound storage array to hashmap",
                before,
                after,
            )
        )
    return apply_edits(source, edits), fixes, diagnostics


def _max_value_array_type_to_hashmap(type_expr: str) -> str | None:
    wrapper = re.fullmatch(r"(?P<name>public|immutable|constant)\s*\((?P<inner>.*)\)", type_expr)
    if wrapper is not None:
        inner_replacement = _max_value_array_type_to_hashmap(wrapper.group("inner").strip())
        if inner_replacement is None:
            return None
        return f"{wrapper.group('name')}({inner_replacement})"
    max_uint256 = "115792089237316195423570985008687907853269984665640564039457584007913129639935"
    array = re.fullmatch(
        rf"(?P<element>.+)\[\s*(?:max_value\s*\(\s*uint256\s*\)|{max_uint256})\s*\]",
        type_expr,
    )
    if array is None:
        return None
    element = array.group("element").strip()
    if not element:
        return None
    return f"HashMap[uint256, {element}]"


def _reserved_flag_storage(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    mask = rule_context.code_mask
    declaration = re.search(
        r"^flag\s*:\s*public\s*\(\s*(?P<type>[^)\n]+)\s*\)(?P<comment>[ \t]*(?:#.*)?)$",
        source,
        re.MULTILINE,
    )
    if declaration is None or not span_is_code(mask, declaration.start(), declaration.end()):
        return source, [], []
    if any(
        span_is_code(mask, match.start(), match.end())
        for match in re.finditer(r"^[ \t]*def\s+flag\s*\(", source, re.MULTILINE)
    ):
        return source, [], []
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    value_type = declaration.group("type").strip()
    replacement = f"_flag: {value_type}{declaration.group('comment')}"
    edits.append(TextEdit(declaration.start(), declaration.end(), replacement))
    fixes.append(
        Fix(
            "VY093",
            line_number(source, declaration.start()),
            "renamed reserved flag storage variable",
            declaration.group(0),
            replacement,
        )
    )
    for match in re.finditer(r"\bself\.flag\b", source):
        if not span_is_code(mask, match.start(), match.end()):
            continue
        edits.append(TextEdit(match.start(), match.end(), "self._flag"))
        fixes.append(
            Fix(
                "VY093",
                line_number(source, match.start()),
                "renamed reserved flag storage reference",
                "self.flag",
                "self._flag",
            )
        )
    insert_at = _first_top_level_function_offset(source)
    getter = f"@external\n@view\ndef flag() -> {value_type}:\n    return self._flag\n\n"
    edits.append(TextEdit(insert_at, insert_at, getter))
    fixes.append(Fix("VY093", line_number(source, insert_at), "added flag getter", "", getter.rstrip()))
    return apply_edits(source, edits), fixes, []


def _unbounded_dynarray_limits(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    mask = rule_context.code_mask
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    for match in re.finditer(r"\bDynArray\s*\[[^\n\]]+,\s*max_value\s*\(\s*int128\s*\)\s*\]", source):
        if not span_is_code(mask, match.start(), match.end()):
            continue
        bound = re.search(r"max_value\s*\(\s*int128\s*\)", match.group(0))
        if bound is None:
            continue
        start = match.start() + bound.start()
        end = match.start() + bound.end()
        edits.append(TextEdit(start, end, "max_value(uint32)"))
        fixes.append(
            Fix(
                "VY094",
                line_number(source, start),
                "bounded legacy unbounded DynArray length",
                source[start:end],
                "max_value(uint32)",
            )
        )
    if edits:
        for match in re.finditer(r"\brange\s*\(\s*max_value\s*\(\s*int128\s*\)\s*\)", source):
            if not span_is_code(mask, match.start(), match.end()):
                continue
            bound = re.search(r"max_value\s*\(\s*int128\s*\)", match.group(0))
            if bound is None:
                continue
            start = match.start() + bound.start()
            end = match.start() + bound.end()
            edits.append(TextEdit(start, end, "max_value(uint32)"))
            fixes.append(
                Fix(
                    "VY094",
                    line_number(source, start),
                    "bounded legacy unbounded range",
                    source[start:end],
                    "max_value(uint32)",
                )
            )
        for match in re.finditer(
            r"\bfor\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*int128\s+in\s+range\s*\(\s*max_value\s*\(\s*int128\s*\)\s*\)",
            source,
        ):
            if not span_is_code(mask, match.start(), match.end()):
                continue
            type_start = source.find("int128", match.start(), match.end())
            edits.append(TextEdit(type_start, type_start + len("int128"), "uint32"))
            fixes.append(
                Fix(
                    "VY094",
                    line_number(source, match.start()),
                    "changed legacy unbounded range loop type",
                    "int128",
                    "uint32",
                )
            )
    return apply_edits(source, edits), fixes, []


def _first_top_level_function_offset(source: str) -> int:
    mask = code_mask(source)
    offset = 0
    pending_decorator = 0
    for line in source.splitlines(keepends=True):
        if not _line_match_starts_outside_string(source, mask, offset):
            offset += len(line)
            continue
        stripped = line.strip()
        if line[:1] not in {" ", "\t"} and stripped.startswith("@"):
            if pending_decorator == 0:
                pending_decorator = offset
        elif line[:1] not in {" ", "\t"} and re.match(r"def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", stripped):
            return pending_decorator or offset
        elif stripped and not stripped.startswith("#"):
            pending_decorator = 0
        offset += len(line)
    return len(source)


def _unreachable_code(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    # Vyper's pre-parser can reconstruct standalone continuations at a different indent.
    continuations = [
        match.start(1)
        for match in re.finditer(r"(?m)^[ \t\f]*(\\)[ \t]*\r?$", lone_cr_as_lf(source))
    ]
    if continuations:
        mask = rule_context.code_mask
        if any(mask[offset] for offset in continuations):
            return source, [], []

    scanner = _UnreachableScanner(source, rewrite_version_pragma=rule_context.is_enabled("VY001"))
    scanner.scan_functions()
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    for start, end in _contiguous_line_ranges(scanner.remove):
        edit_start = scanner.offsets[start]
        edit_end = scanner.offsets[end]
        before = source[edit_start:edit_end].rstrip("\n")
        after = "".join(scanner.comments[line] for line in range(start, end) if line in scanner.comments)
        edits.append(TextEdit(edit_start, edit_end, after))
        fixes.append(
            Fix(
                "VY092",
                start + 1,
                "removed unreachable code",
                before,
                after.rstrip("\n"),
            )
        )
    return apply_edits(source, edits), fixes, []


@dataclass(frozen=True)
class _Statement:
    logical: LogicalStatement

    @property
    def keyword(self) -> str:
        return self.logical.tokens[0].string

    @property
    def opens_suite(self) -> bool:
        return self.logical.tokens[-1].string == ":"


class _UnreachableScanner:
    def __init__(self, source: str, *, rewrite_version_pragma: bool) -> None:
        self.source = source
        self.rewrite_version_pragma = rewrite_version_pragma
        self.offsets = line_offsets(source)
        if self.offsets[-1] != len(source):
            self.offsets.append(len(source))
        self.statements = self._read_statements()
        self.remove: set[int] = set()
        self.comments: dict[int, str] = {}

    def _read_statements(self) -> list[_Statement]:
        try:
            logical = list(logical_statements(self.source))
        except (IndentationError, tokenize.TokenError):
            return []

        for statement in logical:
            first = statement.tokens[0]
            if first.line[:first.start[1]].strip(" "):
                return []
        return [_Statement(statement) for statement in logical]

    def scan_functions(self) -> None:
        end = len(self.statements)
        for index, statement in enumerate(self.statements):
            if statement.logical.depth == 0 and statement.keyword == "def" and statement.opens_suite:
                body_end = self._suite_end(index, end)
                self._scan_suite(index + 1, body_end)

    def _suite_end(self, header: int, end: int) -> int:
        depth = self.statements[header].logical.depth
        index = header + 1
        while index < end and self.statements[index].logical.depth > depth:
            index += 1
        return index

    def _scan_suite(self, index: int, end: int) -> bool:
        while index < end:
            statement = self.statements[index]
            if statement.keyword == "if" and statement.opens_suite:
                index, terminates = self._scan_if_chain(index, end)
                if terminates:
                    self._mark_unreachable(index, end)
                    return True
                continue
            if statement.keyword in {"return", "raise", "break", "continue"}:
                self._mark_unreachable(index + 1, end)
                return True
            suite_end = self._suite_end(index, end)
            self._scan_suite(index + 1, suite_end)
            index = suite_end
        return False

    def _mark_unreachable(self, index: int, end: int) -> None:
        for statement in self.statements[index:end]:
            start_line = statement.logical.tokens[0].start[0] - 1
            self.remove.update(range(start_line, statement.logical.end_line))
            for comment in statement.logical.comments:
                row, column = comment.start
                line_start = self.offsets[row - 1]
                prefix = self.source[line_start:line_start + column]
                # VY001 has already handled the file's standalone version directives.
                if self.rewrite_version_pragma and prefix.strip(" \t") and PRAGMA_RE.fullmatch(comment.string):
                    continue
                indent = len(prefix) - len(prefix.lstrip(" \t"))
                self.comments[row - 1] = (
                    prefix[:indent] + self.source[line_start + column:self.offsets[row]]
                )

    def _scan_if_chain(self, index: int, end: int) -> tuple[int, bool]:
        depth = self.statements[index].logical.depth
        all_terminate = True
        while True:
            branch = self.statements[index]
            branch_end = self._suite_end(index, end)
            all_terminate = self._scan_suite(index + 1, branch_end) and all_terminate
            if branch.keyword == "else":
                return branch_end, all_terminate
            if branch_end == end:
                return branch_end, False
            following = self.statements[branch_end]
            if (
                following.logical.depth != depth
                or following.keyword not in {"elif", "else"}
                or not following.opens_suite
            ):
                return branch_end, False
            index = branch_end


def _contiguous_line_ranges(lines: set[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for line in sorted(lines):
        if not ranges or line != ranges[-1][1]:
            ranges.append((line, line + 1))
        else:
            ranges[-1] = (ranges[-1][0], line + 1)
    return ranges


def _struct_kwargs(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    current = rule_context.source
    all_fixes: list[Fix] = []
    while True:
        facts = parse_source_facts(current)
        fixes: list[Fix] = []
        edits: list[TextEdit] = []
        mask = code_mask(current)
        for struct_name in sorted(facts.structs):
            field_order = list(facts.struct_fields.get(struct_name, {}))
            if not field_order:
                continue
            for match in re.finditer(rf"\b{re.escape(struct_name)}\s*\(", current):
                if not span_is_code(mask, match.start(), match.end()):
                    continue
                paren = current.find("(", match.start())
                close = find_matching(current, paren)
                if close is None:
                    continue
                raw_inner = current[paren + 1 : close]
                vars_for_line = facts.vars_at_line(line_number(current, match.start()))
                replacement_inner = _ordered_struct_args(
                    raw_inner,
                    facts.struct_fields.get(struct_name, {}),
                    vars_for_line,
                    facts,
                )
                if replacement_inner is None or replacement_inner == raw_inner:
                    continue
                replacement = f"{struct_name}({replacement_inner})"
                edits.append(TextEdit(match.start(), close + 1, replacement))
                fixes.append(
                    Fix(
                        "VY060",
                        line_number(current, match.start()),
                        "ordered struct constructor keyword arguments",
                        current[match.start() : close + 1],
                        replacement,
                    )
                )
        if not edits:
            return current, all_fixes, []
        selected_edits, selected_fixes = _innermost_non_overlapping(edits, fixes)
        all_fixes.extend(selected_fixes)
        current = apply_edits(current, selected_edits)


def _ordered_struct_args(
    raw_inner: str,
    struct_fields: dict[str, str],
    vars_for_line: dict[str, str],
    facts: SourceFacts,
) -> str | None:
    field_order = list(struct_fields)
    stripped = raw_inner.strip()
    if "\n" in raw_inner and _has_line_comment(raw_inner):
        if _has_inline_comment(raw_inner):
            return None
        sep = ":" if stripped.startswith("{") and stripped.endswith("}") else "="
        commented = _ordered_commented_struct_args(
            stripped,
            sep,
            field_order,
            struct_fields,
            vars_for_line,
            facts,
        )
        return commented
    if stripped.startswith("{") and stripped.endswith("}"):
        fields = split_top_level_args(_strip_arg_comments(stripped[1:-1]))
        if fields is None:
            return None
        pairs: list[tuple[str, str]] = []
        for field in fields:
            pair = _split_struct_pair(field, ":")
            if pair is None:
                return None
            pairs.append(pair)
        return _ordered_kwarg_string(pairs, field_order, struct_fields, vars_for_line, facts)

    args = split_top_level_args(_strip_arg_comments(raw_inner))
    if args is None:
        return None
    pairs = []
    for arg in args:
        pair = _split_struct_pair(arg, "=")
        if pair is None:
            return None
        pairs.append(pair)
    ordered = _ordered_kwarg_string(pairs, field_order, struct_fields, vars_for_line, facts)
    return ordered if ordered != ", ".join(arg.strip() for arg in args) else None


def _split_struct_pair(raw: str, sep: str) -> tuple[str, str] | None:
    if sep == "=":
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)\Z", raw, re.DOTALL)
    else:
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)\Z", raw, re.DOTALL)
    if match is None:
        return None
    return match.group(1), match.group(2).strip()


def _has_inline_comment(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if _has_line_comment(line):
            return True
    return False


def _ordered_commented_struct_args(
    stripped: str,
    sep: str,
    field_order: list[str],
    struct_fields: dict[str, str],
    vars_for_line: dict[str, str],
    facts: SourceFacts,
) -> str | None:
    body = stripped[1:-1] if sep == ":" else stripped
    records: list[tuple[str, str, list[str]]] = []
    pending_comments: list[str] = []
    indent = ""
    for line in body.splitlines():
        if not line.strip():
            continue
        stripped_line = line.strip()
        if stripped_line.startswith("#"):
            pending_comments.append(stripped_line)
            continue
        indent = indent or line[: len(line) - len(line.lstrip())]
        pair = _split_struct_pair(stripped_line.rstrip(","), sep)
        if pair is None:
            return None
        name, value = pair
        records.append((name, value, pending_comments))
        pending_comments = []
    if pending_comments:
        return None
    if not records:
        return None

    indent = indent or "    "
    close_indent = indent[:-4] if len(indent) >= 4 else ""
    by_name = {name: (value, comments) for name, value, comments in records}
    ordered_names = [name for name in field_order if name in by_name]
    ordered_names.extend(name for name, _value, _comments in records if name not in field_order)
    lines: list[str] = []
    for name in ordered_names:
        value, comments = by_name[name]
        lines.extend(f"{indent}{comment}" for comment in comments)
        casted = cast_integer_arg_to_expected(value, struct_fields.get(name), vars_for_line, facts)
        lines.append(f"{indent}{name}={casted},")
    return "\n" + "\n".join(lines) + f"\n{close_indent}"


def _ordered_kwarg_string(
    pairs: list[tuple[str, str]],
    field_order: list[str],
    struct_fields: dict[str, str],
    vars_for_line: dict[str, str],
    facts: SourceFacts,
) -> str:
    by_name = dict(pairs)
    ordered_names = [name for name in field_order if name in by_name]
    ordered_names.extend(name for name, _value in pairs if name not in field_order)
    return ", ".join(
        f"{name}={cast_integer_arg_to_expected(by_name[name], struct_fields.get(name), vars_for_line, facts)}"
        for name in ordered_names
    )


def _blueprint_default_calls(
    source: str, offsets: list[int],
) -> Iterator[tuple[int, list[tokenize.TokenInfo]]]:
    """Yield calls missing the keyword, from their first argument through the closing paren."""
    for tokens in logical_statement_tokens(source):
        words = [
            unicodedata.normalize("NFKC", token.string) if token.type == tokenize.NAME else token.string
            for token in tokens
        ]
        if "create_from_blueprint" not in words:
            continue
        starts = [offsets[t.start[0] - 1] + t.start[1] for t in tokens]
        for i, word in enumerate(words):
            if word != "create_from_blueprint":
                continue
            left, right = i - 1, i + 1
            while left >= 0 and right < len(words) and words[left] == "(" and words[right] == ")":
                left -= 1
                right += 1
            if right >= len(words) or words[right] != "(":
                continue
            if left >= 0 and words[left] in {".", "def"}:
                continue
            open_at = starts[right]
            close_at = find_matching(source, open_at)
            if close_at is None:
                continue
            spans = split_top_level_arg_spans(source[open_at + 1:close_at])
            if not spans:
                continue
            heads = (bisect_left(starts, open_at + 1 + start) for start, _, _ in spans)
            if any(words[head:head + 2] == ["code_offset", "="] for head in heads):
                continue
            close = bisect_left(starts, close_at)
            if close > right + 1 and words[right + 1] != ",":
                yield tokens[i].start[0], tokens[right + 1:close + 1]


def _create_from_blueprint(rule_context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    diagnostics: list[Diagnostic] = []
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    if source.isascii() and "create_from_blueprint" not in source:
        return source, fixes, diagnostics
    lexical_source = lone_cr_as_lf(source)
    offsets = rule_context.with_source(lexical_source).line_offsets
    for line, tokens in _blueprint_default_calls(lexical_source, offsets):
        close = tokens[-1]
        trailing_comma = tokens[-2].string == ","
        last = tokens[-3] if trailing_comma else tokens[-2]
        end = offsets[last.end[0] - 1] + last.end[1]
        close_indent = close.line[:close.start[1]]
        if close_indent.strip():
            edits.append(TextEdit(end, end, ", code_offset=0"))
        else:
            if not trailing_comma:
                edits.append(TextEdit(end, end, ","))
            start = offsets[close.start[0] - 1]
            indent = re.match(r"[ \t]*", tokens[0].line)[0]
            if len(indent) <= len(close_indent):
                indent = close_indent + "    "
            newline = "\r\n" if source[start - 2:start] == "\r\n" else source[start - 1]
            keyword = "code_offset=0," if trailing_comma else "code_offset=0"
            edits.append(TextEdit(start, start, indent + keyword + newline))
        diagnostics.append(
            Diagnostic(
                "VY080",
                line,
                "create_from_blueprint default code_offset changed from 0 to 3",
            )
        )
        fixes.append(
            Fix(
                "VY080",
                line,
                "added code_offset=0 to preserve 0.3.x behavior",
                "",
                "code_offset=0",
            )
        )
    return apply_edits(source, edits), fixes, diagnostics


def _nonreentrant(
    rule_context: RuleContext,
) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    pattern = re.compile(r"@nonreentrant\(\s*([\"'])(.+?)\1\s*\)")
    mask = rule_context.code_mask
    matches = [
        match
        for match in pattern.finditer(source)
        if span_is_code(mask, match.start(), match.start() + len("@nonreentrant"))
    ]
    locks = {match.group(2) for match in matches}
    diagnostics: list[Diagnostic] = []
    fixes: list[Fix] = []
    if not locks:
        return source, fixes, diagnostics
    if len(locks) > 1 and rule_context.is_enabled("VYD002"):
        first = matches[0]
        diagnostics.append(
            Diagnostic(
                "VYD002",
                line_number(source, first.start()),
                "multiple named reentrancy locks found; 0.4.x uses a global lock, "
                "so merging them changes callback behavior. Use --aggressive to apply VY090",
            )
        )
    if len(locks) > 1 and not rule_context.config.aggressive:
        return source, fixes, diagnostics
    if not rule_context.is_enabled("VY090"):
        return source, fixes, diagnostics
    diagnostics.extend(
        Diagnostic(
            "VY090",
            line_number(source, match.start()),
            "named nonreentrant lock rewritten. Review callback assumptions",
        )
        for match in matches
    )
    edits: list[TextEdit] = []
    for match in matches:
        fixes.append(
            Fix(
                "VY090",
                line_number(source, match.start()),
                "removed named nonreentrant lock",
                match.group(0),
                "@nonreentrant",
            )
        )
        edits.append(TextEdit(match.start(), match.end(), "@nonreentrant"))

    return apply_edits(source, edits), fixes, diagnostics


CONSTRUCTOR_RULES = (
    Rule("constructor_deploy", runner=_constructor_deploy, changes=(crossing("VY002", (0, 4, 0)),)),
    Rule(
        "abi_builtins",
        runner=_abi_builtins,
        changes=(
            crossing("VY010", (0, 4, 0)),
            crossing("VY011", (0, 4, 0)),
        ),
    ),
)

ENUM_RULES = (
    Rule("enum_to_flag", runner=_enum_to_flag, changes=(crossing("VY030", (0, 4, 0)),)),
)

POST_NUMERIC_RULES = (
    Rule("struct_kwargs", runner=_struct_kwargs, changes=(crossing("VY060", (0, 4, 0)),)),
    Rule("create_from_blueprint", runner=_create_from_blueprint, changes=(crossing("VY080", (0, 4, 0)),)),
    Rule(
        "max_value_storage_arrays", runner=_max_value_storage_arrays,
        changes=(crossing("VY091", (0, 4, 0)), crossing("VYD020", (0, 4, 0))),
    ),
    Rule("unreachable_code", runner=_unreachable_code, changes=(crossing("VY092", (0, 4, 0)),)),
    Rule("reserved_flag_storage", runner=_reserved_flag_storage, changes=(crossing("VY093", (0, 3, 4)),)),
    Rule("unbounded_dynarray_limits", runner=_unbounded_dynarray_limits, changes=(crossing("VY094", (0, 4, 0)),)),
    Rule(
        "nonreentrant",
        runner=_nonreentrant,
        changes=(
            crossing("VY090", (0, 4, 0)),
            crossing("VYD002", (0, 4, 0)),
        ),
    ),
)
