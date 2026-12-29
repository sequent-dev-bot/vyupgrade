from __future__ import annotations

import re
import tokenize
import unicodedata

from ..models import Diagnostic, Fix
from ..rule_helpers import (
    find_matching_open as _find_matching_open,
    insert_import as _insert_import,
    line_match_starts_outside_string as _line_match_starts_outside_string,
    pre_021_context as _pre_021_context,
)
from ..rule_registry import Rule, RuleContext, target_floor
from ..source import (
    TextEdit,
    apply_edits,
    code_identifiers,
    code_mask,
    find_matching,
    line_number,
    line_offsets,
    logical_statement_tokens,
    split_top_level_args,
    split_top_level_arg_spans,
    span_is_code,
)
from ..versions import VyperVersion, known_versions_satisfying
from .external_call_helpers import interface_cast_call_matches, method_call_after_receiver
from .legacy_call_helpers import argument_code


IMPORT_RENAMES = {
    "ERC20": "IERC20",
    "ERC20Detailed": "IERC20Detailed",
    "ERC165": "IERC165",
    "ERC4626": "IERC4626",
    "ERC721": "IERC721",
    "ERC1155": "IERC1155",
}

_LINE_START = r"(?:\A|(?<=[\r\n]))"
_LINE_TAIL = r"[ \t]*(?:#[^\r\n]*)?(?=[\r\n]|\Z)"
_INLINE_INTERFACE = r"interface[ \t]+(?P<interface>[A-Za-z_][A-Za-z0-9_]*)[ \t]*:"


def _legacy_maps_and_interfaces(
    rule_context: RuleContext,
) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    context = rule_context.migration
    fixes: list[Fix] = []
    current = source
    if rule_context.is_enabled("VY205"):
        current, map_fixes = _rewrite_map_types(current)
        fixes.extend(map_fixes)
    if rule_context.is_enabled("VY206"):
        legacy_source = _pre_021_context(context)
        if legacy_source:
            current, address_interface_fixes = _rewrite_legacy_address_interface_types(
                current, rule_context
            )
            fixes.extend(address_interface_fixes)
        pattern = re.compile(
            _LINE_START
            + r"([ \t]*)contract[ \t]+([A-Za-z_][A-Za-z0-9_]*)(?:[ \t]*\([ \t]*\))?[ \t]*:"
        )
        mask = code_mask(current)

        def repl(match: re.Match[str]) -> str:
            if not _line_match_starts_outside_string(current, mask, match.start()):
                return match.group(0)
            before = match.group(0)
            after = f"{match.group(1)}interface {match.group(2)}:"
            fixes.append(
                Fix(
                    "VY206",
                    line_number(current, match.start()),
                    "changed contract interface declaration",
                    before,
                    after,
                )
            )
            return after

        current = pattern.sub(repl, current)
        pattern = re.compile(
            _LINE_START
            + r"([ \t]*def[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*\([^#\r\n]*\)"
            r"[ \t]*(?:->[ \t]*[^:#\r\n]+)?[ \t]*:[ \t]*)(constant|modifying)"
            + f"({_LINE_TAIL})"
        )
        mutability_mask = code_mask(current)

        def mutability_repl(match: re.Match[str]) -> str:
            if not span_is_code(mutability_mask, match.start(2), match.end(2)):
                return match.group(0)
            before = match.group(0)
            after_keyword = "view" if match.group(2) == "constant" else "nonpayable"
            after = f"{match.group(1)}{after_keyword}{match.group(3)}"
            fixes.append(
                Fix(
                    "VY206",
                    line_number(current, match.start()),
                    "changed legacy interface mutability",
                    before,
                    after,
                )
            )
            return after

        current = pattern.sub(mutability_repl, current)
        source_versions = known_versions_satisfying(context.source_spec) if legacy_source else ()
        if legacy_source and (
            (source_versions and source_versions[-1] < VyperVersion("0.2.1"))
            or any(fix.rule == "VY206" for fix in fixes)
            or any(fix.rule == "VY201" for fix in rule_context.prior_fixes)
        ):
            mask = code_mask(current)
            interfaces = {
                match["interface"]
                for match in re.finditer(_LINE_START + _INLINE_INTERFACE, current)
                if span_is_code(mask, match.start(), match.end())
            }
            current, storage_fixes = _rewrite_legacy_interface_storage_vars(current, interfaces)
            fixes.extend(storage_fixes)
            current, payable_fixes = _rewrite_value_call_interface_methods_payable(current, interfaces)
            fixes.extend(payable_fixes)
    return current, fixes, []


def _rewrite_legacy_address_interface_types(
    source: str,
    rule_context: RuleContext,
) -> tuple[str, list[Fix]]:
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    imports: dict[str, str | None] = {}
    storage_interfaces: dict[str, str] = {}
    taken = code_identifiers(source)
    mask = code_mask(source)
    for match in re.finditer(r"\baddress\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", source):
        if not span_is_code(mask, match.start(), match.end()):
            continue
        line_start = source.rfind("\n", 0, match.start()) + 1
        prefix = source[line_start : match.start()]
        declaration = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:public\s*\(\s*)?$", prefix)
        old = match.group(1)
        if declaration is None and not old[:1].isupper():
            continue
        new = IMPORT_RENAMES.get(old, old)
        interface_name = new
        alias: str | None = None
        if new != old and new in taken:
            interface_name = old
            alias = old
        if declaration is not None:
            storage_interfaces[declaration.group(1)] = interface_name
        edits.append(TextEdit(match.start(), match.end(), "address"))
        fixes.append(
            Fix(
                "VY206",
                line_number(source, match.start()),
                "changed legacy address interface type",
                match.group(0),
                "address",
            )
        )
        if new != old and rule_context.is_enabled("VY020"):
            imports[new] = alias
    current = apply_edits(source, edits)
    for name, alias in sorted(imports.items()):
        import_line = f"from ethereum.ercs import {name}{f' as {alias}' if alias else ''}\n"
        if import_line.strip() not in current:
            current = _insert_import(current, import_line)
            fixes.append(
                Fix("VY020", 1, "added built-in interface import", "", import_line.rstrip("\n"))
            )
    current, cast_fixes = _cast_legacy_address_interface_calls(current, storage_interfaces)
    fixes.extend(cast_fixes)
    return current, fixes


def _cast_legacy_address_interface_calls(
    source: str, storage_interfaces: dict[str, str]
) -> tuple[str, list[Fix]]:
    if not storage_interfaces:
        return source, []
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    offsets = line_offsets(source)
    for statement in logical_statement_tokens(source):
        for index, token in enumerate(statement[:-2]):
            dot, name = statement[index + 1 : index + 3]
            if token.string != "self" or dot.string != ".":
                continue
            interface = storage_interfaces.get(unicodedata.normalize("NFKC", name.string))
            if interface is None:
                continue
            if index == 0:
                assignment = _legacy_storage_assignment(source, statement, offsets, interface)
                if assignment is not None:
                    assignment_edits, fix = assignment
                    edits.extend(assignment_edits)
                    fixes.append(fix)
            if method_call_after_receiver(statement, index, index + 2) is None:
                continue
            row, column = token.start
            start = offsets[row - 1] + column
            end_row, end_column = name.end
            end = offsets[end_row - 1] + end_column
            receiver = source[start:end]
            replacement = f"{interface}({receiver})"
            edits.append(TextEdit(start, end, replacement))
            fixes.append(Fix("VY206", row, "cast legacy address interface call", receiver, replacement))
    return apply_edits(source, edits), fixes


def _legacy_storage_assignment(
    source: str, statement: list[tokenize.TokenInfo], offsets: list[int], interface: str
) -> tuple[list[TextEdit], Fix] | None:
    if len(statement) < 8 or statement[3].string != "=":
        return None
    rhs = statement[4:]
    starts = [offsets[row - 1] + column for row, column in (token.start for token in rhs)]
    left, right = 0, len(rhs) - 1
    while left + 3 < right and find_matching(source, starts[left]) == starts[right]:
        left += 1
        right -= 1
    cast = rhs[left]
    if (
        rhs[left + 1].string != "("
        or unicodedata.normalize("NFKC", cast.string) != unicodedata.normalize("NFKC", interface)
    ):
        return None
    open_paren, close_paren = starts[left + 1], starts[right]
    if find_matching(source, open_paren) != close_paren:
        return None

    argument_index = right - 1
    trailing_comma = close_paren
    if rhs[argument_index].string == ",":
        trailing_comma = starts[argument_index]
        argument_index -= 1
    args = split_top_level_arg_spans(source[open_paren + 1 : trailing_comma])
    if not args or len(args) != 1:
        return None

    start, end = starts[left], close_paren + 1
    before = source[start:end]
    if "\r" in before or "\n" in before:
        name_end = start + len(cast.string)
        edits = [TextEdit(start, name_end, "")]
        if trailing_comma < close_paren:
            edits.append(TextEdit(trailing_comma, trailing_comma + 1, ""))
            after = source[name_end:trailing_comma] + source[trailing_comma + 1 : end]
        else:
            after = source[name_end:end]
    else:
        arg_start = starts[left + 2]
        arg_end_row, arg_end_column = rhs[argument_index].end
        arg_end = offsets[arg_end_row - 1] + arg_end_column
        edits = [TextEdit(start, arg_start, ""), TextEdit(arg_end, end, "")]
        after = source[arg_start:arg_end]
    return edits, Fix("VY206", cast.start[0], "removed legacy interface cast in address assignment", before, after)


def _rewrite_value_call_interface_methods_payable(
    source: str, interfaces: set[str]
) -> tuple[str, list[Fix]]:
    methods: set[tuple[str, str]] = set()
    for _, end, _, method, interface in interface_cast_call_matches(source, interfaces):
        close = find_matching(source, end - 1)
        if close is None:
            continue
        args = split_top_level_args(source[end:close].replace("\r\n", "\n").replace("\r", "\n"))
        if args and any(re.match(r"\s*value\s*=(?!=)", argument_code(arg)) for arg in args):
            methods.add((interface, method))
    if not methods:
        return source, []
    mask = code_mask(source)
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    interface = None
    for match in re.finditer(
        rf"{_LINE_START}(?:{_INLINE_INTERFACE}|[^\s#]|"
        r"[ \t]+def[ \t]+(?P<method>[A-Za-z_][A-Za-z0-9_]*)[ \t]*\([^#\r\n]*\)"
        r"[ \t]*(?:->[ \t]*[^:#\r\n]+)?[ \t]*:[ \t]*(?P<mode>nonpayable)"
        + _LINE_TAIL
        + ")",
        source,
    ):
        if not _line_match_starts_outside_string(source, mask, match.start()):
            continue
        if match["method"] is None:
            interface = match["interface"]
            continue
        if (interface, match["method"]) not in methods or not span_is_code(
            mask, match.start("mode"), match.end("mode")
        ):
            continue
        replacement = (
            source[match.start() : match.start("mode")]
            + "payable"
            + source[match.end("mode") : match.end()]
        )
        edits.append(TextEdit(match.start(), match.end(), replacement))
        fixes.append(
            Fix(
                "VY206",
                line_number(source, match.start()),
                "changed value-receiving interface mutability",
                match.group(0),
                replacement,
            )
        )
    return apply_edits(source, edits), fixes


def _rewrite_legacy_interface_storage_vars(
    source: str, interfaces: set[str]
) -> tuple[str, list[Fix]]:
    if not interfaces:
        return source, []
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    storage_interfaces: dict[str, str] = {}
    offsets = line_offsets(source)
    for statement in logical_statement_tokens(source):
        if len(statement) < 3:
            continue
        name, colon, *annotation = statement
        if (
            name.start[1] != 0
            or name.type != tokenize.NAME
            or unicodedata.normalize("NFKC", name.string) == "implements"
            or colon.string != ":"
        ):
            continue
        if (
            [token.string for token in annotation[:2]] == ["public", "("]
            and [token.string for token in annotation[3:]] in ([")"], [",", ")"])
        ):
            annotation = annotation[2:3]
        if len(annotation) != 1 or annotation[0].string not in interfaces:
            continue
        interface_type = annotation[0]
        storage_interfaces[unicodedata.normalize("NFKC", name.string)] = interface_type.string
        row, column = interface_type.start
        start = offsets[row - 1] + column
        edits.append(TextEdit(start, start + len(interface_type.string), "address"))
        fixes.append(
            Fix("VY206", row, "changed legacy interface storage type", interface_type.string, "address")
        )
    current = apply_edits(source, edits)
    current, cast_fixes = _cast_legacy_address_interface_calls(current, storage_interfaces)
    fixes.extend(cast_fixes)
    return current, fixes


def _rewrite_map_types(source: str) -> tuple[str, list[Fix]]:
    fixes: list[Fix] = []
    current = source
    current, call_fixes = _rewrite_map_call_types(current)
    fixes.extend(call_fixes)
    current, subscript_fixes = _rewrite_legacy_subscript_map_types(current)
    fixes.extend(subscript_fixes)
    return current, fixes


def _rewrite_map_call_types(source: str) -> tuple[str, list[Fix]]:
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    mask = code_mask(source)
    last_end = -1
    for match in re.finditer(r"\bmap\s*\(", source):
        if match.start() < last_end or not span_is_code(mask, match.start(), match.end()):
            continue
        close = find_matching(source, source.find("(", match.start()))
        if close is None:
            continue
        args = split_top_level_args(source[match.end() : close])
        if args is None or len(args) != 2:
            continue
        replacement = _rewrite_legacy_map_type(source[match.start() : close + 1])
        edits.append(TextEdit(match.start(), close + 1, replacement))
        fixes.append(
            Fix(
                "VY205",
                line_number(source, match.start()),
                "changed legacy map type to HashMap",
                source[match.start() : close + 1],
                replacement,
            )
        )
        last_end = close + 1
    return apply_edits(source, edits), fixes


def _rewrite_legacy_subscript_map_types(source: str) -> tuple[str, list[Fix]]:
    fixes: list[Fix] = []
    current = source
    while True:
        edit = _next_legacy_subscript_map_edit(current)
        if edit is None:
            return current, fixes
        text_edit, before, after = edit
        fixes.append(
            Fix(
                "VY205",
                line_number(current, text_edit.start),
                "changed legacy map type to HashMap",
                before,
                after,
            )
        )
        current = apply_edits(current, [text_edit])


def _next_legacy_subscript_map_edit(source: str) -> tuple[TextEdit, str, str] | None:
    mask = code_mask(source)
    for open_index, char in enumerate(source):
        if char != "[" or not span_is_code(mask, open_index, open_index + 1):
            continue
        close = find_matching(source, open_index, "[", "]")
        if close is None:
            continue
        key = source[open_index + 1 : close].strip()
        if not _legacy_map_key_type(key):
            continue
        value_start = _legacy_map_value_start(source, open_index)
        if value_start is None:
            continue
        value = source[value_start:open_index].strip()
        value = _strip_wrapping_parens(value)
        before = source[value_start : close + 1]
        after = f"HashMap[{key}, {value}]"
        return TextEdit(value_start, close + 1, after), before, after
    return None


def _legacy_map_key_type(text: str) -> bool:
    return bool(re.fullmatch(r"address|bool|bytes[0-9]+|u?int(?:8|16|32|64|128|256)?", text))


def _legacy_map_value_start(source: str, open_index: int) -> int | None:
    index = open_index - 1
    while index >= 0 and source[index].isspace():
        index -= 1
    if index < 0:
        return None
    if source[index] == ")":
        return _find_matching_open(source, index)
    if source[index] == "]":
        start = _find_matching_open(source, index, open_char="[", close_char="]")
        if start is None:
            return None
        return _legacy_map_value_start(source, start) or start
    if not (source[index].isalnum() or source[index] == "_"):
        return None
    while index >= 0 and (source[index].isalnum() or source[index] == "_"):
        index -= 1
    return index + 1


def _strip_wrapping_parens(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("(") or not stripped.endswith(")"):
        return stripped
    close = find_matching(stripped, 0)
    if close == len(stripped) - 1:
        return stripped[1:-1].strip()
    return stripped


def _rewrite_legacy_map_type(text: str) -> str:
    pieces: list[str] = []
    index = 0
    while match := re.search(r"\bmap\s*\(", text[index:]):
        start = index + match.start()
        open_paren = index + match.end() - 1
        close = find_matching(text, open_paren)
        if close is None:
            break
        args = split_top_level_args(text[open_paren + 1 : close])
        if args is None or len(args) != 2:
            break
        pieces.append(text[index:start])
        key = _rewrite_legacy_map_type(args[0].strip())
        value = _rewrite_legacy_map_type(args[1].strip())
        pieces.append(f"HashMap[{key}, {value}]")
        index = close + 1
    pieces.append(text[index:])
    return "".join(pieces)



RULES = (
    Rule(
        "legacy_maps_and_interfaces",
        runner=_legacy_maps_and_interfaces,
        changes=(
            target_floor("VY205", (0, 2, 1)),
            target_floor("VY206", (0, 2, 1)),
        ),
    ),
)
