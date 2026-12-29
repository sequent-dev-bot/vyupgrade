from __future__ import annotations

import re
import tokenize
from collections.abc import Iterable
from keyword import iskeyword

from ..analysis import SourceFacts
from ..source import code_mask, find_matching, line_offsets, logical_statement_tokens, span_is_code


def external_call_matches(
    source: str, facts: SourceFacts
) -> list[tuple[int, int, str, str, str | None]]:
    target_expr = (
        r"(?:self\.)?[A-Za-z_][A-Za-z0-9_]*"
        r"(?:\[[^\]\n]+\])?"
        r"(?:\.[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])?)*"
    )
    variable_call_re = re.compile(
        rf"(?<![\w.])(?P<target>{target_expr})\.(?P<method>[A-Za-z_][A-Za-z0-9_]*)\s*\("
    )
    matches: list[tuple[int, int, str, str, str | None]] = []
    matches.extend(interface_cast_call_matches(source, facts.interfaces))
    matches.extend(_internal_call_result_matches(source, facts))
    matches.extend(_parenthesized_target_call_matches(source))
    matches.extend(_parenthesized_external_call_matches(source))
    matches.extend(
        (match.start(), match.end(), match.group("target"), match.group("method"), None)
        for match in variable_call_re.finditer(source)
    )
    # Matches ending at the same `.method(` describe one call. Keep the widest
    # receiver: in `ERC20(token).decimals()` the cast's argument list
    # `(token)` is not the receiver.
    outermost: dict[int, tuple[int, int, str, str, str | None]] = {}
    for match in sorted(matches, key=lambda match: match[0]):
        outermost.setdefault(match[1], match)
    return sorted(outermost.values())


def _internal_call_result_matches(
    source: str, facts: SourceFacts
) -> list[tuple[int, int, str, str, str | None]]:
    matches: list[tuple[int, int, str, str, str | None]] = []
    mask = code_mask(source)
    for name, return_type in sorted(
        facts.function_return_names.items(), key=lambda item: len(item[0]), reverse=True
    ):
        for match in re.finditer(rf"(?<![\w.])(?:self\.)?{re.escape(name)}\s*\(", source):
            open_index = source.find("(", match.start())
            close = find_matching(source, open_index)
            if close is None or not span_is_code(mask, match.start(), min(close + 1, len(source))):
                continue
            tail = re.match(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", source[close + 1 :])
            if tail is None:
                continue
            matches.append(
                (
                    match.start(),
                    close + 1 + tail.end(),
                    source[match.start() : close + 1],
                    tail.group(1),
                    return_type,
                )
            )
    return matches


def _parenthesized_target_call_matches(
    source: str,
) -> list[tuple[int, int, str, str, str | None]]:
    matches: list[tuple[int, int, str, str, str | None]] = []
    mask = code_mask(source)
    for match in re.finditer(r"\(", source):
        close = find_matching(source, match.start())
        if close is None or not span_is_code(mask, match.start(), min(close + 1, len(source))):
            continue
        inner = source[match.start() + 1 : close].strip()
        if inner.startswith(("staticcall ", "extcall ")):
            continue
        tail = re.match(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", source[close + 1 :])
        if tail is None:
            continue
        matches.append(
            (
                match.start(),
                close + 1 + tail.end(),
                source[match.start() : close + 1],
                tail.group(1),
                None,
            )
        )
    return matches


def interface_cast_call_matches(
    source: str, interfaces: Iterable[str]
) -> list[tuple[int, int, str, str, str]]:
    matches: list[tuple[int, int, str, str, str]] = []
    mask = code_mask(source)
    method_access = re.compile(r"(?:\s|\\)*\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    groups = None
    for interface_name in sorted(interfaces, key=len, reverse=True):
        for match in re.finditer(rf"(?<![\w.]){re.escape(interface_name)}\s*\(", source):
            start = match.start()
            close = find_matching(source, match.end() - 1)
            if close is None or not span_is_code(mask, match.start(), match.end()):
                continue
            end = close + 1
            tail = method_access.match(source, end)
            if tail is None:
                if groups is None:
                    groups = _grouping_parentheses(source)
                while (start, end) in groups:
                    start, end = groups[start, end]
                tail = method_access.match(source, end)
            if tail is not None:
                matches.append((start, tail.end(), source[start:end], tail.group(1), interface_name))
    return matches


def _grouping_parentheses(source: str) -> dict[tuple[int, int], tuple[int, int]]:
    groups: dict[tuple[int, int], tuple[int, int]] = {}
    offsets = line_offsets(source)
    for statement in logical_statement_tokens(source):
        starts = [offsets[row - 1] + column for row, column in (token.start for token in statement)]
        token_indices = {start: index for index, start in enumerate(starts)}
        for index, token in enumerate(statement):
            if token.string != "(":
                continue
            if index:
                previous = statement[index - 1]
                if not (
                    iskeyword(previous.string)
                    or previous.string in {"extcall", "staticcall"}
                    or (previous.type == tokenize.OP and previous.string not in {")", "]", "}", "."})
                ):
                    continue
            start = starts[index]
            close = find_matching(source, start)
            close_index = token_indices.get(close) if close is not None else None
            if close is None or close_index is None or close_index <= index + 1:
                continue
            row, column = statement[close_index - 1].end
            groups[starts[index + 1], offsets[row - 1] + column] = (start, close + 1)
    return groups


def _parenthesized_external_call_matches(
    source: str,
) -> list[tuple[int, int, str, str, str | None]]:
    matches: list[tuple[int, int, str, str, str | None]] = []
    mask = code_mask(source)
    pattern = re.compile(r"\(\s*(?:staticcall|extcall)\s+")
    for match in pattern.finditer(source):
        if not span_is_code(mask, match.start(), match.end()):
            continue
        close = find_matching(source, match.start())
        if close is None:
            continue
        tail = re.match(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", source[close + 1 :])
        if tail is None:
            continue
        matches.append(
            (
                match.start(),
                close + 1 + tail.end(),
                source[match.start() : close + 1],
                tail.group(1),
                None,
            )
        )
    return matches
