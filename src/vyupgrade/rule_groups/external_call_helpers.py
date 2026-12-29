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
    names = set(interfaces)
    matches: list[tuple[int, int, str, str, str]] = []
    if not names:
        return matches
    offsets = line_offsets(source)
    for statement in logical_statement_tokens(source):
        starts = [offsets[row - 1] + column for row, column in (token.start for token in statement)]
        indices = {start: index for index, start in enumerate(starts)}
        for index, token in enumerate(statement[:-1]):
            if token.string not in names or statement[index + 1].string != "(":
                continue
            if index and statement[index - 1].string == ".":
                continue
            close = find_matching(source, starts[index + 1])
            if close is None or close not in indices:
                continue
            method = method_call_after_receiver(statement, index, indices[close])
            if method is None:
                continue
            start, end, method_index = method
            matches.append(
                (
                    starts[start],
                    starts[method_index + 1] + 1,
                    source[starts[start] : starts[end] + 1],
                    statement[method_index].string,
                    token.string,
                )
            )
    return matches


def method_call_after_receiver(
    statement: list[tokenize.TokenInfo], start: int, end: int
) -> tuple[int, int, int] | None:
    """Return the inclusive receiver bounds and method index within the tokens."""
    while (
        start > 0
        and end + 1 < len(statement)
        and statement[start - 1].string == "("
        and statement[end + 1].string == ")"
        and _opens_group(statement, start - 1)
    ):
        start -= 1
        end += 1
    tail = statement[end + 1 : end + 4]
    if (
        len(tail) == 3
        and tail[0].string == "."
        and tail[1].type == tokenize.NAME
        and tail[2].string == "("
    ):
        return start, end, end + 2
    return None


def _opens_group(statement: list[tokenize.TokenInfo], index: int) -> bool:
    if index == 0:
        return True
    previous = statement[index - 1]
    return (
        iskeyword(previous.string)
        or previous.string in {"extcall", "staticcall"}
        or (previous.type == tokenize.OP and previous.string not in {")", "]", "}", "."})
    )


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
