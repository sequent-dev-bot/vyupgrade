from __future__ import annotations

import re

from ..analysis import ATTRIBUTE_SEPARATOR_PATTERN, INDEXED_REFERENCE_PATTERN, SourceFacts
from ..rule_helpers import is_attribute_name
from ..source import code_mask, find_matching, span_is_code


_METHOD_CALL_PATTERN = r"([A-Za-z_][A-Za-z0-9_]*)\s*\("
_METHOD_CALL_TAIL = re.compile(rf"{ATTRIBUTE_SEPARATOR_PATTERN}{_METHOD_CALL_PATTERN}")
_INTERFACE_CAST_TAIL = re.compile(rf"(?:\s|\\)*{_METHOD_CALL_TAIL.pattern}")


def external_call_matches(
    source: str, facts: SourceFacts
) -> list[tuple[int, int, str, str, str | None]]:
    variable_call_re = re.compile(
        rf"(?<![\w.])(?P<target>{INDEXED_REFERENCE_PATTERN}){ATTRIBUTE_SEPARATOR_PATTERN}"
        r"(?P<method>[A-Za-z_][A-Za-z0-9_]*)\s*\("
    )
    matches: list[tuple[int, int, str, str, str | None]] = []
    matches.extend(_interface_cast_call_matches(source, facts.interfaces))
    matches.extend(_internal_call_result_matches(source, facts))
    matches.extend(_parenthesized_target_call_matches(source))
    matches.extend(_parenthesized_external_call_matches(source))
    matches.extend(
        (match.start(), match.end(), match.group("target"), match.group("method"), None)
        for match in variable_call_re.finditer(source)
        if not is_attribute_name(source, match.start())
    )
    # Matches ending at the same `.method(` describe one call. Keep the widest
    # receiver: in `ERC20(token).decimals()` the cast's argument list
    # `(token)` is not the receiver.
    outermost: dict[int, tuple[int, int, str, str, str | None]] = {}
    for match in sorted(matches):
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
        for match in re.finditer(
            rf"(?<![\w.])(?:self{ATTRIBUTE_SEPARATOR_PATTERN})?{re.escape(name)}\s*\(",
            source,
        ):
            if is_attribute_name(source, match.start()):
                continue
            open_index = source.find("(", match.start())
            close = find_matching(source, open_index)
            if close is None or not span_is_code(mask, match.start(), min(close + 1, len(source))):
                continue
            tail = _METHOD_CALL_TAIL.match(source, close + 1)
            if tail is None:
                continue
            matches.append(
                (
                    match.start(),
                    tail.end(),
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
        tail = _METHOD_CALL_TAIL.match(source, close + 1)
        if tail is None:
            continue
        matches.append(
            (
                match.start(),
                tail.end(),
                source[match.start() : close + 1],
                tail.group(1),
                None,
            )
        )
    return matches


def _interface_cast_call_matches(
    source: str, interfaces: dict[str, dict[str, str]]
) -> list[tuple[int, int, str, str, str]]:
    matches: list[tuple[int, int, str, str, str]] = []
    mask = code_mask(source)
    for interface_name in sorted(interfaces, key=len, reverse=True):
        for match in re.finditer(rf"(?<![\w.]){re.escape(interface_name)}\s*\(", source):
            if is_attribute_name(source, match.start()):
                continue
            open_index = source.find("(", match.start())
            close = find_matching(source, open_index)
            if close is None or not span_is_code(mask, match.start(), match.end()):
                continue
            tail = _INTERFACE_CAST_TAIL.match(source, close + 1)
            if tail is None:
                continue
            end = tail.end()
            matches.append(
                (
                    match.start(),
                    end,
                    source[match.start() : close + 1],
                    tail.group(1),
                    interface_name,
                )
            )
    return matches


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
        tail = _METHOD_CALL_TAIL.match(source, close + 1)
        if tail is None:
            continue
        matches.append(
            (
                match.start(),
                tail.end(),
                source[match.start() : close + 1],
                tail.group(1),
                None,
            )
        )
    return matches
