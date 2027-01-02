"""Loops, and the counter types that the source compiler reported for them."""

from __future__ import annotations

import tokenize
from dataclasses import dataclass
from itertools import pairwise

from ..models import LoopType
from ..rule_registry import RuleContext
from ..source import logical_statement_tokens


@dataclass(frozen=True)
class Loop:
    """A `for` statement, whose header ends at its colon."""

    header: list[tokenize.TokenInfo]
    start: int
    body_start: int
    body_end: int
    # Where the positional arguments of its `range` stand, if it has one.
    arguments: tuple[tuple[int, int], ...]
    evidence: LoopType | None

    @property
    def counter(self) -> tokenize.TokenInfo:
        return self.header[1]

    @property
    def is_annotated(self) -> bool:
        return self.header[2].string == ":"


def source_loops(rule_context: RuleContext) -> list[Loop]:
    """Return the current loops, with the compiler's evidence unless any loop differs."""
    statements = list(logical_statement_tokens(rule_context.source))
    function = ""
    found = []
    for index, tokens in enumerate(statements):
        words = [token.string for token in tokens]
        if words[0] == "def":
            function = words[1] if len(words) > 1 else ""
        elif words[0] == "for" and "in" in words[2:]:
            found.append((function, words[1], index))
    evidence: tuple[LoopType | None, ...] = rule_context.compiler_facts.loop_types
    reported = [(loop.function, loop.counter) for loop in rule_context.compiler_facts.loop_types]
    if [loop[:2] for loop in found] != reported:
        evidence = (None,) * len(found)

    loops = []
    for (_function, _counter, index), loop in zip(found, evidence, strict=True):
        tokens = statements[index]
        header = tokens[: _header_length(tokens)]
        following = (
            token_span(rule_context, other[0], other[0])[0]
            for other in statements[index + 1 :]
            if other[0].start[1] <= tokens[0].start[1]
        )
        start, body_start = token_span(rule_context, tokens[0], header[-1])
        loops.append(
            Loop(
                header,
                start,
                body_start,
                next(following, len(rule_context.source)),
                tuple(
                    token_span(rule_context, argument[0], argument[-1])
                    for argument in _range_arguments(header)
                    if argument and [token.string for token in argument[:2]] != ["bound", "="]
                ),
                loop,
            )
        )
    return loops


def token_span(
    rule_context: RuleContext, first: tokenize.TokenInfo, last: tokenize.TokenInfo
) -> tuple[int, int]:
    offsets = rule_context.line_offsets
    return offsets[first.start[0] - 1] + first.start[1], offsets[last.end[0] - 1] + last.end[1]


def _header_length(tokens: list[tokenize.TokenInfo]) -> int:
    # A counter's annotation has a colon of its own, before `in`.
    words = [token.string for token in tokens]
    depth = 0
    for index in range(words.index("in"), len(words)):
        if words[index] == ":" and not depth:
            return index + 1
        depth += (words[index] in "([{") - (words[index] in ")]}")
    return len(words)


def _range_arguments(header: list[tokenize.TokenInfo]) -> list[list[tokenize.TokenInfo]]:
    words = [token.string for token in header]
    iterable = words.index("in") + 1
    if words[iterable : iterable + 2] != ["range", "("]:
        return []
    arguments: list[list[tokenize.TokenInfo]] = [[]]
    depth = 0
    for token in header[iterable + 2 :]:
        depth += (token.string in {"(", "["}) - (token.string in {")", "]"})
        if depth < 0:
            break
        if token.string == "," and not depth:
            arguments.append([])
        else:
            arguments[-1].append(token)
    return arguments


def typed_range_loops(rule_context: RuleContext) -> list[Loop]:
    """Return the loops annotated with the compiler's counter type."""
    return [
        loop
        for loop in source_loops(rule_context)
        if loop.evidence is not None
        and loop.arguments
        and [token.string for token in loop.header[2:5]] == [":", loop.evidence.type, "in"]
    ]


class TypedCounters:
    """Where counters stand that have the source compiler's type, and the statements with one."""

    def __init__(self, rule_context: RuleContext) -> None:
        self.annotations: list[tuple[int, int]] = []
        self._counters: list[tuple[int, int]] = []
        self._statements: list[tuple[int, int]] = []
        loops = typed_range_loops(rule_context)
        if not loops:
            return
        self.annotations = [
            token_span(rule_context, loop.header[2], loop.header[3]) for loop in loops
        ]
        for tokens in logical_statement_tokens(rule_context.source):
            counters = [
                (start, end)
                for previous, token in pairwise([tokens[0], *tokens])
                for start, end in [token_span(rule_context, token, token)]
                if previous.string != "."
                and any(
                    loop.counter.string == token.string and loop.body_start <= start < loop.body_end
                    for loop in loops
                )
            ]
            if counters:
                self._counters += counters
                self._statements.append(token_span(rule_context, tokens[0], tokens[-1]))

    def in_span(self, start: int, end: int) -> bool:
        return any(start <= left and right <= end for left, right in self._counters)

    def in_statement(self, start: int, end: int) -> bool:
        """Return whether a span is in a statement that has a counter."""
        return any(left <= start and end <= right for left, right in self._statements)
