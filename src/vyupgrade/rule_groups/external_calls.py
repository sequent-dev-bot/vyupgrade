from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from ..analysis import (
    SourceFacts,
    dynamic_array_element_type,
    infer_expr_type,
    normalize_type,
    unwrap_type,
)
from ..models import Diagnostic, Fix
from ..rule_helpers import innermost_non_overlapping as _innermost_non_overlapping
from ..rule_registry import Rule, RuleContext, crossing
from ..source import (
    TextEdit,
    apply_edits,
    code_identifiers,
    find_matching,
    line_number,
    logical_statement_tokens,
    lone_cr_as_lf,
    span_is_code,
)
from .compiler_calls import discard_assignment_name, proven_call_keywords
from .external_call_helpers import external_call_matches, interface_cast_call_matches


def ignored_external_call_results(
    rule_context: RuleContext,
) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    facts = rule_context.facts
    taken_names = code_identifiers(source)
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    offsets = rule_context.line_offsets
    cast_method_opens = _cast_method_opens(source, facts)
    for statement in logical_statement_tokens(lone_cr_as_lf(source)):
        first = statement[0]
        if first.string != "staticcall" or len(statement) < 2:
            continue
        line, column = first.start
        start = offsets[line - 1] + column
        receiver_line, column = statement[1].start
        receiver = offsets[receiver_line - 1] + column
        last_line, column = statement[-1].end
        end = offsets[last_line - 1] + column
        if external_call_expression_end(source, receiver, cast_method_opens.get(receiver)) != end:
            continue
        expression = source[start:end]
        typ = infer_expr_type(expression, facts.vars_at_line(line), facts)
        if typ is None:
            continue
        name = discard_assignment_name(line, taken_names)
        prefix = f"{name}: {unwrap_type(typ)} = "
        edits.append(TextEdit(start, start, prefix))
        fixes.append(
            Fix(
                "VY057",
                line,
                "assigned ignored external call result",
                expression,
                prefix + expression,
            )
        )
    return apply_edits(source, edits), fixes, []


def _call_keywords(
    context: RuleContext, *, include_wrapped: bool = False
) -> Iterator[tuple[int, int, str, int | None]]:
    offsets = context.line_offsets
    source = context.source
    for statement in logical_statement_tokens(source):
        for index, token in enumerate(statement[:-1]):
            if token.string not in {"extcall", "staticcall"}:
                continue
            if index and statement[index - 1].string == ".":
                continue
            row, column = token.start
            keyword = offsets[row - 1] + column
            receiver_row, receiver_column = statement[index + 1].start
            receiver = offsets[receiver_row - 1] + receiver_column
            yield keyword, receiver, token.string, None
            if not include_wrapped or source[receiver] != "(":
                continue

            starts = [offsets[row - 1] + column for row, column in (t.start for t in statement)]
            close = find_matching(source, receiver)
            if close not in starts:
                continue
            left, right = index + 1, starts.index(close)
            while left + 1 < right and find_matching(source, starts[left]) == starts[right]:
                left += 1
                right -= 1
                yield keyword, starts[left], token.string, starts[right]


def _cast_method_opens(source: str, facts: SourceFacts) -> dict[int, int]:
    return {
        start: end - 1
        for start, end, _, _, _ in interface_cast_call_matches(source, facts.interfaces)
    }


def external_call_expression_end(
    source: str, start: int, cast_method_open: int | None = None
) -> int | None:
    if cast_method_open is not None:
        close = find_matching(source, cast_method_open)
        return None if close is None else close + 1

    if source[start] == "(":
        target_close = find_matching(source, start)
        if target_close is not None:
            chained_end = _chained_call_end(source, target_close)
            if chained_end is not None:
                return chained_end

    cast_match = re.match(r"[A-Za-z_][A-Za-z0-9_]*\s*\(", source[start:])
    if cast_match is not None:
        target_open = start + cast_match.end() - 1
        target_close = find_matching(source, target_open)
        if target_close is not None:
            chained_end = _chained_call_end(source, target_close)
            if chained_end is not None:
                return chained_end

    call_match = re.match(r"self\.[A-Za-z_][A-Za-z0-9_]*\s*\(", source[start:])
    if call_match is not None:
        target_open = start + call_match.end() - 1
        target_close = find_matching(source, target_open)
        if target_close is not None:
            chained_end = _chained_call_end(source, target_close)
            if chained_end is not None:
                return chained_end

    open_index = source.find("(", start)
    if open_index == -1:
        return None
    close = find_matching(source, open_index)
    return None if close is None else close + 1


def _chained_call_end(source: str, target_close: int) -> int | None:
    method_match = re.match(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", source[target_close + 1 :])
    if method_match is None:
        return None
    method_open = target_close + 1 + method_match.end() - 1
    method_close = find_matching(source, method_open)
    return None if method_close is None else method_close + 1


def _external_call_keywords(
    rule_context: RuleContext,
    owned_functions: set[str],
) -> tuple[str, list[Fix], list[Diagnostic]]:
    current = rule_context.source
    all_fixes: list[Fix] = []
    diagnostics: list[Diagnostic] = []
    for _ in range(3):
        current_context = rule_context.with_source(current)
        current, fixes, diagnostics = _external_call_keywords_once(current_context, owned_functions)
        all_fixes.extend(fixes)
        if not fixes:
            break
    return current, all_fixes, diagnostics


def _claimed_rows(facts: SourceFacts, names: set[str]) -> set[int]:
    return {
        row
        for start, name in facts.function_names.items()
        if name in names
        for row in range(start, facts.function_ends.get(start, start) + 1)
    }


def _conditional_receiver_type(
    target: str, variables: dict[str, str], facts: SourceFacts
) -> str | None:
    if "if" not in target:
        return None
    try:
        expr = ast.parse(target, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(expr, ast.IfExp):
        left = infer_expr_type(ast.get_source_segment(target, expr.body) or "", variables, facts)
        right = infer_expr_type(ast.get_source_segment(target, expr.orelse) or "", variables, facts)
        if left == right:
            return left
    return None


def _external_call_keywords_once(
    rule_context: RuleContext,
    owned_functions: set[str],
) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    facts = rule_context.facts
    fixes: list[Fix] = []
    unknown: dict[int, Diagnostic] = {}
    resolved: set[int] = set()
    protected_lines = _claimed_rows(facts, owned_functions)
    text = lone_cr_as_lf(source)
    edits: list[TextEdit] = []
    mask = rule_context.code_mask
    keywords = {
        (receiver, close): (start, word)
        for start, receiver, word, close in _call_keywords(rule_context, include_wrapped=True)
    }
    for start, end, target, method, cast_type in external_call_matches(source, facts):
        if not span_is_code(mask, start, min(start + 1, len(source))):
            continue
        if target == "self":
            continue
        row = line_number(text, start)
        if row in protected_lines or end in resolved:
            continue
        vars_for_line = facts.vars_at_line(row)
        target_type = (
            cast_type
            or infer_expr_type(target, vars_for_line, facts, preserve_shape=True)
            or _conditional_receiver_type(target, vars_for_line, facts)
        )
        if method in {"append", "pop"} and dynamic_array_element_type(target_type) is not None:
            resolved.add(end)
            unknown.pop(end, None)
            continue
        mutability = facts.interfaces.get(normalize_type(target_type or ""), {}).get(method)
        if mutability is None:
            if rule_context.is_enabled("VYD003"):
                unknown.setdefault(
                    end,
                    Diagnostic(
                        "VYD003",
                        row,
                        f"cannot infer mutability for external call {target}.{method}",
                    ),
                )
            continue
        resolved.add(end)
        unknown.pop(end, None)
        keyword = "staticcall" if mutability in {"view", "pure"} else "extcall"
        rule = "VY041" if keyword == "staticcall" else "VY040"
        if not rule_context.is_enabled(rule):
            continue
        existing = keywords.get((start, None))
        if existing is None and keywords:
            existing = keywords.get((start, find_matching(source, end - 1)))
        if existing is not None:
            keyword_start, existing_keyword = existing
            if existing_keyword == keyword:
                continue
            edits.append(TextEdit(keyword_start, keyword_start + len(existing_keyword), keyword))
            fixes.append(
                Fix(
                    rule,
                    row,
                    f"changed external call keyword to {keyword}",
                    existing_keyword,
                    keyword,
                )
            )
            continue
        edits.append(TextEdit(start, start, keyword + " "))
        fixes.append(
            Fix(
                rule,
                row,
                f"added {keyword} to {mutability} external call",
                source[start:end].rstrip(),
                keyword + " " + source[start:end].rstrip(),
            )
        )

    selected_edits, selected_fixes = _innermost_non_overlapping(edits, fixes)
    return apply_edits(source, selected_edits), selected_fixes, list(unknown.values())


def _external_call_subscripts(
    rule_context: RuleContext, owned_functions: set[str]
) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    protected_lines = _claimed_rows(rule_context.facts, owned_functions)
    text = lone_cr_as_lf(source)
    cast_method_opens = _cast_method_opens(source, rule_context.facts)
    for start, receiver, _, _ in _call_keywords(rule_context):
        row = line_number(text, start)
        if row in protected_lines:
            continue
        expression_end = external_call_expression_end(source, receiver, cast_method_opens.get(receiver))
        if expression_end is None:
            continue
        if expression_end >= len(source) or source[expression_end] not in "[.":
            continue
        before = source[start:expression_end]
        after = f"({before})"
        edits.extend(
            (
                TextEdit(start, start, "("),
                TextEdit(expression_end, expression_end, ")"),
            )
        )
        fixes.append(
            Fix(
                "VY042",
                row,
                "parenthesized external call before subscript",
                before,
                after,
            )
        )
    return apply_edits(source, edits), fixes, []


def _external_call_syntax(context: RuleContext) -> tuple[str, list[Fix], list[Diagnostic]]:
    keywords = context.any_enabled({"VY040", "VY041", "VYD003"})
    proven = proven_call_keywords(context) if keywords else None
    source, fixes, owned_functions = proven if proven is not None else (context.source, [], set())
    diagnostics: list[Diagnostic] = []
    if keywords:
        source, first_fixes, _ = _external_call_keywords(
            context.with_source(source), owned_functions
        )
        fixes.extend(first_fixes)
    if context.is_enabled("VY042"):
        source, subscript_fixes, _ = _external_call_subscripts(
            context.with_source(source), owned_functions
        )
        fixes.extend(subscript_fixes)
    if keywords:
        source, more_fixes, diagnostics = _external_call_keywords(
            context.with_source(source), owned_functions
        )
        fixes.extend(more_fixes)
    return source, fixes, diagnostics


RULES = (
    Rule(
        "external_call_syntax",
        runner=_external_call_syntax,
        changes=(
            crossing("VY040", (0, 4, 0)),
            crossing("VY041", (0, 4, 0)),
            crossing("VY042", (0, 4, 0)),
            crossing("VYD003", (0, 4, 0)),
        ),
    ),
    Rule(
        "ignored_external_call_results",
        runner=ignored_external_call_results,
        changes=(crossing("VY057", (0, 4, 0)),),
    ),
)
