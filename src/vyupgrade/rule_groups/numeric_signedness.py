from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Iterator
from copy import deepcopy

from ..analysis import (
    SourceFacts,
    dynamic_array_element_type,
    infer_expr_type,
    indexed_key_type,
    normalize_type,
    parse_source_facts,
)
from ..constant_evaluation import (
    constant_definitions,
    eval_integer_binary,
    eval_integer_constant_expr,
    integer_constant_values,
)
from ..models import Diagnostic, Fix
from ..rule_helpers import (
    innermost_non_overlapping as _innermost_non_overlapping,
    lhs_assigned_type as _lhs_assigned_type,
    lhs_declared_type as _lhs_declared_type,
)
from ..rule_registry import Rule, RuleContext, crossing
from ..source import (
    TextEdit,
    apply_edits,
    code_mask,
    find_matching,
    find_matching_open,
    index_spans,
    inside_spans,
    line_number,
    line_offsets,
    line_starts_in_code,
    split_top_level_arg_spans,
    split_top_level_args,
    span_is_code,
)
from .numeric_casts import inside_convert_call
from .numeric_types import (
    is_signed_integer_type as _is_signed_integer_type,
    is_unsigned_integer_type as _is_unsigned_integer_type,
)


def _mixed_signed_unsigned_arithmetic(
    rule_context: RuleContext,
) -> tuple[str, list[Fix], list[Diagnostic]]:
    source = rule_context.source
    facts = rule_context.facts
    constant_values = integer_constant_values(source, rule_context.compiler_facts.ast)
    mask = rule_context.code_mask
    code = _code_text(source, mask)
    indexes = index_spans(source)
    fixes: list[Fix] = []
    edits: list[TextEdit] = []
    offset = 0
    for raw_line in source.splitlines(keepends=True):
        if not line_starts_in_code(source, mask, offset):
            offset += len(raw_line)
            continue
        code_line = code[offset : offset + len(raw_line)].rstrip()
        if not code_line.startswith((" ", "\t")) or not (
            re.search(r"[-+*/%<>]=?|==|!=", code_line)
            or re.search(r":\s*[^=]+=", code_line)
            or re.search(r"\b(?:self\.)?[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^=]+\])?\s*=", code_line)
            or re.search(r"\b(?:self\.)?[A-Za-z_][A-Za-z0-9_]*\s*\(", code_line)
            or "[" in code_line
        ):
            offset += len(raw_line)
            continue
        line_no = line_number(source, offset)
        vars_for_line = facts.vars_at_line(line_no)
        rhs_offset = facts.assignment_rhs_columns.get(line_no, 0)
        lhs_type = None
        if rhs_offset:
            lhs_type = (
                _lhs_declared_type(code_line)
                or _lhs_assigned_type(code_line, vars_for_line)
                or _lhs_assigned_expr_type(code_line, vars_for_line, facts)
            )
        rhs_start = offset + rhs_offset
        rhs = code_line[rhs_offset:]
        signed_max_assignment = re.fullmatch(
            r"(?P<prefix>\s*)max_value\s*\(\s*(?P<type>int\d+)\s*\)(?P<suffix>\s*)", rhs
        )
        if signed_max_assignment is not None and _is_unsigned_integer_type(lhs_type):
            replacement = (
                f"{signed_max_assignment.group('prefix')}"
                f"convert(max_value({signed_max_assignment.group('type')}), "
                f"{normalize_type(lhs_type or 'uint256')})"
                f"{signed_max_assignment.group('suffix')}"
            )
            edits.append(TextEdit(rhs_start, rhs_start + len(rhs), replacement))
            fixes.append(
                Fix(
                    "VY052",
                    line_no,
                    "converted signed max_value assigned to unsigned integer",
                    rhs,
                    replacement,
                )
            )
            offset += len(raw_line)
            continue
        negative_assignment = re.fullmatch(
            r"(?P<prefix>\s*)\(?\s*-\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\)?(?P<suffix>\s*)", rhs
        )
        if negative_assignment is not None and _is_unsigned_integer_type(lhs_type):
            name = negative_assignment.group("name")
            if _is_signed_integer_type(vars_for_line.get(name)):
                replacement = f"{negative_assignment.group('prefix')}convert(-{name}, {normalize_type(lhs_type or 'uint256')}){negative_assignment.group('suffix')}"
                edits.append(TextEdit(rhs_start, rhs_start + len(rhs), replacement))
                fixes.append(
                    Fix(
                        "VY052",
                        line_no,
                        "converted signed negation assigned to unsigned integer",
                        rhs,
                        replacement,
                    )
                )
                offset += len(raw_line)
                continue
        loop_vars = facts.loop_vars_at_line(line_no)
        signed_names = sorted(
            (
                name
                for name, type_name in vars_for_line.items()
                if _is_signed_integer_type(type_name)
                and (name in facts.global_vars or name in loop_vars)
            ),
            key=len,
            reverse=True,
        )
        for name in signed_names:
            for match in re.finditer(rf"\b{re.escape(name)}\b", rhs):
                start = rhs_start + match.start()
                end = start + len(name)
                comparison_target = _unsigned_comparison_target_type_at(
                    source, start, name, vars_for_line, facts
                )
                if (
                    _inside_attribute_access(source, start, end)
                    or _inside_dict_key(source, start, end)
                    or inside_convert_call(source, start)
                    or inside_spans(start, indexes)
                    or _inside_loop_declaration(source, start, end)
                    or _inside_range_header(source, start)
                    # VY111 preserves the signed amount expression, including its
                    # checked arithmetic and conversions, before choosing direction.
                    or _inside_shift_amount(source, start)
                    or _inside_type_subscript(source, start)
                    or (
                        name in constant_values
                        and comparison_target is not None
                        and not _integer_value_fits_type(
                            constant_values[name], comparison_target
                        )
                    )
                    or _signed_comparison_target_type_at(source, start, name, vars_for_line)
                    is not None
                    or _signed_internal_call_arg_target_type(source, start, name, facts) is not None
                    or _signed_external_call_arg_target_type(
                        source, start, name, facts, vars_for_line
                    )
                    is not None
                    or (
                        comparison_target is None
                        and not _signed_name_has_unsigned_context(
                            rhs, match.start(), name, lhs_type, vars_for_line, facts
                        )
                    )
                ):
                    continue
                replacement = f"convert({name}, {comparison_target or 'uint256'})"
                edits.append(TextEdit(start, end, replacement))
                fixes.append(
                    Fix(
                        "VY052",
                        line_no,
                        "converted signed integer constant in uint256 arithmetic",
                        name,
                        replacement,
                    )
                )
        unsigned_loop_names = sorted(
            (
                name
                for name in loop_vars
                if _is_unsigned_integer_type(vars_for_line.get(name))
            ),
            key=len,
            reverse=True,
        )
        for name in unsigned_loop_names:
            for match in re.finditer(rf"\b{re.escape(name)}\b", rhs):
                start = rhs_start + match.start()
                end = start + len(name)
                subscript_target = _signed_subscript_key_target_type(
                    code, start, name, vars_for_line, facts
                )
                if (
                    _inside_attribute_access(source, start, end)
                    or _inside_dict_key(source, start, end)
                    or (inside_spans(start, indexes) and subscript_target is None)
                    or inside_convert_call(source, start)
                    or _inside_loop_declaration(source, start, end)
                    or _inside_range_header(source, start)
                    or _unsigned_external_call_arg_context(source, start, name, facts, vars_for_line)
                ):
                    continue
                loop_type = normalize_type(vars_for_line.get(name) or "")
                local_expr = _local_expression(source, start)
                comparison_expr = _comparison_expression_at(source, start)
                comparison_peer = _comparison_peer(comparison_expr, name)
                if (
                    comparison_peer in constant_values
                    and comparison_peer in facts.global_vars
                    and _is_signed_integer_type(vars_for_line.get(comparison_peer))
                    and _integer_value_fits_type(
                        constant_values[comparison_peer], loop_type
                    )
                ):
                    # The signed-name pass casts this constant to the loop
                    # variable's unsigned type. Avoid casting both operands in
                    # opposite directions.
                    continue
                unsigned_comparison_target = _unsigned_comparison_target_type_at(
                    source, start, name, vars_for_line, facts
                )
                if unsigned_comparison_target == loop_type:
                    unsigned_comparison_target = None
                arithmetic_target = (
                    None
                    if comparison_peer is not None
                    else _unsigned_name_signed_arithmetic_target_type(
                        local_expr, name, lhs_type, vars_for_line, facts
                    )
                )
                target_type = (
                    _signed_comparison_target_type(
                        comparison_expr, name, vars_for_line
                    )
                    or _signed_comparison_target_type_at(
                        source, start, name, vars_for_line
                    )
                    or unsigned_comparison_target
                    or arithmetic_target
                    or _signed_internal_call_arg_target_type(source, start, name, facts)
                    or _signed_external_call_arg_target_type(
                        source, start, name, facts, vars_for_line
                    )
                    or subscript_target
                )
                if target_type is None:
                    continue
                literal = _signed_division_unsigned_constant_literal(
                    _local_expression(source, start), name, target_type, constant_values
                )
                replacement = literal or f"convert({name}, {target_type})"
                edits.append(TextEdit(start, end, replacement))
                fixes.append(
                    Fix(
                        "VY052",
                        line_no,
                        "converted unsigned loop variable in signed comparison",
                        name,
                        replacement,
                    )
                )
        unsigned_constant_names = sorted(
            (
                name
                for name, type_name in vars_for_line.items()
                if _is_unsigned_integer_type(type_name) and name in facts.global_vars
            ),
            key=len,
            reverse=True,
        )
        for name in unsigned_constant_names:
            for match in re.finditer(rf"\b{re.escape(name)}\b", rhs):
                start = rhs_start + match.start()
                end = start + len(name)
                call_target = _signed_external_call_arg_target_type(
                    source, start, name, facts, vars_for_line
                )
                if (
                    _inside_attribute_access(source, start, end)
                    or _inside_dict_key(source, start, end)
                    or inside_convert_call(source, start)
                    or _inside_any_convert_call(source, start)
                    or inside_spans(start, indexes)
                    or _inside_loop_declaration(source, start, end)
                    or _inside_range_header(source, start)
                    or _inside_type_subscript(source, start)
                    or (_is_unsigned_integer_type(lhs_type) and call_target is None)
                    or (_unsigned_internal_call_arg_context(source, start, facts) and call_target is None)
                    or (
                        _unsigned_external_call_arg_context(source, start, name, facts, vars_for_line)
                        and call_target is None
                    )
                ):
                    continue
                local_expr = _local_expression(source, start)
                comparison_expr = _comparison_expression_at(source, start)
                comparison_target = _signed_comparison_target_type_at(
                    source, start, name, vars_for_line
                )
                arithmetic_target = (
                    None
                    if _comparison_peer(comparison_expr, name) is not None
                    else _unsigned_name_signed_arithmetic_target_type(
                        local_expr, name, lhs_type, vars_for_line, facts
                    )
                )
                division_target = _unsigned_name_signed_division_target_type(
                    local_expr, name, vars_for_line, facts
                )
                target_type = comparison_target or call_target or arithmetic_target or division_target
                if target_type is None:
                    continue
                literal = _signed_division_unsigned_constant_literal(
                    local_expr, name, target_type, constant_values
                )
                if literal is None and division_target is not None:
                    continue
                replacement = literal or f"convert({name}, {target_type})"
                edits.append(TextEdit(start, end, replacement))
                fixes.append(
                    Fix(
                        "VY052",
                        line_no,
                        "converted unsigned integer constant in signed division",
                        name,
                        replacement,
                    )
                )
        offset += len(raw_line)
    for match in re.finditer(r"\bconvert\s*\(", source):
        close = find_matching(source, match.end() - 1)
        if close is None or inside_spans(match.start(), indexes):
            continue
        inner_indexes = [span for span in indexes if match.end() < span[0] < close]
        arg_spans = split_top_level_arg_spans(code[match.end() : close])
        if arg_spans is None or len(arg_spans) != 2:
            continue
        expr_start, _expr_end, expr = arg_spans[0]
        _target_start, _target_end, target_type = arg_spans[1]
        if not _is_signed_integer_type(target_type):
            continue
        line_no = line_number(source, match.start())
        vars_for_line = facts.vars_at_line(line_no)
        mixed_edits, mixed_fixes = _signed_convert_mixed_integer_casts(
            source,
            expr,
            match.start(),
            close + 1,
            match.end() + expr_start,
            target_type,
            line_no,
            vars_for_line,
            facts,
            inner_indexes,
        )
        edits.extend(mixed_edits)
        fixes.extend(mixed_fixes)
        unsafe_edits, unsafe_fixes = _signed_convert_unsafe_literal_casts(
            source,
            expr,
            match.start(),
            close + 1,
            match.end() + expr_start,
            target_type,
            line_no,
            vars_for_line,
            facts,
            inner_indexes,
        )
        edits.extend(unsafe_edits)
        fixes.extend(unsafe_fixes)
        if not _has_unsigned_context(expr, vars_for_line):
            continue
        absolute_expr_start = match.end() + expr_start
        for name, type_name in sorted(
            vars_for_line.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if not (_is_signed_integer_type(type_name) and name in facts.global_vars):
                continue
            for name_match in re.finditer(rf"\b{re.escape(name)}\b", expr):
                start = absolute_expr_start + name_match.start()
                end = absolute_expr_start + name_match.end()
                if (
                    _inside_attribute_access(source, start, end)
                    or _inside_nested_convert_call(source, start, match.end() - 1)
                    or inside_spans(start, inner_indexes)
                    or _inside_type_subscript(source, start)
                ):
                    continue
                replacement = f"convert({name}, uint256)"
                edits.append(TextEdit(start, end, replacement))
                fixes.append(
                    Fix(
                        "VY052",
                        line_no,
                        "converted signed integer constant inside uint arithmetic before signed cast",
                        name,
                        replacement,
                    )
                )
    max_value_edits, max_value_fixes = _max_value_comparison_casts(source, facts, mask)
    edits.extend(max_value_edits)
    fixes.extend(max_value_fixes)
    bitwise_max_value_edits, bitwise_max_value_fixes = _max_value_bitwise_casts(
        source, facts, mask
    )
    edits.extend(bitwise_max_value_edits)
    fixes.extend(bitwise_max_value_fixes)
    narrow_comparison_edits, narrow_comparison_fixes = (
        _narrow_unsigned_comparison_arithmetic_casts(source, facts, mask, indexes)
    )
    edits.extend(narrow_comparison_edits)
    fixes.extend(narrow_comparison_fixes)
    index_edits, index_fixes, diagnostics = _index_operand_casts(
        source, code, indexes, constant_values, aggressive=rule_context.config.aggressive
    )
    edits.extend(index_edits)
    fixes.extend(index_fixes)
    selected_edits, selected_fixes = _innermost_non_overlapping(edits, fixes)
    current = apply_edits(source, selected_edits)
    cleanup_edits, cleanup_fixes = _signed_loop_comparison_convert_cleanup(
        current, parse_source_facts(current), code_mask(current)
    )
    current = apply_edits(current, cleanup_edits)
    return_edits, return_fixes = _signed_return_unsigned_unsafe_shift_casts(
        current, parse_source_facts(current), code_mask(current)
    )
    return (
        apply_edits(current, return_edits),
        selected_fixes + cleanup_fixes + return_fixes,
        diagnostics,
    )


def _max_value_comparison_casts(
    source: str, facts: SourceFacts, mask: list[bool]
) -> tuple[list[TextEdit], list[Fix]]:
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    comparison_re = re.compile(
        r"(?P<left>len\s*\([^()\n]*\)|(?:self\.)?[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])?(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
        r"(?P<space_left>\s*)(?P<op>==|!=|<=|>=|<|>)(?P<space_right>\s*)"
        r"(?P<right>max_value\s*\(\s*(?P<type>u?int\d+)\s*\))"
    )
    for match in comparison_re.finditer(source):
        if not span_is_code(mask, match.start(), match.end()):
            continue
        vars_for_line = facts.vars_at_line(line_number(source, match.start()))
        left_type = normalize_type(infer_expr_type(match.group("left"), vars_for_line, facts) or "")
        right_type = normalize_type(match.group("type"))
        if not (
            _is_unsigned_integer_type(left_type)
            and (_is_unsigned_integer_type(right_type) or _is_signed_integer_type(right_type))
            and left_type != right_type
        ):
            continue
        before = match.group("right")
        after = f"convert({before}, {left_type})"
        edits.append(TextEdit(match.start("right"), match.end("right"), after))
        fixes.append(
            Fix(
                "VY052",
                line_number(source, match.start("right")),
                "converted max_value comparison to unsigned peer type",
                before,
                after,
            )
        )
    return edits, fixes


def _max_value_bitwise_casts(
    source: str, facts: SourceFacts, mask: list[bool]
) -> tuple[list[TextEdit], list[Fix]]:
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    uint_type = (
        r"uint(?:8|16|24|32|40|48|56|64|72|80|88|96|104|112|120|128|136|144|152|160|"
        r"168|176|184|192|200|208|216|224|232|240|248|256)?"
    )
    value = (
        r"convert\s*\([^()\n]+,\s*uint(?:8|16|24|32|40|48|56|64|72|80|88|96|104|112|"
        r"120|128|136|144|152|160|168|176|184|192|200|208|216|224|232|240|248|256)?\s*\)"
        r"|(?:self\.)?[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])?(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    )
    max_value = rf"max_value\s*\(\s*(?P<max_type>{uint_type})\s*\)"
    patterns = (
        re.compile(
            rf"(?P<peer>{value})(?P<space_left>\s*)(?P<op>[&|^])(?P<space_right>\s*)"
            rf"(?P<max>{max_value})"
        ),
        re.compile(
            rf"(?P<max>{max_value})(?P<space_left>\s*)(?P<op>[&|^])(?P<space_right>\s*)"
            rf"(?P<peer>{value})"
        ),
    )
    for pattern in patterns:
        for match in pattern.finditer(source):
            if not span_is_code(mask, match.start(), match.end()):
                continue
            vars_for_line = facts.vars_at_line(line_number(source, match.start()))
            peer_type = normalize_type(infer_expr_type(match.group("peer"), vars_for_line, facts) or "")
            max_type = normalize_type(match.group("max_type"))
            if not (_is_unsigned_integer_type(peer_type) and peer_type != max_type):
                continue
            before = match.group("max")
            after = f"convert({before}, {peer_type})"
            edits.append(TextEdit(match.start("max"), match.end("max"), after))
            fixes.append(
                Fix(
                    "VY052",
                    line_number(source, match.start("max")),
                    "converted max_value bitwise operand to unsigned peer type",
                    before,
                    after,
                )
            )
    return edits, fixes


def _signed_loop_comparison_convert_cleanup(
    source: str, facts: SourceFacts, mask: list[bool]
) -> tuple[list[TextEdit], list[Fix]]:
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    for match in re.finditer(r"\bconvert\s*\(", source):
        if not span_is_code(mask, match.start(), match.end()):
            continue
        close = find_matching(source, match.end() - 1)
        if close is None:
            continue
        args = split_top_level_arg_spans(source[match.end() : close])
        if args is None or len(args) != 2:
            continue
        _name_start, _name_end, name = args[0]
        _target_start, _target_end, target_type = args[1]
        name = name.strip()
        if (
            target_type.strip() != "uint256"
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
            or not span_is_code(mask, match.start(), close + 1)
        ):
            continue
        line_no = line_number(source, match.start())
        if name not in facts.loop_vars_at_line(line_no):
            continue
        vars_for_line = facts.vars_at_line(line_no)
        loop_type = vars_for_line.get(name)
        if not _is_signed_integer_type(loop_type):
            continue
        converted = source[match.start() : close + 1]
        peer = _comparison_peer_for_expression(_comparison_expression_at(source, match.start()), converted)
        if peer is None or not _expression_is_signed_integer(peer, vars_for_line, facts):
            continue
        edits.append(TextEdit(match.start(), close + 1, name))
        fixes.append(
            Fix(
                "VY052",
                line_no,
                "removed unsigned cast from signed loop comparison",
                converted,
                name,
            )
        )
    return edits, fixes


def _comparison_peer_for_expression(expr: str, target: str) -> str | None:
    expr = expr.strip().removesuffix(":").strip()
    expr = re.sub(r"^(?:if|elif|assert|return)\s+", "", expr)
    for separator in (" and ", " or "):
        if separator in expr:
            for part in expr.split(separator):
                if target in part:
                    peer = _comparison_peer_for_expression(part, target)
                    if peer is not None:
                        return peer
    match = re.match(r"(.+?)\s*(==|!=|<=|>=|<|>)\s*(.+)\Z", expr)
    if match is None:
        return None
    left, _op, right = (part.strip() for part in match.groups())
    if left == target:
        return right
    if right == target:
        return left
    return None


def _expression_is_signed_integer(
    expr: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> bool:
    inferred = infer_expr_type(expr, vars_for_line, facts)
    if _is_signed_integer_type(inferred):
        return True
    return bool(re.search(r"\bconvert\s*\([^,\n]+,\s*int\d*\s*\)", expr))


def _narrow_unsigned_comparison_arithmetic_casts(
    source: str, facts: SourceFacts, mask: list[bool], indexes: list[tuple[int, int]]
) -> tuple[list[TextEdit], list[Fix]]:
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    offset = 0
    for raw_line in source.splitlines(keepends=True):
        line = raw_line.rstrip("\n")
        code_line = line.split("#", 1)[0]
        match = re.match(r"(?P<prefix>\s*(?:if|elif|assert|return)\s+)(?P<expr>.+?)(?P<suffix>:\s*)?$", code_line)
        if match is None or not any(op in match.group("expr") for op in (">=", "<=", ">", "<", "==", "!=")):
            offset += len(raw_line)
            continue
        comparison = re.match(r"(?P<left>.+?)\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<right>.+)\Z", match.group("expr").strip())
        if comparison is None:
            offset += len(raw_line)
            continue
        line_no = line_number(source, offset)
        vars_for_line = facts.vars_at_line(line_no)
        left = comparison.group("left").strip()
        right = comparison.group("right").strip().removesuffix(":").strip()
        left_type = normalize_type(infer_expr_type(left, vars_for_line, facts) or "")
        right_type = normalize_type(infer_expr_type(right, vars_for_line, facts) or "")
        if _is_unsigned_integer_type(left_type) and not _is_unsigned_integer_type(right_type):
            target_expr = right
            target_start = offset + code_line.find(right)
            target_type = left_type
        elif _is_unsigned_integer_type(right_type) and not _is_unsigned_integer_type(left_type):
            target_expr = left
            target_start = offset + code_line.find(left)
            target_type = right_type
        else:
            offset += len(raw_line)
            continue
        if not re.search(r"[-+*/%]", target_expr):
            offset += len(raw_line)
            continue
        for name, type_name in sorted(vars_for_line.items(), key=lambda item: len(item[0]), reverse=True):
            if not _is_narrow_unsigned_integer_type(type_name):
                continue
            for name_match in re.finditer(rf"\b{re.escape(name)}\b", target_expr):
                start = target_start + name_match.start()
                end = target_start + name_match.end()
                if (
                    inside_convert_call(source, start)
                    or inside_spans(start, indexes)
                    or not span_is_code(mask, start, end)
                ):
                    continue
                replacement = f"convert({name}, {target_type})"
                edits.append(TextEdit(start, end, replacement))
                fixes.append(
                    Fix(
                        "VY052",
                        line_no,
                        "converted narrow unsigned comparison operand to peer type",
                        name,
                        replacement,
                    )
                )
        offset += len(raw_line)
    return edits, fixes


def _index_operand_casts(
    source: str,
    code: str,
    indexes: list[tuple[int, int]],
    constant_values: dict[str, int],
    *,
    aggressive: bool,
) -> tuple[list[TextEdit], list[Fix], list[Diagnostic]]:
    """Cast signed constants to ``uint256`` where an index needs or already has unsigned operands.

    An array index may have any integer type; a mapping key has the mapping's.
    """
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    diagnostics: list[Diagnostic] = []
    facts = parse_source_facts(source, plain_types=True)
    for start, end in indexes:
        index = _parse_index(source, start, end)
        if index is None or _subscripts_type(code, start - 1, facts):
            continue
        line_no = line_number(source, start)
        vars_for_line = facts.vars_at_line(line_no)
        counters = facts.loop_vars_at_line(line_no)
        key_type = _mapping_key_type(code, start - 1, vars_for_line, facts)
        key_operands = [] if key_type is None else list(_operands(index))
        casts: dict[ast.expr, None] = {}
        for expressions, required_type in _typed_groups(index, key_type, vars_for_line, facts):
            operands = [operand for part in expressions for operand in _operands(part)]
            types = [
                _node_type(operand, vars_for_line, facts)
                for operand in operands
                if not isinstance(operand, ast.Constant)
            ] if required_type is None else [required_type]
            if types and not any(map(_is_unsigned_integer_type, types)):
                continue
            # The target compiler takes only unsigned shift amounts, of a literal too.
            amounts = [
                operand
                for part in expressions
                for amount in _shift_amounts(part)
                for operand in _operands(amount)
            ]
            names = [
                operand
                for operand in operands + amounts
                if isinstance(operand, ast.Name)
                and _is_signed_integer_type(vars_for_line.get(operand.id))
                and (
                    operand in key_operands
                    if operand.id in counters
                    else _is_constant(operand.id, facts)
                    # Beside an unsigned operand the source compiler took no negative value.
                    and _integer_value_fits_type(constant_values.get(operand.id, 0), "uint256")
                )
            ]
            if names and any(_may_read_own_size(part, vars_for_line, facts) for part in expressions):
                diagnostics.append(
                    Diagnostic(
                        "VY052",
                        line_no,
                        "the index may depend on this contract's own codesize, which changes "
                        "with the compiler; review it and use --aggressive to cast its constants",
                    )
                )
                if not aggressive:
                    continue
            casts |= dict.fromkeys(names)
        for operand in casts:
            name_start, name_end = _node_span(source, start, operand)
            name = source[name_start:name_end]
            replacement = f"convert({name}, uint256)"
            edits.append(TextEdit(name_start, name_end, replacement))
            fixes.append(
                Fix(
                    "VY052",
                    line_no,
                    "converted signed integer inside unsigned index",
                    name,
                    replacement,
                )
            )
    return edits, fixes, diagnostics


def _parse_index(source: str, start: int, end: int) -> ast.expr | None:
    # Python has no external call keywords; blanking them keeps every column.
    text = re.sub(
        r"\b(?:staticcall|extcall)\b", lambda match: " " * len(match[0]), source[start:end]
    )
    try:
        index = ast.parse(f"({text}\n)", mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None
    return _Literals(f"({text}\n)").visit(index)


class _Literals(ast.NodeTransformer):
    """Spell literals so that type inference, which reads expressions as text, knows them."""

    def __init__(self, text: str) -> None:
        self._text = text

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        spelling = ast.get_source_segment(self._text, node) or ""
        if spelling[:2] in {"0x", "0X"}:
            size = len(spelling) // 2 - 1
            type_name = "address" if size == 20 else f"bytes{size}"
            return ast.copy_location(ast.Call(ast.Name("empty"), [ast.Name(type_name)], []), node)
        if isinstance(node.value, str | bytes):
            # It must not look like code.
            node.value = None
        return node


def _node_span(source: str, index_start: int, node: ast.expr) -> tuple[int, int]:
    """Return where a node of the index that ``_parse_index`` read at ``index_start`` stands."""
    text = source[index_start - 1 :]
    offsets = line_offsets(text)

    def offset(row: int, byte_column: int) -> int:
        line_start = offsets[row - 1]
        prefix = text[line_start : line_start + byte_column].encode("utf-8")[:byte_column]
        return index_start - 1 + line_start + len(prefix.decode("utf-8"))

    return offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset)


def _index_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Walk an index, leaving out the indexes inside it, which have their own types."""
    yield node
    for child in _index_children(node):
        yield from _index_nodes(child)


def _index_children(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        if not (isinstance(node, ast.Subscript) and child is node.slice):
            yield child.value if isinstance(child, ast.keyword) else child


_SAME_TYPE_BUILTINS = {"max", "min", "unsafe_add", "unsafe_div", "unsafe_mul", "unsafe_sub"}
_UINT256_BUILTINS = {
    "bitwise_and", "bitwise_not", "bitwise_or", "bitwise_xor",
    "isqrt", "pow_mod256", "uint256_addmod", "uint256_mulmod",
}
# These take their integer arguments as uint256 too, but don't return one.
_UINT256_PARAMETERS = {"blockhash", "ecmul", "ecrecover", "extract32", "slice"}
# Type inference doesn't know these.
_ENVIRONMENT_TYPES = {
    "block.coinbase": "address", "block.gaslimit": "uint256", "msg.gas": "uint256",
    "msg.sender": "address", "self": "address", "tx.gasprice": "uint256", "tx.origin": "address",
}
_ADDRESS_BUILTINS = {
    "create_copy_of", "create_forwarder_to", "create_from_blueprint", "create_minimal_proxy_to",
    "ecrecover",
}
# Compilers before 0.4.0 could fold these to a bare number, which has no type of its own.
_FOLDED_BUILTINS = _SAME_TYPE_BUILTINS | _UINT256_BUILTINS - {"isqrt"} | {
    "abs", "as_wei_value", "ceil", "epsilon", "floor", "keccak256", "len", "max_value",
    "method_id", "min_value", "sha256", "shift", "uint2str",
}


def _same_type_parts(node: ast.expr) -> list[ast.expr]:
    """Return the parts of ``node`` that have its type, or none if it stands for itself."""
    match node:
        case ast.BinOp(op=ast.LShift() | ast.RShift()):
            return [node.left]
        case ast.BinOp():
            return [node.left, node.right]
        case ast.UnaryOp():
            return [node.operand]
        case ast.IfExp():
            return [node.body, node.orelse]
        case ast.Call(func=ast.Name(id="shift")):
            return node.args[:1]
        case ast.Call(func=ast.Name(id=name)) if name in _SAME_TYPE_BUILTINS:
            return node.args
        case ast.Subscript(value=ast.List(elts=items)):
            return items
        case ast.Subscript(value=ast.Subscript() as rows, slice=position):
            return [
                item
                for row in _same_type_parts(rows)
                for item in (
                    row.elts if isinstance(row, ast.List) else [ast.Subscript(row, position)]
                )
            ]
    return []


def _same_type_nodes(node: ast.expr) -> Iterator[ast.expr]:
    yield node
    for part in _same_type_parts(node):
        yield from _same_type_nodes(part)


def _operands(node: ast.expr) -> Iterator[ast.expr]:
    """Yield the operands that share the type of ``node``."""
    return (part for part in _same_type_nodes(node) if not _same_type_parts(part))


def _shift_amounts(node: ast.expr) -> Iterator[ast.expr]:
    """Yield the amounts that operands of ``node`` are shifted by."""
    for part in _same_type_nodes(node):
        if isinstance(part, ast.BinOp) and isinstance(part.op, ast.LShift | ast.RShift):
            yield part.right


def _typed_groups(
    index: ast.expr, key_type: str | None, vars_for_line: dict[str, str], facts: SourceFacts
) -> Iterator[tuple[list[ast.expr], str | None]]:
    """Group the parts of an index that share a type, each group with the type it must have."""
    yield [index], key_type
    for node in _index_nodes(index):
        if isinstance(node, ast.Compare):
            yield [node.left, *node.comparators], None
            continue
        types = _argument_types(node, vars_for_line, facts) if isinstance(node, ast.Call) else {}
        for child in _index_children(node):
            if isinstance(child, ast.expr) and child not in _same_type_parts(node):
                yield [child], types.get(child)


def _node_type(
    node: ast.expr,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
    *,
    preserve_shape: bool = False,
) -> str | None:
    # Type inference reads text. It knows ``empty(T)``, which stands in for a call returning T,
    # and could take a call in an argument for the outer one.
    # It doesn't know a ternary or a literal list either, which have the type of their parts.
    plain = next(_operands(deepcopy(node)))
    for part in ast.walk(plain):
        if isinstance(part, ast.Attribute | ast.Subscript):
            part.value = next(_operands(part.value))
        if not isinstance(part, ast.Call):
            continue
        if result := _call_type(part, vars_for_line, facts):
            part.func, part.args, part.keywords = ast.Name("empty"), [ast.Name(result)], []
        elif isinstance(part.func, ast.Attribute):
            part.args, part.keywords = [], []
    text = ast.unparse(plain)
    type_name = _ENVIRONMENT_TYPES.get(text) or infer_expr_type(
        text, vars_for_line, facts, preserve_shape=preserve_shape
    )
    if type_name is None and isinstance(plain, ast.Attribute):
        receiver_type = _node_type(plain.value, vars_for_line, facts)
        if plain.attr == "address" and receiver_type in facts.interfaces:
            return "address"
        if plain.attr in {"balance", "codesize"} and receiver_type == "address":
            return "uint256"
    return type_name


def _may_read_own_size(
    node: ast.expr, vars_for_line: dict[str, str], facts: SourceFacts
) -> bool:
    """Return whether ``node`` reads the ``codesize`` of an address not known at compile time."""
    variables = {"self"} | {name for name in vars_for_line if not _is_constant(name, facts)}
    return any(
        isinstance(part, ast.Attribute)
        and part.attr == "codesize"
        and _node_type(part.value, vars_for_line, facts) == "address"
        and any(
            isinstance(child, ast.Attribute)
            or (isinstance(child, ast.Name) and child.id in variables)
            for receiver in _operands(part.value)
            for child in ast.walk(receiver)
        )
        for part in ast.walk(node)
    )


def _call_type(
    call: ast.Call, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    """Return what ``call`` returns, where type inference can't tell from its text."""
    match call:
        case ast.Call(func=ast.Name(id=name)) if name in _UINT256_BUILTINS:
            return "uint256"
        case ast.Call(func=ast.Name(id=name)) if name in _ADDRESS_BUILTINS:
            return "address"
        case ast.Call(
            func=ast.Name(id="extract32"), keywords=[ast.keyword(value=output_type)]
        ) | ast.Call(func=ast.Name(id="_abi_decode" | "abi_decode"), args=[_, output_type]):
            return ast.unparse(output_type)
        case ast.Call(func=ast.Name(id=name)) if name in facts.structs | facts.interfaces.keys():
            return name
        case ast.Call(func=ast.Attribute(value=receiver, attr=name)):
            receiver_type = _node_type(receiver, vars_for_line, facts, preserve_shape=True)
            if name == "pop" and (element := dynamic_array_element_type(receiver_type)):
                return element
            return facts.interface_returns.get(receiver_type or "", {}).get(name)
    return None


def _argument_types(
    call: ast.Call, vars_for_line: dict[str, str], facts: SourceFacts
) -> dict[ast.expr, str]:
    """Return the types that the parameters of ``call`` give its arguments, where known."""
    options = {
        option.value: "uint256"
        for option in call.keywords
        if option.arg in {"code_offset", "gas", "value"}
    }
    match call.func:
        case ast.Name(id=name) if name in _UINT256_BUILTINS | _UINT256_PARAMETERS:
            return dict.fromkeys(call.args, "uint256")
        case ast.Name(id=name) if name == "raw_call" or name in _ADDRESS_BUILTINS:
            return options
        case ast.Attribute(value=ast.Name(id="self"), attr=name):
            params = facts.function_params.get(name, {})
        case ast.Attribute(value=ast.Name(id=name)) if name not in vars_for_line:
            # A struct of an imported module, whose fields can have any type.
            return {}
        case ast.Attribute(value=receiver, attr=name):
            interface = _node_type(receiver, vars_for_line, facts)
            params = facts.interface_params.get(interface or "", {}).get(name, {})
        case _:
            return {}
    return dict(zip(call.args, params.values(), strict=False)) | options


def _constant_wrapping_index(
    rule_context: RuleContext,
) -> tuple[str, list[Fix], list[Diagnostic]]:
    """Report arithmetic on constants alone that may wrap in an index.

    Compilers before 0.4.0 read such constants as bare literals and chose the width the
    arithmetic wraps at from their values. In an index only a mapping's key type sets it.
    """
    source = rule_context.source
    facts = parse_source_facts(source, plain_types=True)
    constant_values = integer_constant_values(source, rule_context.compiler_facts.ast)
    code = _code_text(source, rule_context.code_mask)
    definitions: dict[str, ast.expr] = {}
    # Earlier rules may have given the definitions a type.
    for name, text in constant_definitions(rule_context.original_source):
        if definition := _parse_index(text, 0, len(text)):
            definitions[name] = _with_definitions(definition, definitions)
    diagnostics = []
    for start, end in index_spans(source):
        vars_for_line = facts.vars_at_line(line_number(source, start))
        index = _parse_index(source, start, end)
        if index is None or _subscripts_type(code, start - 1, facts):
            continue
        key_type = _mapping_key_type(code, start - 1, vars_for_line, facts)
        key_nodes = [] if key_type is None else list(_same_type_nodes(index))
        for node in _index_nodes(index):
            match node:
                case ast.Call(
                    func=ast.Name(
                        id="unsafe_add" | "unsafe_sub" | "unsafe_mul" | "unsafe_div" as name
                    )
                ) if (
                    node not in key_nodes
                    and not _has_typed_operand(node, vars_for_line, facts, definitions)
                    and _may_wrap(name, node.args, constant_values)
                ):
                    diagnostics.append(
                        Diagnostic(
                            "VYD027",
                            line_number(source, _node_span(source, start, node)[0]),
                            f"{name} on constants alone in an index wraps at a width the "
                            "target compiler may not choose; convert an operand to the intended "
                            "type",
                            "error",
                        )
                    )
    return source, [], diagnostics


def _may_wrap(name: str, arguments: list[ast.expr], constant_values: dict[str, int]) -> bool:
    """Return whether some integer type holds both arguments and not the result."""
    values = [
        eval_integer_constant_expr(ast.unparse(argument), constant_values)
        for argument in arguments
    ]
    if name == "unsafe_div" and len(values) == 2 and values[1] not in {None, -1}:
        return False
    if len(values) != 2 or None in values:
        return True
    operator = {
        "unsafe_add": "Add", "unsafe_sub": "Sub", "unsafe_mul": "Mult", "unsafe_div": "FloorDiv"
    }[name]
    result = eval_integer_binary(operator, *values)
    return result is None or any(
        all(_integer_value_fits_type(value, type_name) for value in values)
        and not _integer_value_fits_type(result, type_name)
        for bits in range(8, 257, 8)
        for type_name in (f"uint{bits}", f"int{bits}")
    )


def _has_typed_operand(
    call: ast.Call,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
    definitions: dict[str, ast.expr],
) -> bool:
    """Return whether anything but literals and constants can set the type of ``call``."""
    variables = {name for name in vars_for_line if not _is_constant(name, facts)}
    return _sets_type(_with_definitions(call, definitions), variables)


def _sets_type(node: ast.AST, variables: set[str]) -> bool:
    match node:
        case ast.Attribute():
            return True
        case ast.Name(id=name):
            return name in variables
        case ast.Call(func=function) if ast.unparse(function) not in _FOLDED_BUILTINS:
            return True
        # Old compilers could fold a builtin only with arguments they could, never a ternary.
        case ast.Call(args=arguments) if not _same_type_parts(node):
            return any(
                isinstance(part, ast.IfExp) or _sets_type(part, variables) for part in arguments
            )
        case ast.Subscript(value=ast.List(elts=items), slice=position) if (
            _sets_type(position, variables) or _stays_list(items, variables)
        ):
            return any(_sets_type(item, variables) for item in items)
        case ast.List(elts=items):
            return all(_sets_type(item, variables) for item in items)
        case ast.Subscript(value=ast.List() | ast.Subscript() as items):
            return _sets_type(items, variables)
        # Only 256-bit integers can be shifted by a variable.
        case ast.BinOp(left=left, right=right):
            parts = [left, right]
        case _:
            parts = _same_type_parts(node) or _index_children(node)
    return any(_sets_type(part, variables) for part in parts)


def _stays_list(items: list[ast.expr], variables: set[str]) -> bool:
    """Return whether old compilers couldn't fold a list of ``items`` to one that has no type.

    They did so before they folded builtins, and only to items that were all of one kind.
    """
    number = (
        ast.Constant, ast.BinOp, ast.UnaryOp, ast.List, ast.Subscript,
        ast.operator, ast.unaryop, ast.expr_context,
    )
    kinds = set()
    for item in items:
        base = item
        while isinstance(base, ast.Subscript):
            base = base.value
        if not isinstance(item, ast.List) and all(
            isinstance(part, number) for part in ast.walk(item)
        ):
            kinds.add(ast.Constant)
        elif isinstance(base, ast.List) or (
            isinstance(base, ast.Name) and base.id not in variables
        ):
            # This could become an item of any kind.
            continue
        else:
            kinds.add(type(item))
    return len(kinds) > 1 or not kinds.isdisjoint({ast.Constant, ast.Name, ast.Attribute})


def _with_definitions(node: ast.expr, definitions: dict[str, ast.expr]) -> ast.expr:
    """Return ``node`` with the constants in it replaced by their definitions."""

    class Definitions(ast.NodeTransformer):
        def visit_Name(self, name: ast.Name) -> ast.expr:
            return definitions.get(name.id, name)

    return Definitions().visit(deepcopy(node))


def _is_constant(name: str, facts: SourceFacts) -> bool:
    return re.search(r"\bconstant\s*\(", facts.global_vars.get(name, "")) is not None


def _code_text(source: str, mask: list[bool]) -> str:
    """Return ``source`` with its strings and comments blanked, every offset unchanged."""
    code = "".join(
        char if is_code or char == "\n" else " " for char, is_code in zip(source, mask, strict=True)
    )
    # The mask counts the prefix of a literal as code.
    for prefix in re.finditer(r"\b(?:[brux]|br|rb)(?=[\"'])", source, re.IGNORECASE):
        code = code[: prefix.start()] + " " * len(prefix[0]) + code[prefix.end() :]
    return code


_BUILTIN_TYPE = r"(?:u?int(?:\d+)?|bool|address|decimal|bytes\d*|Bytes|String|DynArray|HashMap)"


def _subscripts_type(code: str, open_index: int, facts: SourceFacts) -> bool:
    """Return whether the bracket at ``open_index`` holds the bounds of a type."""
    name = _expression_before(code, open_index).split("[", 1)[0].strip("()")
    return (
        name in facts.interfaces.keys() | facts.structs | facts.flags_or_enums
        or re.fullmatch(_BUILTIN_TYPE, name) is not None
    )


def _mapping_key_type(
    code: str, open_index: int, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    """Return the key type if the bracket at ``open_index`` subscripts a mapping."""
    return indexed_key_type(
        infer_expr_type(
            _expression_before(code, open_index), vars_for_line, facts, preserve_shape=True
        )
    )


def _expression_before(code: str, end: int) -> str:
    """Return the name, attribute, call or subscript that ends at ``end``, on one line."""
    start = end
    while part := re.search(
        r"(?:\.?[\s\\]*([A-Za-z_][A-Za-z0-9_]*)|[)\]])[\s\\]*\Z", code[:start]
    ):
        if opener := {")": "(", "]": "["}.get(code[part.start()]):
            opening = find_matching_open(
                code, part.start(), open_char=opener, close_char=code[part.start()]
            )
            if opening is None:
                break
            start = opening
        elif keyword.iskeyword(part[1]):
            break
        else:
            start = part.start()
            if code[start] != ".":
                break
    return re.sub(r"[\s\\]+", "", code[start:end])


def _nonnegative_integer_literal(expr: str) -> bool:
    return re.fullmatch(r"(?:0|[1-9][0-9_]*)", expr) is not None


def _signed_convert_mixed_integer_casts(
    source: str,
    expr: str,
    convert_start: int,
    convert_end: int,
    expr_start: int,
    target_type: str,
    line_no: int,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
    indexes: list[tuple[int, int]],
) -> tuple[list[TextEdit], list[Fix]]:
    if not _expression_has_signed_integer(expr, expr_start, vars_for_line, facts, indexes):
        return [], []
    replacements: list[tuple[int, int, str, str]] = []
    for name, type_name in sorted(vars_for_line.items(), key=lambda item: len(item[0]), reverse=True):
        if not _is_unsigned_integer_type(type_name):
            continue
        for match in re.finditer(rf"\b{re.escape(name)}\b", expr):
            start = expr_start + match.start()
            end = expr_start + match.end()
            if inside_spans(start, indexes) or _inside_nested_convert_call(
                source, start, expr_start - 1
            ) or _unsigned_internal_call_arg_context(
                source, start, facts
            ) or _unsigned_external_call_arg_context(
                source, start, name, facts, vars_for_line
            ):
                continue
            replacement = f"convert({name}, {normalize_type(target_type)})"
            replacements.append((match.start(), match.end(), name, replacement))
    if not replacements:
        return [], []
    new_expr = source[expr_start : expr_start + len(expr)]
    for start, end, _name, replacement in sorted(replacements, reverse=True):
        new_expr = new_expr[:start] + replacement + new_expr[end:]
    outer_replacement = f"({new_expr})" if re.search(r"[-+*/%<>=|&]", new_expr) else new_expr
    fixes = [
        Fix(
            "VY052",
            line_no,
            "converted unsigned operand inside signed integer cast",
            source[convert_start:convert_end],
            outer_replacement,
        )
    ]
    return [TextEdit(convert_start, convert_end, outer_replacement)], fixes


def _signed_convert_unsafe_literal_casts(
    source: str,
    expr: str,
    convert_start: int,
    convert_end: int,
    expr_start: int,
    target_type: str,
    line_no: int,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
    indexes: list[tuple[int, int]],
) -> tuple[list[TextEdit], list[Fix]]:
    if not _is_signed_integer_type(target_type) or _has_signed_index(
        expr, expr_start, vars_for_line, facts, indexes
    ):
        return [], []
    replacements: list[tuple[int, int, str, str]] = []
    for match in re.finditer(r"\bunsafe_(?:add|mul|sub)\s*\(", expr):
        absolute_open = expr_start + match.end() - 1
        if inside_spans(absolute_open, indexes) or _inside_nested_convert_call(
            source, absolute_open, expr_start - 1
        ):
            continue
        absolute_close = find_matching(source, absolute_open)
        if absolute_close is None:
            continue
        relative_close = absolute_close - expr_start
        if relative_close > len(expr):
            continue
        arg_spans = split_top_level_arg_spans(source[absolute_open + 1 : absolute_close])
        if arg_spans is None or len(arg_spans) != 2:
            continue
        args = [(start, end, arg.strip()) for start, end, arg in arg_spans]
        for index, (start, end, arg) in enumerate(args):
            if not _nonnegative_integer_literal(arg):
                continue
            other_arg = args[1 - index][2]
            other_type = infer_expr_type(other_arg, vars_for_line, facts)
            if _is_unsigned_integer_type(other_type):
                continue
            if not _integer_expression_suggests_wide_type(other_arg):
                continue
            replacement = f"convert({arg}, {normalize_type(target_type)})"
            absolute_start = absolute_open + 1 + start
            absolute_end = absolute_open + 1 + end
            replacements.append((absolute_start - expr_start, absolute_end - expr_start, arg, replacement))
    if not replacements:
        return [], []
    new_expr = source[expr_start : expr_start + len(expr)]
    for start, end, _arg, replacement in sorted(replacements, reverse=True):
        new_expr = new_expr[:start] + replacement + new_expr[end:]
    fixes = [
        Fix(
            "VY052",
            line_no,
            "converted unsafe arithmetic literal to enclosing signed type",
            source[convert_start:convert_end],
            new_expr,
        )
    ]
    return [TextEdit(convert_start, convert_end, new_expr)], fixes


def _integer_expression_suggests_wide_type(expr: str) -> bool:
    expr = expr.strip()
    if expr.startswith("convert("):
        return False
    return bool(
        re.search(r"\*\*|[-+*/%]", expr)
        or re.fullmatch(r"(?:self\.)?[A-Za-z_][A-Za-z0-9_.]*(?:\[[^\]\n]+\])*", expr)
    )


def _signed_return_unsigned_unsafe_shift_casts(
    source: str, facts: SourceFacts, mask: list[bool]
) -> tuple[list[TextEdit], list[Fix]]:
    lines = source.splitlines(keepends=True)
    line_offsets: list[int] = []
    offset = 0
    for line in lines:
        line_offsets.append(offset)
        offset += len(line)
    edits: list[TextEdit] = []
    fixes: list[Fix] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.lstrip()
        if not stripped.startswith("return unsafe_mul("):
            index += 1
            continue
        line_no = index + 1
        return_type = normalize_type(facts.return_type_at_line(line_no) or "")
        if not _is_signed_integer_type(return_type):
            index += 1
            continue
        start_line = index
        statement = line
        while statement.rstrip("\n").endswith("\\") and index + 1 < len(lines):
            index += 1
            statement += lines[index]
        statement_end = line_offsets[index] + len(lines[index].rstrip("\n"))
        statement_start = line_offsets[start_line]
        expr_start = statement_start + line.find("return ") + len("return ")
        if not span_is_code(mask, expr_start, expr_start + len("unsafe_mul")):
            index += 1
            continue
        expr = source[expr_start:statement_end]
        if expr.strip().startswith("convert(") or ">>" not in expr:
            index += 1
            continue
        unsafe_open = source.find("(", expr_start, statement_end)
        unsafe_close = find_matching(source, unsafe_open)
        if unsafe_open == -1 or unsafe_close is None or unsafe_close > statement_end:
            index += 1
            continue
        arg_spans = split_top_level_arg_spans(source[unsafe_open + 1 : unsafe_close])
        if arg_spans is None or len(arg_spans) != 2:
            index += 1
            continue
        vars_for_line = facts.vars_at_line(line_no)
        replacements: list[tuple[int, int, str]] = []
        args = [(start, end, arg.strip()) for start, end, arg in arg_spans]
        for arg_index, (start, end, arg) in enumerate(args):
            if not _nonnegative_integer_literal(arg):
                continue
            other = args[1 - arg_index][2]
            other_type = normalize_type(infer_expr_type(other, vars_for_line, facts) or "")
            if not _is_unsigned_integer_type(other_type):
                continue
            replacements.append((unsafe_open + 1 + start, unsafe_open + 1 + end, other_type))
        if not replacements:
            index += 1
            continue
        new_expr = expr
        for start, end, target_type in sorted(replacements, reverse=True):
            relative_start = start - expr_start
            relative_end = end - expr_start
            literal = source[start:end]
            new_expr = (
                new_expr[:relative_start]
                + f"convert({literal}, {target_type})"
                + new_expr[relative_end:]
            )
        replacement = f"convert({new_expr}, {return_type})"
        edits.append(TextEdit(expr_start, statement_end, replacement))
        fixes.append(
            Fix(
                "VY052",
                line_no,
                "converted unsigned unsafe return expression to signed return type",
                expr,
                replacement,
            )
        )
        index += 1
    return edits, fixes


def _expression_has_signed_integer(
    expr: str,
    expr_start: int,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
    indexes: list[tuple[int, int]],
) -> bool:
    return any(
        not inside_spans(expr_start + offset, indexes)
        for offset in _signed_variable_offsets(expr, vars_for_line, facts)
    )


def _has_signed_index(
    expr: str,
    expr_start: int,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
    indexes: list[tuple[int, int]],
) -> bool:
    return any(
        inside_spans(expr_start + offset, indexes)
        for offset in _signed_variable_offsets(expr, vars_for_line, facts)
    )


def _signed_variable_offsets(
    expr: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> list[int]:
    return [
        match.start()
        for match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)
        if match[0] not in facts.global_vars
        and _is_signed_integer_type(infer_expr_type(match[0], vars_for_line, facts))
    ]


def _signed_name_has_unsigned_context(
    source: str,
    index: int,
    name: str,
    lhs_type: str | None,
    vars_for_line: dict[str, str],
    facts: SourceFacts,
) -> bool:
    if _is_signed_integer_type(lhs_type):
        return False
    peer = _comparison_peer(_local_expression(source, index), name)
    if (
        peer is not None
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", peer)
        and peer in facts.global_vars
        and _is_unsigned_integer_type(vars_for_line.get(peer))
    ):
        return False
    if _is_unsigned_integer_type(lhs_type):
        return True
    return _has_unsigned_context(
        _local_expression(source, index), vars_for_line
    ) or _enclosing_argument_has_unsigned_context(source, index, vars_for_line)


def _has_unsigned_context(line: str, vars_for_line: dict[str, str]) -> bool:
    if re.search(r"\bconvert\s*\([^,\n]+,\s*uint(?:\d+)?\s*\)", line):
        return True
    if re.search(
        r"\b(?:block\.(?:timestamp|number|difficulty|basefee|prevhash)|chain\.id|msg\.value|max_value\s*\(\s*uint)",
        line,
    ):
        return True
    for name, type_name in vars_for_line.items():
        if _is_unsigned_integer_type(type_name) and re.search(
            rf"\b(?:self\.)?{re.escape(name)}\b", line
        ):
            return True
    return False


def _enclosing_argument_has_unsigned_context(
    source: str, index: int, vars_for_line: dict[str, str]
) -> bool:
    line_start = source.rfind("\n", 0, index) + 1
    line_end = source.find("\n", index)
    if line_end == -1:
        line_end = len(source)
    opens = [match.start() for match in re.finditer(r"\(", source[line_start:index])]
    for relative_open in reversed(opens):
        open_index = line_start + relative_open
        close = find_matching(source, open_index)
        if close is None or close < index or close > line_end:
            continue
        raw_args = source[open_index + 1 : close]
        offset = index - open_index - 1
        spans = split_top_level_arg_spans(raw_args)
        if spans is None:
            continue
        for start, end, arg in spans:
            if start <= offset <= end and _has_unsigned_context(arg, vars_for_line):
                return True
    return False


def _signed_comparison_target_type(
    expr: str, name: str, vars_for_line: dict[str, str]
) -> str | None:
    expr = expr.strip().removesuffix(":").strip()
    expr = re.sub(r"^(?:if|elif|assert|return)\s+", "", expr)
    match = re.match(r"(.+?)\s*(==|!=|<=|>=|<|>)\s*(.+)\Z", expr)
    if match is None:
        return None
    left, _op, right = (part.strip() for part in match.groups())
    if left == name:
        other_type = infer_expr_type(right, vars_for_line)
    elif right == name:
        other_type = infer_expr_type(left, vars_for_line)
    else:
        return None
    return normalize_type(other_type) if _is_signed_integer_type(other_type) else None


def _lhs_assigned_expr_type(
    line: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    match = re.match(
        r"\s*(?P<lhs>(?:self\.)?[A-Za-z_][A-Za-z0-9_]*(?:\[[^=]+\])?(?:\.[A-Za-z_][A-Za-z0-9_]*(?:\[[^=]+\])?)*)\s*(?://=|[-+*/%]?=)",
        line,
    )
    if match is None:
        return None
    return infer_expr_type(match.group("lhs"), vars_for_line, facts)


def _signed_division_unsigned_constant_literal(
    expr: str, name: str, target_type: str, constant_values: dict[str, int]
) -> str | None:
    if "/" not in expr:
        return None
    value = constant_values.get(name)
    if value is None or not _integer_value_fits_type(value, target_type):
        return None
    return str(value)


def _integer_value_fits_type(value: int, type_name: str) -> bool:
    match = re.fullmatch(r"(u?)int(\d+)", normalize_type(type_name))
    if match is None:
        return False
    bits = int(match.group(2))
    if match.group(1):
        return 0 <= value < 2**bits
    return -(2 ** (bits - 1)) <= value < 2 ** (bits - 1)


def _is_narrow_unsigned_integer_type(type_name: str | None) -> bool:
    match = re.fullmatch(r"uint(\d+)", normalize_type(type_name or ""))
    return match is not None and int(match.group(1)) < 256


def _unsigned_name_signed_division_target_type(
    expr: str, name: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    expr = expr.strip()
    expr = re.sub(r"^(?:return|assert)\s+", "", expr)
    if "=" in expr.split("//", 1)[0]:
        expr = expr.split("=", 1)[1].strip()
    match = re.match(r"(.+?)\s*//\s*(.+)\Z", expr)
    if match is None:
        return None
    left, right = (part.strip() for part in match.groups())
    if left == name:
        other_type = infer_expr_type(right, vars_for_line, facts)
    elif right == name:
        other_type = infer_expr_type(left, vars_for_line, facts)
    else:
        return None
    return normalize_type(other_type) if _is_signed_integer_type(other_type) else None


def _unsigned_name_signed_arithmetic_target_type(
    expr: str, name: str, lhs_type: str | None, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    expr = expr.strip()
    if not re.search(rf"\b{re.escape(name)}\b", expr):
        return None
    if _is_signed_integer_type(lhs_type):
        return normalize_type(lhs_type)
    comparison_type = _unsigned_name_signed_comparison_expression_type(
        expr, name, vars_for_line, facts
    )
    if comparison_type is not None:
        return comparison_type
    return None


def _unsigned_name_signed_comparison_expression_type(
    expr: str, name: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    expr = expr.strip().removesuffix(":").strip()
    expr = re.sub(r"^(?:if|elif|assert|return)\s+", "", expr)
    for separator in (" and ", " or "):
        if separator in expr:
            for part in expr.split(separator):
                if re.search(rf"\b{re.escape(name)}\b", part):
                    target_type = _unsigned_name_signed_comparison_expression_type(
                        part, name, vars_for_line, facts
                    )
                    if target_type is not None:
                        return target_type
    match = re.match(r"(.+?)\s*(==|!=|<=|>=|<|>)\s*(.+)\Z", expr)
    if match is None:
        return None
    left, _op, right = (part.strip() for part in match.groups())
    if re.search(rf"\b{re.escape(name)}\b", left):
        candidate = right
    elif re.search(rf"\b{re.escape(name)}\b", right):
        candidate = left
    else:
        return None
    candidate_type = infer_expr_type(candidate, vars_for_line, facts)
    return normalize_type(candidate_type) if _is_signed_integer_type(candidate_type) else None


def _signed_comparison_target_type_at(
    source: str, index: int, name: str, vars_for_line: dict[str, str]
) -> str | None:
    other = _comparison_peer(_comparison_expression_at(source, index), name)
    if other is None:
        return None
    other_type = infer_expr_type(other, vars_for_line)
    return normalize_type(other_type) if _is_signed_integer_type(other_type) else None


def _unsigned_comparison_target_type_at(
    source: str, index: int, name: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    other = _comparison_peer(_comparison_expression_at(source, index), name)
    if other is None:
        return None
    if (
        other in facts.global_vars
        and other not in facts.loop_vars_at_line(line_number(source, index))
        and _is_unsigned_integer_type(vars_for_line.get(other))
    ):
        return None
    other_type = infer_expr_type(other, vars_for_line, facts)
    return normalize_type(other_type) if _is_unsigned_integer_type(other_type) else None


def _comparison_peer(expr: str, name: str) -> str | None:
    expr = expr.strip().removesuffix(":").strip()
    expr = re.sub(r"^(?:if|elif|assert|return)\s+", "", expr)
    expr = _strip_comparison_wrappers(expr)
    for separator in (" and ", " or "):
        if separator in expr:
            for part in expr.split(separator):
                if re.search(rf"\b{re.escape(name)}\b", part):
                    peer = _comparison_peer(part, name)
                    if peer is not None:
                        return peer
    match = re.match(r"(.+?)\s*(==|!=|<=|>=|<|>)\s*(.+)\Z", expr)
    if match is None:
        return None
    left, _op, right = (_strip_comparison_wrappers(part) for part in match.groups())
    if left == name:
        return right
    if right == name:
        return left
    return None


def _strip_comparison_wrappers(expr: str) -> str:
    expr = expr.strip()
    while expr.startswith("("):
        expr = expr[1:].strip()
    while expr.endswith(")"):
        expr = expr[:-1].strip()
    return expr


def _comparison_expression_at(source: str, index: int) -> str:
    line_start = source.rfind("\n", 0, index) + 1
    line_end = source.find("\n", index)
    if line_end == -1:
        line_end = len(source)
    expr = source[line_start:line_end]
    mask = code_mask(expr)
    comment_start = next(
        (pos for pos, char in enumerate(expr) if char == "#" and (pos == 0 or mask[pos - 1])),
        None,
    )
    return expr[:comment_start] if comment_start is not None else expr


def _signed_internal_call_arg_target_type(
    source: str, index: int, name: str, facts: SourceFacts
) -> str | None:
    line_start = source.rfind("\n", 0, index) + 1
    open_index = source.rfind("(", line_start, index)
    if open_index == -1:
        return None
    close = find_matching(source, open_index)
    if close is None or not (open_index < index < close):
        return None
    func_match = re.search(
        r"(?:self\.)?([A-Za-z_][A-Za-z0-9_]*)\s*$", source[line_start:open_index]
    )
    if func_match is None:
        return None
    params = facts.function_params.get(func_match.group(1))
    if not params:
        return None
    raw_args = source[open_index + 1 : close]
    arg_index = _top_level_arg_index(raw_args, index - open_index - 1)
    if arg_index is None or arg_index >= len(params):
        return None
    arg = split_top_level_args(raw_args)
    if arg is None or arg_index >= len(arg) or arg[arg_index].strip() != name:
        return None
    target_type = list(params.values())[arg_index]
    return normalize_type(target_type) if _is_signed_integer_type(target_type) else None


def _unsigned_internal_call_arg_context(source: str, index: int, facts: SourceFacts) -> bool:
    line_start = source.rfind("\n", 0, index) + 1
    line_end = source.find("\n", index)
    if line_end == -1:
        line_end = len(source)
    for relative_open in reversed([match.start() for match in re.finditer(r"\(", source[line_start:index])]):
        open_index = line_start + relative_open
        close = find_matching(source, open_index)
        if close is None or not (open_index < index < close) or close > line_end:
            continue
        func_match = re.search(
            r"(?:self\.)?([A-Za-z_][A-Za-z0-9_]*)\s*$", source[line_start:open_index]
        )
        if func_match is None:
            continue
        params = facts.function_params.get(func_match.group(1))
        if not params:
            continue
        raw_args = source[open_index + 1 : close]
        arg_index = _top_level_arg_index(raw_args, index - open_index - 1)
        if arg_index is None or arg_index >= len(params):
            continue
        target_type = list(params.values())[arg_index]
        return _is_unsigned_integer_type(target_type)
    return False


def _unsigned_external_call_arg_context(
    source: str, index: int, name: str, facts: SourceFacts, vars_for_line: dict[str, str]
) -> bool:
    target_type = _external_call_arg_expected_type(source, index, name, facts, vars_for_line)
    return _is_unsigned_integer_type(target_type)


def _signed_external_call_arg_target_type(
    source: str, index: int, name: str, facts: SourceFacts, vars_for_line: dict[str, str]
) -> str | None:
    target_type = _external_call_arg_expected_type(source, index, name, facts, vars_for_line)
    return normalize_type(target_type) if _is_signed_integer_type(target_type) else None


def _external_call_arg_expected_type(
    source: str, index: int, arg: str, facts: SourceFacts, vars_for_line: dict[str, str]
) -> str | None:
    line_start = source.rfind("\n", 0, index) + 1
    open_index = source.rfind("(", line_start, index)
    if open_index == -1:
        return None
    close = find_matching(source, open_index)
    if close is None or not (open_index < index < close):
        return None
    raw_args = source[open_index + 1 : close]
    arg_index = _top_level_arg_index(raw_args, index - open_index - 1)
    args = split_top_level_args(raw_args)
    if (
        arg_index is None
        or args is None
        or arg_index >= len(args)
        or re.search(rf"\b{re.escape(arg)}\b", args[arg_index]) is None
    ):
        return None
    prefix = source[line_start:open_index]
    call_match = re.search(
        r"(?:\b(?:staticcall|extcall)\s+)?(?:(?P<cast>[A-Za-z_][A-Za-z0-9_]*)\s*\([^()\n]*\)|(?P<target>(?:self\.)?[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?))\.(?P<method>[A-Za-z_][A-Za-z0-9_]*)\s*$",
        prefix,
    )
    if call_match is None:
        return None
    if call_match.group("cast"):
        target_type = call_match.group("cast")
    else:
        target = call_match.group("target") or ""
        target_type = facts.storage_vars.get(target.removeprefix("self.")) or infer_expr_type(
            target, vars_for_line, facts
        )
    params = facts.interface_params.get(normalize_type(target_type or ""), {}).get(
        call_match.group("method")
    )
    if not params or arg_index >= len(params):
        return None
    return list(params.values())[arg_index]


def _signed_subscript_key_target_type(
    code: str, index: int, name: str, vars_for_line: dict[str, str], facts: SourceFacts
) -> str | None:
    line_start = code.rfind("\n", 0, index) + 1
    open_index = code.rfind("[", line_start, index)
    if open_index == -1:
        return None
    close_index = find_matching(code, open_index, "[", "]")
    if close_index is None or not (open_index < index < close_index):
        return None
    if code[open_index + 1 : close_index].strip() != name:
        return None
    key_type = _mapping_key_type(code, open_index, vars_for_line, facts)
    return normalize_type(key_type) if _is_signed_integer_type(key_type) else None


def _top_level_arg_index(raw_args: str, offset: int) -> int | None:
    spans = split_top_level_arg_spans(raw_args)
    if spans is None:
        return None
    for arg_index, (start, end, _arg) in enumerate(spans):
        if start <= offset <= end:
            return arg_index
    return None


def _local_expression(source: str, index: int) -> str:
    line_start = source.rfind("\n", 0, index) + 1
    line_end = source.find("\n", index)
    if line_end == -1:
        line_end = len(source)
    start = (
        max(
            source.rfind(",", line_start, index),
            source.rfind("(", line_start, index),
            line_start - 1,
        )
        + 1
    )
    end_candidates = [
        pos
        for pos in [source.find(",", index, line_end), source.find(")", index, line_end)]
        if pos != -1
    ]
    end = min(end_candidates) if end_candidates else line_end
    expr = source[start:end]
    mask = code_mask(expr)
    comment_start = next(
        (pos for pos, char in enumerate(expr) if char == "#" and (pos == 0 or mask[pos - 1])),
        None,
    )
    return expr[:comment_start] if comment_start is not None else expr


def _inside_any_convert_call(source: str, index: int) -> bool:
    for match in re.finditer(r"\bconvert\s*\(", source[:index]):
        open_index = match.end() - 1
        close = find_matching(source, open_index)
        if close is not None and open_index < index < close:
            return True
    return False


def _inside_nested_convert_call(source: str, index: int, outer_open: int) -> bool:
    for match in re.finditer(r"\bconvert\s*\(", source[:index]):
        open_index = match.end() - 1
        if open_index == outer_open:
            continue
        close = find_matching(source, open_index)
        if close is not None and open_index < index < close:
            return True
    return False


def _inside_range_header(source: str, index: int) -> bool:
    line_start = source.rfind("\n", 0, index) + 1
    prefix = source[line_start:index]
    return bool(
        re.search(r"\bfor\s+[A-Za-z_][A-Za-z0-9_]*(?::[^:]+)?\s+in\s+range\s*\([^)]*$", prefix)
    )


def _inside_loop_declaration(source: str, start: int, end: int) -> bool:
    line_start = source.rfind("\n", 0, start) + 1
    line_end = source.find("\n", end)
    if line_end == -1:
        line_end = len(source)
    prefix = source[line_start:start]
    suffix = source[end:line_end]
    return bool(
        re.match(r"[ \t]*for[ \t]+$", prefix)
        and re.match(r"[ \t]*(?::[^:]+)?[ \t]+in[ \t]+", suffix)
    )


def _inside_shift_amount(source: str, index: int) -> bool:
    for match in re.finditer(r"\bshift\s*\(", source):
        open_index = match.end() - 1
        if open_index >= index:
            break
        close = find_matching(source, open_index)
        if close is None or not (open_index < index < close):
            continue
        arg_spans = split_top_level_arg_spans(source[open_index + 1 : close])
        if arg_spans is None or len(arg_spans) != 2:
            continue
        start, end, _arg = arg_spans[1]
        return open_index + 1 + start <= index < open_index + 1 + end
    return False


def _inside_type_subscript(source: str, index: int) -> bool:
    line_start = source.rfind("\n", 0, index) + 1
    open_index = source.rfind("[", line_start, index)
    if open_index == -1:
        return False
    close_index = find_matching(source, open_index, "[", "]")
    if close_index is None or not (open_index < index < close_index):
        return False
    return bool(
        re.search(_BUILTIN_TYPE + r"\s*$", source[line_start:open_index])
    )


def _inside_attribute_access(source: str, start: int, end: int) -> bool:
    return (start > 0 and source[start - 1] == ".") or (end < len(source) and source[end] == ".")


def _inside_dict_key(source: str, start: int, end: int) -> bool:
    i = end
    while i < len(source) and source[i].isspace() and source[i] != "\n":
        i += 1
    if i >= len(source) or source[i] != ":":
        return False
    j = start - 1
    while j >= 0 and source[j].isspace() and source[j] != "\n":
        j -= 1
    return j >= 0 and source[j] in "{,"


RULES = (
    Rule(
        "constant_wrapping_index",
        runner=_constant_wrapping_index,
        changes=(crossing("VYD027", (0, 4, 0)),),
    ),
    Rule(
        "mixed_signed_unsigned_arithmetic",
        runner=_mixed_signed_unsigned_arithmetic,
        changes=(crossing("VY052", (0, 4, 0)),),
    ),
)
