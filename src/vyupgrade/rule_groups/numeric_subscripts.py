"""Integer types of the arithmetic inside array indexes and unsigned mapping keys."""

from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass, field

from ..analysis import (
    indexed_key_type,
    indexed_value_type,
    infer_expr_type,
    is_integer_type,
    normalize_type,
)
from ..models import Fix
from ..rule_registry import RuleContext
from ..source import (
    TextEdit,
    ast_offset,
    find_matching,
    find_matching_open,
    line_number,
    line_offsets,
    span_is_code,
)
from .numeric_types import is_signed_integer_type, is_unsigned_integer_type

_SAME_TYPE_BUILTINS = frozenset(
    {"max", "min", "unsafe_add", "unsafe_div", "unsafe_mul", "unsafe_sub"}
)
# Calls that old compilers folded over constants, or typed by arguments they had folded.
_FOLDED_BUILTINS = _SAME_TYPE_BUILTINS | {
    "abs",
    "as_wei_value",
    "bitwise_and",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "ceil",
    "epsilon",
    "floor",
    "keccak256",
    "len",
    "max_value",
    "method_id",
    "min_value",
    "pow_mod256",
    "sha256",
    "shift",
    "uint256_addmod",
    "uint256_mulmod",
    "uint2str",
}


@dataclass
class SubscriptCasts:
    """The casts subscript arithmetic needs, and the operands no other cast may touch."""

    casts: list[tuple[TextEdit, Fix]] = field(default_factory=list)
    operands: set[tuple[int, int]] = field(default_factory=set)
    indexes: list[tuple[int, int]] = field(default_factory=list)

    def inside_index(self, position: int) -> bool:
        return any(start <= position < end for start, end in self.indexes)


@dataclass
class _Group:
    """Operands that share a type, given only if their context sets it."""

    type: str | None = None
    operands: dict[tuple[int, int], ast.expr] = field(default_factory=dict)


def subscript_casts(rule_context: RuleContext, constant_values: dict[str, int]) -> SubscriptCasts:
    """Give the operands in each array index or unsigned mapping key one integer type.

    An array index may have any integer type, so only its own operands decide it.
    """
    source = rule_context.source
    facts = rule_context.facts
    result = SubscriptCasts()
    # The parser gives every name in its NFKC form, so look names up by that.
    constants = {"max_value": None, "min_value": None} | {
        unicodedata.normalize("NFKC", name): constant_values.get(name)
        for name, type_ in facts.global_vars.items()
        if "constant(" in type_
    }
    for bracket in re.finditer(r"\[", source):
        start = bracket.end()
        end = find_matching(source, bracket.start(), "[", "]")
        if end is None or not span_is_code(rule_context.code_mask, bracket.start(), start):
            continue
        line = line_number(source, start)
        types = facts.vars_at_line(line)
        root = infer_expr_type(_root(source, bracket.start()), types, facts, preserve_shape=True)
        key_type = indexed_key_type(root)
        if indexed_value_type(root) is None or not (
            key_type is None or is_unsigned_integer_type(key_type)
        ):
            continue
        result.indexes.append((start, end))
        named_types = {unicodedata.normalize("NFKC", name): type_ for name, type_ in types.items()}
        counters = {unicodedata.normalize("NFKC", name) for name in facts.loop_vars_at_line(line)}
        variables = (named_types.keys() | counters) - constants.keys()
        for group in _same_type_groups(source, start, end, key_type):
            expected = group.type
            result.operands.update(group.operands)
            operand_types = {
                span: normalize_type(operand_type)
                for span, operand in group.operands.items()
                if is_integer_type(
                    operand_type := named_types.get(operand.id)
                    if isinstance(operand, ast.Name)
                    else infer_expr_type(source[slice(*span)], types, facts)
                    or infer_expr_type(_plain_text(operand), types, facts)
                )
            }
            names = {
                span: name
                for span in operand_types
                if (name := _name(group.operands[span])) in counters or name in constants
            }
            # A folded operand was a bare number, so it doesn't show which type the group had.
            declared = [
                type_
                for span, type_ in operand_types.items()
                if span not in names and not _may_fold(group.operands[span], variables)
            ]
            counter_types = [operand_types[span] for span, name in names.items() if name in counters]
            # Without a declared type a counter's may be a guess: an index keeps it unsigned, and
            # an unsigned constant or counter of another type beside it stays for the target
            # compiler to refuse.
            guessed = expected is None and not declared
            if expected is None and declared:
                expected = declared[0]
            elif expected is None and counter_types:
                signed = any(is_signed_integer_type(type_) for type_ in counter_types)
                expected = "uint256" if signed else counter_types[0]
            if expected is None:
                continue
            for span, name in names.items():
                if operand_types[span] == expected or (
                    guessed and is_unsigned_integer_type(operand_types[span])
                ):
                    continue
                value = constants.get(name)
                text = source[slice(*span)]
                if value is not None and (value < 0 or expected != "uint256"):
                    replacement = f"({value})" if value < 0 else str(value)
                elif (
                    name in counters
                    or expected == "uint256"
                    or _always_fits(operand_types[span], expected)
                ):
                    replacement = f"convert({text}, {expected})"
                else:
                    # A constant of unknown value may not fit: the target compiler decides.
                    continue
                result.casts.append(
                    (
                        TextEdit(*span, replacement),
                        Fix(
                            "VY052",
                            line_number(source, span[0]),
                            "gave subscript operand the type of the others",
                            text,
                            replacement,
                        ),
                    )
                )
    return result


def _always_fits(source_type: str, target_type: str) -> bool:
    source_bits, target_bits = (int(type_.lstrip("uint")) for type_ in (source_type, target_type))
    return source_bits < target_bits and (
        is_signed_integer_type(target_type) or is_unsigned_integer_type(source_type)
    )


def _name(operand: ast.expr) -> str:
    """Return an operand's name, or its function's."""
    match operand:
        case ast.Name(id=name) | ast.Call(func=ast.Name(id=name)):
            return name
    return ""


def _plain_text(operand: ast.expr) -> str:
    """Respell an operand on one line, for type inference to read one that spans several."""
    return ast.unparse(operand).replace("await ", "staticcall ")


def _may_fold(node: ast.AST, variables: set[str]) -> bool:
    """Whether an old compiler may have folded an operand to a bare number."""
    match node:
        case ast.Name(id=name):
            return name not in variables
        case ast.List():
            # Folding a subscript drops the elements it doesn't select.
            return True
        case ast.Call(func=ast.Name(id=name), args=args):
            return name in _FOLDED_BUILTINS and all(_may_fold(arg, variables) for arg in args)
        case ast.Attribute() | ast.Call():
            return False
    return all(_may_fold(child, variables) for child in ast.iter_child_nodes(node))


def _root(source: str, open_index: int) -> str:
    """Return the indexed expression: a dotted name with any subscripts of its own."""
    start = open_index
    while match := re.search(r"[\w.]+\s*$|\]\s*$", source[:start]):
        if match[0][0] != "]":
            return source[match.start() : open_index].strip()
        previous = find_matching_open(source, match.start(), "[", "]")
        if previous is None:
            break
        start = previous
    return ""


def _same_type_groups(source: str, start: int, end: int, key_type: str | None) -> list[_Group]:
    """Split an index into the groups of operands that must share a type."""
    # Python spells an awaited call like Vyper's external one.
    python = re.sub(
        r"\b(?:staticcall|extcall)\b",
        lambda word: "await".ljust(len(word[0])),
        f"({source[start:end]}\n)",
    )
    try:
        tree = ast.parse(python, mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return []
    offsets = line_offsets(python)
    groups: list[_Group] = []

    def span(node: ast.expr) -> tuple[int, int]:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return (
            start - 1 + ast_offset(python, offsets, node.lineno, node.col_offset),
            start - 1 + ast_offset(python, offsets, node.end_lineno, node.end_col_offset),
        )

    def collect(pending: list[ast.expr], group_type: str | None = None) -> None:
        group = _Group(group_type)
        groups.append(group)
        while pending:
            match pending.pop(0):
                case ast.BinOp(left=left, op=ast.LShift() | ast.RShift(), right=right):
                    pending.insert(0, left)
                    collect([right])
                case ast.BinOp(left=left, right=right):
                    pending[:0] = [left, right]
                case ast.UnaryOp(op=ast.Not(), operand=operand):
                    collect([operand])
                case ast.UnaryOp(operand=operand):
                    pending.insert(0, operand)
                case ast.Call(func=ast.Name(id=name), args=args) if name in _SAME_TYPE_BUILTINS:
                    pending[:0] = args
                case ast.IfExp(test=test, body=body, orelse=orelse):
                    pending[:0] = [body, orelse]
                    collect([test])
                case ast.Compare(left=left, comparators=comparators):
                    collect([left, *comparators])
                case ast.BoolOp(values=values):
                    for value in values:
                        collect([value])
                case ast.Constant():
                    pass
                case operand:
                    group.operands[span(operand)] = operand

    collect([tree], key_type)
    return groups
