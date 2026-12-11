"""Operator rewrites for legacy ``shift()`` calls whose amount is only known at runtime."""

from __future__ import annotations

import ast
import re

from ..analysis import SourceFacts, infer_expr_type, is_integer_type, normalize_type
from ..rule_helpers import operator_operand
from ..source import TextEdit, apply_edits
from .numeric_types import is_signed_integer_type, is_unsigned_integer_type

# Builtins without side effects. The sign-dispatching rewrite evaluates the amount
# twice, and before the shifted value, which only pure operands make unobservable.
_PURE_BUILTINS = frozenset(
    {
        "abs",
        "convert",
        "len",
        "max",
        "max_value",
        "min",
        "min_value",
        "unsafe_add",
        "unsafe_div",
        "unsafe_mul",
        "unsafe_sub",
    }
)
_INTEGER_LITERAL = re.compile(r"[0-9][0-9_]*")
_UNTYPED_INTEGER = "integer literal"
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_BITWISE = (ast.BitAnd, ast.BitOr, ast.BitXor)
_SHIFTS = (ast.LShift, ast.RShift)


def constant_shift_replacement(value: str, amount: int) -> str:
    word = amount % 2**256
    signed_amount = word - 2**256 if word >= 2**255 else word
    operator = "<<" if signed_amount >= 0 else ">>"
    return f"({operator_operand(value)} {operator} {abs(signed_amount)})"


def runtime_shift_replacement(
    value: str, amount: str, vars_for_line: dict[str, str], facts: SourceFacts,
    constant_values: dict[str, int] | None = None,
) -> str | None:
    """Return ``<<``/``>>`` source equal to ``shift(value, amount)``, or None.

    Legacy ``shift`` compiles to ``if slt(amount, 0) then gshr(0 - amount, value)
    else shl(amount, value)``: bit 255 of the amount word picks the direction and
    the right-shift distance is that word's two's-complement negation. The rewrite
    mirrors both, so ``min_value(int256)`` still shifts right by ``2**255`` where
    ``-amount`` would revert, and a ``uint256`` amount of at least ``2**255`` still
    shifts right.
    """
    if not (_pure(value) and _pure(amount)):
        return None
    amount_type = integer_expression_type(amount, vars_for_line, facts, constant_values)
    amount = _inline_integer_constants(amount, constant_values or {})
    shifted, distance = operator_operand(value), operator_operand(amount)
    if is_signed_integer_type(amount_type):
        magnitude = f"unsafe_sub(0, convert(convert({amount}, bytes32), uint256))"
        return (
            f"(({shifted} >> {magnitude}) if {distance} < 0 "
            f"else ({shifted} << convert({amount}, uint256)))"
        )
    if amount_type == "uint256":
        return (
            f"(({shifted} >> unsafe_sub(0, {amount})) if {distance} >= 2**255 "
            f"else ({shifted} << {distance}))"
        )
    if is_unsigned_integer_type(amount_type):
        return f"({shifted} << {distance})"
    return None


def _inline_integer_constants(expr: str, constants: dict[str, int]) -> str:
    """Preserve legacy constant coercion without removing checked casts or arithmetic."""
    lines = expr.splitlines(keepends=True)
    edits: list[TextEdit] = []
    # _pure already parsed this expression. AST names exclude attributes and text
    # inside literals; Python's column offsets count UTF-8 bytes, not characters.
    for node in ast.walk(ast.parse(expr, mode="eval")):
        if not isinstance(node, ast.Name) or node.id not in constants:
            continue
        prefix = lines[node.lineno - 1].encode("utf-8")[:node.col_offset].decode("utf-8")
        start = sum(map(len, lines[:node.lineno - 1])) + len(prefix)
        value = constants[node.id]
        replacement = f"({value})" if value < 0 else str(value)
        edits.append(TextEdit(start, start + len(node.id), replacement))
    return apply_edits(expr, edits)


def integer_expression_type(
    expr: str, vars_for_line: dict[str, str], facts: SourceFacts,
    constant_values: dict[str, int] | None = None,
    *, include_bitwise: bool = False,
) -> str | None:
    """Return a concrete integer type, an untyped integer literal, or no evidence."""
    constants = constant_values or {}
    source = f"({expr.strip()}\n)"

    def type_of(node: ast.expr) -> str | None:
        if isinstance(node, ast.Constant):
            spelling = ast.get_source_segment(source, node)
            return _UNTYPED_INTEGER if spelling and _INTEGER_LITERAL.fullmatch(spelling) else None
        if isinstance(node, ast.Name) and node.id in constants:
            return _UNTYPED_INTEGER
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, (ast.UAdd, ast.USub)) or (
                include_bitwise and isinstance(node.op, ast.Invert)
            ):
                return type_of(node.operand)
            return None
        if isinstance(node, ast.BinOp):
            operator = node.op
            if include_bitwise and isinstance(operator, _SHIFTS):
                return type_of(node.left) if type_of(node.right) is not None else None
            if isinstance(operator, _ARITHMETIC) or (
                include_bitwise and isinstance(operator, _BITWISE)
            ):
                left, right = type_of(node.left), type_of(node.right)
                if left == _UNTYPED_INTEGER:
                    return right
                if right == _UNTYPED_INTEGER or left == right:
                    return left
            return None
        return reference_type(ast.unparse(node))

    def reference_type(text: str) -> str | None:
        inferred = infer_expr_type(text, vars_for_line, facts, preserve_shape=True)
        return normalize_type(inferred) if is_integer_type(inferred) else None

    try:
        return type_of(ast.parse(source, mode="eval").body)
    except (SyntaxError, ValueError):
        return reference_type(expr) if expr.lstrip().startswith(("extcall ", "staticcall ")) else None
    except RecursionError:
        return None


def _pure(expr: str) -> bool:
    """True when ``expr`` can be copied as text and evaluated repeatedly, in any order."""
    if "#" in expr:
        return False
    try:
        expression = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(expression):
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name) or node.func.id not in _PURE_BUILTINS
        ):
            return False
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "msg"
            and node.attr == "gas"
        ):
            return False
    return True
