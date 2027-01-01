"""Bounded integer constant evaluation shared by source analysis and migration rules."""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

from .ast_facts import integer_constants as ast_integer_constants
from .source import code_mask, span_is_code


def integer_constant_values(
    source: str, source_ast: dict[str, object] | None = None
) -> dict[str, int]:
    values: dict[str, int] = ast_integer_constants(source_ast) if source_ast is not None else {}
    constant_re = re.compile(
        r"^[ \t]*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:public\s*\(\s*)?constant\s*\([^#\n=]+\)\s*\)?\s*=\s*(?P<expr>[^\n#]+)",
        re.MULTILINE,
    )
    mask = code_mask(source)
    for match in constant_re.finditer(source):
        if match.group("name") not in values and span_is_code(mask, match.start(), match.end()):
            value = eval_integer_constant_expr(match.group("expr"), values)
            if value is not None:
                values[match.group("name")] = value
    return values


# Bound fallback work independently of compiler timeouts. Unknown or larger
# expressions remain source text; compiler-provided values take precedence.
_MAX_BITS = 1024
_MAX_NODES = 256


def eval_integer_constant_expr(expr: str, values: dict[str, int]) -> int | None:
    if len(expr) > 4096:
        return None
    try:
        node = ast.parse(expr.strip(), mode="eval")
        if sum(1 for _ in ast.walk(node)) > _MAX_NODES:
            return None
        return _eval_integer_ast(node.body, values)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _bounded(value: int | None) -> int | None:
    return value if type(value) is int and value.bit_length() <= _MAX_BITS else None


def _eval_integer_ast(node: ast.AST, values: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant):
        return _bounded(node.value)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"min_value", "max_value"}
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
    ):
        match = re.fullmatch(r"(u?)int(\d+)", node.args[0].id)
        if match is None:
            return None
        bits = int(match.group(2))
        if not 8 <= bits <= 256 or bits % 8:
            return None
        unsigned = bool(match.group(1))
        if node.func.id == "min_value":
            return 0 if unsigned else -(2 ** (bits - 1))
        return 2 ** (bits if unsigned else bits - 1) - 1
    if isinstance(node, ast.Name):
        return _bounded(values.get(node.id))
    if isinstance(node, ast.UnaryOp):
        operand = _eval_integer_ast(node.operand, values)
        if operand is not None:
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return operand
        return None
    if not isinstance(node, ast.BinOp):
        return None
    left = _eval_integer_ast(node.left, values)
    right = _eval_integer_ast(node.right, values)
    if left is None or right is None:
        return None
    return eval_integer_binary(type(node.op).__name__, left, right)


def eval_integer_binary(operator: str, left: int, right: int) -> int | None:
    """Evaluate an integer operator shared by Python and Vyper ASTs."""
    if _bounded(left) is None or _bounded(right) is None:
        return None
    if operator == "Add":
        return _bounded(left + right)
    if operator == "Sub":
        return _bounded(left - right)
    if operator == "Mult":
        return _bounded(left * right)
    if operator == "FloorDiv" and right != 0:
        quotient = abs(left) // abs(right)
        return -quotient if (left < 0) != (right < 0) else quotient
    if operator == "Mod" and right != 0:
        remainder = abs(left) % abs(right)
        return -remainder if left < 0 else remainder
    if operator == "Pow" and 0 <= right <= _MAX_BITS:
        if abs(left) > 1 and left.bit_length() * right > _MAX_BITS:
            return None
        return _bounded(left**right)
    return None


# The plain operation that each one wraps the result of.
UNSAFE_OPERATORS = {
    "unsafe_add": "Add",
    "unsafe_div": "FloorDiv",
    "unsafe_mul": "Mult",
    "unsafe_sub": "Sub",
}

_WEI_UNITS = {
    unit: 10**power
    for power, units in {
        0: "wei",
        3: "babbage femtoether kwei",
        6: "lovelace mwei picoether",
        9: "gwei nanoether shannon",
        12: "microether szabo",
        15: "finney milliether",
        18: "ether",
        21: "grand kether",
    }.items()
    for unit in units.split()
}


def folded_value(node: ast.expr, values: dict[str, int]) -> int | None:
    """Evaluate what old compilers fold, and `unsafe_*` calls on it before any wrapping."""
    operands = folded_operands(node)
    known = [
        value for operand in operands if (value := folded_value(operand, values)) is not None
    ]
    if len(known) < len(operands):
        return None
    match node:
        case ast.BinOp(op=ast.BitAnd()):
            return known[0] & known[1]
        case ast.BinOp(op=ast.BitOr()):
            return known[0] | known[1]
        case ast.BinOp(op=ast.BitXor()):
            return known[0] ^ known[1]
        case ast.BinOp(op=ast.LShift() | ast.RShift() as shift):
            value, bits = known
            if not 0 <= bits <= 256:
                return None
            return _bounded(value << bits if isinstance(shift, ast.LShift) else value >> bits)
        case ast.BinOp(op=operator):
            # `/` between integers, where its operands' types aren't known yet.
            name = "FloorDiv" if isinstance(operator, ast.Div) else type(operator).__name__
            return eval_integer_binary(name, *known)
        case ast.UnaryOp(op=ast.USub()):
            return -known[0]
        case ast.Call(func=ast.Name(id="len"), args=[ast.Constant(value=bytes() | str() as text)]):
            return len(text)
        case ast.Call(func=ast.Name(id="ceil" | "floor" as name), args=[number]):
            decimal = _decimal(number)
            return None if decimal is None else getattr(math, name)(decimal)
        case ast.Call(
            func=ast.Name(id="as_wei_value"), args=[amount, ast.Constant(value=str() as unit)]
        ) if unit in _WEI_UNITS:
            return int((known[0] if known else _decimal(amount)) * _WEI_UNITS[unit])
        case ast.Call(func=ast.Name(id=name)) if operands:
            return _folded_call(name, known)
    return _eval_integer_ast(node, values)


def _decimal(node: ast.expr) -> Fraction | None:
    """Read a decimal literal. With Vyper's ten places, a float this small has every digit."""
    try:
        number = ast.literal_eval(node)
    except ValueError:
        return None
    return Fraction(repr(number)) if isinstance(number, float) and abs(number) < 10**5 else None


def _folded_call(name: str, arguments: list[int]) -> int | None:
    match name, arguments:
        case _, [left, right] if name in UNSAFE_OPERATORS:
            return eval_integer_binary(UNSAFE_OPERATORS[name], left, right)
        case "abs", [value]:
            return abs(value)
        case "max", _:
            return max(arguments)
        case "min", _:
            return min(arguments)
        case "bitwise_and", [left, right]:
            return left & right
        case "bitwise_or", [left, right]:
            return left | right
        case "bitwise_xor", [left, right]:
            return left ^ right
        case "bitwise_not", [value]:
            return 2**256 - 1 - value
        case "pow_mod256", [base, exponent] if exponent >= 0:
            return pow(base, exponent, 2**256)
        case "shift", [value, bits] if value >= 0 and abs(bits) <= 256:
            return (value << bits) % 2**256 if bits >= 0 else value >> -bits
        case "uint256_addmod", [left, right, modulus] if modulus:
            return (left + right) % modulus
        case "uint256_mulmod", [left, right, modulus] if modulus:
            return (left * right) % modulus
    return None


def folded_operands(node: ast.expr) -> list[ast.expr]:
    match node:
        case ast.BinOp(left=left, right=right):
            return [left, right]
        case ast.UnaryOp(operand=operand):
            return [operand]
        case ast.Call(func=ast.Name(id="as_wei_value"), args=[amount, _]):
            return [amount] if _decimal(amount) is None else []
        case ast.Call(func=ast.Name(id=name), args=arguments) if name not in {
            "ceil",
            "floor",
            "len",
            "max_value",
            "min_value",
        }:
            return arguments
    return []
