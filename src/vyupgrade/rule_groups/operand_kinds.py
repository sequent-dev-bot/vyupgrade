"""What old compilers made of each operand in a statement: a number, or something with a type."""

from __future__ import annotations

import ast
import tokenize
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import cached_property

from ..constant_evaluation import UNSAFE_OPERATORS, folded_operands, folded_value
from ..models import IntegerConstant
from ..rule_registry import RuleContext
from ..source import ast_offset, logical_statement_tokens, lone_cr_as_lf

# Python words of the same length, so positions in the parsed statement hold.
PYTHON_WORDS = {
    "elif": "if  ",
    "log": "not",
    "extcall": "await  ",
    "staticcall": "await     ",
}

# Old compilers fold these to bare numbers; in the target they have a type of their own.
FOLDED_BUILTIN_TYPES = {
    "abs": "int256",
    "as_wei_value": "uint256",
    "bitwise_and": "uint256",
    "bitwise_not": "uint256",
    "bitwise_or": "uint256",
    "bitwise_xor": "uint256",
    "ceil": "int256",
    "floor": "int256",
    "len": "uint256",
    "pow_mod256": "uint256",
    "shift": "uint256",
    "uint256_addmod": "uint256",
    "uint256_mulmod": "uint256",
}
INTEGER_TYPES = [f"{sign}int{bits}" for sign in ("", "u") for bits in range(8, 257, 8)]
TYPE_LIMITS = frozenset({"max_value", "min_value"})
_FOLDED_BUILTINS = FOLDED_BUILTIN_TYPES.keys() | {"max", "min"}
# These are folded to bytes, text or a decimal, which the integer ones read.
_OTHER_FOLDED_BUILTINS = frozenset({"epsilon", "keccak256", "method_id", "sha256", "uint2str"})

_SAME_TYPE_BUILTINS = frozenset(
    {
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "max",
        "min",
        "pow_mod256",
        "uint256_addmod",
        "uint256_mulmod",
        *UNSAFE_OPERATORS,
    }
)

# Deeper than any expression that old compilers accept, with no risk to Python's recursion limit.
_MAX_DEPTH = 200


@dataclass(frozen=True)
class Statement:
    indent: int
    tokens: list[tokenize.TokenInfo]


def split_one_line_block(tokens: list[tokenize.TokenInfo]) -> list[Statement]:
    """Split a one-line `for` or `else`, which Python can't parse alone, from its body."""
    indent = tokens[0].start[1]
    words = [token.string for token in tokens]
    depth = 0
    if words[0] in {"for", "else"}:
        # A counter's annotation has a colon of its own, before `in`.
        first = words.index("in") if words[0] == "for" and "in" in words else 0
        for index in range(first, len(words) - 1):
            if words[index] == ":" and not depth:
                return [
                    Statement(indent, tokens[: index + 1]),
                    Statement(indent + 1, tokens[index + 1 :]),
                ]
            depth += (words[index] in "([{") - (words[index] in ")]}")
    return [Statement(indent, tokens)]


@dataclass(frozen=True)
class ParsedStatement:
    """A statement read as Python, with the position of each node in the source."""

    start: int
    end: int
    tree: ast.Module
    span: Callable[[ast.expr], tuple[int, int]]


def parse(text: str) -> ast.Module | None:
    """Parse source text, or return nothing if Python can't read it or it is nested too deeply."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    level: list[ast.AST] = [tree]
    for _ in range(_MAX_DEPTH):
        level = [child for node in level for child in ast.iter_child_nodes(node)]
        if not level:
            return tree
    return None


def parse_statement(
    rule_context: RuleContext, tokens: list[tokenize.TokenInfo]
) -> ParsedStatement | tuple[int, int]:
    """Parse a statement, or return its span when Python can't read it."""
    source = lone_cr_as_lf(rule_context.source)
    offsets = rule_context.line_offsets
    first_line = tokens[0].start[0]
    start, end = (
        offsets[row - 1] + column for row, column in (tokens[0].start, tokens[-1].end)
    )
    python = source[:end]
    for token in tokens:
        if word := PYTHON_WORDS.get(token.string):
            position = offsets[token.start[0] - 1] + token.start[1]
            python = python[:position] + word + python[position + len(word) :]
    python = python[start:] + ("\n    pass" if tokens[-1].string == ":" else "")
    tree = parse(python)
    if tree is None:
        return start, end

    python_offsets = [0, *(offset - start for offset in offsets[first_line:])]

    def span(node: ast.expr) -> tuple[int, int]:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return (
            start + ast_offset(python, python_offsets, node.lineno, node.col_offset),
            start + ast_offset(python, python_offsets, node.end_lineno, node.end_col_offset),
        )

    return ParsedStatement(start, end, tree, span)


def is_type_limit(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in TYPE_LIMITS
    )


def operands_of_one_type(node: ast.AST) -> list[ast.expr]:
    """Return the operands that must have one type, if the node has any."""
    if isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Pow, ast.LShift, ast.RShift)):
        return [node.left, node.right]
    if isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.Not):
        return [node.operand]
    match node:
        case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[ast.List(elts=elements)]):
            return [node.left, *elements]
        case ast.Compare(ops=[ast.In() | ast.NotIn()]):
            return []
        case ast.Compare():
            return [node.left, *node.comparators]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAME_TYPE_BUILTINS
    ):
        return node.args
    return []


def type_operands(node: ast.AST) -> list[ast.expr]:
    """Return the operands that share the type of the node's result, or of each other."""
    match node:
        case ast.BinOp(op=ast.LShift() | ast.RShift()):
            operands = [node.left]
        case ast.BinOp():
            operands = [node.left, node.right]
        case ast.IfExp():
            operands = [node.body, node.orelse]
        case _:
            operands = operands_of_one_type(node)
    # A comparison's result is a bool, whatever its operands are.
    return [operand for operand in operands if not isinstance(operand, ast.Compare)]


class FoldedElement(ast.Constant):
    """A list element at a fixed index, which old compilers replaced with its number.

    Its value is `None` if it can't be read.
    """

    _fields = ("source",)
    source: ast.Subscript
    # The declared types of the constants in it, or of the constant list.
    types: frozenset[str]
    # From 0.3.4, a number in a constant list keeps the declared type.
    keeps_type: bool


@dataclass(frozen=True)
class ModuleConstants:
    """The constants of a module, as old compilers folded them."""

    integers: dict[str, IntegerConstant]
    # Also those whose value can't be read.
    names: Collection[str]
    # Those left without a type of their own, as the number of a folded call.
    numbers: Collection[str]
    # The type of the numbers in each list, and the list.
    lists: dict[str, tuple[str, ast.List]]

    @cached_property
    def values(self) -> dict[str, int]:
        return {name: constant.value for name, constant in self.integers.items()}

    @classmethod
    def of(cls, rule_context: RuleContext, values: dict[str, int]) -> ModuleConstants:
        types = rule_context.facts.constant_types
        untyped_calls = _FOLDED_BUILTINS
        if not _limits_keep_type(rule_context):
            untyped_calls = untyped_calls | TYPE_LIMITS
        numbers: set[str] = set()
        lists = {}
        for tokens in logical_statement_tokens(rule_context.source):
            if tokens[0].start[1] or "=" not in (token.string for token in tokens):
                continue
            parsed = parse_statement(rule_context, tokens)
            if isinstance(parsed, tuple):
                continue
            match parsed.tree.body:
                case [ast.AnnAssign(target=ast.Name(id=name), value=ast.Name(id=other))]:
                    if other in numbers:
                        numbers.add(name)
                case [
                    ast.AnnAssign(target=ast.Name(id=name), value=ast.Call(func=ast.Name(id=call)))
                ] if call in untyped_calls:
                    numbers.add(name)
                case [
                    ast.AnnAssign(
                        target=ast.Name(id=name), annotation=annotation, value=ast.List() as value
                    )
                ]:
                    element_type = _element_type(annotation)
                    if element_type in INTEGER_TYPES:
                        lists[name] = element_type, value
        integers = {
            name: IntegerConstant(declared, values[name])
            for name, declared in types.items()
            if name in values
        }
        return cls(integers, types.keys() | values.keys(), numbers, lists)


def _limits_keep_type(rule_context: RuleContext) -> bool:
    """Return whether the source compiler gave the number of a type limit that type."""
    return not rule_context.migration.crosses("0.3.8")


def _element_type(annotation: ast.expr) -> str | None:
    match annotation:
        case ast.Name(id=name):
            return name
        case ast.Call(args=[inner]):
            return _element_type(inner)
        case ast.Subscript(value=ast.Name(id="DynArray"), slice=ast.Tuple(elts=[inner, _])):
            return _element_type(inner)
        case ast.Subscript(value=inner):
            return _element_type(inner)
    return None


class OperandKind(Enum):
    """What the source compiler made of an operand."""

    # It put a number in its place.
    FOLDED = auto()
    # The operand has a declared type when it runs.
    TYPED = auto()
    # A loop counter without an annotation, whose type it chose.
    COUNTER = auto()
    UNKNOWN = auto()


@dataclass(frozen=True)
class Scope:
    """What the names in a statement stand for, and what the source compiler made of them."""

    constants: ModuleConstants
    variables: Collection[str]
    # Loop counters without an annotation.
    counters: Collection[str]
    # From 0.3.4, constants and the elements of constant lists keep their declared type, and
    # bare numbers get the type that the target gives them.
    keeps_types: bool
    limits_keep_type: bool
    # Before 0.3.8, `~` folded to a negative number.
    inverts_as_uint256: bool

    @classmethod
    def at_line(cls, rule_context: RuleContext, line: int, constants: ModuleConstants) -> Scope:
        facts = rule_context.facts
        typed = facts.vars_at_line(line)
        folded = {name for name, declared in facts.global_vars.items() if "constant" in declared}
        return cls(
            constants,
            typed.keys() - constants.names - folded,
            facts.local_names_at_line(line) - typed.keys(),
            not rule_context.migration.crosses("0.3.4"),
            _limits_keep_type(rule_context),
            not rule_context.migration.crosses("0.3.8"),
        )

    def kind(self, node: ast.AST) -> OperandKind:
        """Classify an operand. Whatever isn't known to have a type is `UNKNOWN`."""
        folds = True
        match node:
            case ast.Constant():
                return OperandKind.FOLDED
            case ast.Name(id=name):
                return self._name_kind(name)
            case ast.Attribute() | ast.Await():
                return OperandKind.TYPED
            case ast.Subscript():
                return self._subscript_kind(node)
            case ast.BinOp() | ast.UnaryOp():
                parts = folded_operands(node)
            case ast.IfExp():
                folds, parts = False, [node.body, node.orelse]
            case ast.Call(func=ast.Name(id=name)) if name in TYPE_LIMITS:
                return OperandKind.FOLDED
            case ast.Call(func=ast.Name(id=name), args=parts) if (
                name in _FOLDED_BUILTINS or name in _OTHER_FOLDED_BUILTINS
            ):
                pass
            case ast.Call(func=ast.Name(id=name), args=parts) if name in UNSAFE_OPERATORS:
                folds = False
            case ast.Call():
                return OperandKind.TYPED
            case _:
                return OperandKind.UNKNOWN
        kinds = {part: self.kind(part) for part in parts}
        if folds and set(kinds.values()) == {OperandKind.FOLDED}:
            return OperandKind.FOLDED
        if isinstance(node, ast.Call) and name in FOLDED_BUILTIN_TYPES.keys() | _OTHER_FOLDED_BUILTINS:
            known = OperandKind.UNKNOWN not in kinds.values()
            return OperandKind.TYPED if known else OperandKind.UNKNOWN
        shared = {kinds[operand] for operand in type_operands(node) if operand in kinds}
        for kind in (OperandKind.TYPED, OperandKind.COUNTER):
            if kind in shared:
                return kind
        return OperandKind.UNKNOWN

    def parsed(self, text: str) -> ast.expr | None:
        """Parse an expression with its folded list elements and shifts, if Python can read it."""
        match parse(text):
            case ast.Module(body=[ast.Expr() as expression]):
                return _FoldedElements(self).visit(expression).value
        return None

    def _name_kind(self, name: str) -> OperandKind:
        if name in self.constants.names:
            return OperandKind.FOLDED
        if name in self.variables:
            return OperandKind.TYPED
        return OperandKind.COUNTER if name in self.counters else OperandKind.UNKNOWN

    def _subscript_kind(self, node: ast.Subscript) -> OperandKind:
        """Classify an element that isn't at a fixed index of a list of constants."""
        root = _index_chain(node)[0]
        if isinstance(root, ast.Name) and root.id in self.constants.lists:
            return OperandKind.TYPED if self.keeps_types else OperandKind.UNKNOWN
        return self.kind(root)

    def with_folded_elements(self, statement: ParsedStatement) -> ParsedStatement:
        return replace(statement, tree=_FoldedElements(self).visit(statement.tree))

    def folded_element(self, node: ast.Subscript) -> FoldedElement | None:
        """Return what the source compiler put in place of a list of constants and its index."""
        root, indexes = _index_chain(node)
        if any(self.kind(index) is not OperandKind.FOLDED for index in indexes):
            return None
        picked: ast.expr | None
        match root:
            case ast.Name(id=name) if name in self.constants.lists:
                element_type, picked = self.constants.lists[name]
                types = {element_type}
            case ast.List() if all(map(self._is_known_number, _list_elements(root))):
                picked = root
                types = {
                    type_name
                    for element in _list_elements(root)
                    for type_name in constant_types(element, self.constants.integers)
                }
            case _:
                return None
        for index in indexes:
            position = folded_value(index, self.constants.values)
            if position is None or not isinstance(picked, ast.List):
                picked = None
                break
            picked = picked.elts[position] if 0 <= position < len(picked.elts) else None
        if isinstance(picked, ast.List):
            return None
        element = ast.copy_location(FoldedElement(source=node), node)
        element.value = folded_value(picked, self.constants.values) if picked else None
        element.types = frozenset(types)
        element.keeps_type = (
            self.keeps_types and isinstance(root, ast.Name) and isinstance(picked, ast.Constant)
        )
        return element

    def _is_known_number(self, node: ast.expr) -> bool:
        known = folded_value(node, self.constants.values) is not None
        return known and self.kind(node) is OperandKind.FOLDED


class _FoldedElements(ast.NodeTransformer):
    def __init__(self, scope: Scope) -> None:
        self.scope = scope

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        self.generic_visit(node)
        return self.scope.folded_element(node) or node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.expr:
        """Read a folded `~` as the `uint256` operation that it is from 0.3.8, and in the target."""
        self.generic_visit(node)
        if (
            isinstance(node.op, ast.Invert)
            and self.scope.inverts_as_uint256
            and self.scope.kind(node) is OperandKind.FOLDED
        ):
            ones = ast.copy_location(ast.Constant(2**256 - 1), node)
            return ast.copy_location(ast.BinOp(ones, ast.BitXor(), node.operand), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Read a folded `shift(...)` as the operator that replaces it in the target."""
        self.generic_visit(node)
        match node:
            case ast.Call(func=ast.Name(id="shift"), args=[value, amount]) if (
                self.scope.kind(node) is OperandKind.FOLDED
            ):
                bits = folded_value(amount, self.scope.constants.values)
                if bits is not None:
                    operator = ast.LShift() if bits >= 0 else ast.RShift()
                    right = ast.copy_location(ast.Constant(abs(bits)), amount)
                    return ast.copy_location(ast.BinOp(value, operator, right), node)
        return node


def _index_chain(node: ast.expr) -> tuple[ast.expr, list[ast.expr]]:
    """Split `a[1][2]` into what is indexed first, and the indexes in order."""
    indexes: list[ast.expr] = []
    while isinstance(node, ast.Subscript):
        indexes.insert(0, node.slice)
        node = node.value
    return node, indexes


def _list_elements(node: ast.List) -> Iterator[ast.expr]:
    for element in node.elts:
        if isinstance(element, ast.List):
            yield from _list_elements(element)
        else:
            yield element


def folded_steps(node: ast.expr) -> Iterator[ast.expr]:
    yield node
    for operand in folded_operands(node):
        yield from folded_steps(operand)


def constant_types(part: ast.expr, constants: dict[str, IntegerConstant]) -> set[str]:
    types = set()
    for step in folded_steps(part):
        match step:
            case FoldedElement(types=element_types):
                types |= element_types
            case ast.Name(id=name):
                types.add(constants[name].type)
            case ast.Call(func=ast.Name(id="max_value" | "min_value"), args=[ast.Name(id=name)]):
                types.add(name)
            case ast.Call(func=ast.Name(id=name)) if name in FOLDED_BUILTIN_TYPES:
                types.add(FOLDED_BUILTIN_TYPES[name])
    return types
