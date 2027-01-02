"""Operands made of constants, which source compilers below 0.4.0 replaced with their number."""

from __future__ import annotations

import ast
import re
import tokenize
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property

from ..analysis import SourceFacts, infer_expr_type, normalize_type
from ..constant_evaluation import folded_value
from ..models import Fix
from ..rule_registry import RuleContext
from ..source import (
    TextEdit,
    apply_edits,
    ast_offset,
    line_number,
    line_offsets,
    logical_statement_tokens,
    lone_cr_as_lf,
)
from ..versions import VyperVersion
from .compiler_loops import TypedCounters
from .numeric_types import (
    integer_value_fits_type,
    is_signed_integer_type,
)

_TYPE_LIMITS = frozenset({"max_value", "min_value"})
# Their arguments and result have one type.
_SAME_TYPE_BUILTINS = frozenset(
    {
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "max",
        "min",
        "unsafe_add",
        "unsafe_div",
        "unsafe_mul",
        "unsafe_sub",
    }
)
# Calls that source compilers replaced with their result if the arguments were constant.
_FOLDED_BUILTINS = frozenset(
    {
        "abs",
        "as_wei_value",
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "ceil",
        "floor",
        "keccak256",
        "len",
        "max",
        "max_value",
        "method_id",
        "min",
        "min_value",
        "pow_mod256",
        "sha256",
        "shift",
        "uint256_addmod",
        "uint256_mulmod",
        "uint2str",
    }
)
# The types the target gives those whose value may not be known.
_FOLDED_CALL_TYPES = {
    "as_wei_value": "uint256",
    "ceil": "int256",
    "floor": "int256",
    "len": "uint256",
    "pow_mod256": "uint256",
    "uint256_addmod": "uint256",
    "uint256_mulmod": "uint256",
}
# Those whose arguments the target types as `uint256` too.
_UINT256_CALLS = frozenset({"pow_mod256", "uint256_addmod", "uint256_mulmod"})
# Those whose result fits the type of their arguments.
_TYPE_KEEPING_CALLS = frozenset({"abs", "bitwise_and", "bitwise_or", "bitwise_xor", "max", "min"})
_INTEGER_TYPES = [f"{sign}int{bits}" for sign in ("", "u") for bits in range(8, 257, 8)]
_UNSAFE_OPERATORS = {
    "unsafe_add": ast.Add,
    "unsafe_div": ast.FloorDiv,
    "unsafe_mul": ast.Mult,
    "unsafe_sub": ast.Sub,
}
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow)
# Deeper than source compilers accept, with no risk to Python's recursion limit.
_MAX_DEPTH = 150
# Longer than any number in a valid contract, and short enough for Python to print.
_MAX_DIGITS = 1000
# Vyper's words that Python can't parse, and ones of the same length that it can.
_PYTHON_WORDS = {
    "log": "not",
    "extcall": "await  ",
    "staticcall": "await     ",
}
_PYTHON_BLOCKS = {"elif": "if  ", "else": "if 1"}


@dataclass(frozen=True)
class DeclaredConstant:
    type: str
    # Not known if the evaluator can't compute it.
    value: int | None
    # Whether the source compiler gave its number the declared type.
    keeps_type: bool


@dataclass(frozen=True)
class Statement:
    """A statement read as Python, whose nodes keep their positions in the source."""

    source: str
    start: int
    text: str
    tree: ast.Module

    @cached_property
    def _offsets(self) -> list[int]:
        return line_offsets(self.text)

    def span(self, node: ast.expr) -> tuple[int, int]:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return (
            self.start + ast_offset(self.text, self._offsets, node.lineno, node.col_offset),
            self.start + ast_offset(self.text, self._offsets, node.end_lineno, node.end_col_offset),
        )

    def source_of(self, node: ast.expr) -> str:
        return self.source[slice(*self.span(node))]


@dataclass
class OperandGroup:
    """Operands that share one type in a statement."""

    root: ast.expr
    operands: list[ast.expr] = field(default_factory=list)
    # Whether part of it is decided when the contract runs, so its type can matter.
    varies: bool = False
    # Whether an operation in it runs, whose result can depend on the type.
    computes: bool = False


@dataclass(frozen=True)
class Constants:
    """The integer constants of a module, and the elements of its lists of constants."""

    declared: dict[str, DeclaredConstant]
    # Every constant of the module, of any type.
    names: frozenset[str]
    version: VyperVersion | None
    values: dict[str, int] = field(default_factory=dict)
    # Those whose declaration the target may compute as another value, or that weren't read.
    changing: set[str] = field(default_factory=set)
    # Whether it reads a statement with a counter that the source compiler typed.
    beside_counter: bool = False

    @property
    def keeps_types(self) -> bool:
        return self.version is not None and self.version >= VyperVersion("0.3.4")

    @property
    def limits_keep_type(self) -> bool:
        return self.version is not None and self.version >= VyperVersion("0.3.8")

    @property
    def rounds_to_int256(self) -> bool:
        """Return whether `ceil` and `floor` had the type that they have in the target."""
        return self.version is not None and self.version >= VyperVersion("0.3.2")

    @classmethod
    def of(cls, rule_context: RuleContext, values: dict[str, int]) -> Constants:
        version = rule_context.compiler_facts.version or rule_context.migration.source_floor
        names = frozenset(
            name for name, kind in rule_context.facts.global_vars.items() if "constant" in kind
        )
        declared: dict[str, DeclaredConstant] = {}
        constants = cls(declared, names, version)

        def keeps(node: ast.expr) -> bool:
            match node:
                case ast.Name(id=name):
                    return name in declared and declared[name].keeps_type
                case ast.Call(func=ast.Name(id=name)):
                    return name in _TYPE_LIMITS and constants.limits_keep_type
            return constants.keeps_types

        def add(name: str, type_name: str, node: ast.expr) -> None:
            if isinstance(node, ast.List):
                for index, element in enumerate(node.elts):
                    add(f"{name}[{index}]", type_name, element)
                return
            value = values.get(name)
            if value is None:
                value = constants.value(node)
            if value is not None and not integer_value_fits_type(value, type_name):
                value = None
            declared[name] = DeclaredConstant(type_name, value, value is not None and keeps(node))
            if value is not None:
                constants.values[name] = value

        declarations = {
            name: (type_name, statement)
            for name, type_name, statement in _constant_declarations(rule_context)
        }
        constants.changing.update(names - declarations.keys())
        # A constant can be declared after one that names it.
        known = None
        while known != (declared, constants.changing):
            known = dict(declared), set(constants.changing)
            for name, (type_name, statement) in declarations.items():
                # Parsed again, since `_WithElements` changes what it reads.
                value = ast.parse(statement.text).body[0].value
                # An earlier rule may have cast the value to the declared type.
                match value:
                    case ast.Call(func=ast.Name(id="convert"), args=[converted, *_]):
                        value = converted
                inverts = _inverts(value)
                node = _WithElements(constants).visit(value)
                if constants.may_change(node) or (
                    inverts
                    and (not constants.limits_keep_type or constants.may_change_as_index(node))
                ):
                    constants.changing.add(name)
                if type_name is not None:
                    add(name, type_name, node)
        return constants

    def value(self, node: ast.expr) -> int | None:
        return folded_value(node, self.values, signed_invert=not self.limits_keep_type)

    def may_change(self, expression: ast.expr, *, indexes: bool = True) -> bool:
        """Return whether the target may read an index or a constant in it as another number.

        An index whose operands are typed as a group gets the source compiler's number.
        """
        return any(
            indexes and self.may_change_as_index(node.slice)
            if isinstance(node, ast.Subscript)
            else isinstance(node, ast.Name) and node.id.partition("[")[0] in self.changing
            for node in ast.walk(expression)
        )

    def may_change_as_index(self, node: ast.AST) -> bool:
        """Return whether a folded part has a step that its types or `uint256` can't hold."""
        if isinstance(node, ast.Name):
            return False
        if not self.may_be_folded(node):
            return _computes_numbers_alone(node, self) or any(
                map(self.may_change_as_index, ast.iter_child_nodes(node))
            )
        types = {name for step in ast.walk(node) if (name := self.type_of(step))}
        if not types and not _inverts(node):
            return False
        return not all(self._is_valid_in(node, name) for name in types | {"uint256"})

    def may_be_folded(self, node: ast.expr) -> bool:
        """Return whether the source compiler may have replaced an expression with its value."""
        match node:
            case ast.Constant():
                return True
            case ast.Name(id=name):
                return name in self.declared or name in self.names
            case ast.Attribute(value=value) | ast.UnaryOp(operand=value):
                return self.may_be_folded(value)
            case ast.BinOp(left=left, right=right):
                return self.may_be_folded(left) and self.may_be_folded(right)
            case ast.Subscript(value=value, slice=index):
                return self.may_be_folded(index) and self._may_have_folded_element(value)
            case ast.Call(func=ast.Name(id=name), args=arguments) if name in _FOLDED_BUILTINS:
                return name in _TYPE_LIMITS or all(map(self.may_be_folded, arguments))
        return False

    def _may_have_folded_element(self, node: ast.expr) -> bool:
        if isinstance(node, ast.List):
            # Beside a counter, the parts that run are settled too.
            quantifier = all if self.beside_counter else any
            return quantifier(map(self._may_have_folded_element, node.elts))
        return self.may_be_folded(node)

    def type_of(self, node: ast.AST) -> str | None:
        """Return the type that a constant or type limit has in the target."""
        match node:
            case ast.Name(id=name) if name in self.declared:
                return self.declared[name].type
            case ast.Call(func=ast.Name(id=name), args=[ast.Name(id=type_name)]) if (
                name in _TYPE_LIMITS
            ):
                return type_name
        return None

    def kept_type(self, node: ast.expr) -> str | None:
        """Return the type that the source compiler gave the number of this operand, if any."""
        keeps = (
            self.declared[node.id].keeps_type
            if isinstance(node, ast.Name) and node.id in self.declared
            else self.limits_keep_type
        )
        return self.type_of(node) if keeps else None

    def casts(self, statement: Statement, node: ast.expr, target: str | None) -> Iterator[TextEdit]:
        """Yield the edits that give an operand of known value its number in the target type."""
        if isinstance(node, ast.Constant):
            return
        typed = {step: name for step in ast.walk(node) if (name := self.type_of(step))}
        types = set(typed.values())
        value = self.value(node)
        if target is not None and self._is_valid_in(node, target):
            casts = [step for step, type_name in typed.items() if type_name != target]
        elif target is not None and len(types) == 1 and self._is_valid_in(node, min(types)):
            casts = [node]
        else:
            yield TextEdit(*statement.span(node), f"({value})" if value < 0 else str(value))
            return
        for step in casts:
            replacement = f"convert({statement.source_of(step)}, {target})"
            yield TextEdit(*statement.span(step), replacement)

    def is_valid_as(self, expression: str, type_name: str) -> bool:
        """Return whether the target computes a constant expression in this type alone."""
        node = parse_expression(expression)
        if node is None:
            return False
        types = {name for step in ast.walk(node) if (name := self.type_of(step))}
        return types <= {type_name} and self._is_valid_in(node, type_name)

    def is_same_in_any_type(self, node: ast.expr) -> bool:
        """Return whether numbers give one result in every type that can hold all of them."""
        steps = [node.left, *node.comparators] if isinstance(node, ast.Compare) else [node]
        return all(self._is_same_in_types(_Checked().visit(deepcopy(step))) for step in steps)

    def _is_same_in_types(self, node: ast.expr) -> bool:
        numbers = [self.value(number) for number in _numbers(node)]
        types = [
            name
            for name in _INTEGER_TYPES
            if all(value is not None and integer_value_fits_type(value, name) for value in numbers)
        ]
        return bool(types) and all(self._is_valid_in(node, name) for name in types)

    def _is_valid_in(self, node: ast.expr, type_name: str) -> bool:
        """Return whether the target can evaluate every step in one type."""
        match node:
            case ast.BinOp(left=left, right=right) if isinstance(node.op, _ARITHMETIC):
                steps = [left, right]
            case ast.Call(func=ast.Name(id="max" | "min"), args=steps):
                pass
            case ast.UnaryOp(op=ast.USub(), operand=operand) if is_signed_integer_type(type_name):
                steps = [operand]
            case ast.UnaryOp(op=ast.Invert(), operand=operand) if type_name == "uint256":
                steps = [operand]
            case ast.Constant() | ast.Name():
                steps = []
            case ast.Call(func=ast.Name(id="len")) if type_name == "uint256":
                steps = []
            case ast.Call() if self.type_of(node):
                steps = []
            case _:
                return False
        value = self.value(node)
        return (
            value is not None
            and integer_value_fits_type(value, type_name)
            and all(self._is_valid_in(step, type_name) for step in steps)
        )


def _constant_declarations(
    rule_context: RuleContext,
) -> Iterator[tuple[str, str | None, Statement]]:
    """Yield the name, the integer type if it has one, and the statement of each constant."""
    for statement in _statements(rule_context, top_level=True):
        match statement.tree.body:
            case [ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=ast.expr())]:
                declaration = re.match(
                    r"(?:public\()?constant\((?:(?:DynArray\[)?(u?int\d+)\b)?",
                    ast.unparse(annotation),
                )
                if declaration:
                    yield name, declaration[1], statement


def _inverts(tree: ast.AST) -> bool:
    return any(isinstance(node, ast.Invert) for node in ast.walk(tree))


def parse_expression(expression: str) -> ast.expr | None:
    """Read an expression as Python, unless Python can't parse it."""
    try:
        return ast.parse(f"({expression}\n)", mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _numbers(node: ast.expr) -> Iterator[ast.expr]:
    """Yield the operands of arithmetic, a negative literal as one number."""
    match node:
        case ast.BinOp(left=left, right=right):
            yield from _numbers(left)
            yield from _numbers(right)
        case ast.Call(func=ast.Name(id="max" | "min"), args=arguments):
            for argument in arguments:
                yield from _numbers(argument)
        case ast.UnaryOp(operand=operand) if not isinstance(operand, ast.Constant):
            yield from _numbers(operand)
        case _:
            yield node


class _Checked(ast.NodeTransformer):
    """Read unsafe arithmetic as checked arithmetic, which has the same result if it fits."""

    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        match node:
            case ast.Call(func=ast.Name(id=name), args=[left, right]) if name in _UNSAFE_OPERATORS:
                return ast.BinOp(left, _UNSAFE_OPERATORS[name](), right)
        return node


class _WithElements(ast.NodeTransformer):
    """Read the elements at fixed indexes of lists of constants as constants named like `L[0]`."""

    def __init__(self, constants: Constants) -> None:
        self.constants = constants

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and not self.constants.may_change(node):
            name = f"{node.value.id}[{self.constants.value(node.slice)}]"
            values = self.constants.values
            if name in values or any(key.startswith(name + "[") for key in values):
                return ast.copy_location(ast.Name(name), node)
        return node


def correct_folded_operands(
    rule_context: RuleContext,
    values: dict[str, int],
    edits: list[TextEdit],
    fixes: list[Fix],
    counters: TypedCounters,
) -> tuple[list[TextEdit], list[Fix]]:
    """Cast the constants in each group of operands as the source compiler typed their number.

    It gave the number the type of the variables beside it, so those are never cast.
    """
    constants = Constants.of(rule_context, values)
    if constants.version is not None and constants.version >= VyperVersion("0.4.0"):
        return edits, fixes
    proposed = dict(zip(edits, fixes, strict=True))
    kept = dict(proposed)
    for parsed in _statements(
        rule_context, top_level=False, annotations=counters.annotations
    ):
        statement = replace(parsed, tree=_WithElements(constants).visit(parsed.tree))
        types = _Types(constants, statement, rule_context.facts, counters)
        if types.has_counter:
            types = replace(types, constants=replace(constants, beside_counter=True))
        for expression in _expressions(statement.tree):
            decisions = [
                (replaced, [_casts(group, types, replaced) for group in groups])
                for groups, replaced in _decisions(expression, types, proposed)
            ]
            # A correct cast could make the target accept what isn't settled beside it.
            if any(
                None in casts or (any(casts) and not replaced and not types.has_counter)
                for replaced, casts in decisions
            ):
                continue
            # So could one beside an index that the target reads as another number.
            if decisions and constants.may_change(expression, indexes=not types.has_counter):
                continue
            for replaced, casts in decisions:
                for edit in replaced:
                    kept.pop(edit, None)
                for group_casts in casts:
                    kept.update(group_casts or {})
    return list(kept), list(kept.values())


@dataclass(frozen=True)
class _Types:
    """What gives the operands of a statement their type."""

    constants: Constants
    statement: Statement
    facts: SourceFacts
    counters: TypedCounters

    @cached_property
    def line(self) -> int:
        return line_number(self.statement.source, self.statement.start)

    @cached_property
    def has_counter(self) -> bool:
        start = self.statement.start
        return self.counters.in_span(start, start + len(self.statement.text))

    def of_variable(self, node: ast.expr) -> str | None:
        """Return the type of an operand that isn't folded, if it is known."""
        if counter_type := self.counters.type_at(*self.statement.span(node)):
            return counter_type
        name = ast.unparse(node).partition("[")[0]
        is_element = isinstance(node, ast.Subscript) and self.constants.keeps_types
        if "constant" in self.facts.global_vars.get(name, "") and not is_element:
            return None
        known = self._infer(node)
        return self._of_operands(node) if known is None and self.has_counter else known

    def _of_operands(self, node: ast.expr) -> str | None:
        """Return the type that a built-in or an operator gives its result."""
        match node:
            case ast.Attribute(value=ast.Name(id=name), attr=attribute) if (name, attribute) in {
                ("block", "gaslimit"),
                ("msg", "gas"),
            }:
                return "uint256"
            case ast.Call(func=ast.Name(id="ceil" | "floor")) if not self.constants.rounds_to_int256:
                return None
            case ast.Call(func=ast.Name(id=name)) if name in _FOLDED_CALL_TYPES:
                return _FOLDED_CALL_TYPES[name]
            case ast.Call(func=ast.Name(id="abs"), args=[value]):
                operands = [value]
            case _:
                operands = _operands_of_one_type(node)
        types = {
            self.of_variable(operand)
            for operand in operands
            if not self.constants.may_be_folded(operand)
        } - {None}
        return types.pop() if len(types) == 1 else None

    def of_target(self, value: ast.expr) -> str | None:
        """Return the type of what a whole value is assigned to, if it is an integer."""
        for statement in ast.walk(self.statement.tree):
            match statement:
                case (
                    ast.Assign(targets=[target], value=assigned)
                    | ast.AugAssign(target=target, value=assigned)
                    | ast.AnnAssign(target=target, value=assigned)
                ) if assigned is value:
                    type_name = self._infer(target)
                    return type_name if integer_value_fits_type(0, type_name or "") else None
        return None

    def _infer(self, node: ast.expr) -> str | None:
        line_vars = self.facts.vars_at_line(self.line)
        inferred = infer_expr_type(self.statement.source_of(node), line_vars, self.facts)
        return normalize_type(inferred) if inferred else None


def _expressions(tree: ast.AST) -> Iterator[ast.expr]:
    """Yield the whole expressions of a statement, such as the test and the body of an `if`."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.expr):
            yield node
        else:
            yield from _expressions(node)


def _decisions(
    expression: ast.expr, types: _Types, proposed: dict[TextEdit, Fix]
) -> Iterator[tuple[list[OperandGroup], dict[TextEdit, Fix]]]:
    """Yield the groups of an expression, those that share an edit together, with their edits."""
    constants, statement = types.constants, types.statement
    start = statement.start
    near = [
        edit for edit in proposed if start <= edit.start and edit.end <= start + len(statement.text)
    ]
    if not near and not types.has_counter:
        return
    undecided = [
        (group, {edit for edit in near if _concerns(edit, group, types)})
        for group in _groups(expression, constants)
    ]
    while undecided:
        group, edits = undecided.pop()
        groups = [group]
        while shared := [pair for pair in undecided if pair[1] & edits]:
            undecided = [pair for pair in undecided if pair not in shared]
            groups += [other for other, _ in shared]
            edits = edits.union(*(others for _, others in shared))
        if not types.has_counter and not any(
            _holds_declared_constant(group, constants) for group in groups
        ):
            edits = set()
        yield groups, {edit: proposed[edit] for edit in proposed if edit in edits}


def _holds_declared_constant(group: OperandGroup, constants: Constants) -> bool:
    return any(
        constants.type_of(step)
        for operand in group.operands
        if constants.may_be_folded(operand)
        for step in ast.walk(operand)
    )


def _concerns(edit: TextEdit, group: OperandGroup, types: _Types) -> bool:
    """Return whether an edit holds a group, or casts an operand or a part of a folded one."""
    statement = types.statement
    start, end = statement.span(group.root)
    return (edit.start <= start and end <= edit.end) or any(
        (edit.start, edit.end) == (left, right)
        or (
            left <= edit.start
            and edit.end <= right
            and (
                types.constants.may_be_folded(operand)
                or (types.has_counter and isinstance(operand, ast.Attribute))
            )
        )
        for operand in group.operands
        for left, right in [statement.span(operand)]
    )


def _cast_type(edit: TextEdit) -> str | None:
    cast = re.fullmatch(r"convert\(.*, (\w+)\)", edit.replacement, re.DOTALL)
    return cast[1] if cast else None


def _casts(
    group: OperandGroup, types: _Types, replaced: dict[TextEdit, Fix]
) -> dict[TextEdit, Fix] | None:
    """Return the casts for a group, or nothing if its type isn't known."""
    constants, statement = types.constants, types.statement
    if not any(map(constants.may_be_folded, group.operands)):
        return {}
    if not group.varies and not replaced:
        # Its one result is the same at any width, unless `~` is in it.
        return None if _inverts(group.root) else {}
    # Beside a counter, operands without a known type stay as written if nothing computes with
    # them: the target refuses them, or reads the same values.
    unsettled = (
        {}
        if types.has_counter
        and not replaced
        and not group.computes
        and not _inverts(group.root)
        else None
    )
    numbers, unknown = [], []
    target_type = types.of_target(group.root)
    variable_types: set[str | None] = set()
    kept_types: set[str | None] = {target_type} - {None}
    for operand in group.operands:
        kept_type = constants.kept_type(operand) if group.varies else None
        if kept_type is not None:
            kept_types.add(kept_type)
        elif constants.value(operand) is not None:
            numbers.append(operand)
        elif constants.may_be_folded(operand):
            unknown.append(operand)
        else:
            variable_types.add(types.of_variable(operand))
    group_types = variable_types | kept_types
    # An operand of unknown type has the type of what stands beside it.
    if len(group_types) > 1:
        group_types.discard(None)
    # The target types a folded call by itself, so only a variable tells what type it had.
    # It may also give `~` another value.
    if unknown and (not variable_types - {None} or any(map(_inverts, unknown))):
        return unsettled
    if not group_types and not group.varies:
        # Nothing but the edits tells the type of an argument or a returned value.
        cast_types = {_cast_type(edit) for edit in replaced} - {None}
        group_types = cast_types if len(cast_types) == 1 else set()
    # Before 0.3.4, numbers alone got a 256-bit type, which the target doesn't give them.
    untyped = (
        not group_types
        and group.varies
        and not constants.keeps_types
        and not (types.has_counter and constants.is_same_in_any_type(group.root))
    )
    if untyped:
        return None
    if len(group_types) > 1:
        return unsettled
    # Writing literals in another way could make the target accept what it refuses.
    if (
        types.has_counter
        and not group_types
        and not replaced
        and not _holds_declared_constant(group, constants)
    ):
        return {}
    target = next(iter(group_types), None)
    # The same goes for an operation on numbers alone inside a narrower one.
    if (
        not constants.keeps_types
        and target not in {None, "int256", "uint256"}
        and any(
            _computes_numbers_alone(node, constants)
            and not (types.has_counter and constants.is_same_in_any_type(node))
            for node in ast.walk(group.root)
        )
    ):
        return None
    if (
        numbers
        and group_types
        and not all(
            integer_value_fits_type(value or 0, target or "")
            for value in [0, *map(constants.value, numbers)]
        )
    ):
        return unsettled
    written = {(edit.start, edit.end): edit for edit in replaced if edit.replacement.isdecimal()}
    casts = [edit for operand in numbers for edit in constants.casts(statement, operand, target)]
    for operand in unknown:
        start, end = statement.span(operand)
        known = types.has_counter or isinstance(operand, ast.Name)
        operand_type = _folded_type(operand, constants) if known else None
        settled: list[TextEdit] = []
        if types.has_counter:
            settled += _settled(operand, operand_type or target, types)
            # The target folds what holds no cast, and else computes it within a type.
            if settled and _may_leave_type(operand, constants):
                return None
        elif operand_type in {None, target}:
            settled += [
                edit
                for edit in replaced
                if start <= edit.start and edit.end <= end and _cast_type(edit) == target
            ]
        if operand_type not in {None, target}:
            source = apply_edits(statement.source, settled)
            text = source[start : end + len(source) - len(statement.source)]
            settled = [TextEdit(start, end, f"convert({text}, {target})")]
        casts += settled
    result = {}
    for edit in casts:
        cast = written.get((edit.start, edit.end), edit)
        result[cast] = replaced.get(cast) or Fix(
            "VY052",
            types.line,
            "converted constant operand as the source compiler had folded it",
            statement.source[cast.start : cast.end],
            cast.replacement,
        )
    return result


def _settled(node: ast.expr, type_name: str, types: _Types) -> Iterator[TextEdit]:
    """Yield the casts that give a folded operand's parts of known value the type of its calls."""
    if types.constants.value(node) is not None:
        yield from types.constants.casts(types.statement, node, type_name)
        return
    match node:
        case ast.Call(func=ast.Name(id=name)) if name in _UINT256_CALLS:
            type_name = "uint256"
    for step in _steps(node):
        yield from _settled(step, type_name, types)


def _may_leave_type(operand: ast.expr, constants: Constants) -> bool:
    """Return whether a folded operand could compute what doesn't fit the type of its parts."""
    if isinstance(operand, ast.UnaryOp | ast.BinOp) and isinstance(operand.op, ast.USub | ast.Sub):
        return True
    return any(
        isinstance(node, ast.UnaryOp | ast.BinOp) and constants.value(node) is None
        for step in _steps(operand)
        for node in ast.walk(step)
    )


def _steps(node: ast.expr) -> list[ast.expr]:
    """Return the integer operands of a folded operation."""
    match node:
        case ast.BinOp(left=left, op=ast.LShift() | ast.RShift()):
            return [left]
        case ast.BinOp(left=left, right=right):
            return [left, right]
        case ast.UnaryOp(operand=operand):
            return [operand]
        case ast.Subscript(value=ast.List(elts=elements)):
            return elements
        case ast.Call(func=ast.Name(id="shift"), args=[value, _]):
            return [value]
        case ast.Call(func=ast.Name(id=name), args=arguments) if (
            name in _TYPE_KEEPING_CALLS | _UINT256_CALLS
        ):
            return arguments
    return []


def _folded_type(operand: ast.expr, constants: Constants) -> str | None:
    """Return the type that what is unknown in a folded operand has in the target, if it is one."""
    types: set[str | None] = set()
    steps = [operand]
    while steps:
        node = steps.pop()
        if constants.value(node) is not None:
            continue
        match node:
            case ast.Name():
                types.add(constants.type_of(node))
            case ast.Call(func=ast.Name(id=name)) if name in _FOLDED_CALL_TYPES:
                types.add(_FOLDED_CALL_TYPES[name])
            case _ if parts := _steps(node):
                steps += parts
            case _:
                return None
    return types.pop() if len(types) == 1 else None


def _computes_numbers_alone(node: ast.AST, constants: Constants) -> bool:
    """Return whether the source compiled an operation that has no operand but numbers."""
    match node:
        case ast.BinOp() | ast.Call(func=ast.Name(id="unsafe_add" | "unsafe_sub" | "unsafe_mul")):
            group = next(_groups(node, constants))
            return group.varies and all(map(constants.may_be_folded, group.operands))
    return False


def _groups(expression: ast.expr, constants: Constants) -> Iterator[OperandGroup]:
    """Yield the groups of an expression.

    An index has rules of its own, unless the source compiler typed a counter in the statement.
    """
    roots: list[ast.AST] = [expression]
    while roots:
        root = roots.pop()
        if not isinstance(root, ast.expr):
            roots.extend(ast.iter_child_nodes(root))
            continue
        group = OperandGroup(root)
        pending = [root]
        while pending:
            node = pending.pop()
            folded = constants.may_be_folded(node)
            shared = [] if folded else _operands_of_one_type(node)
            pending.extend(shared)
            if not shared:
                group.operands.append(node)
            # Comparisons of constants were folded too, to a bool.
            group.varies |= not folded and not isinstance(node, ast.Compare)
            group.computes |= not folded and _computes(node)
            if folded:
                continue
            children = [
                child
                for child in ast.iter_child_nodes(node)
                if isinstance(child, ast.expr | ast.keyword)
            ]
            if constants.beside_counter and shared:
                # The elements of a list in this group are in it, so the list has no other.
                children = [
                    part
                    for child in children
                    for part in (
                        child.elts
                        if isinstance(child, ast.List) and child not in shared
                        else [child]
                    )
                ]
            elif isinstance(node, ast.Subscript) and not constants.beside_counter:
                children = [] if shared else [node.value]
            roots.extend(child for child in children if child not in shared)
        yield group


def _computes(node: ast.expr) -> bool:
    match node:
        case ast.BinOp() | ast.UnaryOp(op=ast.USub() | ast.Invert()):
            return True
        case ast.Call(func=ast.Name(id=name)):
            return name in _UNSAFE_OPERATORS or name in {"bitwise_not", "shift"}
    return False


def _operands_of_one_type(node: ast.expr) -> list[ast.expr]:
    """Return the operands that share the type of each other, or of the node's result."""
    match node:
        case (
            ast.BinOp(left=value, op=ast.LShift() | ast.RShift())
            | ast.Call(func=ast.Name(id="shift"), args=[value, _])
            | ast.UnaryOp(op=ast.USub(), operand=value)
        ):
            operands = [value]
        case ast.BinOp(left=left, right=right) | ast.IfExp(body=left, orelse=right):
            operands = [left, right]
        case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[ast.List(elts=elements)]):
            operands = [node.left, *elements]
        case ast.Compare(ops=[ast.In() | ast.NotIn()]):
            operands = []
        case ast.Compare():
            operands = [node.left, *node.comparators]
        case ast.Subscript(value=ast.List(elts=elements)):
            operands = elements
        case ast.Call(func=ast.Name(id=name), args=arguments) if name in _SAME_TYPE_BUILTINS:
            operands = arguments
        case _:
            operands = []
    # A comparison's result is a bool, whatever its operands are.
    return [operand for operand in operands if not isinstance(operand, ast.Compare)]


def _statements(
    rule_context: RuleContext,
    *,
    top_level: bool,
    annotations: Sequence[tuple[int, int]] = (),
) -> Iterator[Statement]:
    """Yield the statements that Python can parse, at the top level or in functions.

    It reads the annotations of counters as blanks, which Python has no syntax for.
    """
    source, offsets = lone_cr_as_lf(rule_context.source), rule_context.line_offsets
    for tokens in logical_statement_tokens(source):
        if top_level != (tokens[0].start[1] == 0):
            continue
        if any(t.type == tokenize.NUMBER and len(t.string) > _MAX_DIGITS for t in tokens):
            continue
        start = offsets[tokens[0].start[0] - 1] + tokens[0].start[1]
        python = list(source[start : offsets[tokens[-1].end[0] - 1] + tokens[-1].end[1]])
        for token in tokens:
            words = _PYTHON_BLOCKS if token is tokens[0] else _PYTHON_WORDS
            word = words.get(token.string) or _PYTHON_WORDS.get(token.string)
            if word:
                position = offsets[token.start[0] - 1] + token.start[1] - start
                python[position : position + len(word)] = word
        for left, right in annotations:
            if start <= left and right <= start + len(python):
                python[left - start : right - start] = " " * (right - left)
        text = "".join(python) + ("\n    pass" if tokens[-1].string == ":" else "")
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        if _depth(tree) > _MAX_DEPTH:
            continue
        yield Statement(rule_context.source, start, text, tree)


def _depth(tree: ast.AST) -> int:
    depth, level = 0, [tree]
    while level:
        depth, level = depth + 1, [child for node in level for child in ast.iter_child_nodes(node)]
    return depth
