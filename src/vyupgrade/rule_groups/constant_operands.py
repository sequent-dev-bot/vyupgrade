"""Operands of old sources that are made only of constants, which their compilers folded."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import zip_longest

from ..analysis import SourceFacts, iterable_element_type
from ..constant_evaluation import UNSAFE_OPERATORS, folded_operands, folded_value
from ..rule_registry import RuleContext
from ..source import TextEdit, line_number, logical_statement_tokens, split_top_level_args
from .numeric_types import (
    integer_value_fits_type,
    is_signed_integer_type,
    is_unsigned_integer_type,
)
from .operand_kinds import (
    FOLDED_BUILTIN_TYPES,
    INTEGER_TYPES,
    TYPE_LIMITS,
    FoldedElement,
    ModuleConstants,
    OperandKind,
    ParsedStatement,
    Scope,
    constant_types,
    folded_steps,
    is_type_limit,
    operands_of_one_type,
    parse,
    parse_statement,
    split_one_line_block,
    type_operands,
)


def is_valid_in(part: ast.expr, type_name: str, values: dict[str, int]) -> bool:
    """Return whether the target can evaluate every step of a constant part in one type."""
    for step in _value_steps(part):
        value = folded_value(step, values)
        if value is None or not integer_value_fits_type(value, type_name):
            return False
        # Unsigned types have no negation, even of zero.
        if isinstance(step, ast.UnaryOp) and is_unsigned_integer_type(type_name):
            return False
        if _is_shift(step) and type_name not in {"int256", "uint256"}:
            return False
    return True


def _value_steps(node: ast.expr) -> Iterator[ast.expr]:
    """Yield the folded steps that share the type of the result: all but the amounts of shifts."""
    yield node
    for operand in [node.left] if _is_shift(node) else folded_operands(node):
        yield from _value_steps(operand)


def _is_shift(node: ast.AST) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift | ast.RShift)


@dataclass(frozen=True)
class CompoundConstant:
    """An operand with a typed constant and at least one operation on it."""

    start: int
    end: int
    node: ast.expr


@dataclass(frozen=True)
class ConstantCasts:
    """Cast constants by what the old compiler folded them into."""

    source: str
    constants: ModuleConstants
    # Those with a typed constant in them.
    statements: list[tuple[ParsedStatement, Scope]]
    compounds: list[CompoundConstant]
    # Operands of calls that have a type of their own, and statements that can't be read.
    closed: list[tuple[int, int]]

    def cast(
        self, start: int, end: int, target_type: str, *, literal: str | None = None
    ) -> list[TextEdit]:
        """Cast the constant at this span, or the whole operand it was folded into.

        In an operand with constants of several types, only this one is cast.

        The constant alone is written as `literal` if given.
        """
        name = self.source[start:end]
        compound = self._compound(start, end)
        node = compound.node if compound else ast.Name(name)
        value = folded_value(node, self.constants.values)
        if (
            self._is_closed(start, end)
            or (compound and value is None)
            or (value is not None and not integer_value_fits_type(value, target_type))
        ):
            return []
        single = TextEdit(start, end, literal or f"convert({name}, {target_type})")
        if compound is None:
            return [single]
        types = constant_types(node, self.constants.integers)
        signed_amount = any(
            _is_shift(step)
            and any(map(is_signed_integer_type, constant_types(step.right, self.constants.integers)))
            for step in folded_steps(node)
        )
        if (
            len(types) == 1
            and not signed_amount
            and is_valid_in(node, min(types), self.constants.values)
        ):
            text = self.source[compound.start : compound.end]
            whole = TextEdit(compound.start, compound.end, f"convert({text}, {target_type})")
            return [] if types == {target_type} else [whole]
        # A list element can't be cast to another type inside the operand.
        if not is_valid_in(node, target_type, self.constants.values) or any(
            isinstance(step, FoldedElement) and step.types - {target_type}
            for step in folded_steps(node)
        ):
            return []
        return [single]

    def _is_closed(self, start: int, end: int) -> bool:
        return any(left <= start and end <= right for left, right in self.closed)

    def _compound(self, start: int, end: int) -> CompoundConstant | None:
        return next(
            (part for part in self.compounds if part.start <= start and end <= part.end), None
        )


def constant_casts(rule_context: RuleContext, values: dict[str, int]) -> ConstantCasts:
    constants = ModuleConstants.of(rule_context, values)
    casts = ConstantCasts(rule_context.source, constants, [], [], [])
    for tokens in logical_statement_tokens(rule_context.source):
        typed = rule_context.facts.constant_types.keys() | TYPE_LIMITS
        if not tokens[0].start[1] or typed.isdisjoint(token.string for token in tokens):
            continue
        scope = Scope.at_line(rule_context, tokens[0].start[0], constants)
        for statement in split_one_line_block(tokens):
            parsed = parse_statement(rule_context, statement.tokens)
            if isinstance(parsed, tuple):
                casts.closed.append(parsed)
                continue
            parsed = scope.with_folded_elements(parsed)
            casts.statements.append((parsed, scope))
            casts.closed.extend(
                parsed.span(step)
                for node in ast.walk(parsed.tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id.startswith("unsafe_")
                for step in _result_steps(node)
                if isinstance(step, ast.Name) or is_type_limit(step)
            )
            casts.compounds.extend(
                CompoundConstant(*parsed.span(node), node)
                for node in _compounds(parsed.tree, scope)
            )
    return casts


def _compounds(node: ast.AST, scope: Scope) -> Iterator[ast.expr]:
    if (
        scope.kind(node) is OperandKind.FOLDED
        and folded_operands(node)
        and any(isinstance(step, ast.Name) or is_type_limit(step) for step in folded_steps(node))
    ):
        # The amount of a shift has a type of its own.
        yield from (step.right for step in folded_steps(node) if _is_shift(step))
        yield node
        return
    # An index has its own rules.
    children = [node.value] if isinstance(node, ast.Subscript) else ast.iter_child_nodes(node)
    for child in children:
        yield from _compounds(child, scope)


def _steps(node: ast.AST) -> Iterator[ast.AST]:
    yield node
    for operand in operands_of_one_type(node):
        # A comparison's result is a bool, whatever its operands are.
        if isinstance(operand, ast.Compare):
            yield operand
        else:
            yield from _steps(operand)


def _leaves(node: ast.AST) -> Iterator[ast.AST]:
    for step in _steps(node):
        if not operands_of_one_type(step) or (isinstance(step, ast.Compare) and step is not node):
            yield step


def _typed_parts(leaf: ast.AST) -> Iterator[ast.expr]:
    """Yield what gives a leaf its type: a power, shift or conditional has those of its parts."""
    match leaf:
        case (
            ast.Name()
            | ast.Attribute()
            | ast.Subscript()
            | ast.Call()
            | ast.Await()
            | FoldedElement()
        ):
            yield leaf
        case ast.BinOp() | ast.IfExp():
            for operand in type_operands(leaf):
                for inner in _leaves(operand):
                    yield from _typed_parts(inner)


def _operand_groups(tree: ast.AST) -> Iterator[ast.AST]:
    yield tree
    # With nothing beside a conditional, each of its arms stands alone.
    alone = isinstance(tree, ast.IfExp)
    for leaf in _leaves(tree):
        for node in ast.iter_child_nodes(tree) if alone else _inner_groups(leaf):
            yield from _operand_groups(node)


def _inner_groups(leaf: ast.AST) -> Iterator[ast.AST]:
    """Yield the groups below a leaf, without the operands that share its type."""
    if operands_of_one_type(leaf):
        yield leaf
        return
    shared = type_operands(leaf)
    for child in ast.iter_child_nodes(leaf):
        if child in shared:
            for inner in _leaves(child):
                yield from _inner_groups(inner)
        else:
            yield child


@dataclass(frozen=True)
class Peers:
    """What stands beside a name that needs another type."""

    # The type of the variables, or of the folded list elements and calls if there are none.
    type_name: str | None
    constant_types: frozenset[str]

    @property
    def unsigned_type(self) -> str | None:
        if self.type_name or not any(map(is_unsigned_integer_type, self.constant_types)):
            return self.type_name
        return "uint256"


def operands_to_cast(
    source: str,
    statement: ParsedStatement,
    infer_type: Callable[[str], str | None],
    scope: Scope,
) -> dict[tuple[int, int], Peers]:
    """Return the names beside an operand of another type, and what stands there.

    Names beside operands of an unknown type are left out, and so are those of `untyped_names`.
    """
    operands = {}
    for group in _operand_groups(statement.tree):
        parts = [part for leaf in _leaves(group) for part in _typed_parts(leaf)]
        kinds = {part: scope.kind(part) for part in parts}
        if OperandKind.UNKNOWN in kinds.values():
            continue
        types = {}
        element_types: set[str] = set()
        for part in parts:
            if isinstance(part, FoldedElement):
                element_types |= part.types
                continue
            text = source[slice(*statement.span(part))]
            types[part] = infer_type(text) or text
        variables = {types[part] for part in parts if kinds[part] is not OperandKind.FOLDED}
        folded_types = element_types | {
            FOLDED_BUILTIN_TYPES[node.func.id]
            for node in (*_steps(group), *parts)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FOLDED_BUILTIN_TYPES
        }
        # The target refuses an assertion that it can fold to false.
        if len({*types.values(), *folded_types}) > 1 or (
            not variables and isinstance(group, ast.Compare)
        ):
            calls = {
                types[part]
                for part in types
                if isinstance(part, ast.Call) and not is_type_limit(part)
            }
            fixed = variables or element_types
            peers = {name for name in fixed or calls if is_unsigned_integer_type(name)}
            peer_type = peers.pop() if len(peers) == 1 else None
            if (fixed and peer_type is None) or (not variables and _varies(group, scope)):
                continue
            peers_of_name = Peers(peer_type, frozenset({*types.values(), *folded_types}))
            operands.update(
                (statement.span(part), peers_of_name)
                for part in parts
                if isinstance(part, ast.Name)
            )
    return operands


def untyped_names(statement: ParsedStatement, scope: Scope) -> Iterator[tuple[int, int]]:
    """Yield the constants in comparisons of constants that depend on a condition or a shift.

    The source compiler chose their type from their values, and no cast has that type.
    """
    for group in _operand_groups(statement.tree):
        parts = [part for leaf in _leaves(group) for part in _typed_parts(leaf)]
        if (
            isinstance(group, ast.Compare)
            and _varies(group, scope)
            and all(scope.kind(part) is OperandKind.FOLDED for part in parts)
        ):
            yield from (statement.span(part) for part in parts)


def destination_types(
    source: str, statement: ParsedStatement, infer_type: Callable[[str], str | None], facts: SourceFacts
) -> dict[tuple[int, int], str | None]:
    """Return the names that must have the type of where their value goes, with that type if known.

    A value goes to a variable, a parameter, a struct field, an element of a list or the caller.
    """
    names: dict[tuple[int, int], str | None] = {}

    def add(value: ast.expr | None, type_name: str | None) -> None:
        if isinstance(value, ast.List):
            for element in value.elts:
                add(element, iterable_element_type(type_name))
        elif isinstance(value, ast.Tuple):
            types = split_top_level_args(type_name[1:-1]) if type_name else None
            for element, element_type in zip_longest(value.elts, types or []):
                add(element, element_type)
        elif value is not None and not isinstance(value, ast.Compare):
            names.update(
                (statement.span(step), type_name)
                for step in _result_steps(value)
                if isinstance(step, ast.Name)
            )

    for node in ast.walk(statement.tree):
        match node:
            case ast.Assign(targets=[target]) | ast.AugAssign(target=target) | ast.AnnAssign(target=target):
                add(node.value, infer_type(source[slice(*statement.span(target))]))
            case ast.Return(value=value):
                add(value, facts.return_type_at_line(line_number(source, statement.start)))
            case ast.Call(func=ast.Name(id=name), args=[ast.Dict(keys=keys, values=values)]):
                fields = facts.struct_fields.get(name, {})
                for key, value in zip(keys, values, strict=True):
                    add(value, fields.get(key.id) if isinstance(key, ast.Name) else None)
            case (
                ast.BinOp(op=ast.LShift() | ast.RShift(), right=part)
                | ast.Call(func=ast.Name(id="shift"), args=[_, part])
                | ast.Subscript(slice=part)
            ):
                add(part, None)
            case ast.Call() if not operands_of_one_type(node):
                parameters = _parameters(source, statement, node.func, infer_type, facts)
                types = list(parameters.values())[: len(node.args)]
                for argument, type_name in zip_longest(node.args, types):
                    add(argument, type_name)
                for keyword in node.keywords:
                    add(keyword.value, parameters.get(keyword.arg))
    return names


def _result_steps(node: ast.AST) -> Iterator[ast.AST]:
    """Yield the steps that share the type of the result."""
    match node:
        case ast.Subscript(value=ast.List(elts=operands)):
            pass
        case ast.Call(func=ast.Name(id="shift"), args=[value, _]):
            operands = [value]
        case _:
            operands = type_operands(node)
    yield node
    for operand in operands:
        yield from _result_steps(operand)


# The parameter of built-ins that take one integer type.
_BUILTIN_PARAMETERS = {"abs": {"x": "int256"}, "isqrt": {"x": "uint256"}}


def _parameters(
    source: str,
    statement: ParsedStatement,
    function: ast.expr,
    infer_type: Callable[[str], str | None],
    facts: SourceFacts,
) -> dict[str, str]:
    match function:
        case ast.Name(id=name):
            return _BUILTIN_PARAMETERS.get(name) or facts.struct_fields.get(name, {})
        case ast.Attribute(value=ast.Name(id="self"), attr=name):
            return facts.function_params.get(name, {})
        case ast.Attribute(value=ast.Call(func=ast.Name(id=interface)), attr=name):
            return facts.interface_params.get(interface, {}).get(name, {})
        case ast.Attribute(value=receiver, attr=name):
            interface = infer_type(source[slice(*statement.span(receiver))]) or ""
            return facts.interface_params.get(interface, {}).get(name, {})
    return {}


def _varies(group: ast.AST, scope: Scope) -> bool:
    """Return whether the source compiler couldn't fold one of the operands."""
    return any(scope.kind(leaf) is not OperandKind.FOLDED for leaf in _leaves(group))


def changed_unsafe_widths(rule_context: RuleContext, values: dict[str, int]) -> Iterator[int]:
    """Yield where an `unsafe_*` call on constants could wrap at another width in the target.

    Old compilers chose the width from the folded operands. The target takes the declared types,
    and the numbers as they are written.
    """
    constants = ModuleConstants.of(rule_context, values)
    for tokens in logical_statement_tokens(rule_context.source):
        if UNSAFE_OPERATORS.keys().isdisjoint(token.string for token in tokens):
            continue
        scope = Scope.at_line(rule_context, tokens[0].start[0], constants)
        for statement in split_one_line_block(tokens):
            parsed = parse_statement(rule_context, statement.tokens)
            if isinstance(parsed, tuple):
                continue
            parsed = scope.with_folded_elements(parsed)
            for steps in _unfolded_groups(parsed.tree, scope):
                call = next(filter(_is_unsafe_call, steps), None)
                if call and not _has_fixed_type(steps, scope) and not fits_every_width(steps, values):
                    yield parsed.span(call)[0]


def _has_fixed_type(steps: list[ast.AST], scope: Scope) -> bool:
    """Return whether the operands surely have the same type in the source and the target."""
    kinds = {step: scope.kind(step) for step in steps if not _unfolded_operands(step, scope)}
    if OperandKind.TYPED in kinds.values():
        return True
    unknown = OperandKind.UNKNOWN in kinds.values()
    folded = [leaf for leaf, kind in kinds.items() if kind is OperandKind.FOLDED]
    if scope.keeps_types and not unknown and any(_keeps_type(leaf, scope) for leaf in folded):
        return True
    if unknown or any(map(_has_declared_type, folded)):
        return False
    # The target takes the type of a bare number from every number it is computed from.
    return (
        OperandKind.COUNTER not in kinds.values()
        and scope.keeps_types
        and _fit_the_same_types(
            [folded_value(leaf, {}) for leaf in folded],
            [folded_value(step, {}) for leaf in folded for step in folded_steps(leaf)],
        )
    )


def _keeps_type(leaf: ast.expr, scope: Scope) -> bool:
    """Return whether the source compiler gave the number in place of this operand its type."""
    match leaf:
        case FoldedElement(keeps_type=keeps_type):
            return keeps_type
        case ast.Name(id=name):
            return name not in scope.constants.numbers
    return is_type_limit(leaf) and scope.limits_keep_type


_NO_NAMES = Scope(
    ModuleConstants({}, (), (), {}),
    (),
    (),
    keeps_types=False,
    limits_keep_type=False,
    inverts_as_uint256=False,
)


def literal_call_fits_every_width(call: str) -> bool:
    """Return whether an `unsafe_*` call on number literals has the same value in any type."""
    match parse(call):
        case ast.Module(body=[ast.Expr(value=node)]):
            return fits_every_width(list(_unfolded_steps(node, _NO_NAMES)), {})
    # An external call, or a line break that only the parentheses around it allow.
    return False


def fits_every_width(steps: list[ast.AST], values: dict[str, int]) -> bool:
    """Return whether every step fits each type that can hold all the operands."""
    results = {
        step: folded_value(step, values)
        for step in steps
        if isinstance(step, ast.expr) and not isinstance(step, (ast.Compare, ast.IfExp))
    }
    operands = [results[step] for step in results if not _holds_unsafe_call(step)]
    return _fit_the_same_types(operands, list(results.values()))


def _fit_the_same_types(operands: list[int | None], values: list[int | None]) -> bool:
    """Return whether each type that can hold all the operands can hold all the values."""
    return None not in values and all(
        integer_value_fits_type(value, type_name)
        for type_name in INTEGER_TYPES
        if all(integer_value_fits_type(operand, type_name) for operand in operands)
        for value in values
    )


def _is_unsafe_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in UNSAFE_OPERATORS
    )


def _holds_unsafe_call(node: ast.AST) -> bool:
    return any(_is_unsafe_call(inner) for inner in ast.walk(node))


def _unfolded_operands(node: ast.AST, scope: Scope) -> list[ast.expr]:
    """Return the operands that share the node's type, unless the source compiler folded it."""
    return [] if scope.kind(node) is OperandKind.FOLDED else type_operands(node)


def _unfolded_steps(node: ast.AST, scope: Scope) -> Iterator[ast.AST]:
    yield node
    for operand in _unfolded_operands(node, scope):
        yield from _unfolded_steps(operand, scope)


def _unfolded_groups(node: ast.AST, scope: Scope) -> Iterator[list[ast.AST]]:
    """Yield the steps of each expression in a node whose operands must have one type."""
    steps = list(_unfolded_steps(node, scope))
    yield steps
    for step in steps:
        for child in ast.iter_child_nodes(step):
            if child not in steps:
                yield from _unfolded_groups(child, scope)


def _has_declared_type(operand: ast.expr) -> bool:
    return any(
        isinstance(step, ast.Name | FoldedElement)
        or is_type_limit(step)
        or (isinstance(step, ast.Call) and step.func.id in FOLDED_BUILTIN_TYPES)
        for step in folded_steps(operand)
    )
