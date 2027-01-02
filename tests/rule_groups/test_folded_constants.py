import pytest

from vyupgrade.models import CompilerFacts
from vyupgrade.rules import apply_rules
from vyupgrade.versions import VyperVersion

CONSTANTS = """
SMALL: constant(uint8) = 100
SIGNED: constant(int8) = 100
WIDE: constant(uint256) = 7
TWO: constant(int256) = 2
THREE: constant(int256) = 3
SEVEN: constant(int256) = 7
UNKNOWN: constant(uint256) = as_wei_value(7, "wei")
LIST: constant(uint8[2]) = [100, 2]
INVERTED: constant(uint256) = ~5 % 3
WIDE_LIST: constant(uint256[2]) = [10, 20]
INVERTED_LIST: constant(uint256[2]) = [~5 % 3, 2]
struct Pair:
    a: uint256
    b: uint256
INVERTED_BOOL: constant(bool) = ~0 < 5
INVERTED_PAIR: constant(Pair) = Pair({a: ~5 % 3, b: 2})
EARLY: constant(uint256) = LATE + 1
LATE: constant(uint256) = ~5 % 3
"""


def _migrated_line(config, line: str, version: str) -> str:
    source = f"""# @version {version}
{CONSTANTS}
x: uint256

@external
def f(n: uint8, i: int256, u: uint256) -> int256:
    {line}
    return 0
"""
    result = apply_rules(source, config())
    assert apply_rules(result.source, config()).source == result.source
    return result.source.split("-> int256:\n")[1].removesuffix("    return 0\n").strip()


@pytest.mark.parametrize(
    ("version", "line", "expected"),
    [
        # A variable keeps its width, so its arithmetic still reverts.
        ("0.3.1", "assert 1 <= (n * WIDE)", "assert 1 <= (n * convert(WIDE, uint8))"),
        ("0.3.10", "assert 1 <= (n * (WIDE + 1))", "assert 1 <= (n * (convert(WIDE, uint8) + 1))"),
        ("0.3.10", "assert 1 <= (n * UNKNOWN)", "assert 1 <= (n * convert(UNKNOWN, uint8))"),
        # So does one in a one-line `if`.
        ("0.3.1", "if 1 <= (n * WIDE): self.x = 1", "if 1 <= (n * convert(WIDE, uint8)): self.x = 1"),
        # A part below zero was folded, so the whole operand is cast.
        (
            "0.3.10",
            "self.x *= (TWO - max(THREE, 3)) + max(SEVEN, TWO)",
            "self.x *= convert((TWO - max(THREE, 3)) + max(SEVEN, TWO), uint256)",
        ),
        # No cast keeps the number of an operand with two types, one step of which is too big.
        ("0.3.10", "assert n <= SMALL * 3 - (WIDE + 93)", "assert n <= 200"),
        # Numbers alone had the smallest type that holds them, here int8.
        (
            "0.3.10",
            "return convert((SMALL + 0 if i > 0 and n == SMALL else 3) + 100, int256)",
            "return convert((100 if i > 0 and n == SMALL else 3) + 100, int256)",
        ),
        (
            "0.3.10",
            "assert 1 <= (n + len(b'ab') * (WIDE + 0))",
            "assert 1 <= (n + convert(len(b'ab') * (WIDE + 0), uint8))",
        ),
        # A cast for an index doesn't undo the number that holds its element.
        ("0.3.10", "assert (127 * LIST[TWO - 1]) >= SMALL", "assert (254) >= 100"),
        # Numbers that need no cast don't keep the product from being corrected.
        (
            "0.3.1",
            "assert 1 <= (n * WIDE) and 1 + 1 == 2",
            "assert 1 <= (n * convert(WIDE, uint8)) and 1 + 1 == 2",
        ),
        # `~7` was 2**256 - 8 from 0.3.8, and -8 before.
        ("0.3.10", "self.x *= (TWO - max(THREE, 3)) + (~SEVEN & 15)", "self.x *= 7"),
        ("0.3.7", "assert i < ~SEVEN + WIDE", "assert i < (-1)"),
    ],
)
def test_constants_take_the_type_beside_them(config, version, line, expected) -> None:
    assert _migrated_line(config, line, version) == expected


@pytest.mark.parametrize(
    ("version", "line", "unchanged"),
    [
        # The width of the sum isn't known, so the condition isn't corrected on its own.
        (
            "0.3.10",
            "return convert((len(method_id('f()')) if i > 0 and n == SMALL else 0) + 127, int256)",
            "convert(SMALL, int256)",
        ),
        # A folded call doesn't tell the type of the constants beside it.
        ("0.3.10", "t: int256 = 1 if unsafe_add(SMALL + 0, len(uint2str(1))) > 0 else 0", "convert(SMALL, int256)"),
        # Before 0.3.4, numbers alone had 256 bits.
        ("0.3.3", "t: int256 = 1 if unsafe_add(SMALL + 0, 50) > 0 else 0", "convert(SMALL, int256)"),
        ("0.3.3", "q: uint8 = unsafe_mul(SIGNED + 0, 7) + LIST[0]", "convert(SIGNED, uint256)"),
        # The target would read another element, or fail below zero.
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + LIST[max(~0, 1)]", "convert(THREE, uint256)"),
        ("0.3.10", "self.x *= (TWO - max(THREE, 3)) + LIST[TWO - 3 + 2]", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + INVERTED", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + WIDE_LIST[INVERTED % 3]", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + 3 + INVERTED_LIST[u] % 3", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + THREE + convert(INVERTED_BOOL, uint256)", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + THREE + u + INVERTED_PAIR.a", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + THREE + u + EARLY", "convert(THREE, uint256)"),
        ("0.3.7", "self.x *= (TWO - max(THREE, 3)) + THREE + u + ~5 % as_wei_value(3, 'wei')", "convert(THREE, uint256)"),
        ("0.3.3", "self.x *= (TWO - max(THREE, 3)) + THREE + WIDE_LIST[convert(unsafe_mul(100, 3), uint128) % 3]", "convert(THREE, uint256)"),
    ],
)
def test_unknown_widths_keep_casts_that_the_target_refuses(config, version, line, unchanged) -> None:
    assert unchanged in _migrated_line(config, line, version)


@pytest.mark.parametrize(
    "declaration",
    [
        "A: constant(uint8) = convert()",
        f"A: constant(uint{2**64}) = 1",
        f"A: constant(uint{'9' * 4301}) = 1",
        f"A: constant(uint8) = max_value(uint{'9' * 4301})",
        f"A: constant(uint8[0x{'f' * 4000}]) = [1]",
        "L: constant(uint256[1]) = [1]\nA: constant(uint256) = B\nB: constant(uint256) = A + 1\nA: constant(uint256) = L[0]",
        f"A: constant(uint256) = {'max(' * 180}1{', 1)' * 180}",
        f"A: constant(uint256[{'(1 < ' * 195}1{')' * 195}]) = [1]",
    ],
)
def test_invalid_constants_are_left_to_the_compiler(config, declaration) -> None:
    source = f"# @version 0.3.10\n{declaration}\n"

    assert declaration in apply_rules(source, config()).source


@pytest.mark.parametrize(
    ("statement", "refused"),
    [
        ("self.n = convert(unsafe_add(100, 50), int256)", True),
        ("self.n = convert(unsafe_add(1000 - 900, 50), int256)", True),
        ("self.n = convert(unsafe_sub(-100, 50), int256)", True),
        ("self.n = convert(unsafe_div(0 if u > 1 else -128, -1), int256)", True),
        ("self.n = convert(unsafe_add(127, len(method_id('foo()'))), int256)", True),
        ("self.n = convert(unsafe_add(B, C), int256)", True),
        ("self.n = convert(unsafe_add(B + 0, 50), int256)", True),
        ("self.n = convert(unsafe_add(L[0], L[1]), int256)", True),
        ("self.n = convert(unsafe_sub(min_value(uint16), 1), int256)", True),
        ("self.u = unsafe_add(MAX_UINT256, 1)", True),
        ("self.n = convert(unsafe_add(MAX_INT128, 1), int256)", True),
        ("self.n = convert(unsafe_sub(MIN_INT128, 1), int256)", True),
        ("self.n = convert(unsafe_add(127, len(S)), int256)", True),
        ("self.n = convert(unsafe_add([1000 - 900, 50][u], 100), int256)", True),
        ("self.u = unsafe_add(1 << 2, 1)", True),
        ("self.n = convert(unsafe_add([[100, 50], [u, 1]][0][0], 50), int256)", True),
        ("self.n = convert(unsafe_add([[100, 50], [u, 1]][0][u], 50), int256)", True),
        ("self.n = convert(unsafe_add([[100, 50], [u, 1]][[1, 0][1]][0], 50), int256)", True),
        ("self.n = convert(unsafe_add([[100, 50], [u, 1]][len(S) - 4][0], 50), int256)", True),
        ("self.u = unsafe_add([[u, 100], [u, 50]][len(S) - 4][1], 50)", True),
        ("self.n = convert(unsafe_add([[u, 1], [100, 50]][len(S) - 3][u], 50), int256)", True),
        ("self.u = unsafe_add(u, [10, 20][INVERTED])", True),
        ("self.u = unsafe_add(u, [10, 20][~5 % 3])", True),
        ("self.u = unsafe_add(~[[u, 5], [u, 6]][len(S) - 4][1] % 3, u)", True),
        ("self.u = unsafe_add(u, [10, 20][[0, 1][INVERTED]])", True),
        ("self.n = convert(unsafe_add([max(100, 50), max(u, 1)][0], 50), int256)", True),
        ("self.u = unsafe_add([[u, 1], [2, 3]][1][0] + 1, 1)", True),
        ("self.u = unsafe_add(u, ~[[5, 6], [u, 1]][0][0] % 3)", True),
        ("self.u = unsafe_add(u, 1 if ~5 % 3 == 2 else 2)", True),
        ("self.u = unsafe_add(u, self.xs[unsafe_add(0, 1)])", True),
        ("for i in range(1): self.u = unsafe_add(1, 2)", True),
        ("for i in range(unsafe_add(1, 2), bound=10): pass", True),
        # Later rules cast the constants in these two.
        ("for i in range(u if unsafe_add(W, 1) == 0 else 1, bound=10): pass", True),
        ("self.u = self.o.xs[unsafe_sub(0, max_value(int256)) % 5 + 2]", True),
        # These operands may have another value in the target.
        ("self.u = unsafe_add(u, ~5 % 3)", True),
        ("self.u = unsafe_add(u, INVERTED)", True),
        ("self.u = unsafe_add(u, 1)", False),
        ("self.u = unsafe_add(u, 1 + 1)", False),
        ("self.u = unsafe_add(u, U)", False),
        ("self.u = unsafe_add(~u, 1)", False),
        ("self.u = unsafe_add(u if u > 1 else 1, 2)", False),
        ("self.u = unsafe_add(len(msg.data), 127)", False),
        ("self.u = unsafe_add([u, 1][0], 1)", False),
        ("self.u = unsafe_add([[u, 1], [2, 3]][0][0] + 1, 1)", False),
        ("self.u = unsafe_add([[u, 1], [2, 3]][self.u][0], 1)", False),
        ("self.u = unsafe_add([u, 1][[1, 0][1]], 1)", False),
        ("self.u = unsafe_add([[u, 100], [u, 50]][len(S) - 4][0], 50)", False),
        ("self.u = unsafe_add([self.xs[INVERTED], u][1], 1)", False),
        ("self.u = unsafe_add(~[[u, 1], [u, 2]][len(S) - 4][0], 1)", False),
        ("self.u = unsafe_add(u, self.xs[[u, U][0]])", False),
        ("self.u = unsafe_add(OWNER.balance, 1)", False),
        ("self.u = unsafe_add(~OWNER.balance % 3, 1)", False),
        ("self.u = unsafe_add(u, self.xs[OWNER.balance % U])", False),
        ("self.u = unsafe_add(u, 1 if ~u == 0 else 2)", False),
        ("self.u = unsafe_add(u, [1, 2][~u % 2])", False),
        ("self.u = unsafe_add(u, ~[5, 6][u] % 3)", False),
        ("self.n = convert(unsafe_add(L[u], 100), int256)", False),
        ("self.u = unsafe_add(max_value(uint256) >> u, 1)", False),
        ("self.u = unsafe_add(shift(max_value(uint256), -self.i), 1)", False),
        ("self.u = self.xs[unsafe_add(u, 1)]", False),
        ("for i in range(unsafe_add(u, 1), bound=10): pass", False),
    ],
)
def test_unsafe_call_is_refused_when_it_works_on_numbers_alone(
    config, statement: str, refused: bool
) -> None:
    source = f"""# @version 0.3.7
B: constant(int8) = 50
C: constant(int8) = 120
L: constant(int8[2]) = [100, 50]
U: constant(uint256) = 1
W: constant(uint8) = 255
(S): constant(String[4]) = "abcd"
OWNER: constant(address) = 0x000000000000000000000000000000000000dEaD
INVERTED: constant(uint256) = ~5 % 3
struct O:
    xs: uint256[8]
i: int128
n: int256
u: uint256
xs: uint256[256]
o: O

@external
def f(u: uint256):
    {statement}
"""
    result = apply_rules(source, config())

    assert result.unsafe_arithmetic_width is refused
    assert [diag.line for diag in result.diagnostics if diag.rule == "VYD027"] == [20] * refused


@pytest.mark.parametrize(
    ("operand", "refused"),
    [
        ("LIMITS.balance", True),
        ("(LIMITS).balance", True),
        ("MORE[0].balance", True),
        ("CONFIG.limits.balance", True),
        ("CONFIGS[0].more[1].balance", True),
        ("[LIMITS, MORE[0]][1].balance", True),
        ("[LIMITS, MORE[0]][len(S)].balance", True),
        ("[given, LIMITS][1].balance", True),
        ("[LIMITS, MORE[0]][n].balance", True),
        ("(LIMITS if n > 0 else MORE[0]).balance", True),
        ("~LIMITS.balance % 3", True),
        ("OWNER.balance", False),
        ("TREASURY.balance", False),
        ("LIMITS.owner.balance", False),
        ("OWNERS[1].balance", False),
        ("CONFIG.limits.owner.balance", False),
        ("CONFIGS[0].owners[1].balance", False),
        ("CONFIGS[0].more[1].owner.balance", False),
        ("[OWNER, TREASURY][len(S)].balance", False),
        ("[OWNERS, [OWNER, TREASURY]][len(S)][1].balance", False),
        ("(OWNER if n > 0 else TREASURY).balance", False),
        ("(given if n > 0 else LIMITS).balance", False),
        ("[given, LIMITS][n].balance", False),
        ("[given, LIMITS][0].balance", False),
        ("MORE[n].balance", False),
        ("~OWNER.balance % 3", False),
        ("~CONFIGS[0].owners[1].balance % 3", False),
    ],
)
def test_struct_field_named_like_an_address_member_is_a_number(
    config, operand: str, refused: bool
) -> None:
    address = "0x000000000000000000000000000000000000dEaD"
    limits = f"Limits({{balance: 0, owner: {address}}})"
    settings = (
        f"Settings({{limits: {limits}, more: [{limits}, {limits}], owners: [{address}, {address}]}})"
    )
    source = f"""# @version >=0.3.8
struct Limits:
    balance: uint256
    owner: address
struct Settings:
    limits: (Limits)  # parenthesized
    more: DynArray[(Limits), 2]
    owners: (address) [2]
owner: uint256
(OWNER): constant(address) = {address}
TREASURY: public(constant(address)) = {address}
OWNERS: constant(address[2]) = [{address}, {address}]
LIMITS: constant((Limits)) = {limits}
MORE: constant(Limits[1]) = [{limits}]
CONFIG: constant(Settings) = {settings}
CONFIGS: constant(Settings[1]) = [{settings}]
S: constant(String[1]) = "a"

@external
def f(given: Limits, n: uint256) -> uint256:
    return unsafe_add({operand}, 1)
"""
    assert apply_rules(source, config()).unsafe_arithmetic_width is refused


@pytest.mark.parametrize(
    ("call", "refused"),
    [
        ("unsafe_add(~CONFIG.size % 3, 1)", True),
        ("unsafe_add(~CONFIG.size % 3, n)", False),
        ("unsafe_add(CONFIG.sizes[1], 1)", True),
        ("unsafe_add(CONFIG.sizes[n], 1)", False),
        ("unsafe_add([5, 6][CONFIG.size], 1)", True),
        ("unsafe_add([5, n][CONFIG.size], 1)", False),
    ],
)
def test_field_of_a_constant_struct_is_a_number_that_was_never_folded(
    config, call: str, refused: bool
) -> None:
    source = f"""# @version 0.3.4
struct Config:
    size: uint256
    sizes: uint256[2]
CONFIG: constant(Config) = Config({{size: 1, sizes: [1, 2]}})

@external
def f(n: uint256) -> uint256:
    return {call}
"""
    assert apply_rules(source, config()).unsafe_arithmetic_width is refused


def test_field_of_an_imported_struct_is_a_number(config) -> None:
    source = """# @version >=0.3.8
import limits
LIMITS: constant(limits.Limits) = limits.Limits(balance=0)

@external
def f() -> uint256:
    return unsafe_add(LIMITS.balance, 1)
"""
    assert apply_rules(source, config()).unsafe_arithmetic_width


@pytest.mark.parametrize("declaration", ["A: constant() = 1", "A: public(constant()) = 1"])
def test_constant_without_a_type_is_left_to_the_compiler(config, declaration: str) -> None:
    source = f"# @version 0.3.10\n{declaration}\n"

    assert declaration in apply_rules(source, config()).source


@pytest.mark.parametrize(("compiler", "refused"), [(None, True), ("0.3.10", True), ("0.4.0", False)])
def test_unsafe_call_without_a_version_line_follows_the_compiler_that_succeeded(
    config, compiler: str | None, refused: bool
) -> None:
    source = "@external\n@pure\ndef f() -> int256:\n    return convert(unsafe_add(100, 50), int256)\n"
    facts = CompilerFacts(compiler_version=VyperVersion(compiler) if compiler else None)

    result = apply_rules(source, config(), compiler_facts=facts)

    assert result.unsafe_arithmetic_width is refused
