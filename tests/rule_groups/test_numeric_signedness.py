from __future__ import annotations

import pytest

from vyupgrade.rules import apply_rules


def test_mixed_signedness_rewrite_ignores_docstrings(config) -> None:
    source = '''# @version 0.3.10
SIGNED: constant(int128) = 1

@external
def f():
    """
    documented: uint256 = SIGNED
    """
    actual: uint256 = SIGNED
'''
    selected = config(source_version="0.3.10", select=frozenset({"VY052"}))

    first = apply_rules(source, selected)
    second = apply_rules(first.source, selected)

    assert "documented: uint256 = SIGNED" in first.source
    assert "documented: uint256 = convert" not in first.source
    assert "actual: uint256 = convert(SIGNED, uint256)" in first.source
    assert second.source == first.source


def test_signed_constant_converted_in_uint_arithmetic(config) -> None:
    source = """# @version 0.2.8
N_COINS: constant(int128) = 3

@external
def f(fee: uint256) -> uint256:
    adjusted: uint256 = fee * N_COINS / (4 * (N_COINS - 1))
    for i in range(N_COINS):
        pass
    return adjusted
"""

    result = apply_rules(source, config())

    assert (
        "fee * convert(N_COINS, uint256) // (convert(4 * (N_COINS - 1), uint256))" in result.source
    )
    assert "for i: int128 in range(N_COINS):" in result.source


def test_signed_constant_converted_in_uint_assignment(config) -> None:
    source = """# @version 0.2.8
MAX_COINS: constant(int128) = 8

@external
def f() -> uint256:
    n_coins: uint256 = MAX_COINS
    return n_coins
"""

    result = apply_rules(source, config())

    assert "n_coins: uint256 = convert(MAX_COINS, uint256)" in result.source


def test_signed_constant_does_not_rewrite_struct_literal_key(config) -> None:
    source = """# @version 0.2.8
expanse: public(int128)

struct Lode:
    expanse: int128
    total: uint256

lodes: Lode[2]

@external
def f():
    self.lodes[0] = Lode({total: 1, expanse: 0})
"""

    result = apply_rules(source, config())

    assert "Lode(expanse=convert(0, int128), total=1)" in result.source
    assert "convert(expanse" not in result.source


def test_unsigned_assignment_keeps_unsigned_numerator_when_signed_denominator_converts(
    config,
) -> None:
    source = """# @version 0.3.10
N_COINS: constant(int128) = 3
values: uint256[3]

@external
def f(D: uint256):
    self.values[0] = D / N_COINS
"""

    result = apply_rules(source, config())

    assert "self.values[0] = D // convert(N_COINS, uint256)" in result.source
    assert "convert(D, int128)" not in result.source


def test_signed_loop_variable_converted_in_uint_assignment(config) -> None:
    source = """# @version 0.2.8
MAX_COINS: constant(int128) = 8

@external
def f() -> uint256:
    n_coins: uint256 = convert(MAX_COINS, uint256)
    for i in range(MAX_COINS):
        n_coins = i
    return n_coins
"""

    result = apply_rules(source, config())

    assert "n_coins = convert(i, uint256)" in result.source


def test_signed_constant_comparison_ignores_neighbor_unsigned_comparison(config) -> None:
    source = """# @version 0.3.7
PROXY_SLASH: constant(int128) = 7

@external
def f(flag: int128, end: uint256) -> bool:
    if ((flag == PROXY_SLASH) and (end < block.timestamp)):
        return True
    return False
"""

    result = apply_rules(source, config())

    assert "flag == PROXY_SLASH" in result.source
    assert "convert(PROXY_SLASH, uint256)" not in result.source


def test_signed_loop_index_converted_in_uint_index_arithmetic(config) -> None:
    source = """# @version 0.2.8
MAX_COIN: constant(int128) = 1
BASE_N_COINS: constant(int128) = 3

@external
def f(amounts: uint256[4]) -> uint256[3]:
    base_amounts: uint256[3] = empty(uint256[3])
    for i in range(BASE_N_COINS):
        base_amounts[i] = amounts[i + MAX_COIN]
    return base_amounts
"""

    result = apply_rules(source, config())

    assert (
        "base_amounts[convert(i, uint256)] = "
        "amounts[convert(i, uint256) + convert(MAX_COIN, uint256)]"
    ) in result.source


def test_signed_constant_converted_in_nested_uint_call_argument(config) -> None:
    source = """# @version 0.2.8
interface Pool:
    def calc(i: uint256) -> uint256: view

N_STABLECOINS: constant(int128) = 3

@external
def f(pool: address, i: uint256) -> uint256:
    return Pool(pool).calc(i - (N_STABLECOINS - 1))
"""

    result = apply_rules(source, config())

    assert "staticcall Pool(pool).calc(i - (convert(N_STABLECOINS - 1, uint256)))" in result.source


def test_signed_time_constant_converted_in_uint_comparison(config) -> None:
    source = """# @version 0.2.8
BASE_CACHE_EXPIRES: constant(int128) = 600
base_cache_updated: public(uint256)

@external
def f() -> bool:
    return block.timestamp > self.base_cache_updated + BASE_CACHE_EXPIRES
"""

    result = apply_rules(source, config())

    assert "self.base_cache_updated + convert(BASE_CACHE_EXPIRES, uint256)" in result.source


def test_max_value_comparison_casts_to_unsigned_peer_type(config) -> None:
    source = """# @version 0.3.10
@external
def f(tokens: DynArray[address, max_value(uint8)]) -> bool:
    return len(tokens) == max_value(uint8)
"""

    result = apply_rules(source, config())

    assert "len(tokens) == convert(max_value(uint8), uint256)" in result.source


def test_signed_max_value_comparison_casts_to_unsigned_peer_type(config) -> None:
    source = """# @version 0.2.16
totalSupply: uint256

@external
def rebase():
    if self.totalSupply > max_value(int128):
        self.totalSupply = max_value(int128)
"""

    result = apply_rules(source, config())

    assert "self.totalSupply > convert(max_value(int128), uint256)" in result.source
    assert "self.totalSupply = convert(max_value(int128), uint256)" in result.source


def test_max_value_bitwise_operand_casts_to_unsigned_peer_type(config) -> None:
    source = """# @version 0.3.7
@internal
@pure
def f(digest: bytes32) -> address:
    return convert(convert(digest, uint256) & max_value(uint160), address)
"""

    result = apply_rules(source, config(target_version="0.4.3"))

    assert (
        "convert(convert(digest, uint256) & convert(max_value(uint160), uint256), address)"
        in result.source
    )
    assert any(fix.rule == "VY052" for fix in result.fixes)


def test_narrow_unsigned_comparison_arithmetic_casts_to_peer_type(config) -> None:
    source = """# @version 0.3.10
interface ERC20:
    def balanceOf(owner: address) -> uint256: view

token: ERC20
amount_per_draw: constant(uint8) = 10
ultra_rare_bonus: constant(uint8) = 10

@external
@view
def f() -> bool:
    return self.token.balanceOf(self) >= amount_per_draw * ultra_rare_bonus * 10
"""

    result = apply_rules(source, config())

    assert (
        "staticcall self.token.balanceOf(self) >= "
        "convert(amount_per_draw, uint256) * convert(ultra_rare_bonus, uint256) * 10"
    ) in result.source


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("wide *= (W - max(N, 3)) + 7", "wide *= convert((W - max(N, 3)) + 7, uint256)"),
        ("small = A / B + small", "small = convert(A // B, int8) + small"),
        ("assert wide >= P * B", "assert wide >= convert(P * B, uint256)"),
        (
            "assert wide >= N + P * 2",
            "assert wide >= convert(N, uint256) + convert(P, uint256) * 2",
        ),
        ("wide += len(xs) + N", "wide += len(xs) + convert(N, uint256)"),
        # Signed constants take the type beside them too.
        ("narrow_total *= N + 1", "narrow_total *= convert(N + 1, uint8)"),
        ("assert middle + max(N, 1) > 5", "assert middle + convert(max(N, 1), uint128) > 5"),
        (
            "assert (N + 1 if narrow > 0 else 3) + middle > 5",
            "assert (convert(N + 1, uint128) if narrow > 0 else 3) + middle > 5",
        ),
        # No cast gives these the old compiler's value.
        ("assert wide >= W - N + P", "assert wide >= W - N + P"),
        ("wide *= UNKNOWN - 1", "wide *= UNKNOWN - 1"),
        # Only constants could stand beside another type.
        ("assert 1 <= (narrow * Q)", "assert 1 <= (narrow * Q)"),
        ("assert wide >= FIXED * 2", "assert wide >= FIXED * 2"),
        ("assert wide >= self.stored * 2", "assert wide >= self.stored * 2"),
        # These operands have a type of their own.
        ("wide += as_wei_value(unsafe_sub(W, 3), 'wei')",) * 2,
        ("assert wide >= convert(max(narrow, P), uint256) + 1",) * 2,
        ("total = convert(unsafe_sub(B, 101) if total > 0 else narrow, int256)",) * 2,
        ("total = convert(narrow * narrow if total > 0 else narrow, int256)",) * 2,
        ("total = convert(unsafe_add(100 + 0, 50), int256)",) * 2,
        ("total = convert(unsafe_add(100 + 0, 20) + 10, int256)",) * 2,
        ("total = convert(unsafe_add(1000 - 900, 50), int256)",) * 2,
        # A type limit is part of the operand it stands in.
        ("assert wide >= max_value(uint8) - P", "assert wide >= convert(max_value(uint8) - P, uint256)"),
        ("wide &= wide | max_value(uint8) - B", "wide &= wide | convert(max_value(uint8) - B, uint256)"),
        ("wide = Q ^ max_value(uint8) - 3", "wide = Q ^ convert(max_value(uint8), uint256) - 3"),
        ("assert wide >= max_value(uint8) - 256 + 2",) * 2,
        # Nothing of another type stands beside the constant, whatever a literal may be.
        ("assert narrow + P <= 255",) * 2,
        ("assert self.half(P) + narrow <= 255",) * 2,
        ("assert self.parts[P + 1] + narrow <= 255",) * 2,
        ("assert self.tiny(len(xs)) + P <= 255",) * 2,
        ("assert narrow + P <= len(b'abcd')",) * 2,
        (
            "assert narrow > 1 and 300 < (B - (P * len(b'ab')))",
            "assert narrow > 1 and 300 < (convert(B, uint256) - (convert(P, uint256) * len(b'ab')))",
        ),
        ("assert narrow >= bitwise_and(P, 3)", "assert narrow >= (P & 3)"),
        ("assert (narrow if total > 0 else P) + P <= 255",) * 2,
        ("assert extract32(msg.data, 0, output_type=uint8) + P <= 255",) * 2,
        ("assert wide > 3 and narrow + P <= 255",) * 2,
        ("assert (narrow + P <= 255\n        and wide > 3)",) * 2,
        ("if wide >= 1: narrow_total -= P",) * 2,
        ("if wide >= 1: narrow_total += 1 + (narrow if wide > 3 else P)",) * 2,
        ("assert wide > 3 and middle + middle * P > 5", "assert wide > 3 and middle + middle * convert(P, uint128) > 5"),
        ("assert P * B * 3 <= 900", "assert convert(P, uint256) * convert(B, uint256) * 3 <= 900"),
        # A conditional's test gives its arms no type, and neither does an assignment to a comparison.
        ("total = convert((TINY - 101 + 2 if narrow > 0 else 0) + 127, int256)",) * 2,
        ("assert (TINY - 101 + 2 if narrow > 0 else 0) + 127 > 5",) * 2,
        ("wide = 1 if (TINY + 0 if narrow > 0 else 0) + 100 > 5 else 0",) * 2,
        ("total = 1 if (B + 0 if narrow > 0 else 0) + 100 > 5 else 0",) * 2,
        ("total = convert((TINY + 0 if narrow > 0 else Q + 0) + 100, int256)",) * 2,
        ("total = convert((B + TINY - B if narrow > 0 else 0) + 127, int256)",) * 2,
        ("total = convert(((Q + W if narrow > 0 else 1) if total > 0 else 2) + 100, int256)",) * 2,
        (
            "total = convert((B + TINY - 99 if total > 0 else 3) + narrow, int256)",
            "total = convert((B + convert(TINY, uint8) - 99 if total > 0 else 3) + narrow, int256)",
        ),
        (
            "total = convert(B + TINY if total > 0 else 0, int256)",
            "total = convert(B + convert(TINY, uint256) if total > 0 else 0, int256)",
        ),
        (
            "total = convert((TINY + 0 if total > 0 else narrow) + 1, int256)",
            "total = convert((convert(TINY + 0, uint8) if total > 0 else narrow) + 1, int256)",
        ),
        # A shift has the type of its value, not of its amount.
        ("total = convert((N >> wide) - 2, int256)",) * 2,
        ("assert (N << narrow) - 2 < 0",) * 2,
        ("assert (total >> wide) + N > 0",) * 2,
        ("wide = 1 if ((W + 1) << narrow) < 5 else 0",) * 2,
        ("total = 1 if (Q << narrow) < 5 else 0",) * 2,
        ("assert (W >> narrow) - ((Q - 1) >> narrow) <= 5",) * 2,
        ("assert ((Q - 1) >> narrow) - 99 < W",) * 2,
        ("total = 1 if (Q + 1) * wide > 0 else 0",) * 2,
        ("small = 1 if (P + 10) + narrow < 250 else 0",) * 2,
        ("wide = W << narrow", "wide = convert(W, uint256) << narrow"),
        # Only the signed constant is cast. The target refuses the rest.
        ("wide *= N + (P + 1) ** 2", "wide *= convert(N, uint256) + (P + 1) ** 2"),
        ("wide *= N + P", "wide *= convert(N, uint256) + P"),
        ("wide *= N + max_value(uint8)", "wide *= convert(N, uint256) + max_value(uint8)"),
        # Python can't read these calls alone.
        (
            "total = convert(unsafe_add(Feed(msg.sender).quote(), 1), int256)",
            "total = convert(unsafe_add(staticcall Feed(msg.sender).quote(), 1), int256)",
        ),
        ("total = convert(unsafe_mul\n        (10**32, 3), int256)",) * 2,
        # The space hides none of these types.
        ("wide *= (W - SPACED) + Q",) * 2,
    ],
)
def test_constants_are_cast_by_what_the_old_compiler_folded(
    config, statement: str, expected: str
) -> None:
    source = f"""# @version 0.3.10
interface Feed:
    def quote() -> uint8: view
W: constant(int256) = 2
N: constant(int256) = 3
UNKNOWN: constant(int256) = convert(3, int256)
A: constant(uint8) = 130
B: constant(uint8) = 100
P: public(constant(uint8)) = 2
Q: constant(uint256) = 7
SPACED: constant (uint256) = 3
TINY: constant(int8) = 100
FIXED: immutable(uint8)
stored: uint8
parts: uint8[9]
@external
def __init__():
    FIXED = 1
@internal
def half(x: uint8) -> uint8:
    return x
@internal
def tiny(x: uint256) -> uint8:
    return 1
@external
def f(a: uint256, narrow: uint8, b: int8, xs: DynArray[uint256, 3], middle: uint128):
    wide: uint256 = a
    small: int8 = b
    total: int256 = 1
    narrow_total: uint8 = 9
    {statement}
"""

    migrated = apply_rules(source, config()).source

    assert migrated.endswith(f"    {expected}\n")
    assert apply_rules(migrated, config()).source == migrated


@pytest.mark.parametrize(
    ("version", "statement", "expected"),
    [
        ("0.3.10", "wide = self.whole(W)", "wide = self.whole(convert(W, uint256))"),
        ("0.3.10", "if a > 1: wide = self.whole(W)", "if a > 1: wide = self.whole(convert(W, uint256))"),
        ("0.3.10", "wide = Feed(self).take(W)", "wide = extcall Feed(self).take(convert(W, uint256))"),
        ("0.3.10", "wide = isqrt(W)", "wide = isqrt(convert(W, uint256))"),
        ("0.3.10", "total = abs(Q)", "total = abs(convert(Q, int256))"),
        ("0.3.10", "wide = self.pair([W, 1])", "wide = self.pair([convert(W, uint256), 1])"),
        ("0.3.10", "point: Point = Point({x: W})", "point: Point = Point(x=convert(W, uint256))"),
        (
            "0.3.10",
            "point: Point = Point(x=(W + 1) << a)",
            "point: Point = Point(x=(convert(W + 1, uint256)) << a)",
        ),
        ("0.3.10", "return W", "return convert(W, uint256)"),
        ("0.3.10", "return ((W + 1) << a) - 1", "return ((convert(W + 1, uint256)) << a) - 1"),
        # A shift of a constant by a constant was folded as well. Its amount has its own type.
        ("0.3.10", "wide = a + (W << 2)", "wide = a + (convert(W << 2, uint256))"),
        ("0.3.10", "wide = a + shift(W, 2)", "wide = a + convert((W << 2), uint256)"),
        ("0.3.10", "wide = a << W", "wide = a << convert(W, uint256)"),
        # Only the part that was folded has another type.
        (
            "0.3.10",
            "total = ((Q + 1) << a) - 100",
            "total = ((convert(Q + 1, int256)) << a) - 100",
        ),
        ("0.3.10", "total = ((1 << a) - 9) / 3", "total = ((1 << a) - 9) // 3"),
        (
            "0.3.10",
            "total = [Q + 0, 3][a % 2] - 10",
            "total = [convert(Q + 0, int256), 3][a % 2] - 10",
        ),
        # An argument inside an unsafe_* call has the type of its parameter.
        (
            "0.3.10",
            "wide = unsafe_add(self.whole(W), 1)",
            "wide = unsafe_add(self.whole(convert(W, uint256)), 1)",
        ),
        ("0.3.10", "wide = unsafe_add([W, 3][a % 2], a)", "wide = unsafe_add([W, 3][a % 2], a)"),
        # Another width is left for the target compiler to refuse.
        ("0.3.10", "wide = P", "wide = P"),
        ("0.3.10", "wide = self.whole(P)", "wide = self.whole(P)"),
        # `~` folded to a negative number until 0.3.7, and to a uint256 since.
        ("0.3.10", "wide = a & ~W", "wide = a & ~convert(W, uint256)"),
        ("0.3.7", "wide = ~W + 20", "wide = ~W + 20"),
        ("0.3.7", "total = ~Q", "total = ~Q"),
        (
            "0.3.7",
            "wide = self.parts[([W + 0, 3][a % 2] - 10) % 3]",
            "wide = self.parts[([convert(W, uint256) + 0, 3][a % 2] - 10) % 3]",
        ),
    ],
)
def test_constant_takes_the_type_of_where_its_value_goes(
    config, version: str, statement: str, expected: str
) -> None:
    source = f"""# @version {version}
interface Feed:
    def take(x: uint256) -> uint256: nonpayable
struct Point:
    x: uint256
W: constant(int256) = 2
Q: constant(uint256) = 7
P: constant(uint8) = 100
parts: uint256[3]
@internal
def whole(x: uint256) -> uint256:
    return x
@internal
def pair(xs: uint256[2]) -> uint256:
    return xs[0]
@external
def f(a: uint256, b: int256) -> uint256:
    wide: uint256 = a
    total: int256 = b
    {statement}
"""

    migrated = apply_rules(source, config()).source

    assert migrated.endswith(f"    {expected}\n")
    assert apply_rules(migrated, config()).source == migrated


@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        (
            "((W + 1) << a) - 1, Q + 1",
            "((convert(W + 1, uint256)) << a) - 1, convert(Q + 1, int256)",
        ),
        ("(a, shift(Q + 1, 2))", "(a, convert(((Q + 1) << 2), int256))"),
        ("Q, W", "Q, W"),
    ],
)
def test_each_returned_value_has_its_own_type(config, returned: str, expected: str) -> None:
    source = f"""# @version 0.3.10
W: constant(int256) = 2
Q: constant(uint256) = 7
@external
def f(a: uint256) -> (uint256, int256):
    return {returned}
"""

    migrated = apply_rules(source, config()).source

    assert migrated.endswith(f"    return {expected}\n")


def test_width_error_inside_an_array_index(config) -> None:
    source = """# @version 0.3.10
xs: uint256[300]
@external
def f() -> uint256:
    return self.xs[convert(unsafe_add(1000 - 900, 50) + 106, uint256)]
"""

    result = apply_rules(source, config())

    assert [(d.rule, d.line, d.severity) for d in result.diagnostics] == [("VYD027", 5, "error")]


def test_signed_constant_converted_in_unsigned_index_comparison(config) -> None:
    source = """# @version 0.2.8
PRECISION: constant(int128) = 10 ** 18

@external
def f(rate_multipliers: uint256[4]):
    for i in range(4):
        assert rate_multipliers[i] == PRECISION
"""

    result = apply_rules(source, config())

    assert "assert rate_multipliers[i] == convert(PRECISION, uint256)" in result.source


def test_signed_constant_not_converted_in_signed_loop_comparison(config) -> None:
    source = """# @version 0.2.8
N_COINS: constant(int128) = 2

@internal
def f() -> uint256:
    total: uint256 = 0
    for i in range(N_COINS):
        if i == N_COINS:
            break
        total += convert(i, uint256)
    for i in range(10):
        total += i
    return total
"""

    result = apply_rules(source, config())

    assert "if i == N_COINS:" in result.source
    assert "if i == convert(N_COINS, uint256):" not in result.source


def test_signed_loop_variable_not_converted_against_signed_cast(config) -> None:
    source = """# @version 0.3.10
MAX_COINS: constant(int128) = 8

@internal
def f(n_coins: uint256) -> int128:
    for k in range(MAX_COINS):
        if k >= convert(n_coins, int128):
            return k
    return 0
"""

    result = apply_rules(source, config())

    assert "if k >= convert(n_coins, int128):" in result.source
    assert "if convert(k, uint256) >= convert(n_coins, int128):" not in result.source


def test_signed_loop_comparison_removes_unsigned_subscript_cast(config) -> None:
    source = """# @version 0.3.10
MAX_LONGABLES: constant(int128) = 10

@external
def f(values: DynArray[address, 10]):
    num_longables: uint256 = len(values)
    for i in range(MAX_LONGABLES):
        value: address = values[i]
        if i == convert(num_longables, int128) - 1:
            break
"""

    result = apply_rules(source, config())

    assert "value: address = values[convert(i, uint256)]" in result.source
    assert "if i == convert(num_longables, int128) - 1:" in result.source
    assert "if convert(i, uint256) == convert(num_longables, int128) - 1:" not in result.source


def test_unsigned_external_call_argument_not_cast_to_signed_assignment_lhs(config) -> None:
    source = """# @version 0.3.10
interface VotingEscrow:
    def slope_changes(_ts: uint256) -> int128: view

struct Point:
    ts: uint256

WEEK: constant(uint256) = 86400 * 7
VOTING_ESCROW: constant(address) = 0x0000000000000000000000000000000000000001

@external
def f(point_history: Point):
    start_time: uint256 = WEEK + (point_history.ts / WEEK) * WEEK
    slope_changes: int128[12] = empty(int128[12])
    for i in range(12):
        slope_changes[i] = VotingEscrow(VOTING_ESCROW).slope_changes(start_time + WEEK * i)
"""

    result = apply_rules(source, config())

    assert (
        "slope_changes[i] = staticcall VotingEscrow(VOTING_ESCROW).slope_changes("
        "start_time + WEEK * i)"
    ) in result.source
    assert "convert(WEEK, int128)" not in result.source
    assert "convert(i, int128)" not in result.source


def test_unsigned_loop_variable_converted_against_signed_cast(config) -> None:
    source = """# @version 0.3.10
BASE_N_COINS: constant(int128) = 2

@internal
def f() -> uint256:
    total: uint256 = 0
    for i in range(4):
        if i < convert(BASE_N_COINS, int128):
            total += i
    return total
"""

    result = apply_rules(source, config())

    assert "if convert(i, int128) < BASE_N_COINS:" in result.source


def test_narrow_unsigned_loop_variable_converted_in_wide_unsigned_comparison(config) -> None:
    source = """# @version 0.3.10
@internal
def f(_mint_num: uint256):
    for i in range(0, max_value(uint8)):
        if i == _mint_num:
            break
"""

    result = apply_rules(source, config())

    assert "for i: uint8 in range(0, max_value(uint8)):" in result.source
    assert "if convert(i, uint256) == _mint_num:" in result.source


def test_unsigned_loop_variable_converted_in_elif_signed_comparison(config) -> None:
    source = """# @version 0.2.16
@external
def f(j: int128, xp: uint256[3]) -> uint256:
    total: uint256 = 0
    for _i in range(3):
        if _i == 0:
            total += 1
        elif _i != j:
            total += xp[_i]
    return total
"""

    result = apply_rules(source, config())

    assert "elif convert(_i, int128) != j:" in result.source
    assert "total += xp[_i]" in result.source


def test_comment_identifier_does_not_create_unsigned_context(config) -> None:
    source = """# @version 0.3.7
rate: uint256
sigma: int256

@external
def f(p: int256) -> int256:
    power: int256 = (10**18 - p) * 10**18 / sigma  # low rate
    return power
"""

    result = apply_rules(source, config())

    assert "// sigma  # low rate" in result.source
    assert "convert(sigma, uint256)" not in result.source


def test_unsigned_constant_folds_in_signed_integer_division(config) -> None:
    source = """# @version 0.2.4
MAXTIME: constant(uint256) = 4 * 365 * 86400

struct LockedBalance:
    amount: int128

struct Point:
    slope: int128

@external
def f(old_locked: LockedBalance):
    u_old: Point = empty(Point)
    u_old.slope = old_locked.amount / MAXTIME
"""

    result = apply_rules(source, config())

    assert "u_old.slope = old_locked.amount // 126144000" in result.source
    assert "convert(MAXTIME, int128)" not in result.source


def test_unsigned_constant_folds_in_signed_division_with_multiplied_numerator(config) -> None:
    source = """# @version 0.2.4
MAXTIME: constant(uint256) = 4 * 365 * 86400

struct LockedBalance:
    amount: int128
    end: uint256

struct Point:
    bias: int128

@external
def f(old_locked: LockedBalance):
    u_old: Point = empty(Point)
    u_old.bias = old_locked.amount * convert(old_locked.end - block.timestamp, int128) / MAXTIME
"""

    result = apply_rules(source, config())

    assert (
        "u_old.bias = old_locked.amount * convert(old_locked.end - block.timestamp, int128) // 126144000"
        in result.source
    )
    assert "MAXTIME" in result.source
    assert "/ MAXTIME" not in result.source


def test_unsigned_constant_converted_in_signed_param_comparison(config) -> None:
    source = """# @version 0.2.8
MAX_PCT: constant(uint256) = 10_000

@external
def f(percentage: int256):
    assert percentage <= MAX_PCT
"""

    result = apply_rules(source, config())

    assert "assert percentage <= convert(MAX_PCT, int256)" in result.source


def test_event_field_name_does_not_force_signed_param_to_uint(config) -> None:
    source = """# @version 0.2.8
event DelegateBoost:
    _expire_time: uint256

MIN_DELEGATION_TIME: constant(uint256) = 86400

@external
def f(_expire_time: int256) -> bool:
    time: int256 = convert(block.timestamp, int256)
    return _expire_time > time + MIN_DELEGATION_TIME
"""

    result = apply_rules(source, config())

    assert "convert(_expire_time, uint256)" not in result.source
    assert "time + convert(MIN_DELEGATION_TIME, int256)" in result.source


def test_signed_lhs_keeps_signed_operand_in_mixed_arithmetic(config) -> None:
    source = """# @version 0.3.10
@external
def f(n1: int256, n: uint256) -> int256:
    n2: int256 = n1 + convert(n - 1, int256)
    return n2
"""

    result = apply_rules(source, config())

    assert "n2: int256 = n1 + convert(n - 1, int256)" in result.source
    assert "convert(n1, uint256)" not in result.source


def test_unsigned_constant_inside_final_signed_convert_stays_unsigned(config) -> None:
    source = """# @version 0.3.10
COLLATERAL_PRECISION: immutable(uint256)

@external
def __init__():
    COLLATERAL_PRECISION = 10**18

@external
def f(p: uint256, debt: uint256) -> int256:
    health: int256 = 0
    health += convert(p * COLLATERAL_PRECISION // debt, int256)
    return health
"""

    result = apply_rules(source, config())

    assert "p * COLLATERAL_PRECISION // debt" in result.source
    assert "convert(COLLATERAL_PRECISION, int256)" not in result.source


def test_unsigned_expression_nested_in_uint_internal_arg_stays_unsigned(config) -> None:
    source = """# @version 0.3.10
LOGN_A_RATIO: immutable(int256)

@deploy
def __init__():
    A: uint256 = 100
    LOGN_A_RATIO = self.wad_ln(unsafe_div(A * 10**18, unsafe_sub(A, 1)))

@internal
@pure
def wad_ln(x: uint256) -> int256:
    return convert(x, int256)
"""

    result = apply_rules(source, config())

    assert "LOGN_A_RATIO = self.wad_ln(unsafe_div(A * 10**18, unsafe_sub(A, 1)))" in result.source
    assert "convert(A, int256)" not in result.source


def test_unsigned_array_literal_expression_keeps_unsigned_constants(config) -> None:
    source = """# @version 0.2.16
N_COINS: constant(int128) = 2
PRECISION: constant(uint256) = 10**18

@external
def f(d: uint256, price_scale: uint256) -> uint256[N_COINS]:
    xp: uint256[N_COINS] = [d / N_COINS, d * PRECISION / (N_COINS * price_scale)]
    return xp
"""

    result = apply_rules(source, config())

    assert "d * PRECISION // (convert(N_COINS, uint256) * price_scale)" in result.source
    assert "convert(PRECISION, int128)" not in result.source
    assert "convert(price_scale, int128)" not in result.source


def test_signed_array_constant_assigned_to_unsigned_array_becomes_unsigned(config) -> None:
    source = """# @version 0.2.16
N_COINS: constant(int128) = 2
PRECISION_MUL: constant(int128[N_COINS]) = [1, 1]

@external
def f() -> uint256[N_COINS]:
    result: uint256[N_COINS] = PRECISION_MUL
    return result
"""

    result = apply_rules(source, config())

    assert "PRECISION_MUL: constant(uint256[N_COINS]) = [1, 1]" in result.source


def test_signed_array_constant_kept_when_used_as_signed_array(config) -> None:
    source = """# @version 0.2.16
N_COINS: constant(int128) = 2
PRECISION_MUL: constant(int128[N_COINS]) = [1, 1]

@external
def f() -> int128[N_COINS]:
    result: int128[N_COINS] = PRECISION_MUL
    return result
"""

    result = apply_rules(source, config())

    assert "PRECISION_MUL: constant(int128[N_COINS]) = [1, 1]" in result.source


def test_boolean_comparison_prefers_casting_unsigned_constant_peer(config) -> None:
    source = """# @version 0.2.16
N_COINS: constant(int128) = 2
ETH_INDEX: constant(uint256) = 0

@external
def f(use_eth: bool) -> bool:
    for i in range(N_COINS):
        if use_eth and i == ETH_INDEX:
            return True
    return False
"""

    result = apply_rules(source, config())

    assert "if use_eth and i == convert(ETH_INDEX, int128):" in result.source
    assert "convert(i, uint256) == convert(ETH_INDEX, int128)" not in result.source


def test_array_literal_elements_cast_to_exact_integer_type(config) -> None:
    source = """# @version 0.3.3
@external
def f(amount: uint256) -> DynArray[int256, 3]:
    limits: DynArray[int256, 3] = [
        convert(amount, int256),
        MAX_INT128,
        MAX_INT128,
    ]
    return limits
"""

    result = apply_rules(source, config())

    assert "convert(max_value(int128), int256)" in result.source


def test_unsigned_range_loop_converted_in_signed_comparison(config) -> None:
    source = """# @version 0.2.4
n_gauge_types: int128
points_sum: HashMap[int128, uint256]

@internal
def _get_sum(gauge_type: int128) -> uint256:
    return 0

@internal
def f():
    _n_gauge_types: int128 = self.n_gauge_types
    for gauge_type in range(100):
        if gauge_type == _n_gauge_types:
            break
        self._get_sum(gauge_type)
        value: uint256 = self.points_sum[gauge_type]
"""

    result = apply_rules(source, config())

    assert "for gauge_type: uint256 in range(100):" in result.source
    assert "if convert(gauge_type, int128) == _n_gauge_types:" in result.source
    assert "self._get_sum(convert(gauge_type, int128))" in result.source
    assert "self.points_sum[convert(gauge_type, int128)]" in result.source


def test_unsigned_loop_prefers_casting_nonnegative_signed_constant(config) -> None:
    source = """# @version 0.3.7
MAX_SKIP_TICKS: constant(int256) = 1024

@external
def f(flag: bool):
    for i in range(MAX_SKIP_TICKS + 1):
        assert i < MAX_SKIP_TICKS
        assert flag and i < MAX_SKIP_TICKS
"""

    first = apply_rules(source, config())
    second = apply_rules(first.source, config())

    assert (
        "for i: uint256 in range(convert(MAX_SKIP_TICKS, uint256) + 1"
        in first.source
    )
    assert "assert i < convert(MAX_SKIP_TICKS, uint256)" in first.source
    assert "assert flag and i < convert(MAX_SKIP_TICKS, uint256)" in first.source
    assert "convert(i, int256)" not in first.source
    assert second.source == first.source


def test_unsigned_loop_casts_to_signed_when_constant_does_not_fit(config) -> None:
    source = """# @version 0.3.7
MIN_TICK: constant(int256) = -1

@external
def f(flag: bool):
    for i in range(10):
        assert i > MIN_TICK
        assert flag and i > MIN_TICK
"""

    first = apply_rules(source, config())
    second = apply_rules(first.source, config())

    assert "assert convert(i, int256) > MIN_TICK" in first.source
    assert "assert flag and convert(i, int256) > MIN_TICK" in first.source
    assert "convert(MIN_TICK, uint256)" not in first.source
    assert second.source == first.source


def test_signed_parameter_not_converted_in_uint_arithmetic(config) -> None:
    source = """# @version 0.3.7
@internal
def g(i: int128) -> int128:
    return i

@external
def f(i: int128, x: uint256) -> uint256:
    y: uint256 = x + i
    return y
"""

    result = apply_rules(source, config())

    assert "x + i" in result.source


def test_signed_attribute_fields_are_not_rewritten_as_methods(config) -> None:
    source = """# @version 0.3.10
struct Trade:
    n2: int256

bands_x: HashMap[int256, uint256]
active_band: int256

@internal
@view
def _p_oracle_up(n: int256) -> uint256:
    return 1

@external
def f() -> uint256:
    out: Trade = empty(Trade)
    out.n2 = self.active_band
    p: uint256 = self._p_oracle_up(out.n2)
    x: uint256 = self.bands_x[out.n2]
    y: uint256 = self.bands_x[self.active_band]
    return p + x + y
"""

    result = apply_rules(source, config())

    assert "out.convert" not in result.source
    assert "self.convert" not in result.source
    assert "self._p_oracle_up(out.n2)" in result.source
    assert "self.bands_x[out.n2]" in result.source
    assert "self.bands_x[self.active_band]" in result.source


def test_signed_internal_call_argument_not_converted_for_uint_assignment(config) -> None:
    source = """# @version 0.2.4
points_sum: HashMap[int128, uint256]

@internal
def _get_sum(gauge_type: int128) -> uint256:
    return 0

@external
def f():
    gauge_type: int128 = 0
    old_sum_bias: uint256 = self._get_sum(gauge_type)
    old_sum_slope: uint256 = self.points_sum[gauge_type]
"""

    result = apply_rules(source, config())

    assert "self._get_sum(gauge_type)" in result.source
    assert "self.points_sum[gauge_type]" in result.source
    assert "convert(gauge_type, uint256)" not in result.source


def test_signed_constant_not_converted_when_external_param_is_signed(config) -> None:
    source = """# @version 0.2.16
interface CurveMeta:
    def calc_withdraw_one_coin(_token_amount: uint256, i: int128) -> uint256: view

MAX_COIN: constant(int128) = 2

@external
def f(pool: address, amount: uint256) -> uint256:
    return CurveMeta(pool).calc_withdraw_one_coin(amount, MAX_COIN)
"""

    result = apply_rules(source, config())

    assert "staticcall CurveMeta(pool).calc_withdraw_one_coin(amount, MAX_COIN)" in result.source
    assert "convert(MAX_COIN, uint256)" not in result.source


def test_external_call_argument_casts_to_interface_param_type(config) -> None:
    source = """# @version 0.2.16
interface CurveBase:
    def calc_withdraw_one_coin(_token_amount: uint256, i: int128) -> uint256: view

@external
def f(pool: address, amount: uint256, i: uint256) -> uint256:
    return CurveBase(pool).calc_withdraw_one_coin(amount, i)
"""

    result = apply_rules(source, config())

    assert (
        "staticcall CurveBase(pool).calc_withdraw_one_coin(amount, convert(i, int128))"
        in result.source
    )


def test_signed_cast_argument_preserves_uint_arithmetic_inside_convert(config) -> None:
    source = """# @version 0.2.16
interface StableSwap:
    def calc_withdraw_one_coin(_token_amount: uint256, i: int128) -> uint256: view

N_COINS: constant(int128) = 2

@external
def f(pool: address, amount: uint256, i: uint256) -> uint256:
    return StableSwap(pool).calc_withdraw_one_coin(amount, convert(i - (N_COINS - 1), int128))
"""

    result = apply_rules(source, config())

    assert (
        "staticcall StableSwap(pool).calc_withdraw_one_coin("
        "amount, convert(i - (convert(N_COINS - 1, uint256)), int128)"
        ")"
    ) in result.source


def test_signed_cast_removed_from_unsigned_subscript_arithmetic(config) -> None:
    source = """# @version 0.2.16
MAX_COIN: constant(uint256) = 1
BASE_N_COINS: constant(uint256) = 2

@external
def f(i: int128) -> address:
    base_coins: address[BASE_N_COINS] = empty(address[BASE_N_COINS])
    return base_coins[i - convert(MAX_COIN, int128)]
"""

    result = apply_rules(source, config())

    assert "base_coins[convert(i, uint256) - MAX_COIN]" in result.source


def test_signed_literal_cast_removed_from_unsigned_subscript_arithmetic(config) -> None:
    source = """# @version 0.2.16
MAX_DISCOUNTS: constant(int8) = 10

struct Discount:
    duration: uint256

discounts: Discount[MAX_DISCOUNTS]

@external
def f():
    for i in range(MAX_DISCOUNTS):
        self.discounts[i] = self.discounts[i - convert(1, int8)]
"""

    result = apply_rules(source, config())

    assert "self.discounts[convert(i, uint256) - 1]" in result.source


def test_unsigned_expression_cast_removed_from_unsigned_subscript_arithmetic(config) -> None:
    source = """# @version 0.3.10
META_N_COINS: constant(uint256) = 2
MAX_COINS: constant(uint256) = 8

@external
def f(i: int128) -> address:
    base_coins: DynArray[address, MAX_COINS] = empty(DynArray[address, MAX_COINS])
    return base_coins[i - convert(META_N_COINS - 1, int128)]
"""

    result = apply_rules(source, config())

    assert "base_coins[convert(i, uint256) - (META_N_COINS - 1)]" in result.source


def test_signed_constant_casted_in_unsigned_subscript_arithmetic(config) -> None:
    source = """# @version 0.2.16
N_COINS: constant(int128) = 2
N_STABLECOINS: constant(int128) = 3

@external
def f(i: uint256, dx: uint256) -> uint256[N_STABLECOINS]:
    amounts: uint256[N_STABLECOINS] = empty(uint256[N_STABLECOINS])
    amounts[i - (N_COINS - 1)] = dx
    return amounts
"""

    result = apply_rules(source, config())

    assert "amounts[i - (convert(N_COINS, uint256) - 1)] = dx" in result.source


def test_signed_cast_of_unsigned_arithmetic_keeps_its_revert(config) -> None:
    source = """# @version 0.2.16
interface CurvePool:
    def balances(i: int128) -> uint256: view

MAX_COINS: constant(int128) = 8

@external
def f(pool: address, base_coin_idx: uint256) -> uint256:
    total: uint256 = 0
    for i in range(MAX_COINS):
        total += CurvePool(pool).balances(convert(i - base_coin_idx, int128))
    return total
"""

    result = apply_rules(source, config())

    assert (
        "staticcall CurvePool(pool).balances(convert(i - base_coin_idx, int128))"
        in result.source
    )


def test_unsigned_constant_converted_in_signed_external_arg_expression(config) -> None:
    source = """# @version 0.3.10
interface StableSwap:
    def calc_withdraw_one_coin(token_amount: uint256, i: int128) -> uint256: view

META_N_COINS: constant(uint256) = 2

@external
def f(pool: address, amount: uint256) -> uint256:
    return StableSwap(pool).calc_withdraw_one_coin(amount, META_N_COINS - 1)
"""

    result = apply_rules(source, config())

    assert (
        "staticcall StableSwap(pool).calc_withdraw_one_coin("
        "amount, convert(META_N_COINS - 1, int128))"
    ) in result.source


@pytest.mark.parametrize(
    ("version", "expression", "changes"),
    [
        # The old compiler picked int8 for these numbers, the target takes uint8 from SMALL.
        ("0.3.10", "unsafe_add(SMALL + min_value(uint8), SMALL + 0) if n > 0 else 0", True),
        ("0.3.10", "unsafe_add(unsafe_add(SMALL + 0, 3), 50)", True),
        ("0.3.10", "unsafe_add(SMALL + 0, 3) + 50", True),
        ("0.3.10", "unsafe_add(UNKNOWN + 0, 3)", True),
        # Nothing here shows which type the old compiler picked.
        ("0.3.10", "unsafe_add(SMALL + 0, 50) + (1 if n > 0 else 0)", True),
        ("0.3.10", "unsafe_add(BRACKETED + min_value(uint8), BRACKETED + 0)", True),
        ("0.3.10", "unsafe_add(WRAPPED + min_value(uint8), WRAPPED + 0)", True),
        ("0.3.10", "unsafe_add(LIST[0] + 0, 50)", True),
        # From 0.3.4, a number in a constant list has the declared type.
        ("0.3.10", "unsafe_add(LIST[0], 50)", False),
        ("0.3.3", "unsafe_add(LIST[0], 50)", True),
        ("0.3.3", "unsafe_add(LIST[narrow % 2], 50)", True),
        ("0.3.10", "unsafe_add(FOLDED_LIST[0], 50)", True),
        ("0.3.10", "unsafe_add(NESTED[0][LIST[1] - 2], 50)", False),
        ("0.3.10", "unsafe_add(NESTED[0][narrow % 2], 50)", False),
        ("0.3.10", "unsafe_add([1000, 100][1], 50)", True),
        # The old compiler picked int8 for what such a list can hold.
        ("0.3.10", "unsafe_add([SMALL + 0, 50][narrow % 2], 50)", True),
        ("0.3.10", "unsafe_add([[SMALL + 0, 50], [1, 2]][0][narrow % 2], 50)", True),
        ("0.3.10", "unsafe_add([[SMALL + 0, 50], [1, 2]][narrow % 2][0], 50)", True),
        ("0.3.10", "unsafe_add([[SMALL + 0, 50], [1, 2]][0][narrow % 2], narrow)", False),
        ("0.3.10", "unsafe_add(127, len(method_id('foo()')))", True),
        ("0.3.10", "unsafe_add(127, len(uint2str(12345)))", True),
        ("0.3.10", "unsafe_add(127, len(slice(msg.data, 0, 4)))", False),
        ("0.3.10", "unsafe_add(SMALL + 0, 50) + (narrow if n > 0 else 1)", False),
        ("0.3.10", "unsafe_add(LIST[narrow % 2] + 0, 50)", False),
        # The old compiler folded the element to 100, whatever the other list holds.
        ("0.3.10", "unsafe_add(abs([[100], [n]][0][0]), 50)", True),
        ("0.3.10", "unsafe_add(abs([[100], [convert(narrow, int256)]][0][0]), 50)", True),
        ("0.3.10", "unsafe_add(abs(n), 50)", False),
        ("0.3.10", "unsafe_add(SMALL + 0, 20)", False),
        ("0.3.10", "unsafe_add(SMALL, 200)", False),
        ("0.3.10", "unsafe_add(narrow, SMALL + 100)", False),
        ("0.3.10", "unsafe_add(100 + 0, 50)", False),
        # The target takes the width from 1000 and 200, the source compiler from 100.
        ("0.3.10", "unsafe_add(1000 - 900, 50)", True),
        ("0.3.10", "unsafe_mul(200 - 100, 3)", True),
        ("0.3.3", "unsafe_add(SMALL, 200)", True),
        # The value of these is a folded call, which has no type.
        ("0.3.10", "unsafe_add(LARGER, 50)", True),
        ("0.3.10", "unsafe_add(SHIFTED, 50)", True),
        ("0.3.10", "unsafe_add(ALIAS, 50)", True),
        ("0.3.10", "unsafe_add(LARGER, SMALL)", False),
        ("0.3.3", "unsafe_add(100, 50)", True),
        ("0.3.3", "unsafe_add(100, 20)", False),
        # A type limit has a type from 0.3.8.
        ("0.3.7", "unsafe_sub(min_value(uint8), 1)", True),
        ("0.3.8", "unsafe_sub(min_value(uint8), 1)", False),
        ("0.3.7", "unsafe_sub(LIMIT, 1)", True),
        ("0.3.8", "unsafe_sub(LIMIT, 1)", False),
        ("0.3.7", "unsafe_sub(LIMIT_ALIAS, 1)", True),
        ("0.3.8", "unsafe_sub(LIMIT_ALIAS, 1)", False),
        ("0.3.7", "unsafe_sub(min_value(uint8), narrow)", False),
    ],
)
def test_constant_unsafe_call_with_another_width_in_the_target_is_an_error(
    config, version: str, expression: str, changes: bool
) -> None:
    source = f"""# @version {version}
SMALL: constant(uint8) = 100
UNKNOWN: constant(uint8) = convert(3, uint8)
(BRACKETED): constant(uint8) = 100
WRAPPED: constant((uint8)) = 100
LIST: constant(uint8[2]) = [100, 2]
FOLDED_LIST: constant(uint8[2]) = [max(1, 100), 2]
NESTED: constant(uint8[2][2]) = [[100, 2], [7, 3]]
LARGER: constant(uint8) = max(1, 100)
SHIFTED: public(constant(uint8)) = shift(50, 1)
ALIAS: constant(uint8) = LARGER
LIMIT: constant(uint8) = min_value(uint8)
LIMIT_ALIAS: constant(uint8) = LIMIT

@external
def f(n: int256, narrow: uint8) -> int256:
    return convert({expression}, int256)
"""
    result = apply_rules(source, config())
    expected = [("VYD027", 17, "error")] if changes else []
    assert [(d.rule, d.line, d.severity) for d in result.diagnostics] == expected
    assert f"return convert({expression}, int256)" in result.source


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # The source compiler folded these to 300, which has no place in uint8.
        ("assert THREE * NARROW[0] > 5", None),
        ("assert THREE * NESTED[0][0] > 5", None),
        ("assert THREE * NESTED[0][NARROW[1] - 2] > 5", None),
        ("narrow += THREE * NARROW[0] / 3", None),
        # These fit the element's type, so only the other constant is cast.
        ("assert THREE * NARROW[1] > 5", "assert convert(THREE, uint8) * NARROW[1] > 5"),
        ("assert THREE * NESTED[1][1] > 5", "assert convert(THREE, uint8) * NESTED[1][1] > 5"),
        ("assert THREE * WIDE[0] > 5", "assert convert(THREE, uint256) * WIDE[0] > 5"),
        ("assert WIDE[0] > THREE", "assert WIDE[0] > convert(THREE, uint256)"),
        ("wide += WIDE[0] * THREE", "wide += WIDE[0] * convert(THREE, uint256)"),
        ("assert wide > THREE * WIDE[0]", "assert wide > convert(THREE, uint256) * WIDE[0]"),
        # An element can't be cast to the type of what stands beside it.
        ("assert wide > THREE * NARROW[0]", None),
        # An element at a variable index has the declared type.
        ("assert NARROW[narrow % 2] > THREE", "assert NARROW[narrow % 2] > convert(THREE, uint8)"),
        ("assert NESTED[0][narrow % 2] > THREE", "assert NESTED[0][narrow % 2] > convert(THREE, uint8)"),
        ("assert NARROW[0] > THREE", "assert NARROW[0] > convert(THREE, uint8)"),
        # Nothing shows the type of a list literal at a variable index.
        ("assert THREE * [ONE + 0, 50][narrow % 2] > 5", None),
        ("assert THREE * [[ONE + 0, 50], [1, 2]][0][narrow % 2] > 5", None),
        ("assert THREE * [[ONE + 0, 50], [1, 2]][narrow % 2][0] > 5", None),
        # A variable does.
        ("assert wides[0] > THREE", "assert wides[0] > convert(THREE, uint256)"),
        ("assert grid[1][narrow % 2] > THREE", "assert grid[1][narrow % 2] > convert(THREE, uint8)"),
    ],
)
def test_constant_beside_a_list_element(config, line: str, expected: str | None) -> None:
    source = f"""# @version 0.3.10
ONE: constant(uint8) = 1
THREE: constant(int128) = 3
NARROW: constant(uint8[2]) = [100, 2]
NESTED: constant(uint8[2][2]) = [[100, 2], [7, 3]]
WIDE: constant(uint256[2]) = [100, 2]

@external
def f(n: uint8, w: uint256, wides: uint256[2], grid: uint8[2][2]):
    narrow: uint8 = n
    wide: uint256 = w
    {line}
"""
    result = apply_rules(source, config())
    assert f"    {expected or line.replace(' / ', ' // ')}\n" in result.source
    assert apply_rules(result.source, config()).source == result.source


@pytest.mark.parametrize("depth", [190, 300, 900])
@pytest.mark.parametrize(
    "line",
    [
        "x = convert(unsafe_add(ONE{terms}, 50), int256)",
        "x = convert(unsafe_add(1{terms}, 50), int256)",
        "x = unsafe_add(1{terms}, 50)",
        "x = unsafe_add(x{terms}, ONE)",
        "x = x * (ONE{terms})",
        "assert x > ONE{terms}",
        "x = unsafe_add({max}ONE{ends}, 50)",
        "x = convert(unsafe_add({max}1{ends}, 50), int256)",
        "x = convert({unsafe}1{ends}, int256)",
        "x = x + {lists}ONE{indexes}",
        "x = x + {abs}ONE{closes}",
    ],
)
def test_very_long_constant_expression_does_not_crash(config, line: str, depth: int) -> None:
    line = line.format(
        terms=" + 1" * depth,
        max="max(" * depth,
        unsafe="unsafe_add(" * depth,
        ends=", 1)" * depth,
        abs="abs(" * depth,
        closes=")" * depth,
        lists="[" * depth,
        indexes="][0]" * depth,
    )
    source = f"""# @version 0.3.10
ONE: constant(uint8) = 1

@external
def f(n: int256):
    x: int256 = n
    {line}
"""
    result = apply_rules(source, config())
    assert depth < 200 or line in result.source


@pytest.mark.parametrize(
    ("condition", "changes"),
    [
        # The old compiler picked int8 for the counter and these numbers.
        ("unsafe_add(WIDE + 0, 50) < i", True),
        ("unsafe_add(i, 127) > 3", True),
        ("unsafe_sub(WIDE, i) > 3", False),
        ("unsafe_add(Feed(msg.sender).quote(), SMALL + 50) > 3", False),
    ],
)
def test_unsafe_call_beside_what_later_rules_rewrite(
    config, condition: str, changes: bool
) -> None:
    source = f"""# @version 0.3.10
interface Feed:
    def quote() -> uint8: view

WIDE: constant(uint256) = 100
SMALL: constant(uint8) = 100

@external
def f():
    for i in range(4):
        assert {condition}
"""
    diagnostics = apply_rules(source, config()).diagnostics
    errors = [d for d in diagnostics if d.severity == "error"]
    assert [d.rule for d in errors] == ["VYD027"] * changes
    assert all(d.message.startswith("nothing here fixes the width") for d in errors)


def test_unsafe_mul_literal_casts_to_enclosing_signed_convert(config) -> None:
    source = """# @version 0.3.10
@external
def f() -> int256:
    return convert(unsafe_mul(10**32, 3), int256)
"""

    result = apply_rules(source, config())

    assert "return unsafe_mul(10**32, convert(3, int256))" in result.source


def test_signed_outer_convert_preserves_unsigned_internal_call_arg(config) -> None:
    source = """# @version 0.3.10
@internal
@view
def get_y_effective(collateral: uint256, N: uint256, discount: uint256) -> uint256:
    return collateral + N + discount

@external
def health(collateral: int256, n: uint256) -> int256:
    return convert(self.get_y_effective(convert(collateral, uint256), n, 0), int256)
"""

    result = apply_rules(source, config())

    assert "self.get_y_effective(convert(collateral, uint256), n, 0)" in result.source
    assert "convert(n, int256)" not in result.source


def test_signed_unsafe_sub_convert_keeps_unsigned_operands(config) -> None:
    source = """# @version 0.3.10
@external
def f(N: uint256) -> int256:
    return convert(unsafe_sub(N, 1), int256)
"""

    result = apply_rules(source, config())

    assert "return convert(unsafe_sub(N, 1), int256)" in result.source
    assert "unsafe_sub(N, convert(1, int256))" not in result.source


def test_nested_unsigned_shift_convert_keeps_outer_signed_cast(config) -> None:
    source = """# @version 0.3.10
@external
def f(value: uint256, k: int256) -> int256:
    return convert(convert(convert(value << convert(unsafe_sub(159, k), uint256), bytes32), uint256) >> 159, int256)
"""

    result = apply_rules(source, config())

    assert (
        "return convert(convert(convert(value << convert(unsafe_sub(159, k), uint256), "
        "bytes32), uint256) >> 159, int256)"
    ) in result.source
    assert "unsafe_sub(convert(159, int256), k)" not in result.source


def test_unsigned_unsafe_shift_return_casts_to_signed_return_type(config) -> None:
    source = """# @version 0.3.10
@external
@pure
def wad_exp(r: int256, k: int256) -> int256:
    return unsafe_mul(convert(convert(r, bytes32), uint256), 3_822_833_074_963_236_453_042_738_258_902_158_003_155_416_615_667) >>\\
           convert(unsafe_sub(convert(195, int256), k), uint256)
"""

    result = apply_rules(source, config())

    assert (
        "return convert(unsafe_mul(convert(convert(r, bytes32), uint256), "
        "convert(3_822_833_074_963_236_453_042_738_258_902_158_003_155_416_615_667, uint256)) >>\\\n"
        "           convert(unsafe_sub(convert(195, int256), k), uint256), int256)"
    ) in result.source


def test_signed_loop_index_casted_in_unsigned_subscript_arithmetic(config) -> None:
    source = """# @version 0.2.16
N_COINS: constant(int128) = 2

@external
def f(dx: uint256) -> uint256[N_COINS]:
    amounts: uint256[N_COINS] = empty(uint256[N_COINS])
    for i in range(N_COINS):
        amounts[i - (N_COINS - 1)] = dx
    return amounts
"""

    result = apply_rules(source, config())

    assert "amounts[convert(i, uint256) - (convert(N_COINS, uint256) - 1)] = dx" in result.source


def test_signed_assignment_after_subscript_is_not_treated_as_index_context(config) -> None:
    source = """# @version 0.2.16
gauge_types_: HashMap[address, int128]

@external
def f(addr: address, gauge_type: int128):
    self.gauge_types_[addr] = gauge_type + 1
"""

    result = apply_rules(source, config())

    assert "self.gauge_types_[addr] = gauge_type + 1" in result.source
    assert "convert(gauge_type, uint256)" not in result.source


def test_signed_negation_assigned_to_uint_is_converted(config) -> None:
    source = """# @version 0.2.16
@external
def f(position: int256) -> uint256:
    if position < 0:
        _pos: uint256 = (-position)
        return _pos
    return 0
"""

    result = apply_rules(source, config())

    assert "_pos: uint256 = convert(-position, uint256)" in result.source


def test_external_call_arg_uses_nearest_loop_type_for_reused_name(config) -> None:
    source = """# @version 0.2.12
interface Curve:
    def balances(i: uint256) -> uint256: view
    def price_scale(i: uint256) -> uint256: view

N_COINS: constant(int128) = 3

@external
def f(pool: address) -> uint256:
    total: uint256 = 0
    for k in range(N_COINS):
        total += Curve(pool).balances(k)
    for k in range(N_COINS - 1):
        total += Curve(pool).price_scale(k)
    return total
"""

    result = apply_rules(source, config())

    assert "for k: int128 in range(N_COINS):" in result.source
    assert "staticcall Curve(pool).balances(convert(k, uint256))" in result.source
    assert "for k: uint256 in range(convert(N_COINS, uint256) - 1, bound=2):" in result.source
    assert "staticcall Curve(pool).price_scale(k)" in result.source


def test_signed_loop_declaration_is_not_cast_when_name_reused_by_later_uint_loop(config) -> None:
    source = """# @version 0.2.12
interface Curve:
    def balances(i: uint256) -> uint256: view
    def price_scale(i: uint256) -> uint256: view

N_COINS: constant(int128) = 3
PRECISION: constant(uint256) = 10 ** 18

@external
def f(amounts: uint256[N_COINS], deposit: bool):
    xp: uint256[N_COINS] = empty(uint256[N_COINS])
    for k in range(N_COINS):
        xp[k] = Curve(msg.sender).balances(k)
    if deposit:
        for k in range(N_COINS):
            xp[k] += amounts[k]
    else:
        for k in range(N_COINS):
            xp[k] -= amounts[k]
    for k in range(N_COINS-1):
        p: uint256 = Curve(msg.sender).price_scale(k)
        xp[k+1] = xp[k+1] * p / PRECISION
"""

    result = apply_rules(source, config())

    assert "for convert(k, uint256):" not in result.source
    assert result.source.count("for k: int128 in range(N_COINS):") == 3
    assert "xp[convert(k, uint256)] += amounts[convert(k, uint256)]" in result.source
    assert "for k: uint256 in range(convert(N_COINS, uint256)-1, bound=2):" in result.source


def test_unsafe_sub_array_index_operands_cast_to_unsigned_context(config) -> None:
    source = """# @version 0.3.10
MAX_TICKS: constant(int256) = 5
MAX_TICKS_UINT: constant(uint256) = 5

struct Swap:
    ticks_in: DynArray[uint256, MAX_TICKS_UINT]

@external
def f(n_diff: int256) -> uint256:
    out: Swap = empty(Swap)
    total: uint256 = 0
    for k in range(MAX_TICKS):
        total += out.ticks_in[unsafe_sub(n_diff, k)]
    return total
"""

    result = apply_rules(source, config())

    assert "out.ticks_in[unsafe_sub(convert(n_diff, uint256), convert(k, uint256))]" in result.source


def test_signed_loop_type_is_not_overwritten_by_later_loop_same_name(config) -> None:
    source = """# @version 0.2.4
N_COINS: constant(int128) = 2

@external
def f(i: int128):
    for _i in range(N_COINS):
        if _i != i:
            pass
    for _i in range(2):
        pass
"""

    result = apply_rules(source, config())

    assert "for _i: int128 in range(N_COINS):\n        if _i != i:" in result.source
    assert "convert(_i, int128)" not in result.source


def test_signed_hashmap_key_is_not_rewritten_to_uint_index(config) -> None:
    source = """# pragma version 0.3.10
values: HashMap[int128, uint256]

@external
def get(period: int128) -> uint256:
    return self.values[period]
"""

    result = apply_rules(source, config(target_version="0.4.3"))

    assert "self.values[period]" in result.source
    assert "convert(period, uint256)" not in result.source


def test_signed_storage_hashmap_key_ignores_shadowing_local_name(config) -> None:
    source = """# pragma version 0.3.10
integrate_inv_supply: HashMap[int128, uint256]

@external
def get(period: int128) -> uint256:
    integrate_inv_supply: uint256 = self.integrate_inv_supply[period]
    return integrate_inv_supply
"""

    result = apply_rules(source, config(target_version="0.4.3"))

    assert "self.integrate_inv_supply[period]" in result.source
    assert "convert(period, uint256)" not in result.source


def test_unsigned_loop_assignment_to_signed_local_is_converted(config) -> None:
    source = """# pragma version 0.3.10
@internal
def f() -> int256:
    ret: int256 = -1
    for i in range(8):
        ret = i
    return ret
"""

    result = apply_rules(source, config(target_version="0.4.3"))

    assert "for i: uint256 in range(8):" in result.source
    assert "ret = convert(i, int256)" in result.source


def test_unsigned_loop_augmented_division_in_signed_local_is_converted(config) -> None:
    source = """# pragma version 0.3.10
@internal
def f(x: int256) -> int256:
    term: int256 = x
    for i in range(1, 50):
        term //= (i + 1)
    return term
"""

    result = apply_rules(source, config(target_version="0.4.3"))

    assert "for i: uint256 in range(1, 50):" in result.source
    assert "term //= (convert(i, int256) + 1)" in result.source
