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
        "fee * convert(N_COINS, uint256) // (4 * (convert(N_COINS, uint256) - 1))" in result.source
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

    assert "staticcall Pool(pool).calc(i - (convert(N_STABLECOINS, uint256) - 1))" in result.source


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


def test_signed_loop_comparison_ignores_the_counter_used_as_an_index(config) -> None:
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

    assert "value: address = values[i]" in result.source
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
        "amount, convert(i - (convert(N_COINS, uint256) - 1), int128)"
        ")"
    ) in result.source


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


def test_unsigned_local_converted_inside_signed_external_arg_expression(config) -> None:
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
        "staticcall CurvePool(pool).balances((i - convert(base_coin_idx, int128)))"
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
        "amount, convert(META_N_COINS, int128) - 1)"
    ) in result.source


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
    assert "xp[k] += amounts[k]" in result.source
    assert "for k: uint256 in range(convert(N_COINS, uint256)-1, bound=2):" in result.source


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


_INDEXES = """# @version 0.3.10
import feed as Feed
N: constant(int128) = 2
U: constant(uint256) = 2
BELOW: constant(int128) = -1
b: constant(int128) = 1
m: HashMap[uint256, uint256]
signed: HashMap[int128, uint256]
nested: HashMap[uint256, HashMap[uint256, uint256]]
SPACED: public(constant (int16)) = 127
FOLDED: constant(int128) = min(2, 3)
OWNER: constant(address) = 0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045
queue: DynArray[uint256, 8]
spaced: HashMap [uint256, uint256]
opened: public (HashMap[uint256, uint256])
wrapped: public((DynArray[uint256, 2]))
DATA: constant(Bytes[32]) = b""
rows: (Row)[2]
pairs: public ((uint256)[2][2])
later: lowercase

struct lowercase:
    shares: (uint256)[2]

struct Position:
    balance: int128
    shares: (uint256)
    codesize: uint256

struct Reserve:
    gas: int128
    codesize: int128

struct Row:
    address: Reserve

interface Oracle:
    def at(a: int128, b: uint256) -> uint256: view
    def signed(tag: Bytes[4]) -> int128: view

interface Registry:
    def oracle() -> Oracle: view

@internal
def arr() -> uint256[8]:
    return empty(uint256[8])

@internal
def pick(a: int128, b: uint256) -> int128:
    return a

@internal
def pair() -> (uint256[2], int128[2]):
    return empty(uint256[2]), empty(int128[2])

@internal
def idx(a: uint256) -> uint256:
    return a

@internal
def tagged(tag: Bytes[1], a: uint256, b: int128) -> uint256:
    return a

@external
def f(n: int128, u: uint256, narrow: uint8, v: (uint256)) -> uint256:
    xs: uint256[8] = empty(uint256[8])
    ys: int256[8] = empty(int256[8])
    p: (Position) = empty(Position)
    w: (uint256) [2] = empty(uint256[2])
    for i in range(N):
        total: uint256 = {index}
    return 0
"""


@pytest.mark.parametrize(
    "index",
    [
        "xs[n + 3]",
        "xs[n + N]",
        "xs[i + N]",
        "xs[i - convert(U, int128)]",
        "xs[convert(u, int128) - N]",
        "xs[unsafe_sub(n, N)]",
        "xs[abs(n + N)]",
        "xs[u + BELOW]",
        "self.arr()[n + N]",
        "self.arr()[u + len(b'N')]",
        "xs[n + U]",
        "self.signed[n + N]",
        "self.arr()[n + self.pick(N, u)]",
        "self.arr()[n + self.pick(N + 1, u)]",
        "xs[convert(u >> convert(n, uint256), int256)]",
        "xs[convert(unsafe_add(n, 1), int256)]",
        "convert(ys[len(b'u')] + convert(N, int256), uint256)",
        "self.arr()[self.idx(0 if i < 0 else 1)]",
        "self.arr()[self.idx(0 if n < N else 1)]",
        "self.m[0 if i < 0 else 1]",
        "self.arr()[self.tagged(b'x', u, N)]",
        "xs[convert(ys[u] + N, int256)]",
        "self.arr()[convert(self.pick(N, u), int256)]",
        "self.arr()[u + Feed(msg.sender).at(N)]",
        "self.arr()[self.idx(i)]",
        "xs[u >> (i - 1)]",
        "xs[p.balance - N]",
        "xs[(p if u > 2 else p).balance - N]",
        "xs[[p, p][1].balance - N]",
        "ys[abs(ys[0]) + N]",
        "xs[self.rows[0].address.codesize - N]",
        "xs[Reserve(gas=N - n, codesize=N).gas]",
        "xs[feed.Reserve(gas=N - n).gas]",
        "xs[self.pair()[1][0] - N]",
        "xs[n >> N]",
        "xs[staticcall Oracle(msg.sender).signed(b').at(') - N]",
        "xs[extract32(b'', 0, output_type=int128) - N]",
        "empty(uint256[2][N + U])[0][0]",
        "empty((uint256)[N + U])[0]",
        "empty(Oracle[N + U])[0].at(n, u)",
    ],
)
def test_index_operands_are_not_cast(config, index) -> None:
    result = apply_rules(_INDEXES.format(index=index), config())

    assert f"total: uint256 = {index}\n" in result.source


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        ("xs[u - N]", "xs[u - convert(N, uint256)]"),
        ("self.m[N]", "self.m[convert(N, uint256)]"),
        ("self.m[i + N]", "self.m[convert(i, uint256) + convert(N, uint256)]"),
        ("xs[xs[n + N] + xs[u - N]]", "xs[xs[n + N] + xs[u - convert(N, uint256)]]"),
        ("self.nested[u][N]", "self.nested[u][convert(N, uint256)]"),
        ("self.nested[N][u]", "self.nested[convert(N, uint256)][u]"),
        (
            "(self.nested[u]  # note\n            [N])",
            "(self.nested[u]  # note\n            [convert(N, uint256)])",
        ),
        (
            "self.nested[u] \\\n            [N]",
            "self.nested[u] \\\n            [convert(N, uint256)]",
        ),
        (
            "self.nested[xs[0]] \\\n            [N]",
            "self.nested[xs[0]] \\\n            [convert(N, uint256)]",
        ),
        ("convert(xs[u - N], int128)", "convert(xs[u - convert(N, uint256)], int128)"),
        ("xs[convert(u - N, int128)]", "xs[convert(u - convert(N, uint256), int128)]"),
        ("xs[self.idx(u) - N]", "xs[self.idx(u) - convert(N, uint256)]"),
        (
            "xs[Feed(msg.sender).at(max(u, N))]",
            "xs[Feed(msg.sender).at(max(u, convert(N, uint256)))]",
        ),
        (
            "xs[staticcall Oracle(self).at(n, convert(staticcall Oracle(self).signed(b''), uint256)) - N]",
            "xs[staticcall Oracle(self).at(n, convert(staticcall Oracle(self).signed(b''), uint256))"
            " - convert(N, uint256)]",
        ),
        ("xs[(u % 8) >> (N - 1)]", "xs[(u % 8) >> (convert(N, uint256) - 1)]"),
        ("xs[7 >> N]", "xs[7 >> convert(N, uint256)]"),
        ("xs[u if u < N else 0]", "xs[u if u < convert(N, uint256) else 0]"),
        (
            "xs[self.pick(N, N)]",
            "xs[self.pick(N, convert(N, uint256))]",
        ),
        (
            "xs[Oracle(msg.sender).at(N, N)]",
            "xs[staticcall Oracle(msg.sender).at(N, convert(N, uint256))]",
        ),
        (
            "xs[staticcall Oracle(self).at(n, u, gas=u - N, value=N)]",
            "xs[staticcall Oracle(self).at(n, u, gas=u - convert(N, uint256),"
            " value=convert(N, uint256))]",
        ),
        (
            "xs[staticcall (staticcall Registry(self).oracle()).at(N, N) - N]",
            "xs[staticcall (staticcall Registry(self).oracle()).at(N, convert(N, uint256))"
            " - convert(N, uint256)]",
        ),
        (
            "xs[extract32(b'', N, output_type=uint256) - N]",
            "xs[extract32(b'', convert(N, uint256), output_type=uint256) - convert(N, uint256)]",
        ),
        ("xs[bitwise_and(u, N) - N]", "xs[(u & convert(N, uint256)) - convert(N, uint256)]"),
        ("xs[msg.sender.balance - N]", "xs[msg.sender.balance - convert(N, uint256)]"),
        ("xs[[N, u][1] - N]", "xs[[convert(N, uint256), u][1] - convert(N, uint256)]"),
        ("xs[block.gaslimit - N]", "xs[block.gaslimit - convert(N, uint256)]"),
        ("xs[v - N]", "xs[v - convert(N, uint256)]"),
        ("xs[self.wrapped[1] - N]", "xs[self.wrapped[1] - convert(N, uint256)]"),
        ("xs[self.wrapped.pop() - N]", "xs[self.wrapped.pop() - convert(N, uint256)]"),
        ("xs[self.pair()[0][1] - N]", "xs[self.pair()[0][1] - convert(N, uint256)]"),
        ("self.opened[N]", "self.opened[convert(N, uint256)]"),
        (
            "xs[(p if u > 2 else p).shares - N]",
            "xs[(p if u > 2 else p).shares - convert(N, uint256)]",
        ),
        (
            "xs[(tx.origin if u > 2 else msg.sender).balance - N]",
            "xs[(tx.origin if u > 2 else msg.sender).balance - convert(N, uint256)]",
        ),
        ("xs[p.codesize - N]", "xs[p.codesize - convert(N, uint256)]"),
        ("xs[OWNER.codesize - N]", "xs[OWNER.codesize - convert(N, uint256)]"),
        (
            "self.nested[self.codesize][u - N]",
            "self.nested[self.codesize][u - convert(N, uint256)]",
        ),
        (
            "xs[Oracle(self).address.balance - N]",
            "xs[Oracle(self).address.balance - convert(N, uint256)]",
        ),
        (
            "xs[len(raw_call(self, b'', max_outsize=32, gas=N, value=N + 1))]",
            "xs[len(raw_call(self, b'', max_outsize=32, gas=convert(N, uint256),"
            " value=convert(N, uint256) + 1))]",
        ),
        ("xs[self.queue.pop() - N]", "xs[self.queue.pop() - convert(N, uint256)]"),
        (
            "xs[_abi_decode(b'', uint256) - N]",
            "xs[abi_decode(b'', uint256) - convert(N, uint256)]",
        ),
        (
            "xs[_abi_decode(b'', uint256[2])[0] - N]",
            "xs[abi_decode(b'', uint256[2])[0] - convert(N, uint256)]",
        ),
        ("xs[u - FOLDED]", "xs[u - convert(FOLDED, uint256)]"),
        ("xs[self.pairs[0][1] - N]", "xs[self.pairs[0][1] - convert(N, uint256)]"),
        ("xs[(w[0]) - N]", "xs[(w[0]) - convert(N, uint256)]"),
        ("xs[self.later.shares[0] - N]", "xs[self.later.shares[0] - convert(N, uint256)]"),
        ("xs[[[1, u], [u, 1]][0][1] - N]", "xs[[[1, u], [u, 1]][0][1] - convert(N, uint256)]"),
        (
            "xs[0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045.codesize - N]",
            "xs[0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045.codesize - convert(N, uint256)]",
        ),
        ("self.spaced[N]", "self.spaced[convert(N, uint256)]"),
    ],
)
def test_signed_constants_are_cast_in_unsigned_indexes(config, index, expected) -> None:
    result = apply_rules(_INDEXES.format(index=index), config())

    assert f"total: uint256 = {expected}\n" in result.source
    assert "VY052" not in {diag.rule for diag in result.diagnostics}


@pytest.mark.parametrize(
    ("index", "aggressive"),
    [
        ("xs[self.codesize - N]", "xs[self.codesize - convert(N, uint256)]"),
        ("self.m[self.codesize % 4 + N]", "self.m[self.codesize % 4 + convert(N, uint256)]"),
        (
            "xs[(OWNER if u > 2 else msg.sender).codesize - N]",
            "xs[(OWNER if u > 2 else msg.sender).codesize - convert(N, uint256)]",
        ),
        (
            "xs[Oracle(self).address.codesize - N]",
            "xs[Oracle(self).address.codesize - convert(N, uint256)]",
        ),
        ("xs[xs[self.codesize % 2] - N]", "xs[xs[self.codesize % 2] - convert(N, uint256)]"),
        ("xs[u >> self.codesize % (N + 1)]", "xs[u >> self.codesize % (convert(N, uint256) + 1)]"),
    ],
)
def test_index_on_the_contracts_own_size_is_cast_only_in_aggressive_mode(
    config, index, aggressive
) -> None:
    source = _INDEXES.format(index=index)

    for options, expected in (({}, index), ({"aggressive": True}, aggressive)):
        result = apply_rules(source, config(**options))

        assert f"total: uint256 = {expected}\n" in result.source
        assert {diag.line for diag in result.diagnostics if diag.rule == "VY052"} == {71}


@pytest.mark.parametrize(
    "index",
    [
        "xs[unsafe_mul(N + N, 127)]",
        "xs[n << unsafe_mul(N, 254)]",
        "xs[unsafe_sub(len(b'n'), 128)]",
        "xs[unsafe_sub(N, 3)]",
        "xs[unsafe_mul(SPACED + SPACED, 127)]",
        "self.m[0 if unsafe_sub(N, 3) < 0 else 1]",
        "xs[unsafe_mul(N if convert(N, int256) == 2 else 1, 127)]",
        "xs[unsafe_sub(len(DATA), 128)]",
        "xs[unsafe_mul(len(method_id('f()')), 127)]",
        "xs[unsafe_mul([pow_mod256(2, 1), isqrt(4)][0], 255)]",
        "xs[unsafe_mul([min(2, 3), min(n, 3)][0], 255)]",
        "xs[unsafe_mul([[FOLDED, isqrt(4)], [isqrt(1), isqrt(4)]][0][0], 255)]",
        "xs[unsafe_mul([FOLDED, isqrt(4)][0], 255)]",
    ],
)
def test_wrapping_arithmetic_on_constants_in_an_index_is_an_error(config, index) -> None:
    result = apply_rules(_INDEXES.format(index=index), config())

    errors = [(diag.rule, diag.line) for diag in result.diagnostics if diag.severity == "error"]
    assert errors == [("VYD027", 71)]


@pytest.mark.parametrize(
    "expression",
    [
        "xs[unsafe_sub(n, N)]",
        "xs[unsafe_sub(convert(N, int16), 1)]",
        "xs[unsafe_add(_abi_decode(DATA, uint256) % 2, 1)]",
        "xs[unsafe_mul(isqrt(4), 127)]",
        "xs[unsafe_mul([isqrt(4), isqrt(9)][0], 127)]",
        "xs[unsafe_mul([min(2, 3), isqrt(4)][u], 127)]",
        "xs[unsafe_mul([n, 2][0], 127)]",
        "xs[unsafe_mul([N, n][0], 127)]",
        "xs[unsafe_mul([self.pick(n, u), -1][0], 127)]",
        "xs[unsafe_mul([u % 2, 1 + 1][0], 127)]",
        "xs[unsafe_mul([isqrt(4), N][0], 127)]",
        "xs[unsafe_mul([isqrt(4), [2, 1][0]][0], 127)]",
        "xs[unsafe_mul([u % 2, min(2, 3)][0], 127)]",
        "xs[unsafe_mul(abs(1 if n > 0 else 2), 127)]",
        "self.opened[unsafe_mul(U, 127)]",
        "xs[unsafe_sub(msg.value, 1)]",
        "xs[unsafe_add(N, 1)]",
        "xs[unsafe_add(200, 1)]",
        "self.nested[u][unsafe_mul(N, 127)]",
        "self.nested[u] \\\n            [unsafe_mul(N, 127)]",
        "self.nested[xs[0]] \\\n            [unsafe_mul(N, 127)]",
        "xs[unsafe_div(min(N, 3), 1)]",
        "xs[unsafe_sub(1 >> u, 2)]",
        "xs[unsafe_add(4 >> 1, 1)]",
        "self.spaced[unsafe_mul(N, 127)]",
        "self.m[unsafe_mul(N, 127)]",
        "unsafe_mul(U, 127)",
    ],
)
def test_arithmetic_that_cannot_change_width_is_not_reported(config, expression) -> None:
    result = apply_rules(_INDEXES.format(index=expression), config())

    assert "VYD027" not in {diag.rule for diag in result.diagnostics}


@pytest.mark.parametrize(
    "condition", ["xs[narrow + 1] + 0 == u", "u == xs[narrow + 1] + 0"]
)
def test_narrow_comparison_cast_stays_out_of_indexes(config, condition) -> None:
    source = _INDEXES.format(index=f"0\n        assert {condition}")

    result = apply_rules(source, config())

    assert f"assert {condition}\n" in result.source


@pytest.mark.parametrize(
    "options", [{"ignore": frozenset({"VY052"})}, {"select": frozenset({"VYD027"})}]
)
def test_index_diagnostic_applies_no_casts_of_a_disabled_rule(config, options) -> None:
    source = _INDEXES.format(index="xs[u - N] + xs[unsafe_sub(N, 3)]")

    result = apply_rules(source, config(**options))

    assert "xs[u - N] + xs[unsafe_sub(N, 3)]" in result.source
    assert "VYD027" in {diag.rule for diag in result.diagnostics}


@pytest.mark.parametrize("prefix", ["b", "B", "br"])
def test_literal_prefix_is_not_an_unsigned_operand(config, prefix) -> None:
    line = f"    return convert(offsets[len({prefix}'u')] + N, int256)\n"
    result = apply_rules(f"""# @version 0.3.1
N: constant(int128) = 2

@external
def f({prefix}: uint256, offsets: int128[8]) -> int256:
{line}""", config())

    assert line in result.source
