"""Execute the actual source and migrated bytecode in independent local EVMs."""
import itertools
from pathlib import Path

import pytest
from eth_tester import EthereumTester
from eth_tester.exceptions import TransactionFailed
from eth_utils import keccak

from vyupgrade import compiler, engine
from vyupgrade.models import Config
from vyupgrade.rules import apply_rules


def _deploy(path: Path, source: str, version: str) -> tuple[EthereumTester, str, str]:
    path.write_text(source, encoding="utf-8")
    command, _ = compiler._prepare_command(None, version, None)
    result = compiler._run_compiler_process(
        [*command, "-f", "bytecode", str(path)],
        path,
        project_compiler=version == "0.3.10",
        compiler_timeout=120,
        network_timeout=300,
    )
    assert result.returncode == 0, result.stderr
    vm = EthereumTester()
    sender = vm.get_accounts()[0]
    transaction = vm.send_transaction({"from": sender, "gas": 3_000_000, "data": result.stdout.strip()})
    receipt = vm.get_transaction_receipt(transaction)
    assert receipt["status"] == 1
    return vm, sender, receipt["contract_address"]


def _migrate(path: Path, source: str):
    path.write_text(source, encoding="utf-8")
    config = Config(paths=(path,), target_version="0.4.3")
    batch = engine.prepare_migrations([engine.bounded_migration_request(path, source, config)], config)
    return batch, engine.validate_migrations(batch, config)


def _migration_pair(tmp_path: Path, source: str):
    path = tmp_path / "entry.vy"
    batch, decision = _migrate(path, source)
    assert decision.status == "passed", batch.reports
    target = batch.files[0].rewrite.source
    return _deploy(path, source, batch.files[0].source_compiler), _deploy(path, target, "0.4.3")


def _call(deployment, signature: str, *args: int) -> int:
    vm, sender, address = deployment
    result = vm.call({"from": sender, "to": address, "data": _calldata(signature, args)})
    return int.from_bytes(bytes.fromhex(result[2:]), "big", signed=True)


def _calldata(signature: str, args: tuple[int, ...]) -> str:
    return "0x" + keccak(text=signature)[:4].hex() + "".join(
        (value % 2**256).to_bytes(32, "big").hex() for value in args
    )


def test_unitless_number_preserves_grouping_and_multiline_comments(tmp_path):
    source = """# @version 0.1.0b17
@public
def f(x: uint256, y: uint256) -> uint256:
    return as_unitless_number(
        x + y,  # Keep this comment with the sum.
    ) * 2
"""
    path = tmp_path / "entry.vy"
    rewritten = apply_rules(source, Config(paths=(path,), target_version="0.4.3")).source
    original = _deploy(path, source, "0.1.0b17")
    migrated = _deploy(path, rewritten, "0.4.3")

    assert _call(original, "f(uint256,uint256)", 2, 3) == _call(migrated, "f(uint256,uint256)", 2, 3) == 10


@pytest.mark.parametrize(("expression", "expected"), [
    ("max_value(int128) % 7", 1),
    ("(-5) % 3", -2),
    ("5 % (-3)", 2),
    ("(-5) / 3", -1),
    ("5 / (-3)", -1),
])
def test_constant_rewrites_preserve_executed_results(tmp_path, expression, expected):
    source = f"""# @version 0.3.10
X: constant(int128) = {expression}
@external
@pure
def f() -> int128:
    return X
"""
    original, migrated = _migration_pair(tmp_path, source)
    assert _call(original, "f()") == _call(migrated, "f()") == expected


def test_rewrites_preserve_storage_transitions_and_reverts(tmp_path):
    original, migrated = _migration_pair(tmp_path, """# @version 0.3.10
counter: public(uint256)
@external
def step(x: int128) -> int128:
    self.counter += 1
    assert x != 0
    return x / 3
""")
    for value in (-5, 5, 0, -1):
        if value:
            assert _call(original, "step(int128)", value) == _call(migrated, "step(int128)", value)
        states = []
        for deployment in (original, migrated):
            vm, sender, address = deployment
            tx = vm.send_transaction({
                "from": sender, "to": address, "gas": 300_000,
                "data": _calldata("step(int128)", (value,)),
            })
            states.append((vm.get_transaction_receipt(tx)["status"], _call(deployment, "counter()")))
        assert states[0] == states[1]
        assert states[0][0] == int(value != 0)
    assert _call(original, "counter()") == 3


def test_constant_operands_keep_the_values_the_source_compiler_folded(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
Q: constant(int256) = 7
W: constant(int256) = 2
N: constant(int256) = 3
A: constant(uint8) = 130
B: constant(uint8) = 100
C: constant(int8) = 100
WIDE: constant(uint256[2]) = [100, 2]
NARROW: constant(uint8[2]) = [100, 2]
WIDE_ONE: constant(uint256) = 1

@external
def below_zero(total: uint256) -> uint256:
    x: uint256 = total
    x *= (W - max(N, 3)) + max(Q, W)
    return x

@external
def too_wide(y: int8) -> int8:
    x: int8 = A / B + y
    return x

@external
def converted_maximum(y: uint256, n: uint8) -> bool:
    return y >= convert(max(n, B), uint256) + 1

@external
def wrapped(y: uint256) -> bool:
    return y >= as_wei_value(unsafe_sub(B, 101), "wei") + 1

@external
def wrapped_if_positive(n: int256, z: uint8) -> int256:
    return convert(unsafe_sub(B, 101) if n > 0 else z, int256)

@external
def squared_if_positive(n: int256, z: uint8) -> int256:
    return convert(z * z if n > 0 else z, int256)

@external
def wrapped_literals() -> int256:
    return convert(unsafe_add(100 + 0, 50), int256)

@external
def beside_a_literal(n: uint8) -> bool:
    return n + B <= 255

@external
def folded_if_positive(n: uint8) -> int256:
    return convert((C - 101 + 2 if n > 0 else 0) + 127, int256)

@external
def signed_beside_uint128(n: uint128, total: uint128) -> uint128:
    x: uint128 = total
    x += N + 1
    return (Q + 1 if total > 5 else 3) * n + x

@external
def beside_an_element(total: uint256) -> bool:
    return total > N * WIDE[0]

@external
def wrapped_element() -> int256:
    return convert(unsafe_sub(NARROW[1], 3), int256)

@external
def shifted(s: uint256) -> int256:
    x: int256 = ((WIDE_ONE + 7) << s) - 100
    return x

@external
def shifted_numbers(s: uint256) -> int256:
    x: int256 = ((1 << s) - 9) / 3
    return x

@external
def picked(s: uint256) -> int256:
    x: int256 = [WIDE_ONE + 6, 3][s % 2] - 10
    return x

@internal
def whole(x: uint256) -> uint256:
    return x

@external
def passed(n: uint256) -> uint256:
    return self.whole(Q + 1) + n

@external
def returned(s: uint256) -> uint256:
    return ((Q + 1) << s) - 100
""")
    for signature, arguments, expected in [
        ("below_zero(uint256)", (5,), 30),
        ("below_zero(uint256)", (2**255,), "revert"),
        ("too_wide(int8)", (126,), 127),
        ("too_wide(int8)", (127,), "revert"),
        ("converted_maximum(uint256,uint8)", (101, 7), 1),
        ("converted_maximum(uint256,uint8)", (255, 255), 0),
        ("wrapped(uint256)", (255,), 0),
        ("wrapped(uint256)", (256,), 1),
        ("wrapped_if_positive(int256,uint8)", (1, 7), 255),
        ("squared_if_positive(int256,uint8)", (1, 15), 225),
        ("squared_if_positive(int256,uint8)", (1, 16), "revert"),
        ("wrapped_literals()", (), 2**256 - 106),
        ("beside_a_literal(uint8)", (155,), 1),
        ("beside_a_literal(uint8)", (156,), "revert"),
        ("folded_if_positive(uint8)", (0,), 127),
        ("folded_if_positive(uint8)", (1,), "revert"),
        ("signed_beside_uint128(uint128,uint128)", (10, 6), 90),
        ("signed_beside_uint128(uint128,uint128)", (2**125, 6), "revert"),
        ("beside_an_element(uint256)", (300,), 0),
        ("beside_an_element(uint256)", (301,), 1),
        ("wrapped_element()", (), 255),
        ("shifted(uint256)", (1,), 2**256 - 84),
        ("shifted(uint256)", (4,), 28),
        ("shifted_numbers(uint256)", (1,), 2**256 - 2),
        ("picked(uint256)", (0,), 2**256 - 3),
        ("picked(uint256)", (1,), 2**256 - 7),
        ("passed(uint256)", (1,), 9),
        ("passed(uint256)", (2**256 - 1,), "revert"),
        ("returned(uint256)", (4,), 28),
        ("returned(uint256)", (1,), "revert"),
    ]:
        assert [_outcome(d, signature, *arguments) for d in deployments] == [expected] * 2


@pytest.mark.parametrize(
    ("version", "line", "blockers"),
    [
        # A cast of the variable would lose its overflow check.
        ("0.3.1", "return 1 <= (n * Q)", ["target_compile_failed"]),
        # The source compiler folded this to 300, which a uint8 can't hold.
        ("0.3.10", "return N * L[0] > 5", ["target_compile_failed"]),
        # The source compiler picked int8 here, and the target uint8. The error blocks it.
        ("0.3.10", "return unsafe_add([[B + 0, 50], [1, 2]][0][n % 2], 50) < 0", []),
        # The source compiler folded ~Q to -8, and the target takes it for a uint256.
        ("0.3.7", "return max(~Q, convert(n, int256)) > 0", ["target_compile_failed"]),
    ],
)
def test_constants_without_a_safe_cast_are_not_migrated(tmp_path, version, line, blockers):
    _batch, decision = _migrate(tmp_path / "entry.vy", f"""# @version {version}
Q: constant(uint256) = 7
N: constant(int128) = 3
B: constant(uint8) = 100
L: constant(uint8[2]) = [100, 2]

@external
def f(n: uint8) -> bool:
    {line}
""")

    assert decision.status == "blocked"
    assert [issue.code for issue in decision.blockers] == blockers


def _legacy_shift(x: int, n: int) -> int:
    """Reference model of legacy shift(): ``if slt(n, 0) then gshr(0 - n, x) else shl(n, x)``."""
    word = n % 2**256
    if word >= 2**255:
        return (x >> (2**256 - word)) % 2**256
    return 0 if word >= 256 else (x << word) % 2**256


def _outcome(deployment, signature: str, *args: int) -> int | str:
    try:
        return _call(deployment, signature, *args) % 2**256
    except TransactionFailed:
        return "revert"


def test_named_tuple_index_preserves_checked_unsigned_conversion(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
SIGNED_MEMBER: constant(uint256) = 1

@external
@pure
def is_zero(pair: (uint256, int256)) -> bool:
    return convert(pair[SIGNED_MEMBER], uint256) == 0
""")
    for member, expected in ((-1, "revert"), (0, 1), (1, 0)):
        for deployment in deployments:
            assert _outcome(deployment, "is_zero((uint256,int256))", 4, member) == expected


@pytest.mark.parametrize("index", ["1", "BOOL_MEMBER"])
def test_tuple_assignment_preserves_signed_membership(tmp_path, index):
    deployments = _migration_pair(tmp_path, f"""# @version 0.3.10
BOOL_MEMBER: constant(uint256) = 1

@external
@pure
def selected(first: uint256) -> bool:
    pair: (uint256, bool) = (first, False)
    for k in range(-2, 2):
        pair[{index}] = k in [0, 1, 2]
    return pair[{index}]
""")
    for deployment in deployments:
        assert _outcome(deployment, "selected(uint256)", 4) == 1


def test_runtime_shift_amounts_preserve_executed_results(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
@pure
def signed_amount(x: uint256, n: int256) -> uint256:
    return shift(x, n)

@external
@pure
def signed_value(x: int256, n: int128) -> int256:
    return shift(x, n)

@external
@pure
def uint256_amount(x: int256, n: uint256) -> int256:
    return shift(x, n)

@external
@pure
def narrow_amount(x: uint256, n: uint8) -> uint256:
    return shift(x, n)

@external
@pure
def negated_amount(x: uint256, n: int128) -> uint256:
    return shift(x, -n)
""")
    edge_amounts = (0, 1, 7, 255, 256, 257, -1, -7, -255, -256, -257)
    int128_amounts = (*edge_amounts, -(2**127), 2**127 - 1)
    cases = (
        ("signed_amount(uint256,int256)", (2**256 - 1, 0xF0 << 128), (*edge_amounts, -(2**255))),
        ("signed_value(int256,int128)", (-(2**255), -8, 8), int128_amounts),
        (
            "uint256_amount(int256,uint256)",
            (-8, 2**255 - 1),
            (0, 1, 255, 256, 2**255 - 1, 2**255, 2**256 - 256, 2**256 - 1),
        ),
        ("narrow_amount(uint256,uint8)", (2**256 - 1,), (0, 1, 255)),
    )
    for signature, values, amounts in cases:
        for x, n in itertools.product(values, amounts):
            expected = _legacy_shift(x, n)
            actual = [_outcome(deployment, signature, x, n) for deployment in deployments]
            assert actual == [expected, expected], (signature, x, n)
    for n in int128_amounts:
        # `-n` overflows int128 only at its minimum, before either version shifts.
        expected = "revert" if n == -(2**127) else _legacy_shift(2**256 - 1, -n)
        actual = [_outcome(d, "negated_amount(uint256,int128)", 2**256 - 1, n) for d in deployments]
        assert actual == [expected, expected], n


def test_shift_amount_conversions_and_signs_preserve_executed_results(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
@pure
def signed_cast(x: uint256, n: int256) -> uint256:
    return shift(x, convert(n, int128))

@external
@pure
def unsigned_cast(x: uint256, n: uint256) -> uint256:
    return shift(x, convert(n, int128))

@external
@pure
def negated_cast(x: uint256, n: uint256) -> uint256:
    return shift(x, -convert(n, int128))

@external
@pure
def local_offset(x: uint256, n: int128) -> uint256:
    offset: int128 = -8 * n
    return shift(x, offset)

@external
@pure
def negated_offset(x: uint256, n: int128) -> uint256:
    offset: int128 = -8 * n
    return shift(x, -offset)

@external
@pure
def signed_loop(x: uint256) -> uint256:
    total: uint256 = 0
    for i in range(-1, 3):
        total += shift(x, -8 * i)
    return total

@external
@pure
def high_constant(x: uint256) -> uint256:
    return shift(x, 115792089237316195423570985008687907853269984665640564039457584007913129639935)

@external
@pure
def conditional_value(x: uint256, n: uint256) -> uint256:
    return shift(x if n == 0 else n, 1)
""")
    cases = (
        ("signed_cast(uint256,int256)", (-2**127 - 1, -2**127, -7, 0, 7, 2**127 - 1, 2**127)),
        ("unsigned_cast(uint256,uint256)", (0, 7, 2**127 - 1, 2**127, 2**256 - 1)),
        ("negated_cast(uint256,uint256)", (0, 7, 2**127 - 1, 2**127, 2**256 - 1)),
        ("local_offset(uint256,int128)", (-2**127, -7, 0, 7, 2**127 - 1)),
        ("negated_offset(uint256,int128)", (-2**127, -7, 0, 7, 2**127 - 1)),
    )
    for signature, amounts in cases:
        for n in amounts:
            actual = [_outcome(d, signature, 2**256 - 1, n) for d in deployments]
            assert actual[0] == actual[1], (signature, n, actual)
    for x in (0, 1, 255):
        expected = (x << 8) + x + (x >> 8) + (x >> 16)
        assert [_call(d, "signed_loop(uint256)", x) for d in deployments] == [expected, expected]
        assert [_call(d, "high_constant(uint256)", x) for d in deployments] == [x >> 1, x >> 1]
        assert [_call(d, "conditional_value(uint256,uint256)", x, 0) for d in deployments] == [
            x << 1, x << 1
        ]


def test_interface_widening_changes_accepted_returns_and_requires_aggressive(tmp_path):
    source = """#pragma version 0.4.3
interface IFoo:
    def data() -> Bytes[1]: view

implements: IFoo

@external
@view
def data() -> Bytes[5]:
    return b"abcde"

@external
@view
def read(other: address) -> uint256:
    return len(staticcall IFoo(other).data())
"""
    default = apply_rules(source, Config(paths=(tmp_path,), target_version="0.5.0a3"))
    assert "def data() -> Bytes[1]: view" in default.source
    assert any(diag.rule == "VYD019" for diag in default.diagnostics)
    aggressive = apply_rules(
        source, Config(paths=(tmp_path,), target_version="0.5.0a3", aggressive=True)
    )
    path = tmp_path / "entry.vy"
    original = _deploy(path, source, "0.4.3")
    migrated = _deploy(path, aggressive.source, "0.5.0a3")
    with pytest.raises(TransactionFailed):
        _call(original, "read(address)", int(original[2], 16))
    assert _call(migrated, "read(address)", int(migrated[2], 16)) == 5


def test_shift_preserves_legacy_constant_coercion(tmp_path):
    source = """# @version 0.2.12
WIDTH: constant(int128) = 8

@external
@pure
def f(x: uint256, n: uint256) -> uint256:
    return shift(x, -WIDTH * convert(n, int256))
"""
    rewritten = apply_rules(source, Config(paths=(tmp_path,), target_version="0.4.3"))
    path = tmp_path / "entry.vy"
    original = _deploy(path, source, "0.2.12")
    migrated = _deploy(path, rewritten.source, "0.4.3")
    for n in (0, 1, 7, 31, 32, 2**255 - 1, 2**255):
        actual = [_outcome(d, "f(uint256,uint256)", 2**256 - 1, n) for d in (original, migrated)]
        assert actual[0] == actual[1], (n, actual)


def test_internal_guard_rejects_reentrant_callback(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
def f(n: uint256) -> bool:
    return self._guard(n)

@internal
@nonreentrant("lock")
def _guard(n: uint256) -> bool:
    if n == 0:
        return True
    return raw_call(self, concat(method_id("f(uint256)"), empty(bytes32)), revert_on_failure=False)
""")
    assert [_call(d, "f(uint256)", 1) for d in deployments] == [0] * 2


def test_raw_call_preserves_literal_payload(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
def f() -> uint256:
    return convert(raw_call(self, b"outsize=", max_outsize=32), uint256)

@external
def __default__() -> uint256:
    return len(msg.data)
""")
    assert [_call(d, "f()") for d in deployments] == [8] * 2


def test_blueprint_factory_preserves_headerless_child_creation(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
#pragma evm-version shanghai
@external
def make(blueprint: address) -> address:
    return create_from_blueprint(
        blueprint  # This legacy blueprint uses code_offset zero.
    )
""")
    # Deploy a blueprint whose runtime is itself initcode for a one-byte STOP contract.
    # Its byte at offset 3 is an invalid opcode, so starting there reverts.
    blueprint_initcode = "0x600d600c600039600d6000f3" + "6001600c60003960016000f300"
    for vm, sender, factory in deployments:
        deploy = vm.send_transaction({"from": sender, "gas": 300_000, "data": blueprint_initcode})
        receipt = vm.get_transaction_receipt(deploy)
        assert receipt["status"] == 1
        blueprint = int(receipt["contract_address"], 16)
        call = {
            "from": sender, "to": factory, "gas": 300_000,
            "data": _calldata("make(address)", (blueprint,)),
        }
        child = "0x" + vm.call(call)[-40:]
        assert vm.get_transaction_receipt(vm.send_transaction(call))["status"] == 1
        assert vm.get_code(child) == "0x00"


def test_bitwise_operators_preserve_operand_grouping(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
@pure
def f(x: uint256, y: uint256) -> uint256:
    return bitwise_not(x + y)

@external
@pure
def both(x: uint256, y: uint256) -> uint256:
    return bitwise_and(x | y, x | 4)
""")
    assert [_call(d, "f(uint256,uint256)", 1, 2) for d in deployments] == [-4] * 2
    assert [_call(d, "both(uint256,uint256)", 1, 2) for d in deployments] == [1] * 2


def test_boundary_folding_respects_modulo_precedence(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
@pure
def f() -> int128:
    return 2**127 - 1 % 2
""")
    assert [_call(d, "f()") for d in deployments] == [2**127 - 1] * 2


def test_array_comparison_evaluates_index_once(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.1
items: uint256[2][2]
num: uint256
@internal
def idx() -> uint256:
    self.num += 1
    return 0
@external
def f(skip: bool) -> uint256:
    assert skip or self.items[self.idx()] == empty(uint256[2])
    return self.num
""")
    for skip, calls in ((True, 0), (False, 1)):
        assert [_call(d, "f(bool)", skip) for d in deployments] == [calls] * 2


def test_shift_amount_uses_current_branch_type(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.10
@external
@pure
def f(x: uint256, n: uint256, wide: bool) -> uint256:
    if wide:
        amount: uint256 = n
        return shift(x, amount + 0)
    else:
        amount: uint8 = 1
        return shift(x, amount)
""")
    for wide, expected in ((True, 8), (False, 32)):
        assert [
            _call(d, "f(uint256,uint256,bool)", 16, 2**256 - 1, wide) for d in deployments
        ] == [expected] * 2


def test_method_id_preserves_all_32_bytes(tmp_path):
    deployments = _migration_pair(tmp_path, """# @version 0.3.1
@external
@pure
def f(data: bytes32) -> bool:
    return data == method_id("transfer(address,uint256)", output_type=bytes32)
""")
    selector = int.from_bytes(keccak(text="transfer(address,uint256)")[:4], "big")
    for word in (selector, selector << 224, selector << 224 | 1, 0):
        assert [_call(d, "f(bytes32)", word) for d in deployments] == [int(word == selector)] * 2


def test_max_length_array_to_mapping_blocks_write(tmp_path):
    path = tmp_path / "entry.vy"
    source = """# @version 0.3.7
slots: public(uint256[max_value(uint256)])
@external
def write(i: uint256, x: uint256):
    self.slots[i] = x
"""
    path.write_text(source)
    config = Config(paths=(path,), target_version="0.4.3", aggressive=True)
    batch = engine.prepare_migrations([engine.bounded_migration_request(path, source, config)], config)
    decision = engine.validate_migrations(batch, config)
    report = batch.files[0].report
    assert report.source_compile == report.target_compile == "passed"
    assert report.abi_equal and report.method_ids_equal
    assert report.storage_layout_equal is False
    assert [blocker.code for blocker in decision.blockers] == ["storage_layout_changed"]


def test_positional_imported_custom_error_preserves_revert_payload(tmp_path):
    (tmp_path / "errors.vy").write_text(
        "#pragma version >=0.5.0b1\nerror InsufficientBalance:\n"
        "    available: uint256\n    required: uint256\n"
    )
    source = """#pragma version 0.5.0b1
import errors

@external
def withdraw(amount: uint256):
    # The fullwidth "a" binds to the same name and occupies three UTF-8 bytes.
    assert \uff41mount == 0, errors.InsufficientBalance(
        (self.balance),  # observed balance
        amount,
    )

@external
def observe(amount: uint256) -> Bytes[68]:
    ok: bool = False
    data: Bytes[68] = b""
    ok, data = raw_call(
        self, concat(method_id("withdraw(uint256)"), convert(amount, bytes32)),
        max_outsize=68, revert_on_failure=False,
    )
    assert not ok
    return data
"""
    path = tmp_path / "entry.vy"
    path.write_text(source)
    config = Config(paths=(path,), target_version="0.5.0b2")
    batch = engine.prepare_migrations([engine.bounded_migration_request(path, source, config)], config)
    assert engine.validate_migrations(batch, config).status == "passed", batch.reports
    migration = batch.files[0]
    assert "available=(self.balance),  # observed balance" in migration.rewrite.source
    assert "required=amount," in migration.rewrite.source

    selector = keccak(text="InsufficientBalance(uint256,uint256)")[:4]
    for code, version in ((source, "0.5.0b1"), (migration.rewrite.source, "0.5.0b2")):
        vm, sender, address = _deploy(path, code, version)
        result = vm.call({"from": sender, "to": address, "data": _calldata("observe(uint256)", (37,))})
        expected = selector + bytes(32) + (37).to_bytes(32, "big")
        header = (32).to_bytes(32, "big") + len(expected).to_bytes(32, "big")
        assert bytes.fromhex(result[2:]) == header + expected.ljust(96, b"\0")


def test_beta_factory_deploys_forwarder_after_explicit_opt_in(tmp_path):
    path = tmp_path / "factory.vy"
    source = """# @version 0.1.0b8
@public
def child(target: address) -> address:
    return create_with_code_of(target)
"""
    migrated = apply_rules(source, Config(paths=(path,), aggressive=True))
    for code, version in ((source, "0.1.0b8"), (migrated.source, "0.4.3")):
        vm, sender, address = _deploy(path, code, version)
        message = {
            "from": sender, "to": address, "gas": 1_000_000,
            "data": _calldata("child(address)", (int(address, 16),)),
        }
        child = "0x" + vm.call(message)[-40:]
        assert vm.get_transaction_receipt(vm.send_transaction(message))["status"] == 1
        child_code = vm.get_code(child)
        assert address[2:].lower() in child_code.lower()
        assert child_code != vm.get_code(address)


def test_stateless_initializer_removal_preserves_embedded_nonreentrancy_pragma(
    tmp_path: Path,
) -> None:
    path = tmp_path / "main.vy"
    (tmp_path / "lib.vy").write_text("#pragma version >=0.5.0b1\nX: constant(uint256) = 1\n")
    source = """#pragma version 0.5.0b1
import lib
initializes: (
    #pragma nonreentrancy on
    lib
)

@internal
@nonreentrant
def keep_lock_slot():
    pass

@external
def probe() -> bool:
    return raw_call(self, method_id("ping()"), revert_on_failure=False)

@external
def ping():
    pass
"""
    path.write_text(source)
    config = Config(
        paths=(path,),
        target_version="0.5.0b2",
        source_snapshot=compiler.resolve_import_closure({path: source}),
    )
    result = apply_rules(source, config, path)
    assert any(fix.rule == "VY126" for fix in result.fixes)
    original_compile = compiler.compile_source_file(path, config, "0.5.0b1")
    migrated_compile = compiler.compile_target_source(path, result.source, config)
    assert original_compile.status == migrated_compile.status == "passed"
    assert compiler.compare_artifacts(original_compile, migrated_compile) == (True, True, True)

    original = _deploy(path, source, "0.5.0b1")
    migrated = _deploy(path, result.source, "0.5.0b2")
    assert _call(original, "probe()") == 0
    assert _call(migrated, "probe()") == 0
