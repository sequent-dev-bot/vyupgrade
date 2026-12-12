from __future__ import annotations

from pathlib import Path

import pytest

from vyupgrade.interfaces import split_interfaces_to_vyi


def test_split_interface_import_follows_module_docstring(tmp_path: Path) -> None:
    source = '''#pragma version 0.4.3
# First\u2028second
"""
@title Example
"""

import Utilities  # Modules, Token

interface Token:
    # First\fsecond
    def balanceOf(owner: address) -> uint256: view

@external
def f(token: Token, owner: address) -> uint256:
    return staticcall token.balanceOf(owner)
'''

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source.startswith(
        '''#pragma version 0.4.3
# First\u2028second
"""
@title Example
"""

import Utilities  # Modules, Token
import Token
'''
    )
    assert result.generated[0].path == tmp_path / "Token.vyi"
    assert result.generated[0].source.startswith(
        "# First\fsecond\n@view\n@external\ndef balanceOf"
    )


def test_split_interface_keeps_blank_lines_inside_strings(tmp_path: Path) -> None:
    source = '''#pragma version 0.4.3

interface Foo:
    def bar() -> uint256: view

@external
@view
def f() -> uint256:
    return len("""a


""")
'''

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert '"""a\n\n\n"""' in result.source


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
@pytest.mark.parametrize("header_comment", ["", " # header"])
def test_split_interface_mutability_stub(
    tmp_path: Path, newline: str, header_comment: str
) -> None:
    source_lines = [
        f"interface Token:{header_comment}",
        "\f    def ping(",
        "        amount: uint256,  # previous: view",
        "    ) -> (  # was: view",
        "# return component types (see #pragma optimize gas)",
        "  # column two",
        "        uint256, bool",
        "    ): pure\f",
        "    def receive():  # accepts funds",
        "        payable  # any amount",
        "status: bool",
        "",
    ]

    result = split_interfaces_to_vyi(newline.join(source_lines), tmp_path / "Main.vy")

    assert result.source == f"import Token\nstatus: bool{newline}"
    assert result.generated[0].path == tmp_path / "Token.vyi"
    assert result.generated[0].source == (
        f"@pure\n@external\ndef ping({newline}"
        f"    amount: uint256,  # previous: view{newline}"
        f") -> (  # was: view{newline}"
        f"# return component types (see #pragma optimize gas){newline}"
        f"# column two{newline}"
        f"    uint256, bool{newline}"
        "): ...\n"
        "@payable\n@external\ndef receive(): ...  # accepts funds\n"
        "# any amount\n"
    )


@pytest.mark.parametrize(
    "signature_tail",
    [
        "#pragma optimize gas\n        uint256, bool\n    ): pure\n",
        "uint256,  #pragma optimize gas\n        bool\n    ): pure\n",
        "uint256, bool\n    ): pure  #pragma optimize gas\n",
        "        uint256, bool\n    ): pure  #pragma optimize gas\n",
    ],
)
def test_split_interface_leaves_file_directive_in_place(tmp_path: Path, signature_tail: str) -> None:
    source = "interface Token:\n    def ping() -> (\n" + signature_tail

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == source
    assert not result.generated


@pytest.mark.parametrize("signature", ["def ping()): view", "def ping((", "def ping():"])
def test_split_interface_leaves_incomplete_block_inline(tmp_path: Path, signature: str) -> None:
    source = f"interface Token:\n    def pong(): pure\n    {signature}\n\n\nstatus: bool\n"

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == source
    assert not result.generated
    assert not result.fixes


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
@pytest.mark.parametrize(
    "prefix",
    [
        "@external\n",
        "@external\n@view\n# interface comment\n\n",
        "@(\n    external\n)\n",
        "@external \\\n",
        "\\\n",
        "@external\n  \\\n# interface comment\n\n",
        "@external\ndef f():\n    pass\n  \f@external\n",
    ],
)
def test_split_interface_leaves_declaration_with_prefix_inline(
    tmp_path: Path, newline: str, prefix: str
) -> None:
    source = (prefix + "interface Token:\n    def ping(): view\n").replace("\n", newline)

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == source
    assert not result.generated
    assert not result.fixes


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
@pytest.mark.parametrize(
    "prefix",
    [
        "@external\ndef f():\n    pass\n",
        '"""\n@external\n"""\n',
        "@external\ndef f():\n    pass \\\n# comment\n",
        '"""module docstring""" \\\n\n',
    ],
)
def test_split_interface_accepts_header_after_completed_statement(
    tmp_path: Path, newline: str, prefix: str
) -> None:
    source = (prefix + "interface Token:\n    def ping(): view\n").replace("\n", newline)

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert prefix.replace("\n", newline) in result.source
    assert [(file.path.name, file.source) for file in result.generated] == [
        ("Token.vyi", "@view\n@external\ndef ping(): ...\n")
    ]


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
def test_split_interface_preserves_multiline_default(
    tmp_path: Path, newline: str
) -> None:
    signature = f'def greet(name: String[32] = """hello{newline}    world{newline}again""")'
    source = f"interface Token:{newline}    {signature}: view{newline}"

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert [(file.path.name, file.source) for file in result.generated] == [
        ("Token.vyi", f"@view\n@external\n{signature}: ...\n")
    ]


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
@pytest.mark.parametrize(
    "method",
    [
        "    def (): view",
        "    def ping(a: ): view",
        "    def ping() -> : view",
        "    def ping(a): view",
        "    def ping(*a: uint256): view",
        "    def ping(a: uint256, /): view",
        "    def ping(*, a: uint256): view",
        "    def ping[T](a: uint256): view",
        '    def ping(a: String[4] = t"hi"): view',
        '    def ping(a: String[4] = "\x00"): view',
        "    def ping(): view; pass",
        "    def ping():\n        view\n        pass",
        "    def\\\n        ping(): view",
        "    def ping(): vi\\\new",
        "    def ping():\n\tview",
        "  def ping():\n\tview",
        "  def ping():\n    \\\n  view",
        "  def ping():\n \t  \\\n  view",
        "    def ping(gas: uint256): view",
        "    def ping(data: lib.Payload): view",
        "    def ping() -> DynArray[Other, 4]: view",
        "    def ping(amount: uint256 = SIZE): view",
        "    def ping(amount: uint256 = lib.SIZE): view",
    ],
)
def test_split_interface_declines_unrecognized_method(
    tmp_path: Path, newline: str, method: str
) -> None:
    first = method.split("\n", 1)[0]
    indent = first[: len(first) - len(first.lstrip())]
    source = f"interface Token:\n{indent}def pong(): pure\n{method}\nstatus: bool\n"
    source = source.replace("\n", newline)

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == source
    assert not result.generated
    assert not result.fixes


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
@pytest.mark.parametrize(
    ("source_method", "stub_method"),
    [
        ("  def ping():\n \t  view", "def ping(): ...\n"),
        ("    def ping():\n        view \\\n        # note", "def ping(): ...\n# note\n"),
        (
            "    def ping(nums: uint256[max_value(uint8)], owner: address = tx.origin): view",
            "def ping(nums: uint256[max_value(uint8)], owner: address = tx.origin): ...\n",
        ),
        ('    def ping(a: Bytes[2] = x"beef"): view', 'def ping(a: Bytes[2] = x"beef"): ...\n'),
        ('    def ping(a: Bytes[2] = x "beef"): view', 'def ping(a: Bytes[2] = x "beef"): ...\n'),
        ('    def ping(a: Bytes[2] = x\t"beef"): view', 'def ping(a: Bytes[2] = x\t"beef"): ...\n'),
        ('    def ping(a: Bytes[2] = x\f"beef"): view', 'def ping(a: Bytes[2] = x\f"beef"): ...\n'),
    ],
)
def test_split_interface_recognizes_method(
    tmp_path: Path, newline: str, source_method: str, stub_method: str
) -> None:
    source = f"interface Token:\n{source_method}\nstatus: bool\n".replace("\n", newline)

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == f"import Token\nstatus: bool{newline}"
    assert result.generated[0].source == "@view\n@external\n" + stub_method


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
def test_split_interface_keeps_import_separate_from_eof_comment(
    tmp_path: Path, newline: str
) -> None:
    source = newline.join(["interface Token:", "    def ping(): view", "# end"])

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == "# end\nimport Token\n"
    assert result.generated[0].source == "@view\n@external\ndef ping(): ...\n"


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
@pytest.mark.parametrize(
    ("header", "between_methods", "stub_path"),
    [
        ("Token([)", "", None),
        ("Token(#)", "", None),
        ("Token(;)", "", None),
        ("Token(a=)", "", None),
        ("def", "", None),
        ("class", "", None),
        ("None", "", None),
        ('Token(t"hi")', "", None),
        ('Token("\x00")', "", None),
        ("Token", "\v\n", None),
        ("Token", "\xa0\n", None),
        ("Token", "\f\n", "Token.vyi"),
        ("Token()", "", "Token.vyi"),
        ("Token(Base)", "", "Token.vyi"),
        ('Token("[x]")', "", "Token.vyi"),
        ("Token([object])", "", "Token.vyi"),
        ("Token(*objects)", "", "Token.vyi"),
        ("Token(a=b)", "", "Token.vyi"),
        ('Token("a",x"ab")', "", "Token.vyi"),
        ("""Token("x'a'")""", "", "Token.vyi"),
        ("Vault()", "", "Vault.vyi"),
    ],
)
def test_split_interface_checks_bounded_block_syntax(
    tmp_path: Path, newline: str, header: str, between_methods: str, stub_path: str | None
) -> None:
    source = (
        f"interface {header}:\n    def ping(): pure\n{between_methods}"
        "    def pong(): view\nstatus: bool\n"
    ).replace("\n", newline)

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    if stub_path is None:
        assert result.source == source
        assert not result.generated
        assert not result.fixes
    else:
        blank = newline if between_methods else ""
        assert result.source == f"import {Path(stub_path).stem}\nstatus: bool{newline}"
        assert result.generated[0].path.name == stub_path
        assert result.generated[0].source == (
            f"@pure\n@external\ndef ping(): ...\n{blank}"
            "@view\n@external\ndef pong(): ...\n"
        )


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"], ids=["LF", "CR", "CRLF"])
@pytest.mark.parametrize(
    ("literal", "extracts"),
    [
        ('x r"beef"', True),
        ('x u"beef"', True),
        ('x \\\n"beef"', True),
        ('x """beef"""', True),
        ('x "be" "ef"', True),
        ('x f"beef"', False),
        ('x rf"beef"', False),
        ('x b"beef"', False),
        ('x rb"beef"', False),
        ('x # comment\n"beef"', False),
        ('x\n"beef"', False),
        ('s.x "beef"', False),
    ],
)
def test_split_interface_adapts_hex_literal_tokens(
    tmp_path: Path, newline: str, literal: str, extracts: bool
) -> None:
    signature = f"def ping(a: Bytes[2] = {literal}):".replace("\n", f"{newline}    ")
    comment = '  # example: x "beef"'
    source = f"interface Token:{newline}    {signature} view{comment}{newline}"

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    if extracts:
        assert result.source == "import Token\n"
        stub = signature.replace(f"{newline}    ", newline)
        assert result.generated[0].source == f"@view\n@external\n{stub} ...{comment}\n"
    else:
        assert result.source == source
        assert not result.generated
        assert not result.fixes
