from __future__ import annotations

from pathlib import Path

import pytest

from vyupgrade.interfaces import split_interfaces_to_vyi


@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_split_interface_import_follows_module_docstring(tmp_path: Path, bom: str) -> None:
    source = bom + '''#pragma version 0.4.3
"""
@title Example
"""

interface Token:
    def balanceOf(owner: address) -> uint256: view

@external
def f(token: Token, owner: address) -> uint256:
    return staticcall token.balanceOf(owner)
'''

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source.startswith(
        bom + '''#pragma version 0.4.3
"""
@title Example
"""

import Token
'''
    )
    assert result.generated[0].path == tmp_path / "Token.vyi"


@pytest.mark.parametrize("bom", ["", "\ufeff"])
@pytest.mark.parametrize("pragma_position", ["header", "body", "between-methods"])
def test_split_interface_keeps_module_pragma_in_original_block(
    tmp_path: Path, bom: str, pragma_position: str
) -> None:
    header = "interface Token:"
    member = "    def balanceOf(owner: address) -> uint256: view"
    pragma = "#pragma optimize gas"
    if pragma_position == "header":
        member_declaration = f"{header}  {pragma}\n{member}\n"
    elif pragma_position == "body":
        member_declaration = f"{header}\n    {pragma}\n{member}\n"
    else:
        member_declaration = f"{header}\n{member}\n{pragma}\n    def supply() -> uint256: view\n"
    source = bom + member_declaration + "\ninterface Peer:\n    def f() -> uint256: view\n"

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source.startswith(bom + "import Peer\n")
    assert member_declaration in result.source
    assert [file.path.name for file in result.generated] == ["Peer.vyi"]


def test_split_interface_moves_between_method_comments_but_keeps_trailing_pragma(tmp_path: Path) -> None:
    source = """interface Token:
    def first() -> uint256: view
# Both methods are views.
    def second() -> uint256: view
#pragma optimize gas
"""

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == "#pragma optimize gas\nimport Token\n"
    (generated,) = result.generated
    assert generated.source == (
        "@view\n@external\ndef first() -> uint256: ...\n"
        "# Both methods are views.\n@view\n@external\ndef second() -> uint256: ...\n"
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
