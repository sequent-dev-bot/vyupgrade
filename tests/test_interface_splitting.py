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


@pytest.mark.parametrize(
    "block",
    [
        "interface Token:  #pragma optimize codesize\n    def token() -> address: view\n",
        "interface Token:\n    #pragma\tversion 0.4.3\n    def token() -> address: view\n",
        "interface Token:\n    def token() -> address:  #pragma\n        view  # read-only\n",
        "interface Token:\n    def token() -> address: view\n# Methods\n    def supply() -> uint256: view\n",
        "interface Token:\n    def first(): view\n\f    def second(): view\n",
        "interface Token:  # API\r    def reserves() -> (  # See: #42\r"
        "        uint256, uint256\r    ):\r        view\r    def token() -> address: view\r",
    ],
    ids=["header-directive", "tab-version", "incomplete-stub", "interrupted-block", "form-feed", "lone-cr"],
)
def test_split_interface_leaves_unsafe_blocks_inline(tmp_path: Path, block: str) -> None:
    ending = "\r" if "\r" in block else "\n"
    source = "\ufeff" + ending * 3 + block

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == source
    assert result.generated == result.fixes == ()


def test_split_interface_keeps_unsafe_block_and_splits_sibling(tmp_path: Path) -> None:
    good = "interface Token:\n    def token() -> address: view  #pragma\tversion 0.4.3\n"
    bad = "interface Pool:\n    def reserves() -> uint256:\n        view\n"

    result = split_interfaces_to_vyi(good + "\n" + bad, tmp_path / "Main.vy")

    assert result.source == "import Token\n" + bad
    (generated,) = result.generated
    assert generated.path == tmp_path / "Token.vyi"
    assert generated.source == "@view\n@external\ndef token() -> address: ...  #pragma\tversion 0.4.3\n"


def test_split_interface_terminates_final_comment_before_import(tmp_path: Path) -> None:
    source = "interface Token:\n    def token() -> address: view\n# EOF"

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == "# EOF\nimport Token\n"
    assert len(result.generated) == 1
