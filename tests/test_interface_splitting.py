from __future__ import annotations

from pathlib import Path

import pytest

from vyupgrade.interfaces import split_interfaces_to_vyi
from vyupgrade.versions import infer_pragma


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


@pytest.mark.parametrize("bom", ["", "\ufeff"])
@pytest.mark.parametrize("trailer", ["#pragma optimize gas", "# A module comment."])
@pytest.mark.parametrize("two_interfaces", [False, True])
def test_split_interface_inserts_imports_after_unterminated_comment(
    tmp_path: Path, bom: str, trailer: str, two_interfaces: bool,
) -> None:
    source = """interface Token:
    def first() -> uint256: view
# Both methods are views.
    def second() -> uint256: view
"""
    if two_interfaces:
        source += "interface Peer:\n    def first() -> uint256: view\n"
    path = tmp_path / "Main.vy"

    result = split_interfaces_to_vyi(bom + source + trailer, path)

    imports = "import Token\nimport Peer\n" if two_interfaces else "import Token\n"
    assert result.source == bom + trailer + "\n" + imports
    assert result.generated[0].source == (
        "@view\n@external\ndef first() -> uint256: ...\n"
        "# Both methods are views.\n@view\n@external\ndef second() -> uint256: ...\n"
    )
    assert split_interfaces_to_vyi(result.source, path).source == result.source


@pytest.mark.parametrize("bom", ["", "\ufeff"])
@pytest.mark.parametrize("separator", ["\u2028", "\x0c"], ids=["unicode", "form-feed"])
def test_split_interface_keeps_comment_separators(tmp_path: Path, bom: str, separator: str) -> None:
    header = f"# Module header{separator} still a comment.\n"
    middle = f"# Between methods{separator} still a comment.\n"
    tail = f"# Before the function{separator} still a comment.\n"
    function = "@external\ndef f():\n    pass\n"
    block = (
        "interface Token:\n"
        "    def first() -> uint256: view\n"
        + middle
        + "    def second() -> uint256: view\n"
    )
    path = tmp_path / "Main.vy"

    result = split_interfaces_to_vyi(bom + header + block + tail + function, path)

    assert result.source == bom + header + tail + "import Token\n" + function
    (generated,) = result.generated
    assert generated.source == (
        "@view\n@external\ndef first() -> uint256: ...\n"
        + middle
        + "@view\n@external\ndef second() -> uint256: ...\n"
    )
    assert split_interfaces_to_vyi(result.source, path).source == result.source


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


@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_split_interface_keeps_previous_crlf_header_eligibility(tmp_path: Path, bom: str) -> None:
    source = bom + "interface Token:\r\n    def token() -> address: view\r\n"

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == source
    assert result.generated == result.fixes == ()


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize(
    ("body", "stub"),
    [
        ("    def token() -> address: view", "@view\n@external\ndef token() -> address: ...\n"),
        ("    def token() -> address:\n        view", "@view\n@external\ndef token() -> address: ...\n"),
        (
            "    def token() -> address:  # old mutability: nonpayable\n\n"
            "        # Before mutability\n        view  #pragma\tversion 0.4.4",
            "# Before mutability\n@view\n@external\n"
            "def token() -> address: ...  # old mutability: nonpayable  #pragma\tversion 0.4.4\n",
        ),
    ],
)
def test_split_interface_renders_method_bodies(tmp_path: Path, ending: str, body: str, stub: str) -> None:
    source = ("\ufeffinterface Token:  # Header\n" + body + "\n").replace("\n", ending)

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert result.source == "\ufeffimport Token\n"
    (generated,) = result.generated
    assert generated.source.replace("\r\n", "\n").replace("\r", "\n") == stub


@pytest.mark.parametrize(
    ("method_body", "version"),
    [
        (" view\n#pragma\tversion 0.4.3", "0.4.3"),
        (" view\n    #pragma\tversion 0.4.3", "0.4.3"),
        (" view  #pragma\tversion 0.4.3", None),
        ("\n        view  #pragma\tversion 0.4.3", None),
        (" view\n#pragma\tversion ", None),
    ],
)
def test_split_interface_preserves_version_inference(
    tmp_path: Path, method_body: str, version: str | None
) -> None:
    source = (
        f"interface Token:\n    def first():{method_body}\n    def second(): view\n"
    )

    result = split_interfaces_to_vyi(source, tmp_path / "Main.vy")

    assert infer_pragma(source) == infer_pragma(result.source) == version
    if version:
        assert result.source == source
        assert result.generated == ()
    else:
        assert result.source == "import Token\n"
        (generated,) = result.generated
        assert infer_pragma(generated.source) is None
