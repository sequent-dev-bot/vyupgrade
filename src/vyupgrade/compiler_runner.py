# This adapter runs inside provisioned compiler environments, which use Python 3.8
# for Vyper < 0.3.1. Keep it compatible with Python 3.8 syntax and standard library.
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from vyper import ast as vy_ast
    from vyper.compiler.phases import CompilerData


_VERSION_PATTERN = re.compile(r"\b\d+\.\d+\.\d+(?:[A-Za-z0-9.+-]*)?\b")
_RELEASE_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+)")
_MANAGED_WORKER_ARGUMENT = "--managed-compiler-worker"
SOURCE_VALIDATION_ARGUMENT = "--source-validation"
EXPLICIT_IDENTITY_ARGUMENT = "--explicit-compiler-identity"
INTERFACE_AST_FORMAT = "interface_ast_v1"
IMPORT_PROBE_FORMAT = "source_imports_v1"
LOOP_TYPES_FORMAT = "loop_types_v1"
SOURCE_EVIDENCE_FORMATS = {
    "0.2.15": "external_calls_v1",
    "0.3.7": "external_calls_v1",
    "0.3.8": "external_calls_v1",
    "0.3.9": "external_calls_v1",
    "0.3.10": "external_calls_v1",
    "0.4.3": INTERFACE_AST_FORMAT,
    "0.5.0a3": "annotated_ast",
    "0.5.0b1": "annotated_ast",
}


class _ImportBindingPayload(TypedDict):
    importer: str
    name: str
    request: str
    target: str
    sha256: str


@dataclass(frozen=True)
class ImportBinding:
    importer: str
    name: str
    request: str
    target: str
    sha256: str


class ImportInventoryPayload(TypedDict):
    modules: dict[str, str]
    imports: list[_ImportBindingPayload]


@dataclass(frozen=True)
class ImportInventory:
    modules: dict[str, str]
    imports: tuple[ImportBinding, ...]

    @classmethod
    def from_payload(cls, payload: ImportInventoryPayload) -> ImportInventory:
        return cls(payload["modules"], tuple(ImportBinding(**binding) for binding in payload["imports"]))


def main() -> None:
    if sys.argv[1:2] == [_MANAGED_WORKER_ARGUMENT]:
        _managed_compiler_worker(sys.argv[3:], tuple(filter(None, sys.argv[2].split(","))))
        return
    result_path, timeout, managed_value, coherence, *command = sys.argv[1:]
    explicit_identity = ()
    if command[:1] == [EXPLICIT_IDENTITY_ARGUMENT]:
        explicit_identity = tuple(command[1:4])
        command = command[4:]
    source_validation = command[:1] == [SOURCE_VALIDATION_ARGUMENT]
    if source_validation:
        command = command[1:]
    requested = ()
    if managed_value == "managed" and command[:1] == ["--source-evidence"]:
        requested = command[1].split(",")
        command = command[2:]
    destination = Path(result_path)
    managed = managed_value == "managed"
    _write_result(destination, {"state": "started"})
    budget = float(timeout)
    deadline = monotonic() + budget
    try:
        resolved_compiler, compiler_identity = _resolved_compiler(
            command, managed, deadline, explicit_identity
        )
        packages = _resolved_packages()
    except OSError as exc:
        _write_result(
            destination,
            _failure_payload(
                origin="environment" if managed else "launch",
                completion_status="not-started",
                error=f"could not identify compiler: {exc}",
            ),
        )
        return
    except subprocess.TimeoutExpired:
        _write_result(
            destination,
            _failure_payload(
                origin="timeout",
                completion_status="timed-out",
                error=f"compiler version query timed out after {timeout} seconds",
            ),
        )
        return
    except RuntimeError as exc:
        _write_result(
            destination,
            _failure_payload(
                origin="environment" if managed else "adapter",
                completion_status="not-started",
                error=f"could not identify compiler: {exc}",
            ),
        )
        return

    evidence = {
        "resolved_compiler": resolved_compiler,
        "compiler_identity": compiler_identity,
        "resolved_packages": packages,
    }
    coherence_error = _compiler_coherence_error(resolved_compiler, coherence)
    if coherence_error is not None:
        _write_result(
            destination,
            _failure_payload(
                origin="environment",
                completion_status="not-started",
                error=coherence_error,
                **evidence,
            ),
        )
        return

    if source_validation:
        command = source_validation_command(command, resolved_compiler)
    remaining = budget if managed else deadline - monotonic()
    try:
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, budget)
        process = (
            _run_managed_compiler(
                command,
                remaining,
                _requested_evidence_formats(resolved_compiler, requested),
            )
            if managed and command and command[0] == "vyper"
            else _run_explicit_compiler(command, remaining)
        )
    except subprocess.TimeoutExpired as exc:
        _write_result(
            destination,
            _failure_payload(
                origin="timeout",
                completion_status="timed-out",
                compiler_started=remaining > 0,
                stdout=_timeout_text(exc.stdout),
                stderr=_timeout_text(exc.stderr),
                error=f"compiler timed out after {timeout} seconds",
                **evidence,
            ),
        )
        return
    except OSError as exc:
        _write_result(
            destination,
            _failure_payload(
                origin="launch",
                completion_status="not-started",
                error=f"compiler failed to start: {exc}",
                **evidence,
            ),
        )
        return

    _write_result(
        destination,
        {
            "state": "complete",
            "compiler_started": True,
            "failure_origin": process["failure_origin"],
            "error_type": process.get("error_type"),
            "errors": process.get("errors"),
            "completion_status": process["completion_status"],
            "returncode": process["returncode"],
            "stdout": process["stdout"],
            "stderr": process["stderr"],
            "rewrite_evidence": process.get("rewrite_evidence"),
            "loaded_sources": process.get("loaded_sources"),
            "initialized_sources": process.get("initialized_sources"),
            **evidence,
        },
    )


def source_validation_command(command: list[str], resolved_compiler: str | None) -> list[str]:
    """Select source outputs after identifying the compiler that will run."""
    release = _RELEASE_PATTERN.match(resolved_compiler or "")
    if release is None or tuple(map(int, release.groups())) >= (0, 2, 16):
        return command
    index = command.index("-f", 1) + 1
    formats = command[index].split(",")
    if "layout" not in formats:
        return command
    # Vyper 0.2.16 added layout output. Keep the other source formats required.
    formats.remove("layout")
    return [*command[:index], ",".join(formats), *command[index + 1 :]]


def _requested_evidence_formats(version: str, requested: list[str]) -> tuple[str, ...]:
    release = _RELEASE_PATTERN.match(version)
    typed_loops = release is None or tuple(map(int, release.groups())) >= (0, 4, 0)
    if IMPORT_PROBE_FORMAT in requested and release and typed_loops:
        return (IMPORT_PROBE_FORMAT,)
    available = (SOURCE_EVIDENCE_FORMATS.get(version), None if typed_loops else LOOP_TYPES_FORMAT)
    return tuple(name for name in available if name in requested)


def _run_managed_compiler(
    command: list[str], timeout: float, evidence_formats: tuple[str, ...] = ()
) -> dict[str, object]:
    # The worker flushes the completed CLI result before querying optional
    # metadata. A timeout or crash after that boundary cannot erase validation.
    try:
        process = subprocess.run(
            [
                sys.executable,
                *(("-S",) if sys.flags.no_site else ()),
                str(Path(__file__).resolve()),
                _MANAGED_WORKER_ARGUMENT,
                ",".join(evidence_formats),
                *command,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        checkpoint = _completed_worker_result(_timeout_text(exc.stdout))
        if checkpoint is not None:
            return checkpoint
        raise
    checkpoint = _completed_worker_result(process.stdout)
    if checkpoint is not None:
        return checkpoint
    if process.returncode != 0:
        signaled = process.returncode < 0
        return {
            "returncode": process.returncode,
            "failure_origin": "compiler-internal",
            "completion_status": "signaled" if signaled else "adapter-failed",
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError:
        return {
            "returncode": 1,
            "failure_origin": "adapter",
            "completion_status": "adapter-failed",
            "stdout": process.stdout,
            "stderr": process.stderr or "managed compiler worker returned invalid output",
        }
    if not isinstance(result, dict):
        return {
            "returncode": 1,
            "failure_origin": "adapter",
            "completion_status": "adapter-failed",
            "stdout": process.stdout,
            "stderr": process.stderr or "managed compiler worker returned invalid output",
        }
    return result


def _completed_worker_result(output: str) -> dict | None:
    required_line, newline, optional_line = output.partition("\n")
    if not newline:
        return None
    try:
        result = json.loads(required_line)
    except ValueError:
        return None
    if (
        not isinstance(result, dict)
        or result.get("completion_status") != "completed"
        or type(result.get("returncode")) is not int
        or not isinstance(result.get("stdout"), str)
        or not isinstance(result.get("stderr"), str)
        or "failure_origin" not in result
    ):
        return None
    if result.get("returncode") == 0 and optional_line.endswith("\n"):
        try:
            metadata = json.loads(optional_line)
        except ValueError:
            return result
        if not isinstance(metadata, dict):
            return result
        evidence = metadata.get("evidence")
        if isinstance(evidence, dict):
            result["rewrite_evidence"] = evidence
        for field in ("loaded_sources", "initialized_sources"):
            paths = metadata.get(field)
            if isinstance(paths, list) and all(isinstance(path, str) for path in paths):
                result[field] = paths
    return result


def _managed_compiler_worker(command: list[str], evidence_formats: tuple[str, ...]) -> None:
    captured = []
    required = _managed_compiler_result(command, captured)
    print(json.dumps(required), flush=True)
    if len(captured) != 1 or required["returncode"] != 0:
        return
    metadata = {}
    (data,) = captured
    # The adapter exposes loaded imports even when they have no initialization.
    source_ids = getattr(getattr(data, "input_bundle", None), "_source_ids", None)
    if isinstance(source_ids, dict):
        metadata["loaded_sources"] = sorted(str(Path(path).resolve()) for path in source_ids)
    initialized = _initialized_source_paths(data)
    if initialized is not None:
        metadata["initialized_sources"] = initialized
    evidence = {}
    for name in evidence_formats:
        # Compiler internals vary. The first record is already complete.
        with contextlib.suppress(Exception):
            # Optional printers must never leak diagnostics into the required CLI
            # output or the worker's two JSON records.
            with contextlib.redirect_stdout(sys.stderr):
                collected = _collect_source_evidence(data, name)
            if collected is not None:
                json.dumps(collected)
                evidence[name] = collected
    if evidence:
        metadata["evidence"] = evidence
    if metadata:
        print(json.dumps(metadata), flush=True)


def _initialized_source_paths(data: CompilerData) -> list[str] | None:
    # AST-only and pre-0.4 compiles have no cached compilation target.
    if "compilation_target" not in vars(data):
        return None
    try:
        analysis = importlib.import_module("vyper.semantics.analysis.global_")
        target = data.compilation_target._metadata["type"]
        return sorted(
            str(Path(module.decl_node.resolved_path).resolve())
            for module in analysis._collect_initialized_modules_r(target)
        )
    except (ImportError, AttributeError, KeyError, TypeError):
        return None


@contextlib.contextmanager
def _capture_compiler_data(captured):
    try:
        compiler = importlib.import_module("vyper.compiler")
        formats = compiler.OUTPUT_FORMATS
        original = formats["ast_dict"]
    except (ImportError, AttributeError, KeyError):
        yield
        return
    if not hasattr(compiler, "CompilerData"):
        # Vyper 0.1 passes source text and metadata to the AST printer.
        yield
        return

    def remember(data):
        raw_ast = original(data)
        captured.append(data)
        return raw_ast

    formats["ast_dict"] = remember
    try:
        yield
    finally:
        formats["ast_dict"] = original


def _managed_compiler_result(command: list[str], captured: list) -> dict[str, object]:
    with tempfile.TemporaryFile("w+", encoding="utf-8") as stdout, tempfile.TemporaryFile(
        "w+", encoding="utf-8"
    ) as stderr:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            error_type = None
            errors: list[dict[str, str]] = []
            list_type = None
            try:
                vyper_compile = importlib.import_module("vyper.cli.vyper_compile")
                vyper_exceptions = importlib.import_module("vyper.exceptions")
                vyper_exception_type = vyper_exceptions.VyperException
                # Vyper 0.1 betas have no `ExceptionList`: they stop at their first error.
                list_type = getattr(vyper_exceptions, "ExceptionList", None)
                with _capture_compiler_data(captured):
                    vyper_compile._parse_args(command[1:])
                returncode = 0
                origin = None
            except SystemExit as exc:
                returncode = exc.code if type(exc.code) is int else 1
                origin = None if returncode == 0 else "adapter"
            except BaseException as exc:
                if "vyper_exception_type" in locals() and isinstance(exc, vyper_exception_type):
                    origin = "compiler"
                    error_type = type(exc).__name__
                else:
                    origin = "compiler-internal"
                if list_type is not None:
                    errors = [
                        {"type": type(error).__name__, "message": str(error)}
                        for error in _raised_errors(exc, list_type)
                    ]
                traceback.print_exception(type(exc), exc, exc.__traceback__, file=stderr)
                returncode = 1
        stdout.seek(0)
        stderr.seek(0)
        return {
            "returncode": returncode,
            "failure_origin": origin,
            "error_type": error_type,
            "errors": errors,
            "completion_status": "completed",
            "stdout": stdout.read(),
            "stderr": stderr.read(),
        }


def _raised_errors(exc: BaseException, list_type: type) -> list[BaseException]:
    """The errors behind one exception, which can join a whole `ExceptionList` into its text."""
    frames = [frame for frame, _ in traceback.walk_tb(exc.__traceback__)]
    listed = frames[-1].f_locals.get("self") if frames else None
    # A list of one raises its only error as it is.
    if not isinstance(listed, list_type) or any(error is exc for error in listed):
        return [exc]
    return [raised for error in listed for raised in _raised_errors(error, list_type)]


def _collect_source_evidence(data, evidence_format):
    if evidence_format == IMPORT_PROBE_FORMAT:
        return asdict(_source_import_inventory(data))
    if evidence_format == LOOP_TYPES_FORMAT:
        return _loop_types(data)
    if evidence_format == "external_calls_v1":
        version = importlib.metadata.version("vyper")
        if version == "0.2.15":
            return _bounded_shift_products_0215(data)
        if version != "0.3.10":
            return _source_call_evidence(data, version)
        from vyper.evm.opcodes import anchor_evm_version

        with anchor_evm_version(data.settings.evm_version):
            return _source_call_evidence(data, version)
    if evidence_format in {"annotated_ast", INTERFACE_AST_FORMAT}:
        from vyper.compiler.output import build_annotated_ast_dict
        from vyper.compiler.settings import anchor_settings

        if evidence_format == INTERFACE_AST_FORMAT:
            with anchor_settings(data.settings):
                return build_annotated_ast_dict(data)

        from vyper import ast as vy_ast

        for node in data.vyper_module.get_descendants((vy_ast.Raise, vy_ast.Assert)):
            reason = node.exc if isinstance(node, vy_ast.Raise) else node.msg
            if isinstance(reason, vy_ast.Call) and reason.args:
                with anchor_settings(data.settings):
                    return build_annotated_ast_dict(data)
    return None


def _source_import_inventory(data: CompilerData) -> ImportInventory:
    from vyper.ast import Import

    imports: list[ImportBinding] = []
    resolved = getattr(data, "resolved_imports", None)
    if resolved is None:  # Vyper 0.4.0 resolves imports during semantic analysis.
        modules = (data.compilation_target, *data.input_bundle._cache._ast_of.values())
    else:
        modules = resolved.seen
    for module in modules:
        for node in module.get_children(Import):
            metadata = node._metadata
            infos = metadata["import_infos"] if "import_infos" in metadata else (metadata["import_info"],)
            for info in infos:
                target = info.compiler_input
                imports.append(ImportBinding(
                    importer=str(module.resolved_path),
                    name=info.qualified_module_name,
                    request=str(target.path),
                    target=str(target.resolved_path),
                    sha256=target.sha256sum,
                ))
    return ImportInventory(
        {
            str(module.resolved_path): hashlib.sha256(module.full_source_code.encode("utf-8")).hexdigest()
            for module in modules
        },
        tuple(imports),
    )


def _bounded_shift_products_0215(data) -> dict | None:
    from vyper import ast as vy_ast
    from vyper.builtin_functions.functions import Convert, Shift
    from vyper.semantics.types.value.numeric import Int128Definition, Uint256Definition

    def literal_product(call):
        amount = call.args[1]
        if not isinstance(amount, vy_ast.Call) or len(amount.args) != 2:
            return None
        product = amount.args[0]
        if (
            isinstance(product, vy_ast.BinOp)
            and isinstance(product.op, vy_ast.Mult)
            and isinstance(product.left, vy_ast.Name)
            and isinstance(product.right, vy_ast.Int)
        ):
            return product
        return None

    original = {
        (call.node_id, call.src): product
        for call in data.vyper_module.get_descendants(vy_ast.Call)
        if isinstance(call.func, vy_ast.Name)
        and call.func.id == "shift"
        and len(call.args) == 2
        and (product := literal_product(call)) is not None
    }
    if not original or not data.source_code.endswith("\n"):
        return None

    products = {}
    for call in data.vyper_module_folded.get_descendants(vy_ast.Call):
        raw = original.get((call.node_id, call.src))
        if raw is None or not isinstance(call.func._metadata.get("type"), Shift):
            continue
        amount = call.args[1]
        if (
            not isinstance(amount, vy_ast.Call)
            or not isinstance(amount.func._metadata.get("type"), Convert)
            or not isinstance(amount._metadata.get("type"), Int128Definition)
        ):
            continue
        product = literal_product(call)
        if (
            product is None
            or product.left.id != raw.left.id
            or product.right.value != raw.right.value
            or not all(
                isinstance(operand._metadata.get("type"), Uint256Definition)
                for operand in (product.left, product.right)
            )
        ):
            continue

        if _bounded_range_product_0215(call, product.left.id, product.right.value):
            products[call.src] = product.left.id

    if not products:
        return None
    return dict(
        source_sha256sum=hashlib.sha256(data.source_code[:-1].encode("utf-8")).hexdigest(),
        bounded_shift_products=products,
    )


def _bounded_range_product_0215(call, index: str, factor: int) -> bool:
    from vyper import ast as vy_ast
    from vyper.semantics.types.value.numeric import Uint256Definition

    loop = call.get_ancestor(vy_ast.For)
    while loop is not None and loop.target.id != index:
        loop = loop.get_ancestor(vy_ast.For)
    if loop is None or not isinstance(loop.target._metadata.get("type"), Uint256Definition):
        return False
    bounds = loop.iter
    if (
        not isinstance(bounds, vy_ast.Call)
        or not isinstance(bounds.func, vy_ast.Name)
        or bounds.func.id != "range"
        or len(bounds.args) != 1
        or not isinstance(bounds.args[0], vy_ast.Int)
    ):
        return False
    stop = bounds.args[0].value
    return stop > 0 and 0 <= factor < 2**256 and (stop - 1) * factor < 2**127


def _integer_constants(compiler_data):
    from vyper import ast as vy_ast
    from vyper.ast import folding

    # The compiler drops constant declarations from its own folded module.
    module = copy.deepcopy(compiler_data.vyper_module)
    folding.fold(module)
    constants = {}
    for node in module.get_children():
        if hasattr(node, "annotation") and isinstance(node.value, vy_ast.Int):
            # Vyper up to 0.3.1 keeps the constant(...) wrapper in the annotation.
            declared = node.annotation.get("args") or [node.annotation]
            constants[node.target.id] = {"type": declared[0].id, "value": node.value.value}
    return constants


def _loop_types(compiler_data):
    from vyper import ast as vy_ast

    loops = []
    for node in sorted(
        compiler_data.vyper_module_folded.get_descendants(vy_ast.For),
        key=lambda node: (node.lineno, node.col_offset),
    ):
        # Vyper up to 0.2.8 keeps analysis results outside _metadata.
        metadata = getattr(node.target, "_metadata", {})
        counter_type = str(metadata.get("type") or getattr(node.target, "_type", None))
        is_range = isinstance(node.iter, vy_ast.Call) and node.iter.get("func.id") == "range"
        loops.append(
            {
                "function": node.get_ancestor(vy_ast.FunctionDef).name,
                "counter": node.target.id,
                "type": counter_type if re.match(r"^u?int\d+$", counter_type) else None,
                "bounds": [
                    argument.value if isinstance(argument, vy_ast.Int) else None
                    for argument in (node.iter.args if is_range else ())
                ],
            }
        )
    return {
        "source_sha256sum": hashlib.sha256(compiler_data.source_code[:-1].encode("utf-8")).hexdigest(),
        "loops": loops,
        "integer_constants": _integer_constants(compiler_data),
    }


def _source_call_evidence(compiler_data, version: str) -> dict | None:
    from vyper import ast as vy_ast

    # These compilers read with universal newlines and append
    # exactly one newline. The caller verifies the resulting hash against the
    # normalized compiler view while retaining a separate raw-file identity.
    source = compiler_data.source_code
    if not source.endswith("\n"):
        return {}
    source = source[:-1]
    source_sha256sum = hashlib.sha256(source.encode("utf-8")).hexdigest()
    # The regular semantic phase folds constants, including array bounds.
    # Only export calls whose ID, full span and callee survive that transformation.
    original_calls = compiler_data.vyper_module.get_descendants(vy_ast.Call)
    external = {
        (node.node_id, node.src, node.func.attr)
        for node in original_calls
        if version == "0.3.10"
        and isinstance(node.func, vy_ast.Attribute)
        and not (isinstance(node.func.value, vy_ast.Name) and node.func.value.id == "self")
    }
    original_shifts = {
        (node.node_id, node.src): node
        for node in original_calls
        if isinstance(node.func, vy_ast.Name)
        and node.func.id == "shift"
        and not isinstance(node.args[1], vy_ast.Int)
    }
    divisions = _division_ids(compiler_data) if version == "0.3.10" else None
    self_interface_lines = _self_interface_lines_0310(compiler_data, source) if version == "0.3.10" else []
    if not external and not original_shifts and divisions is None and not self_interface_lines:
        return None
    typed_calls = compiler_data.vyper_module_folded.get_descendants(vy_ast.Call)
    typing = _ShiftTyping(version) if original_shifts else None
    evidence = dict(
        source_sha256sum=source_sha256sum,
        shift_amounts=_shift_amount_types(original_shifts, typed_calls, typing) if typing else {},
    )
    if divisions is not None:
        evidence.update(integer_divisions=divisions.integer, erased_divisions=divisions.erased)
    if external:
        evidence.update(_external_calls_0310(external, typed_calls))
    if self_interface_lines:
        evidence["self_interface_lines"] = self_interface_lines
    return evidence


def _external_calls_0310(
    original: set[tuple[int, str, str]], typed_calls: list[vy_ast.Call],
) -> dict:
    from vyper import ast as vy_ast
    from vyper.semantics.analysis.base import FunctionVisibility
    from vyper.semantics.types.function import ContractFunctionT, MemberFunctionT
    from vyper.semantics.types.subscriptable import DArrayT
    from vyper.semantics.types.user import InterfaceT

    calls = []
    member_calls = []
    for node in typed_calls:
        callee = node.func
        if (
            not isinstance(callee, vy_ast.Attribute)
            or (node.node_id, node.src, callee.attr) not in original
        ):
            continue
        function = callee._metadata.get("type")
        receiver = callee.value._metadata.get("type")
        if receiver is None and isinstance(callee.value, vy_ast.Subscript):
            # 0.3.10 can clear a subscript's final type after caching its
            # analysis. Bind a sole receiver only if it owns this exact function.
            candidates = callee.value._metadata.get("possible_types_from_node_True")
            if isinstance(candidates, list) and len(candidates) == 1:
                candidate = candidates[0]
                if (
                    isinstance(candidate, (InterfaceT, DArrayT))
                    and candidate.members.get(callee.attr) is function
                ):
                    receiver = candidate
        if (
            isinstance(receiver, DArrayT)
            and isinstance(function, MemberFunctionT)
            and function.name == callee.attr
            and callee.attr in {"append", "pop"}
        ):
            member_calls.append({"node_id": node.node_id, "src": node.src, "method": callee.attr})
        elif (
            isinstance(function, ContractFunctionT)
            and function.visibility is FunctionVisibility.EXTERNAL
            and isinstance(receiver, InterfaceT)
            and function.name == callee.attr
        ):
            calls.append(
                {
                    "node_id": node.node_id,
                    "src": node.src,
                    "method": callee.attr,
                    "interface": str(receiver),
                    "mutability": function.mutability.value,
                    "return_type": str(function.return_type)
                    if function.return_type is not None
                    else None,
                }
            )
    return dict(calls=calls, member_calls=member_calls)


@dataclass(frozen=True)
class _ShiftTypes:
    amount: str
    value: str
    folded_value: int | None
    constants: dict[str, int] | None


def _shift_amount_types(
    original: dict[tuple[int, str], vy_ast.Call], typed_calls: list[vy_ast.Call], typing: _ShiftTyping,
) -> dict[str, dict]:
    from vyper import ast as vy_ast

    types = {}
    for node in typed_calls:
        if (
            (node.node_id, node.src) not in original
            or not isinstance(node.func, vy_ast.Name)
            or node.func.id != "shift"
        ):
            continue
        value, amount = node.args
        value_type = str(value._metadata.get("type"))
        if value_type in {"int256", "uint256"} and typing.is_fixed(amount):
            folded_value = value.value if isinstance(value, vy_ast.Int) else None
            constants = _shift_folded_constants(original[node.node_id, node.src], node, folded_value)
            types[node.src] = asdict(
                _ShiftTypes(str(amount._metadata["type"]), value_type, folded_value, constants)
            )
    return types


def _shift_folded_constants(
    original: vy_ast.Call, typed: vy_ast.Call, folded_value: int | None,
) -> dict[str, int] | None:
    from vyper import ast as vy_ast

    if len(original.args) != len(typed.args):
        return None
    constants = {}
    operands = zip(original.args, typed.args)
    if folded_value is not None:
        next(operands)
    for before, after in operands:
        original_nodes = {
            (node.node_id, node.src): node
            for node in before.get_descendants((vy_ast.Int, vy_ast.Name), include_self=True)
        }
        for literal in after.get_descendants(vy_ast.Int, include_self=True):
            source = original_nodes.get((literal.node_id, literal.src))
            if isinstance(source, vy_ast.Name):
                constants[source.id] = literal.value
            elif not isinstance(source, vy_ast.Int) or source.value != literal.value:
                # The rewrite can carry a whole folded value or a named integer constant.
                return None
    return constants


class _ShiftTyping:
    def __init__(self, version: str) -> None:
        self.legacy = version == "0.3.7"
        self.integer_bases: tuple[type, ...]
        if self.legacy:
            from vyper.builtin_functions import functions
            from vyper.semantics.types.abstract import IntegerAbstractType
            from vyper.semantics.types.bases import ValueTypeDefinition

            self.integer_bases = (IntegerAbstractType, ValueTypeDefinition)
        else:
            from vyper.builtins import functions
            from vyper.semantics.types.primitives import IntegerT

            self.integer_bases = (IntegerT,)
        self.fixed_calls = (functions.Abs, functions.Convert, functions.Empty, functions.Len)
        self.common_calls = (
            functions.Max, functions.Min, functions.UnsafeAdd, functions.UnsafeDiv,
            functions.UnsafeMul, functions.UnsafeSub,
        )

    def is_fixed(self, node: vy_ast.VyperNode) -> bool:
        from vyper import ast as vy_ast

        integer_type = node._metadata.get("type")
        if not all(isinstance(integer_type, base) for base in self.integer_bases):
            return False
        if isinstance(node, vy_ast.Call):
            callee_type = node.func._metadata.get("type")
            # A common type chosen solely from literals can be contextual.
            if isinstance(callee_type, self.common_calls):
                return any(self.is_fixed(arg) for arg in node.args)
            return isinstance(callee_type, self.fixed_calls)
        if node.ast_type == "IfExp":
            return self.is_fixed(node.body) or self.is_fixed(node.orelse)
        if isinstance(node, vy_ast.UnaryOp):
            return self.is_fixed(node.operand)
        if isinstance(node, vy_ast.BinOp):
            return self.is_fixed(node.left) or (
                node.op.ast_type not in {"LShift", "RShift"} and self.is_fixed(node.right)
            )
        if self.legacy:
            # 0.3.7 derives these types from bindings without caching candidates.
            while isinstance(node, vy_ast.Subscript):
                node = node.value
            return isinstance(node, (vy_ast.Name, vy_ast.Attribute))
        return isinstance(node, (vy_ast.Name, vy_ast.Attribute, vy_ast.Subscript)) and (
            node._metadata.get("possible_types_from_node_False") == [integer_type]
        )


@dataclass(frozen=True)
class _DivisionIds:
    integer: list[int]
    erased: list[int]


class _DivisionFold:
    def __init__(self, module: vy_ast.Module, candidates: dict[int, str]) -> None:
        self.module = module
        self.candidates = candidates
        self.is_integer: dict[int, bool] = {}
        self.get_children = module.get_children
        self.get_descendants = module.get_descendants

    def replace_in_tree(self, old: vy_ast.VyperNode, new: vy_ast.VyperNode) -> None:
        from vyper import ast as vy_ast

        self.module.replace_in_tree(old, new)
        if (
            self.candidates.get(old.node_id) == old.src
            and isinstance(old, vy_ast.BinOp)
            and isinstance(old.op, vy_ast.Div)
            and isinstance(new, (vy_ast.Int, vy_ast.Decimal))
        ):
            self.is_integer[old.node_id] = isinstance(new, vy_ast.Int)


def _division_ids(compiler_data: CompilerData) -> _DivisionIds | None:
    from vyper import ast as vy_ast
    from vyper.semantics.types.primitives import IntegerT

    original = {
        node.node_id: node.src
        for node in compiler_data.vyper_module.get_descendants((vy_ast.BinOp, vy_ast.AugAssign))
        if isinstance(node.op, vy_ast.Div)
    }
    if not original:
        return None

    nodes = {
        node.node_id: node
        for node in compiler_data.vyper_module_folded.get_descendants()
        if original.get(node.node_id) == node.src
    }
    integer: set[int] = set()
    for node_id, node in nodes.items():
        if isinstance(node, vy_ast.Int):
            integer.add(node_id)
        elif isinstance(node, (vy_ast.BinOp, vy_ast.AugAssign)) and isinstance(node.op, vy_ast.Div):
            value = node.target if isinstance(node, vy_ast.AugAssign) else node
            if isinstance(value._metadata.get("type"), IntegerT):
                integer.add(node_id)
    missing = original.keys() - nodes.keys()
    if missing:
        # A constant declaration can be removed after its quotient already folded to an integer.
        fold = _DivisionFold(
            deepcopy(compiler_data.vyper_module), {node_id: original[node_id] for node_id in missing}
        )
        vy_ast.folding.fold(fold)
        integer.update(node_id for node_id, is_integer in fold.is_integer.items() if is_integer)
        missing -= fold.is_integer.keys()
    return _DivisionIds(sorted(integer), sorted(missing))


def _self_interface_lines_0310(data: CompilerData, source: str) -> list[int]:
    from vyper import ast as vy_ast

    module = data.vyper_module
    own_imports = module.get_children(vy_ast.Import, {"name": Path(data.contract_name).stem})
    if not own_imports:
        return []
    lines = source.split("\n")
    removable = []
    for imported in own_imports:
        alias = imported.alias
        binding = data.interface_codes[alias]
        if binding["type"] != "vyper" or binding["code"] != source:
            continue
        declarations = module.get_children(vy_ast.ImplementsDecl, {"annotation.id": alias})
        if not declarations:
            continue
        implemented = {entry.annotation.node_id for entry in declarations}
        references = {node.node_id for node in module.get_descendants(vy_ast.Name, {"id": alias})}
        if implemented != references:
            continue
        statements = [imported, *declarations]
        if all(
            node.lineno == node.end_lineno
            and lines[node.lineno - 1].partition("#")[0].rstrip() == node.node_source_code
            for node in statements
        ):
            removable.extend(node.lineno for node in statements)
    return sorted(removable)


def _run_explicit_compiler(command: list[str], timeout: float) -> dict[str, object]:
    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    signaled = process.returncode < 0
    return {
        "returncode": process.returncode,
        "failure_origin": (
            "compiler-internal" if signaled else "adapter" if process.returncode != 0 else None
        ),
        "completion_status": "signaled" if signaled else "completed",
        "stdout": process.stdout,
        "stderr": process.stderr,
    }


def _resolved_compiler(
    command: list[str], managed: bool, deadline: float, explicit_identity: tuple[str, ...]
) -> tuple[str, dict[str, object]]:
    if managed:
        version = importlib.metadata.version("vyper")
        executable = _managed_executable_identity("vyper")
        artifact = _compiler_artifact_identity()
    else:
        executable = _file_identity(_resolved_executable(command[0]))
        version = (
            explicit_identity[2]
            if explicit_identity[:2] == (executable["path"], executable["sha256"])
            else _explicit_compiler_version(command[0], deadline)
        )
        artifact = executable
    return version, {
        "version": version,
        "executable": executable,
        "artifact": artifact,
    }


def _explicit_compiler_version(executable: str, deadline: float) -> str:
    command = [executable, "--version"]
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(command, 0)
    process = subprocess.run(command, capture_output=True, text=True, timeout=remaining)
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip() or "version query failed")
    match = _VERSION_PATTERN.search(process.stdout)
    if match is None:
        raise RuntimeError("version query returned no version")
    return match.group(0)


def _resolved_executable(command: str) -> Path:
    resolved = shutil.which(command)
    if resolved is None:
        return Path(command).resolve(strict=True)
    return Path(resolved).resolve(strict=True)


def _managed_executable_identity(command: str) -> dict[str, str]:
    path = _resolved_executable(command)
    lines = path.read_bytes().splitlines(keepends=True)
    if lines and lines[0].startswith(b"#!"):
        lines[0] = b"#!python\n"
    return {
        "path": command,
        "sha256": hashlib.sha256(b"".join(lines)).hexdigest(),
    }


def _compiler_artifact_identity() -> dict[str, str]:
    distribution = importlib.metadata.distribution("vyper")
    artifact = _distribution_artifact(distribution)
    if artifact is None:
        raise RuntimeError("vyper distribution has no RECORD or METADATA artifact")
    return artifact


def _resolved_packages() -> list[dict[str, str | None]]:
    packages: dict[tuple[str, str, str | None, str], dict[str, str | None]] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        artifact = _distribution_artifact(distribution)
        if artifact is None:
            continue
        source = _canonical_json(distribution.read_text("direct_url.json"))
        identity = (name.lower(), distribution.version, source, artifact["sha256"])
        packages[identity] = {
            "name": name,
            "version": distribution.version,
            "source": source,
            "artifact_sha256": artifact["sha256"],
        }
    return [packages[identity] for identity in sorted(packages, key=repr)]


def _distribution_artifact(
    distribution: importlib.metadata.Distribution,
) -> dict[str, str] | None:
    files = distribution.files or ()
    for suffix in (".dist-info/RECORD", ".dist-info/METADATA"):
        entry = next((file for file in files if str(file).endswith(suffix)), None)
        if entry is None:
            continue
        path = Path(distribution.locate_file(entry)).resolve()
        if path.is_file():
            return _file_identity(path)
    return None


def _canonical_json(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return json.dumps(json.loads(value), sort_keys=True, separators=(",", ":"))
    except json.JSONDecodeError:
        return value


def _file_identity(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _compiler_coherence_error(version: str, raw_evidence: str) -> str | None:
    if not raw_evidence:
        return None
    try:
        evidence = json.loads(raw_evidence)
    except json.JSONDecodeError:
        return "compiler coherence evidence is malformed"
    if not isinstance(evidence, dict):
        return "compiler coherence evidence is malformed"
    declaration = evidence.get("declaration")
    versions = evidence.get("versions")
    if (
        not isinstance(declaration, str)
        or not isinstance(versions, list)
        or not all(isinstance(candidate, str) for candidate in versions)
    ):
        return "compiler coherence evidence is malformed"
    # Vyper release executables report versions such as
    # ``0.4.1+commit.8a93dd27`` while pragmas name the public ``0.4.1`` release.
    public_version = version.partition("+")[0]
    if public_version in {candidate.partition("+")[0] for candidate in versions}:
        return None
    return f"resolved project compiler {version} conflicts with source declaration {declaration}"


def _failure_payload(
    *,
    origin: str,
    completion_status: str,
    compiler_started: bool = False,
    error: str,
    **evidence: object,
) -> dict[str, object]:
    return {
        "state": "complete",
        "compiler_started": compiler_started,
        "failure_origin": origin,
        "completion_status": completion_status,
        "returncode": None,
        "error": error,
        **evidence,
    }


def _timeout_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _write_result(path: Path, result: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
