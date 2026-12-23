from __future__ import annotations

import json
import os
import re
from pathlib import Path

from src.build import report_assembly as native_assembly
from src.build.compiler_options import compiler_policy
from src.build.native import (
    build_key as native_build_key,
    clean_stale_builds as native_clean_stale_builds,
    join_flags as native_join_flags,
    ninja_escape as native_ninja_escape,
    resolve_program as native_resolve_program,
    run_text as native_run_text,
)
from src.build.report_vectorization import (
    collect_report_text,
    missed_loop_count,
    region_vector_reports,
    replace_summary_record,
    vectorized_loop_count,
)
from src.system.compilers import require_compiler


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = REPO_ROOT / "src" / "methods" / "cpp"
BUILD_ROOT = REPO_ROOT / ".build" / "cpp"
ASM_REPORT_ROOT = BUILD_ROOT / "asm_reports"

OPTIMIZED_PROFILE_FUNCTIONS = {
    ("float32", "p-nosmt"): {
        "gemm_cpp_optimized_f32_p_nosmt",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-smt"): {
        "gemm_cpp_optimized_f32_p_smt",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "e"): {
        "gemm_cpp_optimized_f32_e",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-nosmt_e_mixed"): {
        "gemm_cpp_optimized_f32_p_nosmt_e_mixed",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-smt_e_mixed"): {
        "gemm_cpp_optimized_f32_p_smt_e_mixed",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float64", "p-nosmt"): {
        "gemm_cpp_optimized_f64_p_nosmt",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-smt"): {
        "gemm_cpp_optimized_f64_p_smt",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "e"): {
        "gemm_cpp_optimized_f64_e",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-nosmt_e_mixed"): {
        "gemm_cpp_optimized_f64_p_nosmt_e_mixed",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-smt_e_mixed"): {
        "gemm_cpp_optimized_f64_p_smt_e_mixed",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
}
EXPERIMENTAL_PROFILE_FUNCTIONS = {
    profile: {
        function.replace("gemm_cpp_optimized", "gemm_cpp_experimental")
        for function in functions
    }
    for profile, functions in OPTIMIZED_PROFILE_FUNCTIONS.items()
}
for (dtype, _profile), functions in EXPERIMENTAL_PROFILE_FUNCTIONS.items():
    if dtype == "float64":
        functions.difference_update(
            {
                "run_f64_4x8",
                "pack_a_f64",
                "micro_f64_4x8",
                "scalar_tile_f64",
            }
        )
        functions.update(
            {
                "run_f64_6x8",
                "pack_a_f64_6",
                "micro_f64_6x8_gemm",
                "scalar_tile_f64_6",
            }
        )


def _naive_region_specs() -> tuple[dict[str, object], ...]:
    specs = []
    for dtype, symbol in (
        ("float32", "gemm_cpp_naive_f32"),
        ("float64", "gemm_cpp_naive_f64"),
    ):
        for role in ("entrypoint", "parallel_body", "effective_hot_loop"):
            specs.append(
                {
                    "method_kind": "naive",
                    "region_role": role,
                    "requested_symbol": symbol,
                    "source_symbol": "gemm_naive",
                    "source_name": "naive.cpp",
                    "dtype": dtype,
                    "profiles": ("n/a",),
                }
            )
    return tuple(specs)


def _profiled_region_specs(
    method_kind: str,
    source_name: str,
    profile_functions: dict[tuple[str, str], set[str]],
) -> tuple[dict[str, object], ...]:
    specs = []
    seen = set()
    for (dtype, profile), functions in sorted(profile_functions.items()):
        for function in sorted(functions):
            role = _region_role_for_function(function)
            container_symbol = _container_symbol_for_region(
                method_kind,
                source_name,
                dtype,
                role,
            )
            key = (role, function, dtype, profile)
            if key in seen:
                continue
            seen.add(key)
            spec = {
                "method_kind": method_kind,
                "region_role": role,
                "requested_symbol": function,
                "source_symbol": function,
                "source_name": source_name,
                "dtype": dtype,
                "profiles": (profile,),
            }
            if container_symbol:
                spec["container_symbol"] = container_symbol
            specs.append(spec)
    return tuple(specs)


def _region_role_for_function(function: str) -> str:
    if function.startswith(("gemm_cpp_optimized_", "gemm_cpp_experimental_")):
        return "entrypoint"
    if function.startswith("run_"):
        return "kernel"
    if function.startswith("pack_a"):
        return "pack_a"
    if function.startswith("pack_b"):
        return "pack_b"
    if function.startswith("micro_"):
        return "microkernel"
    if function.startswith("scalar_tile"):
        return "scalar_tile"
    return "effective_hot_loop"


def _container_symbol_for_region(
    method_kind: str,
    source_name: str,
    dtype: str,
    role: str,
) -> str:
    if role in {"pack_a", "pack_b", "microkernel", "scalar_tile"}:
        if dtype == "float32":
            return "run_f32_8x8"
        if dtype == "float64":
            if method_kind == "experimental" and source_name == "experimental.cpp":
                return "run_f64_6x8"
            return "run_f64_4x8"
    return ""


REGION_SPECS = (
    *_naive_region_specs(),
    *_profiled_region_specs(
        "optimized",
        "optimized.cpp",
        OPTIMIZED_PROFILE_FUNCTIONS,
    ),
    *_profiled_region_specs(
        "experimental",
        "experimental.cpp",
        EXPERIMENTAL_PROFILE_FUNCTIONS,
    ),
)


def _method_kind(build_name: str) -> str | None:
    if build_name.startswith("naive-"):
        return "naive"
    if build_name.startswith("optimized-"):
        return "optimized"
    if build_name.startswith("experimental-"):
        return "experimental"
    return None


def build_cpp_kernel(spec) -> Path:
    (
        source_paths,
        compiler,
        compiler_version,
        dependency_cflags,
        dependency_libs,
    ) = _resolve_build_inputs(spec)
    report_flags = compiler_policy(spec.compiler).vector_report_flags
    return _build_shared_library(
        source_paths=source_paths,
        build_name=spec.build_name,
        library_name=spec.library_name,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=tuple(spec.compile_flags),
        report_flags=tuple(report_flags),
        link_flags=tuple(spec.link_flags),
        dependency_cflags=tuple(dependency_cflags),
        dependency_libs=tuple(dependency_libs),
    )


def clean_stale_builds(specs) -> None:
    active_dirs = {_build_dir_for_spec(spec) for spec in specs}
    native_clean_stale_builds(BUILD_ROOT, active_dirs)


def _build_dir_for_spec(spec) -> Path:
    (
        source_paths,
        compiler,
        compiler_version,
        dependency_cflags,
        dependency_libs,
    ) = _resolve_build_inputs(spec)
    report_flags = compiler_policy(spec.compiler).vector_report_flags
    build_key = _build_key(
        source_paths=source_paths,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=(*tuple(spec.compile_flags), *tuple(report_flags)),
        link_flags=tuple(spec.link_flags),
        dependency_cflags=tuple(dependency_cflags),
        dependency_libs=tuple(dependency_libs),
    )
    return BUILD_ROOT / spec.build_name / build_key


def _resolve_build_inputs(spec):
    compiler_status = require_compiler(spec.compiler)
    if compiler_status.definition.language != "cpp":
        raise ValueError(
            f"Compiler `{spec.compiler}` targets "
            f"`{compiler_status.definition.language}`, "
            "but the C++ builder requires a C++ compiler."
        )

    source_paths = tuple(
        SOURCE_DIR / source_name for source_name in spec.source_names
    )
    dependency_cflags, dependency_libs = _dependency_flags(spec.dependency)

    return (
        source_paths,
        str(compiler_status.path),
        compiler_status.banner,
        dependency_cflags,
        dependency_libs,
    )


def _dependency_flags(dependency: str | None) -> tuple[list[str], list[str]]:
    if dependency is None:
        return [], []
    raise ValueError(f"Unsupported C++ dependency `{dependency}`.")


def _build_shared_library(
    *,
    source_paths: tuple[Path, ...],
    build_name: str,
    library_name: str,
    compiler: str,
    compiler_version: str,
    compile_flags: tuple[str, ...],
    report_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
) -> Path:
    ninja = _resolve_program("ninja")
    build_key = _build_key(
        source_paths=source_paths,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=(*compile_flags, *report_flags),
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
    )
    build_dir = BUILD_ROOT / build_name / build_key
    library_path = build_dir / library_name
    ninja_path = build_dir / "build.ninja"

    build_dir.mkdir(parents=True, exist_ok=True)
    ninja_text = _render_ninja(
        source_paths=source_paths,
        compiler=compiler,
        compile_flags=compile_flags,
        report_flags=report_flags,
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
        library_path=library_path,
    )
    if not ninja_path.exists() or ninja_path.read_text() != ninja_text:
        ninja_path.write_text(ninja_text)

    try:
        _run_text([ninja, "-C", str(build_dir), str(library_path)])
    except RuntimeError as exc:
        build_failure_details = _build_failure_details(build_dir)
        if build_failure_details:
            raise RuntimeError(f"{exc}\n\n{build_failure_details}") from exc
        raise
    vector_report_record = _write_vector_report_summary(
        source_paths=source_paths,
        build_name=build_name,
        library_path=library_path,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=compile_flags,
        report_flags=report_flags,
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
    )
    _write_assembly_report_summary(vector_report_record)
    return library_path


def _build_key(
    *,
    source_paths: tuple[Path, ...],
    compiler: str,
    compiler_version: str,
    compile_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
) -> str:
    return native_build_key(
        repo_root=REPO_ROOT,
        source_paths=source_paths,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=compile_flags,
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
    )


def _render_ninja(
    *,
    source_paths: tuple[Path, ...],
    compiler: str,
    compile_flags: tuple[str, ...],
    report_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
    library_path: Path,
) -> str:
    object_paths = [
        library_path.parent / f"{source_path.stem}.o" for source_path in source_paths
    ]
    lines = [
        f"cxx = {_ninja_escape(compiler)}",
        "cxxflags = "
        + _join_flags((*compile_flags, *report_flags, *dependency_cflags)),
        "ldflags = " + _join_flags((*link_flags, *dependency_libs)),
        "",
        "rule cxx",
        "  command = $cxx $cxxflags -c $in -o $out > $out.compile.stdout 2> $out.compile.stderr",
        "  description = CXX $out",
        "",
        "rule link",
        "  command = $cxx $in $ldflags -o $out > $out.link.stdout 2> $out.link.stderr",
        "  description = LINK $out",
        "",
    ]
    for source_path, object_path in zip(source_paths, object_paths, strict=True):
        lines.append(
            f"build {_ninja_escape(object_path)}: cxx {_ninja_escape(source_path)}"
        )
    lines.extend(
        [
            "",
            "build "
            + _ninja_escape(library_path)
            + ": link "
            + " ".join(_ninja_escape(object_path) for object_path in object_paths),
            "",
            "default " + _ninja_escape(library_path),
            "",
        ]
    )
    return "\n".join(lines)


def _write_vector_report_summary(
    *,
    source_paths: tuple[Path, ...],
    build_name: str,
    library_path: Path,
    compiler: str,
    compiler_version: str,
    compile_flags: tuple[str, ...],
    report_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
) -> dict[str, object]:
    build_dir = library_path.parent
    report_text = collect_report_text(build_dir)
    report_path = build_dir / "cpp_vector_report.txt"
    report_path.write_text(report_text)
    method_kind = _method_kind(build_name)
    region_specs = tuple(
        spec for spec in REGION_SPECS if spec.get("method_kind") == method_kind
    )

    record = {
        "build_name": build_name,
        "library_path": str(library_path.relative_to(REPO_ROOT)),
        "source": ", ".join(
            str(source_path.relative_to(REPO_ROOT)) for source_path in source_paths
        ),
        "compiler": Path(compiler).name,
        "compiler_path": compiler,
        "compiler_version": compiler_version,
        "compile_flags": " ".join(compile_flags),
        "report_flags": " ".join(report_flags),
        "link_flags": " ".join(link_flags),
        "dependency_cflags": " ".join(dependency_cflags),
        "dependency_libs": " ".join(dependency_libs),
        "vectorized_loop_count": vectorized_loop_count(report_text),
        "missed_loop_count": missed_loop_count(report_text),
        "report_path": str(report_path.relative_to(REPO_ROOT)),
    }
    record["region_reports"] = region_vector_reports(
        report_text,
        source_paths=source_paths,
        region_specs=region_specs,
        source_ranges=_source_ranges(source_paths),
    )

    replace_summary_record(
        summary_path=BUILD_ROOT / "vector_reports" / "summary.json",
        record=record,
    )
    return record


def inspect_cpp_assembly_records(
    vector_records: list[dict[str, object]],
    *,
    build_name: str | None = None,
    library_path: str | None = None,
    latest: bool = False,
) -> list[dict[str, object]]:
    return native_assembly.inspect_assembly_records(
        vector_records,
        repo_root=REPO_ROOT,
        asm_report_root=ASM_REPORT_ROOT,
        region_specs=REGION_SPECS,
        build_name=build_name,
        library_path=library_path,
        latest=latest,
    )


def write_cpp_assembly_summary(
    asm_records: list[dict[str, object]],
    *,
    replace_libraries: set[str] | None = None,
) -> Path:
    return native_assembly.write_assembly_summary(
        asm_records,
        asm_report_root=ASM_REPORT_ROOT,
        replace_libraries=replace_libraries,
    )


def _write_assembly_report_summary(vector_report_record: dict[str, object]) -> None:
    native_assembly.write_assembly_report_summary(
        vector_report_record,
        repo_root=REPO_ROOT,
        asm_report_root=ASM_REPORT_ROOT,
        region_specs=REGION_SPECS,
    )


def _source_ranges(source_paths: tuple[Path, ...]) -> dict[str, dict[str, tuple[int, int]]]:
    return {
        source_path.name: _cpp_function_ranges(source_path)
        for source_path in source_paths
        if source_path.exists()
    }


def _cpp_function_ranges(source_path: Path) -> dict[str, tuple[int, int]]:
    source_lines = source_path.read_text(errors="replace").splitlines()
    ranges: dict[str, tuple[int, int]] = {}
    header_lines: list[str] = []
    header_start: int | None = None
    current_name: str | None = None
    current_start: int | None = None
    brace_depth = 0

    for line_number, line in enumerate(source_lines, start=1):
        if current_name is not None:
            brace_depth += _brace_delta(line)
            if brace_depth <= 0 and current_start is not None:
                ranges[current_name] = (current_start, line_number)
                current_name = None
                current_start = None
                brace_depth = 0
            continue

        stripped = line.strip()
        if not stripped:
            header_lines = []
            header_start = None
            continue
        if header_start is None:
            header_start = line_number
        header_lines.append(line)
        if "{" not in line:
            if stripped.endswith(";"):
                header_lines = []
                header_start = None
            continue

        header_text = "\n".join(header_lines)
        function_name = _cpp_function_name_from_header(header_text)
        if function_name is None:
            header_lines = []
            header_start = None
            continue
        current_name = function_name
        current_start = header_start
        brace_depth = _brace_delta(line)
        if brace_depth <= 0:
            ranges[current_name] = (current_start, line_number)
            current_name = None
            current_start = None
            brace_depth = 0
        header_lines = []
        header_start = None

    return ranges


def _brace_delta(line: str) -> int:
    return line.count("{") - line.count("}")


def _cpp_function_name_from_header(header_text: str) -> str | None:
    before_body = header_text.split("{", maxsplit=1)[0]
    compact = " ".join(before_body.split())
    if "(" not in compact or compact.endswith(";"):
        return None
    match = re.search(
        r"(?:^|[\s*&>:])([A-Za-z_][A-Za-z0-9_:]*)\s*\([^;{}]*\)\s*(?:const\s*)?$",
        compact,
    )
    if not match:
        return None
    function_name = match.group(1).split("::")[-1]
    if function_name in {"if", "for", "while", "switch", "catch"}:
        return None
    return function_name


def _build_failure_details(build_dir: Path) -> str:
    link_detail_parts = _build_log_details(
        build_dir,
        ("*.link.stderr", "*.link.stdout"),
    )
    detail_parts = link_detail_parts or _build_log_details(
        build_dir,
        ("*.compile.stderr", "*.compile.stdout"),
    )
    if not detail_parts:
        return ""
    details = "\n\n".join(detail_parts)
    if len(details) > 4000:
        details = details[:4000] + "\n..."
    return details


def _build_log_details(build_dir: Path, patterns: tuple[str, ...]) -> list[str]:
    detail_parts = []
    for pattern in patterns:
        for report_path in sorted(build_dir.glob(pattern)):
            report_text = report_path.read_text(errors="replace").strip()
            if report_text:
                detail_parts.append(f"{report_path.name}:\n{report_text}")
    return detail_parts


def _resolve_program(name: str) -> str:
    return native_resolve_program(name)


def _run_text(command: list[str], *, required: bool = True) -> str:
    return native_run_text(command, required=required)


def _join_flags(flags: tuple[str, ...]) -> str:
    return native_join_flags(flags)


def _ninja_escape(value) -> str:
    return native_ninja_escape(value)
