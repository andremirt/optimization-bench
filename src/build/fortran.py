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
SOURCE_DIR = REPO_ROOT / "src" / "methods" / "fortran"
BUILD_ROOT = REPO_ROOT / ".build" / "fortran"
ASM_REPORT_ROOT = BUILD_ROOT / "asm_reports"

OPTIMIZED_PROFILE_SUBROUTINES = {
    ("float32", "p-nosmt"): {
        "gemm_optimized_f32_p_nosmt",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-smt"): {
        "gemm_optimized_f32_p_smt",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "e"): {
        "gemm_optimized_f32_e",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-nosmt_e_mixed"): {
        "gemm_optimized_f32_p_nosmt_e_mixed",
        "run_f32_8x8_dynamic",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-smt_e_mixed"): {
        "gemm_optimized_f32_p_smt_e_mixed",
        "run_f32_8x8_dynamic",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float64", "p-nosmt"): {
        "gemm_optimized_f64_p_nosmt",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-smt"): {
        "gemm_optimized_f64_p_smt",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "e"): {
        "gemm_optimized_f64_e",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-nosmt_e_mixed"): {
        "gemm_optimized_f64_p_nosmt_e_mixed",
        "run_f64_4x8_dynamic",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-smt_e_mixed"): {
        "gemm_optimized_f64_p_smt_e_mixed",
        "run_f64_4x8_dynamic",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
}

EXPERIMENTAL_PROFILE_SUBROUTINES = {
    (dtype, profile): {
        subroutine.replace("gemm_optimized_", "gemm_experimental_")
        for subroutine in subroutines
    }
    for (dtype, profile), subroutines in OPTIMIZED_PROFILE_SUBROUTINES.items()
}
EXPERIMENTAL_PROFILE_SUBROUTINES[("float64", "p-nosmt")] = {
    "gemm_experimental_f64_p_nosmt",
    "run_f64_4x8_u1",
    "pack_a_f64_4",
    "pack_b_f64",
    "micro_f64_4x8_u1",
    "scalar_tile_f64_4",
}

def _naive_region_specs() -> tuple[dict[str, object], ...]:
    specs = []
    for dtype, symbol in (
        ("float32", "gemm_naive_f32"),
        ("float64", "gemm_naive_f64"),
    ):
        for role in ("entrypoint", "parallel_body", "effective_hot_loop"):
            specs.append(
                {
                    "method_kind": "naive",
                    "region_role": role,
                    "requested_symbol": symbol,
                    "source_symbol": symbol,
                    "source_name": "naive.f90",
                    "dtype": dtype,
                    "profiles": ("n/a",),
                }
            )
    return tuple(specs)


def _profile_region_specs(
    method_kind: str,
    source_name: str,
    profile_subroutines: dict[tuple[str, str], set[str]],
) -> tuple[dict[str, object], ...]:
    specs = []
    seen = set()
    for (dtype, profile), subroutines in sorted(profile_subroutines.items()):
        for subroutine in sorted(subroutines):
            role = _region_role_for_subroutine(subroutine)
            key = (method_kind, role, subroutine, dtype, profile)
            if key in seen:
                continue
            seen.add(key)
            specs.append(
                {
                    "method_kind": method_kind,
                    "region_role": role,
                    "requested_symbol": subroutine,
                    "source_symbol": subroutine,
                    "source_name": source_name,
                    "dtype": dtype,
                    "profiles": (profile,),
                }
            )
    return tuple(specs)


def _region_role_for_subroutine(subroutine: str) -> str:
    if subroutine.startswith(("gemm_optimized_", "gemm_experimental_")):
        return "entrypoint"
    if subroutine.startswith("run_"):
        return "kernel"
    if subroutine.startswith("pack_a"):
        return "pack_a"
    if subroutine.startswith("pack_b"):
        return "pack_b"
    if subroutine.startswith("micro_"):
        return "microkernel"
    if subroutine.startswith("scalar_tile"):
        return "scalar_tile"
    return "effective_hot_loop"


REGION_SPECS = (
    *_naive_region_specs(),
    *_profile_region_specs("optimized", "optimized.f90", OPTIMIZED_PROFILE_SUBROUTINES),
    *_profile_region_specs(
        "experimental",
        "experimental.f90",
        EXPERIMENTAL_PROFILE_SUBROUTINES,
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


def build_openblas_gfortran() -> Path:
    from src.methods.fortran_composer import FORTRAN_KERNEL_SPECS

    return build_fortran_kernel(FORTRAN_KERNEL_SPECS["fortran_openblas"])


def build_mkl_gfortran() -> Path:
    from src.methods.fortran_composer import FORTRAN_KERNEL_SPECS

    return build_fortran_kernel(FORTRAN_KERNEL_SPECS["fortran_mkl"])


def build_fortran_kernel(spec) -> Path:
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
    if compiler_status.definition.language != "fortran":
        raise ValueError(
            f"Compiler `{spec.compiler}` targets "
            f"`{compiler_status.definition.language}`, "
            "but the Fortran builder requires a Fortran compiler."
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
    if dependency == "openblas":
        pkg_config = _resolve_program("pkg-config")
        cflags = _split_flags(
            _run_text([pkg_config, "--cflags", "openblas"], required=False)
        )
        libs = _split_flags(_run_text([pkg_config, "--libs", "openblas"]))
        return cflags, libs
    if dependency == "mkl":
        return _mkl_dynamic_flags()
    raise ValueError(f"Unsupported Fortran dependency `{dependency}`.")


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


def _mkl_dynamic_flags() -> tuple[list[str], list[str]]:
    mklroot = os.environ.get("MKLROOT")
    if not mklroot:
        raise RuntimeError(
            "MKLROOT is not set. Source Intel oneAPI setvars.sh or use the "
            "Intel target for the Docker image before selecting an Intel MKL method."
        )

    mklroot_path = Path(mklroot)
    include_dir = mklroot_path / "include"
    candidate_lib_dirs = (
        mklroot_path / "lib",
        mklroot_path / "lib" / "intel64",
    )
    lib_dirs = [lib_dir for lib_dir in candidate_lib_dirs if lib_dir.exists()]
    if not lib_dirs:
        raise RuntimeError(
            f"No MKL library directory found below MKLROOT `{mklroot_path}`."
        )

    cflags = [f"-I{include_dir}"] if include_dir.exists() else []
    libs = []
    for lib_dir in lib_dirs:
        libs.extend((f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"))
    libs.append("-lmkl_rt")
    return cflags, libs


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
        f"fc = {_ninja_escape(compiler)}",
        "fflags = "
        + _join_flags((*compile_flags, *report_flags, *dependency_cflags)),
        "ldflags = " + _join_flags((*link_flags, *dependency_libs)),
        "",
        "rule fc",
        "  command = $fc $fflags -c $in -o $out > $out.compile.stdout 2> $out.compile.stderr",
        "  description = FC $out",
        "",
        "rule link",
        "  command = $fc $in $ldflags -o $out > $out.link.stdout 2> $out.link.stderr",
        "  description = LINK $out",
        "",
    ]
    for source_path, object_path in zip(source_paths, object_paths, strict=True):
        lines.append(
            f"build {_ninja_escape(object_path)}: fc {_ninja_escape(source_path)}"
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
    report_path = build_dir / "fortran_vector_report.txt"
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


def inspect_fortran_assembly_records(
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


def write_fortran_assembly_summary(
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
        source_path.name: _fortran_subroutine_ranges(source_path)
        for source_path in source_paths
        if source_path.exists()
    }


def _fortran_subroutine_ranges(source_path: Path) -> dict[str, tuple[int, int]]:
    source_lines = source_path.read_text(errors="replace").splitlines()
    ranges: dict[str, tuple[int, int]] = {}
    current_name = None
    current_start = None
    for line_number, line in enumerate(source_lines, start=1):
        start_match = re.match(
            r"\s*subroutine\s+([a-z_][a-z\d_]*)\b",
            line,
            re.IGNORECASE,
        )
        if start_match:
            current_name = start_match.group(1).lower()
            current_start = line_number
            continue
        end_match = re.match(
            r"\s*end\s+subroutine(?:\s+([a-z_][a-z\d_]*))?\b",
            line,
            re.IGNORECASE,
        )
        if end_match and current_name is not None and current_start is not None:
            ranges[current_name] = (current_start, line_number)
            current_name = None
            current_start = None
    return ranges


def _resolve_program(name: str) -> str:
    return native_resolve_program(name)


def _run_text(command: list[str], *, required: bool = True) -> str:
    return native_run_text(command, required=required).strip()


def _format_command(command: list[str]) -> str:
    return " ".join(command)


def _split_flags(flags_text: str) -> list[str]:
    return flags_text.split() if flags_text else []


def _join_flags(flags: tuple[str, ...]) -> str:
    return native_join_flags(flags)


def _ninja_escape(value: os.PathLike[str] | str) -> str:
    return native_ninja_escape(value)
