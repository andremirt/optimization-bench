from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from src.system.compilers import compiler_definition, host_architecture
from src.system.runtimes import OpenMPRuntimeStatus, require_openmp_runtime


SUPPORTED_NATIVE_OPTIMIZATION_LEVELS = ("O0", "O2", "O3")
SUPPORTED_NATIVE_CPU_TARGETS = ("none", "portable", "native")
SUPPORTED_NATIVE_TOGGLES = ("fast-math", "loop-unroll", "debug")


@dataclass(frozen=True, slots=True)
class CompilerPolicy:
    language: str
    language_flags: tuple[str, ...]
    openmp_runtime: str
    openmp_compile_flags: tuple[str, ...]
    openmp_link_flags: tuple[str, ...]
    portable_flags: tuple[str, ...]
    native_flags: tuple[str, ...]
    fast_math_flags: tuple[str, ...]
    loop_unroll_flags: tuple[str, ...]
    debug_flags: tuple[str, ...]
    vector_report_flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NativeBuildFlags:
    compile_flags: tuple[str, ...]
    link_flags: tuple[str, ...]


_GNU_FORTRAN = CompilerPolicy(
    language="fortran",
    language_flags=(),
    openmp_runtime="gnu_openmp",
    openmp_compile_flags=("-fopenmp",),
    openmp_link_flags=("-fopenmp",),
    portable_flags=("-mtune=generic",),
    native_flags=("-march=native",),
    fast_math_flags=("-ffast-math",),
    loop_unroll_flags=("-funroll-loops",),
    debug_flags=("-g", "-fno-omit-frame-pointer"),
    vector_report_flags=(
        "-fopt-info-vec-optimized",
        "-fopt-info-vec-missed",
    ),
)

_GNU_CPP = replace(
    _GNU_FORTRAN,
    language="cpp",
    language_flags=("-std=c++20",),
)

_LLVM_FORTRAN = replace(
    _GNU_FORTRAN,
    openmp_runtime="llvm_openmp",
    loop_unroll_flags=("-mllvm", "-unroll-threshold=512"),
    debug_flags=("-g",),
    vector_report_flags=(
        "-Rpass=loop-vectorize",
        "-Rpass-missed=loop-vectorize",
        "-Rpass-analysis=loop-vectorize",
    ),
)

_LLVM_CPP = replace(
    _LLVM_FORTRAN,
    language="cpp",
    language_flags=("-std=c++20",),
    openmp_compile_flags=("-fopenmp=libomp",),
    openmp_link_flags=("-fopenmp=libomp",),
    debug_flags=("-g", "-fno-omit-frame-pointer"),
)

_INTEL_FORTRAN = replace(
    _GNU_FORTRAN,
    openmp_runtime="intel_openmp",
    openmp_compile_flags=("-qopenmp",),
    openmp_link_flags=("-qopenmp",),
    portable_flags=(),
    native_flags=("-xHost",),
    fast_math_flags=("-fp-model=fast=2",),
    vector_report_flags=(
        "-qopt-report=5",
        "-qopt-report-phase=vec",
    ),
)

_INTEL_CPP = replace(
    _INTEL_FORTRAN,
    language="cpp",
    language_flags=("-std=c++20",),
)

_POLICIES = {
    ("gnu_cpp", "x86_64"): _GNU_CPP,
    ("gnu_fortran", "x86_64"): _GNU_FORTRAN,
    ("llvm_cpp", "x86_64"): _LLVM_CPP,
    ("llvm_fortran", "x86_64"): _LLVM_FORTRAN,
    ("intel_cpp", "x86_64"): _INTEL_CPP,
    ("intel_fortran", "x86_64"): _INTEL_FORTRAN,
}


def compiler_policy(compiler_id: str) -> CompilerPolicy:
    definition = compiler_definition(compiler_id)
    architecture = host_architecture()

    if architecture not in definition.host_architectures:
        raise ValueError(
            f"Compiler `{compiler_id}` does not declare support for "
            f"host architecture `{architecture}`."
        )

    try:
        policy = _POLICIES[(definition.build_policy, architecture)]
    except KeyError:
        raise ValueError(
            f"No build policy `{definition.build_policy}` is defined "
            f"for host architecture `{architecture}`."
        ) from None

    if policy.language != definition.language:
        raise ValueError(
            f"Build policy `{definition.build_policy}` targets "
            f"`{policy.language}`, but compiler `{compiler_id}` targets "
            f"`{definition.language}`."
        )

    return policy


def native_build_flags(
    compiler_id: str,
    options: Mapping[str, str],
    *,
    openmp: bool = True,
) -> NativeBuildFlags:
    policy = compiler_policy(compiler_id)
    optimization, cpu_target = _validated_native_options(options)

    compile_flags = [
        *policy.language_flags,
        f"-{optimization}",
        "-fPIC",
    ]
    link_flags = ["-shared"]

    if cpu_target == "portable":
        compile_flags.extend(policy.portable_flags)
    elif cpu_target == "native":
        compile_flags.extend(policy.native_flags)

    if enabled_option(options, "fast_math"):
        compile_flags.extend(policy.fast_math_flags)
    if enabled_option(options, "loop_unroll"):
        compile_flags.extend(policy.loop_unroll_flags)
    if enabled_option(options, "debug"):
        compile_flags.extend(policy.debug_flags)

    if openmp:
        runtime = require_openmp_runtime(policy.openmp_runtime)

        if policy.openmp_runtime == "llvm_openmp":
            include_flags, library_flags = _llvm_openmp_search_flags(
                runtime,
                language=policy.language,
            )
            compile_flags.extend(include_flags)
            link_flags.extend(library_flags)

        compile_flags.extend(policy.openmp_compile_flags)
        link_flags.extend(policy.openmp_link_flags)

    return NativeBuildFlags(
        compile_flags=tuple(compile_flags),
        link_flags=tuple(link_flags),
    )


def enabled_option(options: Mapping[str, str], name: str) -> bool:
    value = options.get(name, "False").strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(
            f"Option `{name}` must be `True` or `False`; "
            f"received `{options[name]}`."
        )
    return value == "true"


def native_option_slug(options: Mapping[str, str]) -> str:
    optimization, cpu_target = _validated_native_options(options)
    parts = [optimization.lower(), cpu_target]

    if enabled_option(options, "fast_math"):
        parts.append("fastmath")
    if enabled_option(options, "loop_unroll"):
        parts.append("unroll")
    if enabled_option(options, "debug"):
        parts.append("debug")

    return "-".join(parts)


def _validated_native_options(
    options: Mapping[str, str],
) -> tuple[str, str]:
    optimization = options.get("optimization", "O3").strip().upper()
    if optimization not in SUPPORTED_NATIVE_OPTIMIZATION_LEVELS:
        raise ValueError(
            f"Unsupported native optimization level `{optimization}`. "
            f"Expected one of {SUPPORTED_NATIVE_OPTIMIZATION_LEVELS}."
        )

    cpu_target = options.get("cpu_target", "portable").strip().lower()
    if cpu_target not in SUPPORTED_NATIVE_CPU_TARGETS:
        raise ValueError(
            f"Unsupported native CPU target `{cpu_target}`. "
            f"Expected one of {SUPPORTED_NATIVE_CPU_TARGETS}."
        )

    return optimization, cpu_target


def _llvm_openmp_search_flags(
    runtime: OpenMPRuntimeStatus,
    *,
    language: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if (
        runtime.library is None
        or runtime.include_dir is None
        or runtime.library_dir is None
    ):
        raise RuntimeError(
            "LLVM OpenMP discovery did not provide its header and library paths."
        )

    # Only the selected OpenMP header directory is exposed to Clang.
    # Flang obtains its compiler-specific omp_lib module from its installation.
    include_flags = (
        ("-I", str(runtime.include_dir))
        if language == "cpp"
        else ()
    )

    library_flags = ["-L", str(runtime.library_dir)]

    # The loader requests the ELF SONAME, which may be libomp.so.5 rather
    # than the unversioned linker name exposed in the controlled prefix.
    runtime_directories = tuple(
        dict.fromkeys(
            (runtime.library_dir, Path(runtime.library).parent)
        )
    )
    for directory in runtime_directories:
        library_flags.append(f"-Wl,-rpath,{directory}")

    return include_flags, tuple(library_flags)