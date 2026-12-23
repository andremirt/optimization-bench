from __future__ import annotations

import ctypes
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.build.compiler_options import native_build_flags, native_option_slug
from src.build.fortran import build_fortran_kernel
from src.methods.native_ctypes import (
    configure_profiled_signatures,
    configure_signatures,
    validate_inputs,
)
from src.system.compilers import compiler_definition
from src.system.cpu import discover_cpu_topology


_LOADED_MKL_THREADING_LAYER: str | None = None


@dataclass(frozen=True, slots=True)
class FortranKernelSpec:
    method_name: str
    build_name: str
    source_names: tuple[str, ...]
    compiler: str
    compile_flags: tuple[str, ...]
    link_flags: tuple[str, ...]
    dependency: str | None
    library_name: str
    symbol_prefix: str
    runtime_env: tuple[tuple[str, str], ...]


FORTRAN_KERNEL_SPECS = {
    "fortran_openblas": FortranKernelSpec(
        method_name="fortran_openblas",
        build_name="openblas-gfortran-16",
        source_names=("openblas.f90",),
        compiler="gfortran-16",
        compile_flags=("-O3", "-fPIC"),
        link_flags=("-shared",),
        dependency="openblas",
        library_name="libgemm_openblas_gfortran_16.so",
        symbol_prefix="gemm_openblas",
        runtime_env=(),
    ),
    "fortran_mkl": FortranKernelSpec(
        method_name="fortran_mkl",
        build_name="mkl-gfortran-16",
        source_names=("intel_mkl.f90",),
        compiler="gfortran-16",
        compile_flags=("-O3", "-fPIC"),
        link_flags=("-shared",),
        dependency="mkl",
        library_name="libgemm_mkl_gfortran_16.so",
        symbol_prefix="gemm_mkl",
        runtime_env=(("MKL_DYNAMIC", "FALSE"),),
    ),
}


def prepare_fortran_openblas(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    validate_inputs(a, b, c, "fortran_openblas")
    _fortran_kernel_library(FORTRAN_KERNEL_SPECS["fortran_openblas"])


def run_fortran_openblas(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    validate_inputs(a, b, c, "fortran_openblas")
    spec = FORTRAN_KERNEL_SPECS["fortran_openblas"]
    library = _fortran_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(
            m,
            k,
            n,
            a,
            b,
            c,
        )
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(
            m,
            k,
            n,
            a,
            b,
            c,
        )
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_openblas.")


def prepare_fortran_mkl(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_mkl")
    _mkl_library(_mkl_threading_layer_from_options(options))


def run_fortran_mkl(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _run_fortran_mkl(
        a,
        b,
        c,
        threading_layer=_mkl_threading_layer_from_options(options),
    )


def _run_fortran_mkl(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    threading_layer: str,
) -> None:
    validate_inputs(a, b, c, "fortran_mkl")
    library = _mkl_library(threading_layer)
    spec = _fortran_mkl_spec(threading_layer)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_mkl.")


def prepare_fortran_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_naive")
    _fortran_kernel_library(_fortran_naive_spec(options))


def run_fortran_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_naive")
    spec = _fortran_naive_spec(options)
    library = _fortran_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_naive.")


def prepare_fortran_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_optimized")
    _fortran_kernel_library(_fortran_optimized_spec(options))


def run_fortran_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_optimized")
    profile = _selected_fortran_optimized_profile()
    library = _fortran_kernel_library(_fortran_optimized_spec(options))
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"gemm_optimized_f32_{profile}")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"gemm_optimized_f64_{profile}")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_optimized.")


def prepare_fortran_experimental(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_experimental")
    _fortran_kernel_library(_fortran_experimental_spec(options))


def run_fortran_experimental(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "fortran_experimental")
    profile = _selected_fortran_optimized_profile()
    library = _fortran_kernel_library(_fortran_experimental_spec(options))
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"gemm_experimental_f32_{profile}")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"gemm_experimental_f64_{profile}")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_experimental.")


def _fortran_naive_spec(options: Mapping[str, str]) -> FortranKernelSpec:
    compiler = _fortran_compiler(options)
    flags = native_build_flags(compiler, options)
    option_slug = native_option_slug(options)
    return FortranKernelSpec(
        method_name="fortran_naive",
        build_name=f"naive-{compiler}-{option_slug}",
        source_names=("naive.f90",),
        compiler=compiler,
        compile_flags=flags.compile_flags,
        link_flags=flags.link_flags,
        dependency=None,
        library_name=f"libgemm_naive_{compiler.replace('-', '_')}_{option_slug}.so",
        symbol_prefix="gemm_naive",
        runtime_env=(),
    )


def _fortran_optimized_spec(options: Mapping[str, str]) -> FortranKernelSpec:
    compiler = _fortran_compiler(options)
    flags = native_build_flags(compiler, options)
    option_slug = native_option_slug(options)
    return FortranKernelSpec(
        method_name="fortran_optimized",
        build_name=f"optimized-{compiler}-{option_slug}",
        source_names=("optimized.f90",),
        compiler=compiler,
        compile_flags=flags.compile_flags,
        link_flags=flags.link_flags,
        dependency=None,
        library_name=(
            f"libgemm_optimized_{compiler.replace('-', '_')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_optimized",
        runtime_env=(),
    )


def _fortran_experimental_spec(options: Mapping[str, str]) -> FortranKernelSpec:
    compiler = _fortran_compiler(options)
    flags = native_build_flags(compiler, options)
    option_slug = native_option_slug(options)
    return FortranKernelSpec(
        method_name="fortran_experimental",
        build_name=f"experimental-{compiler}-{option_slug}",
        source_names=("experimental.f90",),
        compiler=compiler,
        compile_flags=flags.compile_flags,
        link_flags=flags.link_flags,
        dependency=None,
        library_name=(
            f"libgemm_experimental_{compiler.replace('-', '_')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_experimental",
        runtime_env=(),
    )


def _fortran_mkl_spec(threading_layer: str) -> FortranKernelSpec:
    normalized_threading_layer = threading_layer.upper()
    if normalized_threading_layer in {"GNU", "INTEL"}:
        return FORTRAN_KERNEL_SPECS["fortran_mkl"]
    raise ValueError(
        "Unsupported MKL threading layer "
        f"`{threading_layer}`. Expected `GNU` or `INTEL`."
    )


def _selected_fortran_optimized_profile() -> str:
    return _fortran_symbol_profile(_selected_affinity_profile())


def _fortran_symbol_profile(affinity_profile: str) -> str:
    return {
        "p-nosmt_only": "p_nosmt",
        "p-smt_only": "p_smt",
        "e_only": "e",
        "p-nosmt_e_mixed": "p_nosmt_e_mixed",
        "p-smt_e_mixed": "p_smt_e_mixed",
    }[affinity_profile]


def selected_affinity_profile_for_cpu_ids(cpu_ids: tuple[int, ...]) -> str:
    cpu_kind_by_id = _cpu_kind_by_id()
    selected_core_kinds = {
        cpu_kind_by_id[cpu_id]
        for cpu_id in cpu_ids
        if cpu_id in cpu_kind_by_id
    }
    sibling_sets = _cpu_sibling_sets_by_id()
    selected_cpu_ids = set(cpu_ids)
    p_smt_selected = any(
        len(selected_cpu_ids.intersection(sibling_set)) > 1
        for cpu_id, sibling_set in sibling_sets.items()
        if cpu_kind_by_id.get(cpu_id) == "P"
    )
    if selected_core_kinds == {"P"}:
        if p_smt_selected:
            return "p-smt_only"
        return "p-nosmt_only"
    if selected_core_kinds == {"E"}:
        return "e_only"
    if selected_core_kinds == {"P", "E"}:
        if p_smt_selected:
            return "p-smt_e_mixed"
        return "p-nosmt_e_mixed"
    return "p-nosmt_e_mixed"


def _selected_affinity_profile() -> str:
    if not hasattr(os, "sched_getaffinity"):
        return "p-nosmt_e_mixed"
    return selected_affinity_profile_for_cpu_ids(tuple(os.sched_getaffinity(0)))


@lru_cache(maxsize=1)
def _cpu_kind_by_id() -> dict[int, str]:
    discovered_cpu = discover_cpu_topology()
    return {
        cpu_entry["cpu_id"]: cpu_entry["core_kind"]
        for cpu_entry in discovered_cpu["topology"]
    }


@lru_cache(maxsize=1)
def _cpu_sibling_sets_by_id() -> dict[int, frozenset[int]]:
    discovered_cpu = discover_cpu_topology()
    return {
        cpu_entry["cpu_id"]: frozenset(cpu_entry["sibling_cpu_ids"])
        for cpu_entry in discovered_cpu["topology"]
    }


def _fortran_compiler(options: Mapping[str, str]) -> str:
    compiler = options.get("compiler", "gfortran-15")
    definition = compiler_definition(compiler)
    if definition.language != "fortran":
        raise ValueError(
            f"Compiler `{compiler}` targets `{definition.language}`, "
            "but a Fortran compiler is required."
        )
    return definition.identifier


@lru_cache(maxsize=None)
def _fortran_kernel_library(spec: FortranKernelSpec) -> ctypes.CDLL:
    library_path = build_fortran_kernel(spec)
    library = ctypes.CDLL(str(library_path))
    if spec.method_name in {"fortran_optimized", "fortran_experimental"}:
        configure_profiled_signatures(library, spec.symbol_prefix)
    else:
        configure_signatures(library, spec.symbol_prefix)
    return library


@lru_cache(maxsize=2)
def _mkl_library(threading_layer: str) -> ctypes.CDLL:
    normalized_threading_layer = threading_layer.upper()
    if normalized_threading_layer not in {"GNU", "INTEL"}:
        raise ValueError(
            "Unsupported MKL threading layer "
            f"`{threading_layer}`. Expected `GNU` or `INTEL`."
        )
    _set_mkl_threading_layer(normalized_threading_layer)
    return _fortran_kernel_library(_fortran_mkl_spec(normalized_threading_layer))


def fortran_mkl_runtime_env(options: Mapping[str, str]) -> dict[str, str]:
    return {
        "MKL_THREADING_LAYER": _mkl_threading_layer_from_options(options),
        "MKL_DYNAMIC": "FALSE",
    }


def _mkl_threading_layer_from_options(options: Mapping[str, str]) -> str:
    threading_layer = options.get("threading_layer", "GNU").upper()
    if threading_layer not in {"GNU", "INTEL"}:
        raise ValueError(
            "Unsupported MKL threading layer "
            f"`{threading_layer}`. Expected `GNU` or `INTEL`."
        )
    return threading_layer


def fortran_cleanup_specs(
    method_names: tuple[str, ...],
    method_base_names: Mapping[str, str] | None = None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None = None,
) -> tuple[FortranKernelSpec, ...]:
    specs = []
    for method_name in method_names:
        spec = _fortran_cleanup_spec(method_name, method_base_names, method_options)
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def _fortran_cleanup_spec(
    method_name: str,
    method_base_names: Mapping[str, str] | None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None,
) -> FortranKernelSpec | None:
    base_name = _method_base_name(method_name, method_base_names)
    options = _method_options(method_name, method_options)
    return _fortran_spec_from_base_name(base_name, options)


def _method_base_name(
    method_name: str,
    method_base_names: Mapping[str, str] | None,
) -> str:
    if method_base_names is None:
        return method_name
    return method_base_names.get(method_name, method_name)


def _method_options(
    method_name: str,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None,
) -> dict[str, str]:
    if method_options is None:
        return {}
    return dict(method_options.get(method_name, ()))


def _fortran_spec_from_base_name(
    base_name: str,
    options: Mapping[str, str],
) -> FortranKernelSpec | None:
    if base_name == "fortran_naive":
        return _fortran_naive_spec(options)
    if base_name == "fortran_optimized":
        return _fortran_optimized_spec(options)
    if base_name == "fortran_experimental":
        return _fortran_experimental_spec(options)
    if base_name == "fortran_mkl":
        threading_layer = _mkl_threading_layer_from_options(options)
        return _fortran_mkl_spec(threading_layer)
    return FORTRAN_KERNEL_SPECS.get(base_name)


def fortran_runtime_env(method_name: str) -> dict[str, str]:
    spec = FORTRAN_KERNEL_SPECS.get(method_name)
    return dict(spec.runtime_env) if spec is not None else {}


def _set_mkl_threading_layer(threading_layer: str) -> None:
    global _LOADED_MKL_THREADING_LAYER

    if (
        _LOADED_MKL_THREADING_LAYER is not None
        and _LOADED_MKL_THREADING_LAYER != threading_layer
    ):
        raise RuntimeError(
            "Intel MKL was already loaded with "
            f"MKL_THREADING_LAYER={_LOADED_MKL_THREADING_LAYER}. "
            "Run GNU OpenMP and Intel OpenMP MKL methods in separate benchmark "
            "worker processes."
        )
    existing_threading_layer = os.environ.get("MKL_THREADING_LAYER")
    if existing_threading_layer and existing_threading_layer.upper() != threading_layer:
        raise RuntimeError(
            "MKL_THREADING_LAYER is already set to "
            f"`{existing_threading_layer}`, but this method requires "
            f"`{threading_layer}`."
        )
    os.environ["MKL_THREADING_LAYER"] = threading_layer
    os.environ["MKL_DYNAMIC"] = "FALSE"
    _LOADED_MKL_THREADING_LAYER = threading_layer
