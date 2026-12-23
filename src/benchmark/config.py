from dataclasses import dataclass

from src.build.compiler_options import (
    SUPPORTED_NATIVE_CPU_TARGETS,
    SUPPORTED_NATIVE_OPTIMIZATION_LEVELS,
    SUPPORTED_NATIVE_TOGGLES,
)
from src.matrix.sizes import compute_matrix_sizes_mb
from src.system.compilers import compiler_definitions


SUPPORTED_DTYPES = ("float32", "float64")
SUPPORTED_MONITORING_PROFILES = ("minimal", "standard", "diagnostic")
SUPPORTED_AGGREGATION_MODES = ("best", "mean", "median")

SUPPORTED_FORTRAN_COMPILERS = tuple(
    definition.identifier
    for definition in compiler_definitions(language="fortran")
)
SUPPORTED_CPP_COMPILERS = tuple(
    definition.identifier
    for definition in compiler_definitions(language="cpp")
)

COMPILED_LANGUAGE_METADATA = {
    "fortran": {
        "display_name": "Fortran",
        "prefix": "fortran",
        "supported_methods": ("naive", "optimized", "experimental"),
        "supported_compilers": SUPPORTED_FORTRAN_COMPILERS,
    },
    "cpp": {
        "display_name": "C++",
        "prefix": "cpp",
        "supported_methods": ("naive", "optimized", "experimental"),
        "supported_compilers": SUPPORTED_CPP_COMPILERS,
    },
}

METHOD_VARIANTS = {
    "fortran_mkl_gnu_openmp": (
        "fortran_mkl",
        (("threading_layer", "GNU"),),
    ),
    "fortran_mkl_intel_openmp": (
        "fortran_mkl",
        (("threading_layer", "INTEL"),),
    ),
}


def build_compiled_fortran_method_name(
    *,
    compiler: str,
    optimization: str,
    cpu_target: str,
    fast_math: bool,
    loop_unroll: bool,
    debug: bool = False,
    method: str = "naive",
) -> str:
    return build_compiled_method_name(
        "fortran",
        compiler=compiler,
        optimization=optimization,
        cpu_target=cpu_target,
        fast_math=fast_math,
        loop_unroll=loop_unroll,
        debug=debug,
        method=method,
    )


def build_compiled_cpp_method_name(
    *,
    compiler: str,
    optimization: str,
    cpu_target: str,
    fast_math: bool,
    loop_unroll: bool,
    debug: bool = False,
    method: str = "naive",
) -> str:
    return build_compiled_method_name(
        "cpp",
        compiler=compiler,
        optimization=optimization,
        cpu_target=cpu_target,
        fast_math=fast_math,
        loop_unroll=loop_unroll,
        debug=debug,
        method=method,
    )


def build_compiled_method_name(
    language: str,
    *,
    compiler: str,
    optimization: str,
    cpu_target: str,
    fast_math: bool,
    loop_unroll: bool,
    debug: bool = False,
    method: str = "naive",
) -> str:
    metadata = _compiled_language_metadata(language)
    display_name = metadata["display_name"]
    prefix = metadata["prefix"]
    supported_methods = metadata["supported_methods"]
    if method not in supported_methods:
        expected = ", ".join(f"`{value}`" for value in supported_methods)
        raise ValueError(
            f"Unsupported compiled {display_name} method `{method}`. "
            f"Expected one of {expected}."
        )
    _validate_compiled_option(
        display_name,
        "compiler",
        compiler,
        metadata["supported_compilers"],
    )
    _validate_compiled_option(
        display_name,
        "optimization",
        optimization,
        SUPPORTED_NATIVE_OPTIMIZATION_LEVELS,
    )
    _validate_compiled_option(
        display_name,
        "cpu target",
        cpu_target,
        SUPPORTED_NATIVE_CPU_TARGETS,
    )
    tokens = [compiler, optimization, cpu_target]
    if fast_math:
        tokens.append("fast-math")
    if loop_unroll:
        tokens.append("loop-unroll")
    if debug:
        tokens.append("debug")
    return f"{prefix}_{method}[{','.join(tokens)}]"


@dataclass(frozen=True, slots=True)
class MatrixConfig:
    m: int
    k: int
    n: int
    dtype_name: str


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    execution_target: str
    cpu_thread_count: int
    cpu_affinity_name: str
    cpu_affinity_cpu_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MonitoringConfig:
    monitoring_profile: str
    warmup_repeats: int
    timed_repeats: int
    aggregation_mode: str
    warmup_m: int
    warmup_k: int
    warmup_n: int


@dataclass(frozen=True, slots=True)
class BenchmarkJob:
    m: int
    k: int
    n: int
    dtype_name: str
    execution_target: str
    cpu_thread_count: int
    cpu_affinity_name: str
    cpu_affinity_cpu_ids: tuple[int, ...]
    monitoring_profile: str
    warmup_repeats: int
    timed_repeats: int
    aggregation_mode: str
    warmup_m: int
    warmup_k: int
    warmup_n: int
    methods: tuple[str, ...]
    method_base_names: dict[str, str]
    method_options: dict[str, tuple[tuple[str, str], ...]]
    matrix_sizes_mb: dict[str, float]
    minimum_live_mb: float


def build_benchmark_job(
    matrix: MatrixConfig,
    execution: ExecutionConfig,
    monitoring: MonitoringConfig,
    methods: list[str],
) -> BenchmarkJob:
    m = matrix.m
    k = matrix.k
    n = matrix.n
    dtype_name = matrix.dtype_name
    execution_target = execution.execution_target
    cpu_thread_count = execution.cpu_thread_count
    cpu_affinity_name = execution.cpu_affinity_name
    cpu_affinity_cpu_ids = execution.cpu_affinity_cpu_ids
    monitoring_profile = monitoring.monitoring_profile
    warmup_repeats = monitoring.warmup_repeats
    timed_repeats = monitoring.timed_repeats
    aggregation_mode = monitoring.aggregation_mode
    warmup_m = monitoring.warmup_m
    warmup_k = monitoring.warmup_k
    warmup_n = monitoring.warmup_n

    if min(m, k, n) < 1:
        raise ValueError("Matrix dimensions must all be at least 1.")

    if dtype_name not in SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype `{dtype_name}`. Expected one of {SUPPORTED_DTYPES}."
        )

    if execution_target not in {"cpu", "gpu"}:
        raise ValueError(f"Unsupported execution target `{execution_target}`.")

    if execution_target == "gpu":
        raise ValueError("GPU execution is not implemented yet.")

    if cpu_thread_count < 1:
        raise ValueError("CPU thread count must be at least 1.")

    if not cpu_affinity_cpu_ids:
        raise ValueError("CPU affinity must include at least one logical CPU.")

    if cpu_thread_count > len(cpu_affinity_cpu_ids):
        raise ValueError(
            "CPU thread count cannot exceed the number of pinned logical CPUs."
        )

    if monitoring_profile not in SUPPORTED_MONITORING_PROFILES:
        raise ValueError(
            f"Unsupported monitoring profile `{monitoring_profile}`. "
            f"Expected one of {SUPPORTED_MONITORING_PROFILES}."
        )

    if warmup_repeats < 0:
        raise ValueError("Warmup repeats must be non-negative.")

    if timed_repeats < 1:
        raise ValueError("Timed repeats must be at least 1.")

    if aggregation_mode not in SUPPORTED_AGGREGATION_MODES:
        raise ValueError(
            f"Unsupported aggregation mode `{aggregation_mode}`. "
            f"Expected one of {SUPPORTED_AGGREGATION_MODES}."
        )

    if min(warmup_m, warmup_k, warmup_n) < 0:
        raise ValueError("Warmup dimensions must be 0 or positive.")

    method_names = tuple(methods)
    method_base_names = {}
    method_options = {}
    for method_name in method_names:
        base_name, options = _method_variant(method_name)
        method_base_names[method_name] = base_name
        method_options[method_name] = options
    matrix_sizes_mb = compute_matrix_sizes_mb(m, k, n, dtype_name)
    minimum_live_mb = (
        matrix_sizes_mb["A"] + matrix_sizes_mb["B"] + matrix_sizes_mb["C"]
    )

    return BenchmarkJob(
        m=m,
        k=k,
        n=n,
        dtype_name=dtype_name,
        execution_target=execution_target,
        cpu_thread_count=cpu_thread_count,
        cpu_affinity_name=cpu_affinity_name,
        cpu_affinity_cpu_ids=cpu_affinity_cpu_ids,
        monitoring_profile=monitoring_profile,
        warmup_repeats=warmup_repeats,
        timed_repeats=timed_repeats,
        aggregation_mode=aggregation_mode,
        warmup_m=warmup_m,
        warmup_k=warmup_k,
        warmup_n=warmup_n,
        methods=method_names,
        method_base_names=method_base_names,
        method_options=method_options,
        matrix_sizes_mb=matrix_sizes_mb,
        minimum_live_mb=minimum_live_mb,
    )


def _method_variant(method_name: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    if method_name in METHOD_VARIANTS:
        return METHOD_VARIANTS[method_name]
    for language, metadata in COMPILED_LANGUAGE_METADATA.items():
        prefix = metadata["prefix"]
        for method in metadata["supported_methods"]:
            if method_name.startswith(f"{prefix}_{method}[") and method_name.endswith(
                "]"
            ):
                return _compiled_method_variant(method_name, language, method)
    return method_name, ()


def _compiled_method_variant(
    method_name: str,
    language: str,
    method: str,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    metadata = _compiled_language_metadata(language)
    display_name = metadata["display_name"]
    prefix = metadata["prefix"]
    option_text = method_name.removeprefix(f"{prefix}_{method}[").removesuffix("]")
    tokens = tuple(token.strip() for token in option_text.split(",") if token.strip())
    if len(tokens) < 3:
        raise ValueError(
            f"compiled {display_name} method labels must include compiler, optimization, "
            "and CPU target options."
        )
    compiler, optimization, cpu_target, *option_tokens = tokens
    _validate_compiled_option(
        display_name,
        "compiler",
        compiler,
        metadata["supported_compilers"],
    )
    _validate_compiled_option(
        display_name,
        "optimization",
        optimization,
        SUPPORTED_NATIVE_OPTIMIZATION_LEVELS,
    )
    _validate_compiled_option(
        display_name,
        "cpu target",
        cpu_target,
        SUPPORTED_NATIVE_CPU_TARGETS,
    )
    toggle_tokens = []
    unknown_options = []
    for option_token in option_tokens:
        if option_token in SUPPORTED_NATIVE_TOGGLES:
            toggle_tokens.append(option_token)
        else:
            unknown_options.append(option_token)
    if unknown_options:
        raise ValueError(
            f"Unsupported compiled {display_name} option(s): "
            + ", ".join(f"`{option}`" for option in sorted(unknown_options))
            + "."
        )
    toggles = set(toggle_tokens)
    options = (
        ("compiler", compiler),
        ("optimization", optimization),
        ("cpu_target", cpu_target),
        ("fast_math", str("fast-math" in toggles)),
        ("loop_unroll", str("loop-unroll" in toggles)),
        ("debug", str("debug" in toggles)),
    )
    return (f"{prefix}_{method}", options)


def _compiled_language_metadata(language: str) -> dict[str, object]:
    try:
        return COMPILED_LANGUAGE_METADATA[language]
    except KeyError as exc:
        raise ValueError(f"Unsupported compiled native language `{language}`.") from exc


def _validate_compiled_option(
    display_name: str,
    option_name: str,
    value: str,
    supported_values: tuple[str, ...],
) -> None:
    if value not in supported_values:
        raise ValueError(
            f"Unsupported compiled {display_name} {option_name} `{value}`. "
            f"Expected one of {supported_values}."
        )
