import marimo

__generated_with = "0.23.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import importlib
    import math
    import marimo as mo
    import multiprocessing as mp
    import os
    import pandas as pd
    import plotly.graph_objects as go
    from pathlib import Path
    from time import perf_counter

    from src.benchmark import config as benchmark_config
    benchmark_config = importlib.reload(benchmark_config)
    from src.benchmark import metrics as benchmark_metrics
    benchmark_metrics = importlib.reload(benchmark_metrics)
    from src.build import report_assembly as build_report_assembly
    build_report_assembly = importlib.reload(build_report_assembly)
    from src.build import report_selector as build_report_selector
    build_report_selector = importlib.reload(build_report_selector)

    from src.benchmark.config import (
        ExecutionConfig,
        MatrixConfig,
        MonitoringConfig,
        SUPPORTED_AGGREGATION_MODES,
        SUPPORTED_DTYPES,
        build_benchmark_job,
        build_compiled_cpp_method_name,
        build_compiled_fortran_method_name,
    )
    from src.benchmark.metrics import (
        compute_arithmetic_intensity_flops_per_byte,
        compute_vector_compute_efficiency_percent,
    )
    from src.benchmark.worker import benchmark_worker
    from src.build.compiler_options import compiler_policy
    from src.methods.fortran_composer import selected_affinity_profile_for_cpu_ids
    from src.monitors.cpu_frequency import read_selected_cpu_frequency_summary
    from src.monitors.perf import read_perf_status
    from src.system.compilers import discover_compilers
    from src.system.cpu import (
        compute_theoretical_flops_per_cycle,
        compute_theoretical_flops_per_cycle_per_core,
        compute_theoretical_peak_summary,
        discover_cpu_cache_topology,
        discover_cpu_topology,
        format_cpu_id_list,
        parse_cpu_affinity_spec,
    )
    from src.system.gpu import discover_gpus
    from src.system.libraries import discover_available_libraries
    from src.system.memory import discover_memory
    from src.system.runtimes import discover_openmp_runtimes

    format_assembly_report_dataframe = (
        build_report_assembly.format_assembly_report_dataframe
    )
    native_option_slug = build_report_selector.native_option_slug
    matching_vector_report_rows = build_report_selector.matching_vector_report_rows

    SUPPORTED_NATIVE_CPU_TARGETS = benchmark_config.SUPPORTED_NATIVE_CPU_TARGETS
    SUPPORTED_NATIVE_OPTIMIZATION_LEVELS = (
        benchmark_config.SUPPORTED_NATIVE_OPTIMIZATION_LEVELS
    )

    compiler_statuses = discover_compilers(
        (
            *benchmark_config.SUPPORTED_CPP_COMPILERS,
            *benchmark_config.SUPPORTED_FORTRAN_COMPILERS,
        )
    )
    _openmp_runtimes = discover_openmp_runtimes()
    _available_libraries = discover_available_libraries()

    compiler_unavailability = {}
    for _compiler_id, _status in compiler_statuses.items():
        if not _status.available:
            compiler_unavailability[_compiler_id] = _status.reason
        else:
            _runtime_id = compiler_policy(_compiler_id).openmp_runtime
            _runtime = _openmp_runtimes[_runtime_id]
            compiler_unavailability[_compiler_id] = (
                ""
                if _runtime.available
                else f"{_runtime_id}: {_runtime.reason}"
            )

    # The BLAS wrappers do not themselves require GNU OpenMP.
    # Their selected math backend determines the runtime requirement.
    _wrapper_available = compiler_statuses["gfortran-16"].available
    math_library_availability = {
        "fortran_openblas": (
            _wrapper_available
            and _available_libraries["openblas"]
            and _openmp_runtimes["gnu_openmp"].available
        ),
        "fortran_mkl_gnu_openmp": (
            _wrapper_available
            and _available_libraries["mkl"]
            and _openmp_runtimes["gnu_openmp"].available
        ),
        "fortran_mkl_intel_openmp": (
            _wrapper_available
            and _available_libraries["mkl"]
            and _openmp_runtimes["intel_openmp"].available
        ),
    }

    from src.build import fortran as fortran_build_module
    fortran_build_module = importlib.reload(fortran_build_module)
    from src.build import cpp as cpp_build_module
    cpp_build_module = importlib.reload(cpp_build_module)

    def format_fortran_compiler_name(compiler):
        if compiler.startswith(("gfortran-", "flang-")):
            return compiler.replace("-", "")
        if compiler == "ifx":
            _version = compiler_statuses["ifx"].version
            if _version:
                return f"ifx{_version}"
        return compiler.replace("-", "")

    def format_cpp_compiler_name(compiler):
        if compiler.startswith("g++-"):
            return compiler.replace("++-", "xx")
        if compiler.startswith("clang++-"):
            return compiler.replace("++-", "")
        if compiler == "icpx":
            _version = compiler_statuses["icpx"].version
            if _version:
                return f"icpx{_version}"
        return compiler.replace("++", "xx").replace("-", "")

    def format_method_display_name(method_name):
        for compiled_method in ("naive", "optimized", "experimental"):
            prefix = f"fortran_{compiled_method}["
            if method_name.startswith(prefix) and method_name.endswith("]"):
                option_text = method_name.removeprefix(prefix).removesuffix("]")
                compiler = option_text.split(",", maxsplit=1)[0].strip()
                return f"{format_fortran_compiler_name(compiler)}_{compiled_method}"
        for compiled_method in ("naive", "optimized", "experimental"):
            prefix = f"cpp_{compiled_method}["
            if method_name.startswith(prefix) and method_name.endswith("]"):
                option_text = method_name.removeprefix(prefix).removesuffix("]")
                compiler = option_text.split(",", maxsplit=1)[0].strip()
                return f"{format_cpp_compiler_name(compiler)}_cpp_{compiled_method}"
        return method_name

    return (
        ExecutionConfig,
        MatrixConfig,
        MonitoringConfig,
        SUPPORTED_AGGREGATION_MODES,
        SUPPORTED_DTYPES,
        SUPPORTED_NATIVE_CPU_TARGETS,
        SUPPORTED_NATIVE_OPTIMIZATION_LEVELS,
        benchmark_worker,
        build_benchmark_job,
        build_compiled_cpp_method_name,
        build_compiled_fortran_method_name,
        compiler_statuses,
        compiler_unavailability,
        compute_arithmetic_intensity_flops_per_byte,
        compute_theoretical_flops_per_cycle,
        compute_theoretical_flops_per_cycle_per_core,
        compute_theoretical_peak_summary,
        compute_vector_compute_efficiency_percent,
        discover_cpu_cache_topology,
        discover_cpu_topology,
        discover_gpus,
        discover_memory,
        format_assembly_report_dataframe,
        format_cpu_id_list,
        format_method_display_name,
        go,
        matching_vector_report_rows,
        math,
        math_library_availability,
        mo,
        mp,
        native_option_slug,
        os,
        parse_cpu_affinity_spec,
        Path,
        pd,
        perf_counter,
        read_perf_status,
        read_selected_cpu_frequency_summary,
        selected_affinity_profile_for_cpu_ids,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # System Analysis
    """)
    return


@app.cell(hide_code=True)
def _(
    discover_cpu_cache_topology,
    discover_cpu_topology,
    discover_gpus,
    discover_memory,
):
    discovered_system = {
        **discover_memory(),
        "cpu": discover_cpu_topology(),
        "cpu_cache_topology": discover_cpu_cache_topology(),
        "gpus": discover_gpus(),
    }
    return (discovered_system,)


@app.cell(hide_code=True)
def _(
    compute_theoretical_peak_summary,
    discovered_system,
    format_cpu_id_list,
    mo,
    pd,
):
    discovered_cpu = discovered_system["cpu"]
    discovered_cpu_cache_topology = discovered_system["cpu_cache_topology"]
    discovered_gpus = discovered_system["gpus"]
    system_memory_view = mo.accordion(
        {
            "CPU RAM Memory Information": "\n".join(
                [
                    f'- total RAM: `{discovered_system["ram_total_gib"]:.2f} GiB`',
                    f'- available RAM: `{discovered_system["ram_available_gib"]:.2f} GiB`',
                    f'- used RAM: `{discovered_system["ram_used_gib"]:.2f} GiB`',
                    f'- used memory percent: `{discovered_system["ram_percent"]:.1f}%`',
                    f'- total swap: `{discovered_system["swap_total_gib"]:.2f} GiB`',
                    f'- used swap: `{discovered_system["swap_used_gib"]:.2f} GiB`',
                ]
            )
        }
    )
    register_info = discovered_cpu["register_info"]
    core_kind_summary = discovered_cpu["core_kind_summary"]
    p_core_base_mhz = core_kind_summary.get("P", {}).get("base_mhz")
    p_core_max_mhz = core_kind_summary.get("P", {}).get("max_mhz")
    e_core_base_mhz = core_kind_summary.get("E", {}).get("base_mhz")
    e_core_max_mhz = core_kind_summary.get("E", {}).get("max_mhz")
    standard_core_base_mhz = core_kind_summary.get("standard", {}).get("base_mhz")
    standard_core_max_mhz = core_kind_summary.get("standard", {}).get("max_mhz")
    available_cpu_peak_fp32 = compute_theoretical_peak_summary(
        discovered_cpu,
        "float32",
        cpu_ids=discovered_cpu["affinity_presets"]["all"]["cpu_ids"],
        cpu_thread_count=None,
    )
    available_cpu_peak_fp64 = compute_theoretical_peak_summary(
        discovered_cpu,
        "float64",
        cpu_ids=discovered_cpu["affinity_presets"]["all"]["cpu_ids"],
        cpu_thread_count=None,
    )

    cpu_topology_peak_max_mhz = max(
        (
            cpu_topology_entry["max_mhz"]
            for cpu_topology_entry in discovered_cpu["topology"]
            if cpu_topology_entry["max_mhz"] is not None
        ),
        default=None,
    )
    cpu_physical_core_rows = {}
    for cpu_topology_entry in discovered_cpu["topology"]:
        cpu_physical_core_key = (
            cpu_topology_entry["socket_id"],
            cpu_topology_entry["core_id"],
        )
        if cpu_physical_core_key in cpu_physical_core_rows:
            continue
        cpu_physical_core_rows[cpu_physical_core_key] = {
            "socket_id": cpu_topology_entry["socket_id"],
            "core_id": cpu_topology_entry["core_id"],
            "core_kind": cpu_topology_entry["core_kind"],
            "online": cpu_topology_entry["online"],
            "sibling_count": cpu_topology_entry["sibling_count"],
            "sibling_cpu_ids": tuple(sorted(cpu_topology_entry["sibling_cpu_ids"])),
            "allowed_sibling_cpu_ids": tuple(
                sorted(cpu_topology_entry["allowed_sibling_cpu_ids"])
            ),
            "base_mhz": cpu_topology_entry["base_mhz"],
            "all_turbo_mhz": cpu_topology_entry["max_mhz"],
            "max_turbo_eligible": (
                cpu_topology_peak_max_mhz is not None
                and cpu_topology_entry["max_mhz"] == cpu_topology_peak_max_mhz
            ),
        }

    cpu_topology_groups = {}
    for cpu_physical_core_row in cpu_physical_core_rows.values():
        cpu_topology_group_key = (
            cpu_physical_core_row["core_kind"],
            cpu_physical_core_row["base_mhz"],
            cpu_physical_core_row["all_turbo_mhz"],
            cpu_physical_core_row["sibling_count"],
            cpu_physical_core_row["max_turbo_eligible"],
        )
        cpu_topology_group = cpu_topology_groups.setdefault(
            cpu_topology_group_key,
            {
                "core_kind": cpu_physical_core_row["core_kind"],
                "physical_core_count": 0,
                "logical_cpu_ids": [],
                "available_logical_cpu_ids": [],
                "base_mhz": cpu_physical_core_row["base_mhz"],
                "all_turbo_mhz": cpu_physical_core_row["all_turbo_mhz"],
                "threads_per_core": cpu_physical_core_row["sibling_count"],
                "max_turbo_eligible": (
                    "yes" if cpu_physical_core_row["max_turbo_eligible"] else "no"
                ),
            },
        )
        cpu_topology_group["physical_core_count"] += 1
        cpu_topology_group["logical_cpu_ids"].extend(
            cpu_physical_core_row["sibling_cpu_ids"]
        )
        cpu_topology_group["available_logical_cpu_ids"].extend(
            cpu_physical_core_row["allowed_sibling_cpu_ids"]
        )

    cpu_topology_rows = []
    for cpu_topology_group in sorted(
        cpu_topology_groups.values(),
        key=lambda row: (
            row["core_kind"],
            -(row["all_turbo_mhz"] or 0.0),
            -(row["base_mhz"] or 0.0),
        ),
    ):
        cpu_topology_rows.append(
            {
                "core_kind": cpu_topology_group["core_kind"],
                "physical_core_count": cpu_topology_group["physical_core_count"],
                "logical_cpu_ids": format_cpu_id_list(
                    tuple(sorted(cpu_topology_group["logical_cpu_ids"]))
                ),
                "available_logical_cpu_ids": format_cpu_id_list(
                    tuple(sorted(cpu_topology_group["available_logical_cpu_ids"]))
                ),
                "threads_per_core": cpu_topology_group["threads_per_core"],
                "base_mhz": cpu_topology_group["base_mhz"],
                "all_turbo_mhz": cpu_topology_group["all_turbo_mhz"],
                "max_turbo_eligible": cpu_topology_group["max_turbo_eligible"],
            }
        )

    cpu_topology_df = pd.DataFrame(cpu_topology_rows)
    if cpu_topology_df.empty:
        cpu_topology_markdown = "No CPU topology information available."
    else:
        cpu_topology_markdown = cpu_topology_df.to_markdown(index=False)

    cpu_id_to_core_info = {
        cpu_topology_entry["cpu_id"]: (
            cpu_topology_entry["socket_id"],
            cpu_topology_entry["core_id"],
            cpu_topology_entry["core_kind"],
        )
        for cpu_topology_entry in discovered_cpu["topology"]
    }

    def _parse_cpu_list(cpu_list_text: str) -> tuple[int, ...]:
        parsed_cpu_ids = []
        for cpu_range_text in cpu_list_text.split(","):
            normalized_cpu_range_text = cpu_range_text.strip()
            if not normalized_cpu_range_text:
                continue
            if "-" in normalized_cpu_range_text:
                start_text, end_text = normalized_cpu_range_text.split("-", 1)
                parsed_cpu_ids.extend(range(int(start_text), int(end_text) + 1))
            else:
                parsed_cpu_ids.append(int(normalized_cpu_range_text))
        return tuple(sorted(parsed_cpu_ids))

    cpu_cache_groups = {}
    for cpu_cache_entry in discovered_cpu_cache_topology:
        cache_cpu_ids = _parse_cpu_list(cpu_cache_entry["shared_cpu_list"])
        cache_core_keys = set()
        cache_core_kinds = set()
        for cpu_id in cache_cpu_ids:
            if cpu_id not in cpu_id_to_core_info:
                continue
            socket_id, core_id, core_kind = cpu_id_to_core_info[cpu_id]
            cache_core_keys.add((socket_id, core_id))
            cache_core_kinds.add(core_kind)
        cache_group_key = (
            cpu_cache_entry["level"],
            cpu_cache_entry["type"],
            cpu_cache_entry["size"],
            len(cache_cpu_ids),
            len(cache_core_keys),
            tuple(sorted(cache_core_kinds)),
        )
        cache_group = cpu_cache_groups.setdefault(
            cache_group_key,
            {
                "level": cpu_cache_entry["level"],
                "type": cpu_cache_entry["type"],
                "size": cpu_cache_entry["size"],
                "instance_count": 0,
                "shared_logical_cpus_per_instance": len(cache_cpu_ids),
                "shared_physical_cores_per_instance": len(cache_core_keys),
                "core_kind": (
                    "/".join(sorted(cache_core_kinds)) if cache_core_kinds else "unknown"
                ),
                "example_shared_cpu_list": cpu_cache_entry["shared_cpu_list"],
            },
        )
        cache_group["instance_count"] += 1

    cpu_cache_topology_rows = sorted(
        cpu_cache_groups.values(),
        key=lambda row: (
            int(row["level"][1:]),
            row["type"],
            row["core_kind"],
            row["shared_logical_cpus_per_instance"],
            row["size"],
        ),
    )
    cpu_cache_topology_df = pd.DataFrame(cpu_cache_topology_rows)
    if cpu_cache_topology_df.empty:
        cpu_cache_topology_markdown = "No CPU cache topology information available."
    else:
        cpu_cache_topology_markdown = cpu_cache_topology_df.to_markdown(index=False)

    cpu_information_lines = [
        f'- vendor: `{discovered_cpu["vendor"]}`',
        f'- model: `{discovered_cpu["model_name"]}`',
        f'- host logical CPUs: `{discovered_cpu["host_logical_cpu_count"]}`',
        f'- host physical cores: `{discovered_cpu["host_physical_core_count"]}`',
        f'- available logical CPUs: `{discovered_cpu["logical_cpu_count"]}`',
        f'- available physical cores: `{discovered_cpu["physical_core_count"]}`',
        f'- cpuset restricted: `{"yes" if discovered_cpu["cpuset_restricted"] else "no"}`',
        f'- available CPU IDs: `{format_cpu_id_list(discovered_cpu["allowed_cpu_ids"])}`',
        f'- inferred available P-cores: `{discovered_cpu["p_core_count"]}`',
        f'- inferred available E-cores: `{discovered_cpu["e_core_count"]}`',
    ]
    if p_core_base_mhz is not None:
        cpu_information_lines.append(
            f'- P-core base clock: `{p_core_base_mhz / 1000.0:.2f} GHz`'
        )
    if p_core_max_mhz is not None:
        cpu_information_lines.append(
            f'- P-core max turbo clock: `{p_core_max_mhz / 1000.0:.2f} GHz`'
        )
    if e_core_base_mhz is not None:
        cpu_information_lines.append(
            f'- E-core base clock: `{e_core_base_mhz / 1000.0:.2f} GHz`'
        )
    if e_core_max_mhz is not None:
        cpu_information_lines.append(
            f'- E-core max turbo clock: `{e_core_max_mhz / 1000.0:.2f} GHz`'
        )
    if standard_core_base_mhz is not None:
        cpu_information_lines.append(
            f'- core base clock: `{standard_core_base_mhz / 1000.0:.2f} GHz`'
        )
    if standard_core_max_mhz is not None:
        cpu_information_lines.append(
            f'- core max turbo clock: `{standard_core_max_mhz / 1000.0:.2f} GHz`'
        )
    cpu_information_lines.extend(
        [
            '- SIMD features: `'
            + " ".join(
                flag
                for flag in discovered_cpu["flags"]
                if flag in {"fma", "avx", "avx2", "avx_vnni"}
            )
            + "`",
            f'- architecture: `{register_info["architecture"]}`',
            f'- scalar register width: `{register_info["scalar_register_bits"]}-bit`',
            f'- widest SIMD width: `{register_info["widest_simd_bits"]}-bit`',
            f'- SIMD ISA: `{register_info["simd_isa"]}`',
            f'- FMA support: `{"yes" if register_info["fma_supported"] else "no"}`',
            f'- available CPU peak, FP32 base-clock: `{available_cpu_peak_fp32["base"]:.2f} GFLOP/s`',
            f'- available CPU peak, FP32 max-turbo: `{available_cpu_peak_fp32["max_turbo"]:.2f} GFLOP/s`',
            f'- available CPU peak, FP32 all-turbo: `{available_cpu_peak_fp32["all_turbo"]:.2f} GFLOP/s`',
            f'- available CPU peak, FP64 base-clock: `{available_cpu_peak_fp64["base"]:.2f} GFLOP/s`',
            f'- available CPU peak, FP64 max-turbo: `{available_cpu_peak_fp64["max_turbo"]:.2f} GFLOP/s`',
            f'- available CPU peak, FP64 all-turbo: `{available_cpu_peak_fp64["all_turbo"]:.2f} GFLOP/s`',
        ]
    )

    cpu_information_view = mo.accordion(
        {"CPU Information": "\n".join(cpu_information_lines)},
    )
    cpu_topology_view = mo.accordion(
        {"CPU Topology": cpu_topology_markdown},
    )
    cpu_cache_topology_view = mo.accordion(
        {"CPU Cache Topology": cpu_cache_topology_markdown},
    )

    if discovered_gpus:
        gpu_characteristic_lines = []
        for gpu_entry in discovered_gpus:
            gpu_characteristic_lines.append(
                "- "
                + ", ".join(
                    part
                    for part in [
                        gpu_entry["vendor"],
                        gpu_entry["name"],
                        (
                            f"driver {gpu_entry['driver_version']}"
                            if gpu_entry["driver_version"]
                            else ""
                        ),
                        (
                            f"{gpu_entry['memory_mib']} MiB"
                            if gpu_entry["memory_mib"]
                            else ""
                        ),
                        (
                            f"compute capability {gpu_entry['compute_capability']}"
                            if gpu_entry["compute_capability"]
                            else ""
                        ),
                    ]
                    if part
                )
            )
    else:
        gpu_characteristic_lines = [
            "- no GPU inventory detected",
        ]

    gpu_characteristics_view = mo.accordion(
        {"GPU Characteristics": "\n".join(gpu_characteristic_lines)}
    )
    system_analysis_view = mo.vstack(
        [
            system_memory_view,
            cpu_information_view,
            cpu_topology_view,
            cpu_cache_topology_view,
            gpu_characteristics_view,
        ]
    )
    system_analysis_view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Compute Configuration
    """)
    return


@app.cell(hide_code=True)
def _(discovered_system, mo):
    affinity_preset_options = {
        preset["label"]: preset_name
        for preset_name, preset in discovered_system["cpu"]["affinity_presets"].items()
    }
    affinity_preset_options["Custom CPU list"] = "custom"

    execution_target = mo.ui.dropdown(
        options={"CPU": "cpu", "GPU (placeholder)": "gpu"},
        value="CPU",
        label="target",
    )
    cpu_affinity_preset = mo.ui.dropdown(
        options=affinity_preset_options,
        value=discovered_system["cpu"]["affinity_presets"]["all"]["label"],
        label="Affinity preset",
    )
    cpu_affinity_custom = mo.ui.text(
        placeholder="0,2,4-7",
        label="Custom CPU affinity",
    )

    return cpu_affinity_custom, cpu_affinity_preset, execution_target


@app.cell(hide_code=True)
def _(cpu_affinity_custom, cpu_affinity_preset, execution_target, mo):
    custom_affinity_control = (
        cpu_affinity_custom
        if cpu_affinity_preset.value == "custom"
        else mo.md("")
    )

    compute_configuration_controls = mo.vstack(
        [
            "Select the execution target and CPU placement used for the benchmark worker.",
            mo.hstack([
                    execution_target, 
                    cpu_affinity_preset
                ],
                justify="start",
                align="center",
                gap=0.5,
                widths="equal",
),
            custom_affinity_control,
        ]
    )
    compute_configuration_controls
    return


@app.cell(hide_code=True)
def _(
    compute_theoretical_peak_summary,
    discovered_system,
    job,
    job_error,
    mo,
    selected_affinity_profile_for_cpu_ids,
):
    if job_error is not None:
        compute_configuration_view = mo.md(f"**Current Compute Configuration**\n\n`{job_error}`")
    else:
        compute_configuration_peak_summary = compute_theoretical_peak_summary(
            discovered_system["cpu"],
            job.dtype_name,
            cpu_ids=job.cpu_affinity_cpu_ids,
            cpu_thread_count=job.cpu_thread_count,
        )
        selected_affinity_profile = selected_affinity_profile_for_cpu_ids(
            job.cpu_affinity_cpu_ids
        )
        compute_configuration_view = mo.md(
            f"""

            **Current Compute Configuration**

            - target: `{job.execution_target}`
            - affinity preset: `{job.cpu_affinity_name}`
            - pinned logical CPUs: `{", ".join(str(cpu_id) for cpu_id in job.cpu_affinity_cpu_ids)}`
            - CPU threads (derived from selected logical CPUs): `{job.cpu_thread_count}`
            - discovered CPU affinity profile: `{selected_affinity_profile}`

            **Theoretical CPU Peaks**

            - theoretical peak (`{job.dtype_name}`, base-clock model): `{compute_configuration_peak_summary["base"]:.2f} GFLOP/s`
            - theoretical peak (`{job.dtype_name}`, max-turbo model): `{compute_configuration_peak_summary["max_turbo"]:.2f} GFLOP/s`
            - theoretical peak (`{job.dtype_name}`, all-turbo model): `{compute_configuration_peak_summary["all_turbo"]:.2f} GFLOP/s`

            """
        )

    compute_configuration_view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Monitoring
    """)
    return


@app.cell(hide_code=True)
def _(read_perf_status):
    monitoring_perf_status = read_perf_status()
    return (monitoring_perf_status,)


@app.cell(hide_code=True)
def _(mo):
    monitoring_profile_selector = mo.ui.radio(
        options={
            "Minimal": "minimal",
            "Standard": "standard",
            "Diagnostic": "diagnostic",
        },
        value="Standard",
        inline=True,
        label="Monitoring profile",
    )

    monitoring_profile_controls = mo.vstack(
        [
            "Select one monitoring profile.",
            monitoring_profile_selector,
        ]
    )
    monitoring_profile_controls
    return (monitoring_profile_selector,)


@app.cell(hide_code=True)
def _(mo, monitoring_perf_status, monitoring_profile_selector, pd):
    monitoring_profile = monitoring_profile_selector.value
    monitoring_profile_overview = {
        "minimal": [
            ("elapsed time", False),
            ("GFLOP/s", False),
            ("max absolute error", False),
        ],
        "standard": [
            ("all minimal monitors and metrics", False),
            ("peak RSS and live RSS", False),
            ("process CPU percent", False),
            ("user/system/total CPU time", False),
            ("effective CPU cores", False),
            ("selected CPU utilization percent", False),
            ("selected-core CPU frequency min/average/max", False),
        ],
        "diagnostic": [
            ("all standard monitors and metrics", False),
            ("process OS-thread peak and live OS-thread count", False),
            ("active CPU-thread peak and live active-thread count", False),
            ("voluntary and involuntary context-switch counts/rates", False),
            (
                "generic perf stat counters: cycles, instructions, cache references, cache misses",
                True,
            ),
            (
                "Intel cpu_core perf counters: uops, scoreboard stalls, store-buffer stalls, L1D/L2 miss stall cycles",
                True,
            ),
            ("derived perf metrics: IPC, cycles/FLOP, cache miss rate", True),
            (
                "vectorization diagnostics: FLOPs/cycle, instructions/FLOP, SIMD efficiency estimate",
                True,
            ),
            (
                "cache/TLB perf counters and derived L1D, LLC, and dTLB miss behavior",
                True,
            ),
            (
                "system-wide DRAM read/write bandwidth from uncore perf counters",
                True,
            ),
            (
                "roofline diagnostics from arithmetic intensity, bandwidth, and compute ceiling",
                True,
            ),
            ("worker CPU-affinity verification", False),
        ],
    }
    monitoring_perf_status_df = pd.DataFrame(
        [
            {
                "perf_available": monitoring_perf_status["perf_available"],
                "perf_event_paranoid": monitoring_perf_status[
                    "perf_event_paranoid"
                ],
                "perf_stat_works": monitoring_perf_status["perf_stat_works"],
                "perf_status": monitoring_perf_status["perf_status"],
            }
        ]
    )
    monitoring_profile_lines = [
        monitoring_perf_status_df.to_markdown(index=False),
    ]
    monitoring_profile_overview_lines = []
    for profile_name in ("minimal", "standard", "diagnostic"):
        profile_marker = " `selected`" if profile_name == monitoring_profile else ""
        monitoring_profile_overview_lines.extend(
            [
                f"**{profile_name}**{profile_marker}",
                "",
                *(
                    f"- {metric_name}{' *' if requires_perf else ''}"
                    for metric_name, requires_perf in monitoring_profile_overview[
                        profile_name
                    ]
                ),
                "",
            ]
        )
    monitoring_profile_overview_lines.extend(["\\*requires perf", ""])
    monitoring_profile_view = mo.vstack(
        [
            mo.md("\n".join(monitoring_profile_lines)),
            mo.accordion(
                {"Profile Overview": "\n".join(monitoring_profile_overview_lines)}
            ),
        ]
    )
    monitoring_profile_view
    return (monitoring_profile,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Benchmark
    """)
    return


@app.cell(hide_code=True)
def _(
    SUPPORTED_AGGREGATION_MODES,
    SUPPORTED_DTYPES,
    SUPPORTED_NATIVE_CPU_TARGETS,
    SUPPORTED_NATIVE_OPTIMIZATION_LEVELS,
    compiler_statuses,
    compiler_unavailability,
    math_library_availability,
    mo,
):
    from html import escape as _escape

    dim_M = mo.ui.number(start=1024, step=256, label="M", value=4096)
    dim_N = mo.ui.number(start=1024, step=256, label="N", value=4096)
    dim_K = mo.ui.number(start=1024, step=256, label="K", value=4096)
    dtype_name = mo.ui.dropdown(
        options=list(SUPPORTED_DTYPES),
        value="float64",
        label="dtype",
    )

    def _compiler_checkbox(_status):
        _definition = _status.definition
        _reason = compiler_unavailability[_definition.identifier]
        _label = _definition.display_name
        if _definition.vendor == "intel" and _status.version:
            _label = f"{_label} {_status.version}"
        _title = _escape(_reason or _status.banner, quote=True)
        _style = ' style="color: #8a8a8a"' if _reason else ""
        return mo.ui.checkbox(
            value=False,
            label=(
                f'<span title="{_title}"{_style}>'
                f"{_escape(_label)}</span>"
            ),
            disabled=bool(_reason),
        )

    cpp_compilers = mo.ui.dictionary(
        {
            _identifier: _compiler_checkbox(_status)
            for _identifier, _status in compiler_statuses.items()
            if _status.definition.language == "cpp"
        }
    )
    fortran_compilers = mo.ui.dictionary(
        {
            _identifier: _compiler_checkbox(_status)
            for _identifier, _status in compiler_statuses.items()
            if _status.definition.language == "fortran"
        }
    )

    def _library_checkbox(_label, _available):
        _checkbox = mo.ui.checkbox(
            value=False,
            label=_label if _available else "",
            disabled=not _available,
        )
        _control = (
            _checkbox
            if _available
            else mo.hstack(
                [
                    _checkbox,
                    mo.md(
                        '<span style="color: #8a8a8a">'
                        f"{_escape(_label)}</span>"
                    ),
                ],
                justify="start",
                align="center",
                gap=0.25,
            )
        )
        return _checkbox, _control

    method_numpy = mo.ui.checkbox(value=False, label="NumPy OpenBLAS")
    method_numba_naive = mo.ui.checkbox(value=False, label="Numba naive")
    method_numba_optimized = mo.ui.checkbox(value=False, label="Numba optimized")

    method_cpp_naive = mo.ui.checkbox(value=False, label="Naive")
    method_cpp_optimized = mo.ui.checkbox(value=False, label="Optimized")
    method_cpp_experimental = mo.ui.checkbox(value=False, label="Experimental")
    method_fortran_naive = mo.ui.checkbox(value=False, label="Naive")
    method_fortran_optimized = mo.ui.checkbox(value=False, label="Optimized")
    method_fortran_experimental = mo.ui.checkbox(
        value=False,
        label="Experimental",
    )

    (
        method_fortran_openblas,
        method_fortran_openblas_control,
    ) = _library_checkbox(
        "OpenBLAS + GNU OpenMP *",
        math_library_availability["fortran_openblas"],
    )
    (
        method_fortran_mkl_gnu_openmp,
        method_fortran_mkl_gnu_openmp_control,
    ) = _library_checkbox(
        "Intel MKL + GNU OpenMP *",
        math_library_availability["fortran_mkl_gnu_openmp"],
    )
    (
        method_fortran_mkl_intel_openmp,
        method_fortran_mkl_intel_openmp_control,
    ) = _library_checkbox(
        "Intel MKL + Intel OpenMP *",
        math_library_availability["fortran_mkl_intel_openmp"],
    )

    native_optimization = mo.ui.radio(
        options=list(SUPPORTED_NATIVE_OPTIMIZATION_LEVELS),
        value="O3",
        label="optimization",
    )
    native_cpu_target = mo.ui.radio(
        options=list(SUPPORTED_NATIVE_CPU_TARGETS),
        value="native",
        label="CPU target",
    )
    native_fast_math = mo.ui.checkbox(value=False, label="Fast math")
    native_loop_unroll = mo.ui.checkbox(value=False, label="loop unroll")
    native_debug = mo.ui.checkbox(value=False, label="debug")

    warmup_repeats = mo.ui.number(
        start=0, step=1, label="warmups", value=1,
    )
    timed_repeats = mo.ui.number(
        start=1, step=1, label="timed repeats", value=1,
    )
    aggregation_mode = mo.ui.dropdown(
        options=list(SUPPORTED_AGGREGATION_MODES),
        value="best",
        label="aggregate",
    )
    custom_warmup_dimensions = mo.ui.checkbox(
        value=False,
        label="Custom warmup dimensions",
    )
    warmup_dim_M = mo.ui.number(
        start=0, step=128, label="warmup M", value=256,
    )
    warmup_dim_N = mo.ui.number(
        start=0, step=128, label="warmup N", value=256,
    )
    warmup_dim_K = mo.ui.number(
        start=0, step=128, label="warmup K", value=256,
    )

    benchmark_configuration_controls = mo.vstack(
        [
            "Multiply matrices of dimension `MxK` with `KxN` to obtain `MxN`.",
            mo.hstack([dim_M, dim_N, dim_K, dtype_name]),
            mo.hstack([warmup_repeats, timed_repeats, aggregation_mode]),
            custom_warmup_dimensions,
        ]
    )
    benchmark_configuration_controls
    return (
        aggregation_mode,
        cpp_compilers,
        custom_warmup_dimensions,
        dim_K,
        dim_M,
        dim_N,
        dtype_name,
        fortran_compilers,
        method_cpp_experimental,
        method_cpp_naive,
        method_cpp_optimized,
        method_fortran_experimental,
        method_fortran_mkl_gnu_openmp,
        method_fortran_mkl_gnu_openmp_control,
        method_fortran_mkl_intel_openmp,
        method_fortran_mkl_intel_openmp_control,
        method_fortran_naive,
        method_fortran_openblas,
        method_fortran_openblas_control,
        method_fortran_optimized,
        method_numba_naive,
        method_numba_optimized,
        method_numpy,
        native_cpu_target,
        native_debug,
        native_fast_math,
        native_loop_unroll,
        native_optimization,
        timed_repeats,
        warmup_dim_K,
        warmup_dim_M,
        warmup_dim_N,
        warmup_repeats,
    )


@app.cell(hide_code=True)
def _(custom_warmup_dimensions, mo, warmup_dim_K, warmup_dim_M, warmup_dim_N):
    warmup_dimension_controls = (
        mo.hstack([warmup_dim_M, warmup_dim_N, warmup_dim_K])
        if custom_warmup_dimensions.value
        else mo.md("")
    )
    warmup_dimension_controls
    return


@app.cell(hide_code=True)
def _(
    cpp_compilers,
    fortran_compilers,
    method_cpp_experimental,
    method_cpp_naive,
    method_cpp_optimized,
    method_fortran_experimental,
    method_fortran_mkl_gnu_openmp_control,
    method_fortran_mkl_intel_openmp_control,
    method_fortran_naive,
    method_fortran_openblas_control,
    method_fortran_optimized,
    method_numba_naive,
    method_numba_optimized,
    method_numpy,
    mo,
    native_cpu_target,
    native_debug,
    native_fast_math,
    native_loop_unroll,
    native_optimization,
):
    _compiled_cpp_selected = (
        method_cpp_naive.value
        or method_cpp_optimized.value
        or method_cpp_experimental.value
    )
    _compiled_fortran_selected = (
        method_fortran_naive.value
        or method_fortran_optimized.value
        or method_fortran_experimental.value
    )

    _cpp_configuration = (
        mo.vstack(
            [
                mo.md("**C++ Compiler**"),
                cpp_compilers.hstack(
                    justify="start",
                    align="center",
                    gap=0.5,
                    widths="equal",
                ),
                mo.md(
                    "Fixed flags: `-std=c++20`, `-fPIC`, OpenMP, "
                    "and compiler vector-report flags."
                ),
            ]
        )
        if _compiled_cpp_selected
        else mo.md("")
    )
    _fortran_configuration = (
        mo.vstack(
            [
                mo.md("**Fortran Compiler**"),
                fortran_compilers.hstack(
                    justify="start",
                    align="center",
                    gap=0.5,
                    widths="equal",
                ),
                mo.md(
                    "Fixed flags: `-fPIC`, OpenMP, "
                    "and compiler vector-report flags."
                ),
            ]
        )
        if _compiled_fortran_selected
        else mo.md("")
    )
    _native_options = (
        mo.vstack(
            [
                mo.md("**Compiler Options**"),
                mo.hstack(
                    [
                        mo.hstack([native_optimization]),
                        mo.hstack([native_cpu_target]),
                        mo.vstack(
                            [
                                native_fast_math,
                                native_loop_unroll,
                                native_debug,
                            ]
                        ),
                    ]
                ),
            ]
        )
        if _compiled_cpp_selected or _compiled_fortran_selected
        else mo.md("")
    )

    benchmark_method_controls = mo.vstack(
        [
            mo.md("**Python Methods**"),
            mo.hstack(
                [method_numpy, method_numba_naive, method_numba_optimized],
                justify="start",
                align="center",
                gap=0.5,
                widths="equal",
            ),
            mo.md("**Math Libraries**"),
            mo.hstack(
                [
                    method_fortran_openblas_control,
                    method_fortran_mkl_gnu_openmp_control,
                    method_fortran_mkl_intel_openmp_control,
                ],
                justify="start",
                align="center",
                gap=0.5,
                widths="equal",
            ),
            mo.md("\\* Requires `gfortran-16` to build the Fortran wrapper."),
            mo.md("**Compiled Fortran Methods**"),
            mo.hstack(
                [
                    method_fortran_naive,
                    method_fortran_optimized,
                    method_fortran_experimental,
                ],
                justify="start",
                align="center",
                gap=0.5,
                widths="equal",
            ),
            _fortran_configuration,
            mo.md("**Compiled C++ Methods**"),
            mo.hstack(
                [
                    method_cpp_naive,
                    method_cpp_optimized,
                    method_cpp_experimental,
                ],
                justify="start",
                align="center",
                gap=0.5,
                widths="equal",
            ),
            _cpp_configuration,
            _native_options,
        ]
    )
    benchmark_method_controls
    return


@app.cell(hide_code=True)
def _(
    ExecutionConfig,
    MatrixConfig,
    MonitoringConfig,
    aggregation_mode,
    build_benchmark_job,
    build_compiled_cpp_method_name,
    build_compiled_fortran_method_name,
    compiler_unavailability,
    cpp_compilers,
    cpu_affinity_custom,
    cpu_affinity_preset,
    custom_warmup_dimensions,
    dim_K,
    dim_M,
    dim_N,
    discovered_system,
    dtype_name,
    execution_target,
    fortran_compilers,
    math_library_availability,
    method_cpp_experimental,
    method_cpp_naive,
    method_cpp_optimized,
    method_fortran_experimental,
    method_fortran_mkl_gnu_openmp,
    method_fortran_mkl_intel_openmp,
    method_fortran_naive,
    method_fortran_openblas,
    method_fortran_optimized,
    method_numba_naive,
    method_numba_optimized,
    method_numpy,
    monitoring_profile,
    native_cpu_target,
    native_debug,
    native_fast_math,
    native_loop_unroll,
    native_optimization,
    parse_cpu_affinity_spec,
    timed_repeats,
    warmup_dim_K,
    warmup_dim_M,
    warmup_dim_N,
    warmup_repeats,
):
    try:
        _selected_methods = []
        for _name, _control in (
            ("numpy_openblas", method_numpy),
            ("numba_naive", method_numba_naive),
            ("numba_optimized", method_numba_optimized),
        ):
            if _control.value:
                _selected_methods.append(_name)

        _native_arguments = {
            "optimization": native_optimization.value,
            "cpu_target": native_cpu_target.value,
            "fast_math": native_fast_math.value,
            "loop_unroll": native_loop_unroll.value,
            "debug": native_debug.value,
        }
        for _language, _selector, _variants, _build_name in (
            (
                "C++",
                cpp_compilers,
                (
                    ("naive", method_cpp_naive),
                    ("optimized", method_cpp_optimized),
                    ("experimental", method_cpp_experimental),
                ),
                build_compiled_cpp_method_name,
            ),
            (
                "Fortran",
                fortran_compilers,
                (
                    ("naive", method_fortran_naive),
                    ("optimized", method_fortran_optimized),
                    ("experimental", method_fortran_experimental),
                ),
                build_compiled_fortran_method_name,
            ),
        ):
            _enabled_variants = tuple(
                _variant
                for _variant, _control in _variants
                if _control.value
            )
            if not _enabled_variants:
                continue

            _selected_compilers = tuple(
                _identifier
                for _identifier, _selected in _selector.value.items()
                if _selected
            )
            if not _selected_compilers:
                raise ValueError(
                    f"Select at least one {_language} compiler before "
                    f"enabling a compiled {_language} method."
                )

            for _identifier in _selected_compilers:
                _reason = compiler_unavailability[_identifier]
                if _reason:
                    raise ValueError(f"{_identifier}: {_reason}")
                for _variant in _enabled_variants:
                    _selected_methods.append(
                        _build_name(
                            method=_variant,
                            compiler=_identifier,
                            **_native_arguments,
                        )
                    )

        for _name, _control in (
            ("fortran_openblas", method_fortran_openblas),
            ("fortran_mkl_gnu_openmp", method_fortran_mkl_gnu_openmp),
            ("fortran_mkl_intel_openmp", method_fortran_mkl_intel_openmp),
        ):
            if _control.value:
                if not math_library_availability[_name]:
                    raise ValueError(
                        f"Required compiler, library, or OpenMP runtime "
                        f"is unavailable for `{_name}`."
                    )
                _selected_methods.append(_name)

        _affinity_presets = discovered_system["cpu"]["affinity_presets"]
        _affinity_name = cpu_affinity_preset.value
        if _affinity_name == "custom":
            _affinity_cpu_ids = parse_cpu_affinity_spec(
                cpu_affinity_custom.value,
                discovered_system["cpu"]["allowed_cpu_ids"],
            )
        else:
            _affinity_cpu_ids = _affinity_presets[_affinity_name]["cpu_ids"]

        _matrix_config = MatrixConfig(
            m=dim_M.value,
            k=dim_K.value,
            n=dim_N.value,
            dtype_name=dtype_name.value,
        )
        _execution_config = ExecutionConfig(
            execution_target=execution_target.value,
            cpu_thread_count=len(_affinity_cpu_ids),
            cpu_affinity_name=_affinity_name,
            cpu_affinity_cpu_ids=_affinity_cpu_ids,
        )
        _monitoring_config = MonitoringConfig(
            monitoring_profile=monitoring_profile,
            warmup_repeats=int(warmup_repeats.value),
            timed_repeats=int(timed_repeats.value),
            aggregation_mode=aggregation_mode.value,
            warmup_m=(
                int(warmup_dim_M.value)
                if custom_warmup_dimensions.value
                else 0
            ),
            warmup_k=(
                int(warmup_dim_K.value)
                if custom_warmup_dimensions.value
                else 0
            ),
            warmup_n=(
                int(warmup_dim_N.value)
                if custom_warmup_dimensions.value
                else 0
            ),
        )
        job = build_benchmark_job(
            _matrix_config,
            _execution_config,
            _monitoring_config,
            _selected_methods,
        )
        job_error = None
    except ValueError as _error:
        job = None
        job_error = str(_error)

    return job, job_error


@app.cell(hide_code=True)
def _(format_method_display_name, job, job_error, mo):
    if job_error is not None:
        configuration_view = mo.md(f"**Current Configuration**\n\n`{job_error}`")
    else:
        configuration_sizes = job.matrix_sizes_mb
        configuration_methods = ", ".join(
            format_method_display_name(method_name)
            for method_name in job.methods
        )
        configuration_view = mo.md(
            f"""

            **Current Matrix Configuration**

            - dtype: `{job.dtype_name}`
            - matrix A: `{configuration_sizes["A"]:.2f} MB`
            - matrix B: `{configuration_sizes["B"]:.2f} MB`
            - matrix C: `{configuration_sizes["C"]:.2f} MB`
            - resident lower bound during multiply: `{job.minimum_live_mb:.2f} MB`

            **Current Method Configuration**

            - methods: `{configuration_methods}`
            - monitoring profile: `{job.monitoring_profile}`
            - warmups: `{job.warmup_repeats}` at `{job.warmup_m or job.m}x{job.warmup_k or job.k}x{job.warmup_n or job.n}`
            - timed repeats: `{job.timed_repeats}`
            - aggregate: `{job.aggregation_mode}`

            """
        )

    configuration_view
    return


@app.cell(hide_code=True)
def _(mo):
    get_active_job, set_active_job = mo.state(None)
    get_active_peak_mb, set_active_peak_mb = mo.state(0.0)
    get_cpu_frequency_history, set_cpu_frequency_history = mo.state([])
    get_roofline_calibration, set_roofline_calibration = mo.state(None)
    get_current_method, set_current_method = mo.state(None)
    get_events, set_events = mo.state(None)
    get_history, set_history = mo.state([])
    get_pid, set_pid = mo.state(None)
    get_proc, set_proc = mo.state(None)
    get_results, set_results = mo.state([])
    get_running, set_running = mo.state(False)
    get_run_started_at, set_run_started_at = mo.state(None)
    get_sampling_active, set_sampling_active = mo.state(False)
    get_stage, set_stage = mo.state("idle")
    get_status, set_status = mo.state("Idle.")
    return (
        get_active_job,
        get_active_peak_mb,
        get_cpu_frequency_history,
        get_roofline_calibration,
        get_current_method,
        get_events,
        get_history,
        get_pid,
        get_proc,
        get_results,
        get_run_started_at,
        get_running,
        get_stage,
        get_status,
        set_active_job,
        set_active_peak_mb,
        set_cpu_frequency_history,
        set_roofline_calibration,
        set_current_method,
        set_events,
        set_history,
        set_pid,
        set_proc,
        set_results,
        set_run_started_at,
        set_running,
        set_sampling_active,
        set_stage,
        set_status,
    )


@app.cell(hide_code=True)
def _(mo):
    run = mo.ui.run_button(label="Run")
    stop = mo.ui.run_button(label="Stop", kind="danger")
    refresh = mo.ui.refresh(
        options=["500ms", "1s", "2s"],
        default_interval="500ms",
        label="Sample interval",
    )
    run_controls = mo.hstack([run, stop, refresh])
    run_controls
    return refresh, run, stop

@app.cell(hide_code=True)
def _(
    benchmark_worker,
    get_running,
    job,
    job_error,
    mp,
    os,
    perf_counter,
    run,
    set_active_job,
    set_active_peak_mb,
    set_cpu_frequency_history,
    set_current_method,
    set_events,
    set_history,
    set_pid,
    set_proc,
    set_results,
    set_roofline_calibration,
    set_run_started_at,
    set_running,
    set_sampling_active,
    set_stage,
    set_status,
):
    should_launch = run.value
    launch_status = None

    if should_launch and get_running():
        launch_status = "A benchmark is already running."
    elif should_launch and job_error is not None:
        launch_status = job_error
    elif should_launch and job is None:
        launch_status = "No benchmark job is available."
    elif should_launch:
        os.environ["OMP_NUM_THREADS"] = str(job.cpu_thread_count)
        os.environ["OPENBLAS_NUM_THREADS"] = str(job.cpu_thread_count)
        os.environ["MKL_NUM_THREADS"] = str(job.cpu_thread_count)
        os.environ["NUMBA_NUM_THREADS"] = str(job.cpu_thread_count)
        os.environ["NUMBA_THREADING_LAYER"] = "omp"

        ctx = mp.get_context("spawn")
        launch_events = ctx.Queue()
        launch_proc = ctx.Process(target=benchmark_worker, args=(job, launch_events))

        set_cpu_frequency_history([])
        set_history([])
        set_results([])
        set_active_job(job)
        set_active_peak_mb(0.0)
        set_current_method(None)
        set_events(launch_events)
        set_pid(None)
        set_proc(None)
        set_running(False)
        set_roofline_calibration(None)
        set_run_started_at(None)
        set_sampling_active(False)
        set_stage("starting")
        set_status("Launching worker process.")

        launch_proc.start()

        set_pid(launch_proc.pid)
        set_proc(launch_proc)
        set_running(True)
        set_run_started_at(perf_counter())
        set_stage("preparing")
        set_status(f"Worker PID {launch_proc.pid} preparing input matrices.")

    if launch_status is not None:
        set_status(launch_status)
    return


@app.cell(hide_code=True)
def _(
    get_proc,
    set_active_peak_mb,
    set_cpu_frequency_history,
    set_current_method,
    set_events,
    set_pid,
    set_proc,
    set_roofline_calibration,
    set_run_started_at,
    set_running,
    set_sampling_active,
    set_stage,
    set_status,
    stop,
):
    import psutil

    def terminate_process_tree(proc, *, timeout_s=1.0):
        if proc is None or proc.pid is None:
            return []

        try:
            root_process = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            proc.join(timeout=0)
            return []

        processes = root_process.children(recursive=True) + [root_process]
        for process in processes:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass

        _, alive_processes = psutil.wait_procs(processes, timeout=timeout_s)
        for process in alive_processes:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass

        _, still_alive_processes = psutil.wait_procs(
            alive_processes,
            timeout=timeout_s,
        )
        proc.join(timeout=0.1)
        return [
            process.pid
            for process in still_alive_processes
            if process.is_running()
        ]

    should_stop = stop.value
    stop_proc = get_proc()

    if should_stop and stop_proc is None:
        set_status("No worker process is currently running.")
    elif should_stop:
        still_alive_pids = terminate_process_tree(stop_proc)

        set_active_peak_mb(0.0)
        set_cpu_frequency_history([])
        set_current_method(None)
        set_events(None)
        set_pid(None)
        set_proc(None)
        set_running(False)
        set_roofline_calibration(None)
        set_run_started_at(None)
        set_sampling_active(False)
        set_stage("terminated")
        if still_alive_pids:
            set_status(
                "Stop requested, but these PIDs are still alive: "
                f"{still_alive_pids}."
            )
        else:
            set_status("Worker process tree terminated.")
    return


@app.cell(hide_code=True)
def _(
    format_method_display_name,
    get_active_job,
    get_current_method,
    get_running,
    get_stage,
    get_status,
    mo,
):
    status_active_job = get_active_job()
    status_stage = get_stage()
    if ":" in status_stage:
        status_prefix, status_method_name = status_stage.split(":", maxsplit=1)
        status_stage = (
            f"{status_prefix}:{format_method_display_name(status_method_name)}"
        )

    if status_active_job is None:
        benchmark_status_view = mo.md(
            f"""
            **Benchmark Status**

            - running: `{get_running()}`
            - stage: `{status_stage}`
            - status: {get_status()}
            """
        )
    else:
        benchmark_sizes = status_active_job.matrix_sizes_mb
        benchmark_methods = ", ".join(
            format_method_display_name(method_name)
            for method_name in status_active_job.methods
        )
        benchmark_current_method = (
            format_method_display_name(get_current_method())
            if get_current_method() is not None
            else "none"
        )
        benchmark_status_view = mo.md(
            f"""
            **Benchmark Status**

            - running: `{get_running()}`
            - stage: `{status_stage}`
            - status: {get_status()}
            - current method: `{benchmark_current_method}`
            - methods: `{benchmark_methods}`
            - target: `{status_active_job.execution_target}`
            - CPU threads (derived from selected logical CPUs): `{status_active_job.cpu_thread_count}`
            - affinity: `{status_active_job.cpu_affinity_name}`
            - monitoring profile: `{status_active_job.monitoring_profile}`
            - timed repeats: `{status_active_job.timed_repeats}`
            - aggregate: `{status_active_job.aggregation_mode}`
            """
        )

    benchmark_status_view
    return


@app.cell(hide_code=True)
def _(
    discovered_system,
    format_method_display_name,
    get_active_job,
    get_active_peak_mb,
    get_cpu_frequency_history,
    get_current_method,
    get_events,
    get_history,
    get_pid,
    get_proc,
    get_results,
    get_run_started_at,
    get_stage,
    mo,
    perf_counter,
    read_selected_cpu_frequency_summary,
    refresh,
    set_active_peak_mb,
    set_cpu_frequency_history,
    set_current_method,
    set_events,
    set_history,
    set_pid,
    set_proc,
    set_results,
    set_roofline_calibration,
    set_run_started_at,
    set_running,
    set_sampling_active,
    set_stage,
    set_status,
):
    from queue import Empty

    monitor_proc = get_proc()
    monitor_events = get_events()
    worker_pid = get_pid()

    mo.stop(monitor_proc is None or monitor_events is None or worker_pid is None)
    _ = refresh.value

    monitor_history = list(get_history())
    history_changed = False
    monitor_cpu_frequency_history = list(get_cpu_frequency_history())
    cpu_frequency_history_changed = False
    monitor_results = list(get_results())
    results_changed = False

    monitor_active_job = get_active_job()
    run_started_at = get_run_started_at()

    while True:
        try:
            message = monitor_events.get_nowait()
        except Empty:
            break

        event_type = message["type"]

        if event_type == "prepared":
            set_stage("prepared")
            set_status("Input matrices prepared. Computing reference output.")
            continue

        if event_type == "reference_started":
            set_stage("reference")
            set_status("Computing reference output.")
            continue

        if event_type == "reference_finished":
            set_stage("reference_finished")
            set_status("Reference output prepared. Waiting for multiply method.")
            continue

        if event_type == "method_worker_started":
            started_method_name = message["method"]
            started_display_method_name = format_method_display_name(
                started_method_name
            )
            set_pid(message["pid"])
            set_current_method(started_method_name)
            set_stage(f"worker:{started_method_name}")
            set_status(
                f"Worker PID {message['pid']} preparing "
                f"`{started_display_method_name}`."
            )
            continue

        if event_type == "method_preparing":
            preparing_method_name = message["method"]
            preparing_display_method_name = format_method_display_name(
                preparing_method_name
            )
            set_current_method(preparing_method_name)
            set_stage(f"preparing:{preparing_method_name}")
            set_status(f"Preparing `{preparing_display_method_name}`.")
            continue

        if event_type == "method_warming":
            warming_method_name = message["method"]
            warming_display_method_name = format_method_display_name(
                warming_method_name
            )
            set_current_method(warming_method_name)
            set_stage(f"warming:{warming_method_name}")
            set_status(
                f"Warming `{warming_display_method_name}` "
                f"({message['repeat']}/{message['repeats']})."
            )
            continue

        if event_type == "method_started":
            started_method_name = message["method"]
            started_display_method_name = format_method_display_name(
                started_method_name
            )
            monitor_history = []
            monitor_cpu_frequency_history = []
            history_changed = True
            cpu_frequency_history_changed = True
            run_started_at = perf_counter()
            set_run_started_at(run_started_at)
            set_active_peak_mb(0.0)
            set_current_method(started_method_name)
            set_sampling_active(True)
            set_stage(f"running:{started_method_name}")
            set_status(
                f"Running multiply method `{started_display_method_name}` "
                f"({message['repeat']}/{message['repeats']})."
            )
            continue

        if event_type == "method_validating":
            validating_method_name = message["method"]
            validating_display_method_name = format_method_display_name(
                validating_method_name
            )
            set_stage(f"validating:{validating_method_name}")
            set_status(f"Validating `{validating_display_method_name}`.")
            continue

        if event_type == "method_sample":
            if message["method"] == get_current_method():
                monitor_history.append(
                    {
                        "time_s": message["time_s"],
                        "rss_mb": message["rss_mb"],
                        "cpu_percent": message["cpu_percent"],
                        "cpu_user_s": message["cpu_user_s"],
                        "cpu_system_s": message["cpu_system_s"],
                        "cpu_total_s": message["cpu_total_s"],
                        "voluntary_ctx_switches": message[
                            "voluntary_ctx_switches"
                        ],
                        "involuntary_ctx_switches": message[
                            "involuntary_ctx_switches"
                        ],
                        "voluntary_ctx_switches_per_s": message[
                            "voluntary_ctx_switches_per_s"
                        ],
                        "involuntary_ctx_switches_per_s": message[
                            "involuntary_ctx_switches_per_s"
                        ],
                        "thread_count": message["thread_count"],
                        "active_thread_count": message["active_thread_count"],
                        "method": format_method_display_name(message["method"]),
                        "method_key": message["method"],
                    }
                )
                history_changed = True
            continue

        if event_type == "method_finished":
            finished_method_name = message["method"]
            finished_display_method_name = format_method_display_name(
                finished_method_name
            )
            if (
                monitor_active_job is not None
                and monitor_active_job.monitoring_profile in {"standard", "diagnostic"}
                and run_started_at is not None
            ):
                cpu_frequency_summary = read_selected_cpu_frequency_summary(
                    discovered_system["cpu"],
                    monitor_active_job.cpu_affinity_cpu_ids,
                )
                monitor_cpu_frequency_history.append(
                    {
                        "time_s": perf_counter() - run_started_at,
                        "avg_p_core_mhz": cpu_frequency_summary["avg_p_core_mhz"],
                        "avg_e_core_mhz": cpu_frequency_summary["avg_e_core_mhz"],
                        "avg_standard_core_mhz": cpu_frequency_summary[
                            "avg_standard_core_mhz"
                        ],
                        "min_selected_mhz": cpu_frequency_summary["min_selected_mhz"],
                        "avg_selected_mhz": cpu_frequency_summary["avg_selected_mhz"],
                        "max_selected_mhz": cpu_frequency_summary["max_selected_mhz"],
                        "method": finished_display_method_name,
                        "method_key": finished_method_name,
                    }
                )
                cpu_frequency_history_changed = True
            set_active_peak_mb(message["peak_rss_mb"])
            finished_frequency_avg_values = [
                frequency_sample["avg_selected_mhz"]
                for frequency_sample in monitor_cpu_frequency_history
                if frequency_sample.get("avg_selected_mhz") is not None
            ]
            finished_frequency_min_values = [
                frequency_sample["min_selected_mhz"]
                for frequency_sample in monitor_cpu_frequency_history
                if frequency_sample.get("min_selected_mhz") is not None
            ]
            finished_frequency_max_values = [
                frequency_sample["max_selected_mhz"]
                for frequency_sample in monitor_cpu_frequency_history
                if frequency_sample.get("max_selected_mhz") is not None
            ]
            finished_run_min_selected_mhz = (
                min(finished_frequency_min_values)
                if finished_frequency_min_values
                else None
            )
            finished_run_avg_selected_mhz = (
                sum(finished_frequency_avg_values) / len(finished_frequency_avg_values)
                if finished_frequency_avg_values
                else None
            )
            finished_run_max_selected_mhz = (
                max(finished_frequency_max_values)
                if finished_frequency_max_values
                else None
            )

            finished_job_row = {
                "m": monitor_active_job.m if monitor_active_job is not None else None,
                "k": monitor_active_job.k if monitor_active_job is not None else None,
                "n": monitor_active_job.n if monitor_active_job is not None else None,
                "dtype": (
                    monitor_active_job.dtype_name
                    if monitor_active_job is not None
                    else ""
                ),
                "monitoring_profile": (
                    monitor_active_job.monitoring_profile
                    if monitor_active_job is not None
                    else ""
                ),
                "cpu_affinity_name": (
                    monitor_active_job.cpu_affinity_name
                    if monitor_active_job is not None
                    else ""
                ),
                "cpu_affinity_cpu_ids": (
                    monitor_active_job.cpu_affinity_cpu_ids
                    if monitor_active_job is not None
                    else ()
                ),
                "cpu_thread_count": (
                    monitor_active_job.cpu_thread_count
                    if monitor_active_job is not None
                    else None
                ),
                "warmup_repeats": (
                    monitor_active_job.warmup_repeats
                    if monitor_active_job is not None
                    else None
                ),
                "warmup_m": (
                    monitor_active_job.warmup_m or monitor_active_job.m
                    if monitor_active_job is not None
                    else None
                ),
                "warmup_k": (
                    monitor_active_job.warmup_k or monitor_active_job.k
                    if monitor_active_job is not None
                    else None
                ),
                "warmup_n": (
                    monitor_active_job.warmup_n or monitor_active_job.n
                    if monitor_active_job is not None
                    else None
                ),
                "timed_repeats": (
                    monitor_active_job.timed_repeats
                    if monitor_active_job is not None
                    else None
                ),
                "aggregation_mode": (
                    monitor_active_job.aggregation_mode
                    if monitor_active_job is not None
                    else ""
                ),
                "method": finished_display_method_name,
                "method_key": finished_method_name,
                "elapsed_s": message["elapsed_s"],
                "gflops": message["gflops"],
                "peak_rss_mb": message["peak_rss_mb"],
                "cpu_user_s": message["cpu_user_s"],
                "cpu_system_s": message["cpu_system_s"],
                "cpu_total_s": message["cpu_total_s"],
                "avg_cpu_percent": message["avg_cpu_percent"],
                "effective_cpu_cores": message["effective_cpu_cores"],
                "selected_cpu_util_percent": message["selected_cpu_util_percent"],
                "process_thread_peak": message["process_thread_peak"],
                "active_thread_peak": message["active_thread_peak"],
                "voluntary_ctx_switches": message["voluntary_ctx_switches"],
                "involuntary_ctx_switches": message["involuntary_ctx_switches"],
                "voluntary_ctx_switches_per_s": message[
                    "voluntary_ctx_switches_per_s"
                ],
                "involuntary_ctx_switches_per_s": message[
                    "involuntary_ctx_switches_per_s"
                ],
                "minor_page_faults": message["minor_page_faults"],
                "major_page_faults": message["major_page_faults"],
                "minor_page_faults_per_s": message["minor_page_faults_per_s"],
                "major_page_faults_per_s": message["major_page_faults_per_s"],
                "perf_available": message["perf_available"],
                "perf_event_paranoid": message["perf_event_paranoid"],
                "perf_stat_works": message["perf_stat_works"],
                "perf_status": message["perf_status"],
                "perf_counter_status": message["perf_counter_status"],
                "cpu_core_perf_counter_status": message[
                    "cpu_core_perf_counter_status"
                ],
                "cycles": message["cycles"],
                "instructions": message["instructions"],
                "uops_executed": message["uops_executed"],
                "uops_issued": message["uops_issued"],
                "resource_stalls_scoreboard": message[
                    "resource_stalls_scoreboard"
                ],
                "resource_stalls_store_buffer": message[
                    "resource_stalls_store_buffer"
                ],
                "stall_cycles_l1d_miss": message["stall_cycles_l1d_miss"],
                "stall_cycles_l2_miss": message["stall_cycles_l2_miss"],
                "cache_references": message["cache_references"],
                "cache_misses": message["cache_misses"],
                "l1d_loads": message["l1d_loads"],
                "l1d_load_misses": message["l1d_load_misses"],
                "llc_loads": message["llc_loads"],
                "llc_load_misses": message["llc_load_misses"],
                "dtlb_loads": message["dtlb_loads"],
                "dtlb_load_misses": message["dtlb_load_misses"],
                "ipc": message["ipc"],
                "cycles_per_flop": message["cycles_per_flop"],
                "flops_per_cycle": message["flops_per_cycle"],
                "instructions_per_flop": message["instructions_per_flop"],
                "uops_executed_per_cycle": message["uops_executed_per_cycle"],
                "uops_issued_per_cycle": message["uops_issued_per_cycle"],
                "uops_executed_per_flop": message["uops_executed_per_flop"],
                "uops_issued_per_flop": message["uops_issued_per_flop"],
                "scoreboard_stalls_per_cycle": message[
                    "scoreboard_stalls_per_cycle"
                ],
                "store_buffer_stalls_per_cycle": message[
                    "store_buffer_stalls_per_cycle"
                ],
                "l1d_miss_stall_cycles_per_cycle": message[
                    "l1d_miss_stall_cycles_per_cycle"
                ],
                "l2_miss_stall_cycles_per_cycle": message[
                    "l2_miss_stall_cycles_per_cycle"
                ],
                "cache_miss_rate": message["cache_miss_rate"],
                "l1d_miss_rate": message["l1d_miss_rate"],
                "llc_miss_rate": message["llc_miss_rate"],
                "dtlb_miss_rate": message["dtlb_miss_rate"],
                "l1d_misses_per_gflop": message["l1d_misses_per_gflop"],
                "llc_misses_per_gflop": message["llc_misses_per_gflop"],
                "dtlb_misses_per_gflop": message["dtlb_misses_per_gflop"],
                "memory_bandwidth_status": message["memory_bandwidth_status"],
                "dram_read_bytes": message["dram_read_bytes"],
                "dram_write_bytes": message["dram_write_bytes"],
                "dram_total_bytes": message["dram_total_bytes"],
                "dram_read_gb_s": message["dram_read_gb_s"],
                "dram_write_gb_s": message["dram_write_gb_s"],
                "dram_total_gb_s": message["dram_total_gb_s"],
                "bytes_per_flop": message["bytes_per_flop"],
                "run_min_selected_mhz": finished_run_min_selected_mhz,
                "run_avg_selected_mhz": finished_run_avg_selected_mhz,
                "run_max_selected_mhz": finished_run_max_selected_mhz,
                "cpu_affinity_count": message["cpu_affinity_count"],
                "cpu_affinity_matches_expected": message[
                    "cpu_affinity_matches_expected"
                ],
                "max_abs_error": message["max_abs_error"],
                "status": "ok",
            }
            monitor_results.append(finished_job_row)
            results_changed = True
            set_current_method(None)
            set_pid(monitor_proc.pid if monitor_proc is not None else None)
            set_run_started_at(None)
            set_sampling_active(False)
            set_stage("prepared")
            set_status(
                f"Finished `{finished_display_method_name}` with "
                f"{monitor_active_job.aggregation_mode if monitor_active_job is not None else 'aggregate'} "
                f"{message['elapsed_s']:.6f} s at {message['gflops']:.3f} GFLOP/s."
            )
            continue

        if event_type == "roofline_calibration_started":
            set_stage("roofline_calibration")
            set_status("Calibrating roofline memory bandwidth.")
            continue

        if event_type == "roofline_calibration_finished":
            set_roofline_calibration(message["calibration"])
            set_stage("roofline_calibrated")
            set_status(
                "Roofline memory bandwidth calibration completed at "
                f"{message['calibration']['bandwidth_gb_s']:.2f} GB/s."
            )
            continue

        if event_type == "roofline_calibration_failed":
            set_roofline_calibration(
                {
                    "status": "error",
                    "calibration_path": (
                        "src.calibration.memory.calibrate_memory_bandwidth"
                    ),
                    "message": message["message"],
                }
            )
            set_stage("roofline_calibration_failed")
            set_status(f"Roofline calibration failed: {message['message']}")
            continue

        if event_type == "all_done":
            set_stage("done")
            set_status("All enabled multiply methods completed.")
            continue

        if event_type == "error":
            method = message.get("method")
            display_method = (
                format_method_display_name(method) if method is not None else "unknown"
            )
            if monitor_active_job is not None:
                monitor_results.append(
                    {
                        "m": monitor_active_job.m,
                        "k": monitor_active_job.k,
                        "n": monitor_active_job.n,
                        "dtype": monitor_active_job.dtype_name,
                        "monitoring_profile": monitor_active_job.monitoring_profile,
                        "cpu_affinity_name": monitor_active_job.cpu_affinity_name,
                        "cpu_affinity_cpu_ids": monitor_active_job.cpu_affinity_cpu_ids,
                        "cpu_thread_count": monitor_active_job.cpu_thread_count,
                        "warmup_repeats": monitor_active_job.warmup_repeats,
                        "warmup_m": monitor_active_job.warmup_m or monitor_active_job.m,
                        "warmup_k": monitor_active_job.warmup_k or monitor_active_job.k,
                        "warmup_n": monitor_active_job.warmup_n or monitor_active_job.n,
                        "timed_repeats": monitor_active_job.timed_repeats,
                        "aggregation_mode": monitor_active_job.aggregation_mode,
                        "method": display_method,
                        "method_key": method or "unknown",
                        "elapsed_s": None,
                        "gflops": None,
                        "peak_rss_mb": get_active_peak_mb(),
                        "cpu_user_s": None,
                        "cpu_system_s": None,
                        "cpu_total_s": None,
                        "avg_cpu_percent": None,
                        "effective_cpu_cores": None,
                        "selected_cpu_util_percent": None,
                        "process_thread_peak": None,
                        "active_thread_peak": None,
                        "voluntary_ctx_switches": None,
                        "involuntary_ctx_switches": None,
                        "voluntary_ctx_switches_per_s": None,
                        "involuntary_ctx_switches_per_s": None,
                        "minor_page_faults": None,
                        "major_page_faults": None,
                        "minor_page_faults_per_s": None,
                        "major_page_faults_per_s": None,
                        "perf_available": None,
                        "perf_event_paranoid": None,
                        "perf_stat_works": None,
                        "perf_status": None,
                        "perf_counter_status": None,
                        "cpu_core_perf_counter_status": None,
                        "cycles": None,
                        "instructions": None,
                        "uops_executed": None,
                        "uops_issued": None,
                        "resource_stalls_scoreboard": None,
                        "resource_stalls_store_buffer": None,
                        "stall_cycles_l1d_miss": None,
                        "stall_cycles_l2_miss": None,
                        "cache_references": None,
                        "cache_misses": None,
                        "l1d_loads": None,
                        "l1d_load_misses": None,
                        "llc_loads": None,
                        "llc_load_misses": None,
                        "dtlb_loads": None,
                        "dtlb_load_misses": None,
                        "ipc": None,
                        "cycles_per_flop": None,
                        "flops_per_cycle": None,
                        "instructions_per_flop": None,
                        "uops_executed_per_cycle": None,
                        "uops_issued_per_cycle": None,
                        "uops_executed_per_flop": None,
                        "uops_issued_per_flop": None,
                        "scoreboard_stalls_per_cycle": None,
                        "store_buffer_stalls_per_cycle": None,
                        "l1d_miss_stall_cycles_per_cycle": None,
                        "l2_miss_stall_cycles_per_cycle": None,
                        "cache_miss_rate": None,
                        "l1d_miss_rate": None,
                        "llc_miss_rate": None,
                        "dtlb_miss_rate": None,
                        "l1d_misses_per_gflop": None,
                        "llc_misses_per_gflop": None,
                        "dtlb_misses_per_gflop": None,
                        "memory_bandwidth_status": None,
                        "dram_read_bytes": None,
                        "dram_write_bytes": None,
                        "dram_total_bytes": None,
                        "dram_read_gb_s": None,
                        "dram_write_gb_s": None,
                        "dram_total_gb_s": None,
                        "bytes_per_flop": None,
                        "run_min_selected_mhz": None,
                        "run_avg_selected_mhz": None,
                        "run_max_selected_mhz": None,
                        "cpu_affinity_count": None,
                        "cpu_affinity_matches_expected": None,
                        "max_abs_error": None,
                        "status": f"error: {message['message']}",
                    }
                )
                results_changed = True
            set_active_peak_mb(0.0)
            set_current_method(None)
            set_run_started_at(None)
            set_sampling_active(False)
            set_stage("error")
            set_status(message["message"])

    if (
        monitor_active_job is not None
        and monitor_active_job.monitoring_profile in {"standard", "diagnostic"}
        and get_current_method() is not None
        and run_started_at is not None
    ):
        cpu_frequency_summary = read_selected_cpu_frequency_summary(
            discovered_system["cpu"],
            monitor_active_job.cpu_affinity_cpu_ids,
        )
        monitor_cpu_frequency_history.append(
            {
                "time_s": perf_counter() - run_started_at,
                "avg_p_core_mhz": cpu_frequency_summary["avg_p_core_mhz"],
                "avg_e_core_mhz": cpu_frequency_summary["avg_e_core_mhz"],
                "avg_standard_core_mhz": cpu_frequency_summary["avg_standard_core_mhz"],
                "min_selected_mhz": cpu_frequency_summary["min_selected_mhz"],
                "avg_selected_mhz": cpu_frequency_summary["avg_selected_mhz"],
                "max_selected_mhz": cpu_frequency_summary["max_selected_mhz"],
                "method": format_method_display_name(get_current_method()),
                "method_key": get_current_method(),
            }
        )
        cpu_frequency_history_changed = True

    if history_changed:
        set_history(monitor_history)

    if cpu_frequency_history_changed:
        set_cpu_frequency_history(monitor_cpu_frequency_history)

    if results_changed:
        set_results(monitor_results)

    if monitor_proc is not None and not monitor_proc.is_alive():
        monitor_proc.join(timeout=0.1)
        exit_code = monitor_proc.exitcode
        set_events(None)
        set_pid(None)
        set_proc(None)
        set_running(False)
        set_run_started_at(None)
        set_sampling_active(False)
        set_current_method(None)

        if exit_code not in (0, None) and get_stage() != "error":
            set_stage("error")
            set_status(f"Worker exited with code {exit_code}.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Monitors
    """)
    return


@app.cell(hide_code=True)
def _(get_active_job, get_history, go, mo, pd):
    memory_history = get_history()
    memory_df = pd.DataFrame(memory_history)

    if memory_df.empty:
        memory_plot_view = mo.md("No samples recorded yet.")
    else:
        memory_figure = go.Figure()
        memory_plot_method_name = memory_df["method"].iloc[-1]
        memory_method_df = memory_df[memory_df["method"] == memory_plot_method_name]
        memory_figure.add_trace(
            go.Scatter(
                x=memory_method_df["time_s"],
                y=memory_method_df["rss_mb"],
                name=f"{memory_plot_method_name} RSS MB",
                mode="lines",
                line={"width": 2},
            )
        )
        memory_peak_idx = memory_method_df["rss_mb"].idxmax()
        memory_peak_sample = memory_method_df.loc[memory_peak_idx]
        memory_figure.add_trace(
            go.Scatter(
                x=[memory_peak_sample["time_s"]],
                y=[memory_peak_sample["rss_mb"]],
                name=f"Peak RSS {memory_peak_sample['rss_mb']:.2f} MB",
                mode="markers",
                marker={"size": 10, "symbol": "diamond"},
            )
        )

        memory_active_job = get_active_job()
        if memory_active_job is not None:
            memory_min_x = memory_method_df["time_s"].min()
            memory_max_x = memory_method_df["time_s"].max()
            if memory_min_x == memory_max_x:
                memory_max_x = memory_min_x + 1.0e-9
            memory_figure.add_trace(
                go.Scatter(
                    x=[memory_min_x, memory_max_x],
                    y=[
                        memory_active_job.minimum_live_mb,
                        memory_active_job.minimum_live_mb,
                    ],
                    name=(
                        "A+B+C footprint "
                        f"{memory_active_job.minimum_live_mb:.2f} MB"
                    ),
                    mode="lines",
                    line={"width": 2, "dash": "dash"},
                )
            )

        memory_figure.update_layout(
            title=f"Live memory usage: {memory_plot_method_name}",
            xaxis_title="Multiply elapsed time (s)",
            yaxis_title="Worker RSS (MB)",
            height=450,
            showlegend=True,
        )
        memory_figure.update_yaxes(rangemode="tozero")
        memory_plot_view = mo.ui.plotly(memory_figure)

    memory_plot_view

    return


@app.cell(hide_code=True)
def _(get_active_job, get_history, go, mo, pd):
    process_samples = get_history()
    process_df = pd.DataFrame(process_samples)

    if process_df.empty or "cpu_percent" not in process_df:
        process_cpu_plot_view = mo.md("")
    else:
        process_cpu_figure = go.Figure()
        process_cpu_plot_method_name = process_df["method"].iloc[-1]
        process_cpu_method_df = process_df[
            process_df["method"] == process_cpu_plot_method_name
        ].sort_values("time_s")
        process_cpu_active_job = get_active_job()
        process_cpu_figure.add_trace(
            go.Scatter(
                x=process_cpu_method_df["time_s"],
                y=process_cpu_method_df["cpu_percent"],
                name="Process CPU",
                mode="lines",
                line={"width": 2},
            )
        )
        if (
            "thread_count" in process_cpu_method_df
            and process_cpu_method_df["thread_count"].notna().any()
        ):
            process_cpu_figure.add_trace(
                go.Scatter(
                    x=process_cpu_method_df["time_s"],
                    y=process_cpu_method_df["thread_count"],
                    name="Process OS threads",
                    mode="lines",
                    line={"width": 2, "dash": "dot"},
                    yaxis="y2",
                )
            )
        if (
            "active_thread_count" in process_cpu_method_df
            and process_cpu_method_df["active_thread_count"].notna().any()
        ):
            process_cpu_figure.add_trace(
                go.Scatter(
                    x=process_cpu_method_df["time_s"],
                    y=process_cpu_method_df["active_thread_count"],
                    name="Active CPU threads",
                    mode="lines",
                    line={"width": 2},
                    yaxis="y2",
                )
            )
        if process_cpu_active_job is not None:
            process_cpu_selected_cpu_count = process_cpu_active_job.cpu_thread_count
            process_cpu_figure.add_trace(
                go.Scatter(
                    x=[
                        process_cpu_method_df["time_s"].min(),
                        process_cpu_method_df["time_s"].max(),
                    ],
                    y=[
                        process_cpu_selected_cpu_count,
                        process_cpu_selected_cpu_count,
                    ],
                    name="Selected logical CPUs",
                    mode="lines",
                    line={"width": 2, "dash": "dash"},
                    yaxis="y2",
                )
            )

        process_cpu_figure.update_layout(
            title=f"Live process CPU usage: {process_cpu_plot_method_name}",
            xaxis_title="Multiply elapsed time (s)",
            yaxis_title="Process CPU (%)",
            yaxis2={
                "title": "OS threads / selected logical CPUs",
                "overlaying": "y",
                "side": "right",
                "rangemode": "tozero",
            },
            height=450,
            showlegend=True,
        )
        process_cpu_figure.update_yaxes(rangemode="tozero")
        process_cpu_plot_view = mo.ui.plotly(process_cpu_figure)

    process_cpu_plot_view

    return


@app.cell(hide_code=True)
def _(get_history, go, mo, pd):
    context_switch_samples = get_history()
    context_switch_df = pd.DataFrame(context_switch_samples)

    if ( 
        context_switch_df.empty
        or "voluntary_ctx_switches_per_s" not in context_switch_df
        or not context_switch_df["voluntary_ctx_switches_per_s"].notna().any()
        ):
        context_switch_plot_view = mo.md("")
    else:
        context_switch_figure = go.Figure()
        context_switch_plot_method_name = context_switch_df["method"].iloc[-1]
        context_switch_method_df = context_switch_df[
            context_switch_df["method"] == context_switch_plot_method_name
        ].sort_values("time_s")
        context_switch_figure.add_trace(
            go.Scatter(
                x=context_switch_method_df["time_s"],
                y=context_switch_method_df["voluntary_ctx_switches_per_s"],
                name="Voluntary context switches/s",
                mode="lines",
                line={"width": 2},
            )
        )
        context_switch_figure.add_trace(
            go.Scatter(
                x=context_switch_method_df["time_s"],
                y=context_switch_method_df["involuntary_ctx_switches_per_s"],
                name="Involuntary context switches/s",
                mode="lines",
                line={"width": 2},
            )
        )

        context_switch_figure.update_layout(
            title=f"Live context switches: {context_switch_plot_method_name}",
            xaxis_title="Multiply elapsed time (s)",
            yaxis_title="Context switches/s",
            height=450,
            showlegend=True,
        )
        context_switch_figure.update_yaxes(rangemode="tozero")
        context_switch_plot_view = mo.ui.plotly(context_switch_figure)

    context_switch_plot_view

    return


@app.cell(hide_code=True)
def _(get_cpu_frequency_history, go, mo, pd):
    cpu_frequency_samples = get_cpu_frequency_history()
    cpu_frequency_df = pd.DataFrame(cpu_frequency_samples)

    if cpu_frequency_df.empty:
        cpu_frequency_plot_view = mo.md("")
    else:
        cpu_frequency_figure = go.Figure()
        cpu_frequency_plot_method_name = cpu_frequency_df["method"].iloc[-1]
        cpu_frequency_method_df = cpu_frequency_df[
            cpu_frequency_df["method"] == cpu_frequency_plot_method_name
        ].sort_values("time_s")
        if "avg_p_core_mhz" in cpu_frequency_method_df and cpu_frequency_method_df[
            "avg_p_core_mhz"
        ].notna().any():
            cpu_frequency_figure.add_trace(
                go.Scatter(
                    x=cpu_frequency_method_df["time_s"],
                    y=cpu_frequency_method_df["avg_p_core_mhz"],
                    name="Selected P-core average MHz",
                    mode="lines+markers",
                    line={"width": 2},
                    marker={"size": 5},
                )
            )
        if "avg_e_core_mhz" in cpu_frequency_method_df and cpu_frequency_method_df[
            "avg_e_core_mhz"
        ].notna().any():
            cpu_frequency_figure.add_trace(
                go.Scatter(
                    x=cpu_frequency_method_df["time_s"],
                    y=cpu_frequency_method_df["avg_e_core_mhz"],
                    name="Selected E-core average MHz",
                    mode="lines+markers",
                    line={"width": 2},
                    marker={"size": 5},
                )
            )
        if (
            "avg_standard_core_mhz" in cpu_frequency_method_df
            and cpu_frequency_method_df[
                "avg_standard_core_mhz"
            ].notna().any()
        ):
            cpu_frequency_figure.add_trace(
                go.Scatter(
                    x=cpu_frequency_method_df["time_s"],
                    y=cpu_frequency_method_df["avg_standard_core_mhz"],
                    name="Selected core average MHz",
                    mode="lines+markers",
                    line={"width": 2},
                    marker={"size": 5},
                )
            )
        if "min_selected_mhz" in cpu_frequency_method_df and cpu_frequency_method_df[
            "min_selected_mhz"
        ].notna().any():
            cpu_frequency_figure.add_trace(
                go.Scatter(
                    x=cpu_frequency_method_df["time_s"],
                    y=cpu_frequency_method_df["min_selected_mhz"],
                    name="Selected min MHz",
                    mode="lines+markers",
                    line={"width": 1, "dash": "dot"},
                    marker={"size": 5},
                )
            )
        if "avg_selected_mhz" in cpu_frequency_method_df and cpu_frequency_method_df[
            "avg_selected_mhz"
        ].notna().any():
            cpu_frequency_figure.add_trace(
                go.Scatter(
                    x=cpu_frequency_method_df["time_s"],
                    y=cpu_frequency_method_df["avg_selected_mhz"],
                    name="Selected average MHz",
                    mode="lines+markers",
                    line={"width": 2, "dash": "dash"},
                    marker={"size": 5},
                )
            )
        if "max_selected_mhz" in cpu_frequency_method_df and cpu_frequency_method_df[
            "max_selected_mhz"
        ].notna().any():
            cpu_frequency_figure.add_trace(
                go.Scatter(
                    x=cpu_frequency_method_df["time_s"],
                    y=cpu_frequency_method_df["max_selected_mhz"],
                    name="Selected max MHz",
                    mode="lines+markers",
                    line={"width": 1, "dash": "dot"},
                    marker={"size": 5},
                )
            )

        cpu_frequency_figure.update_layout(
            title=f"Live CPU frequency: {cpu_frequency_plot_method_name}",
            xaxis_title="Benchmark elapsed time (s)",
            yaxis_title="Frequency (MHz)",
            height=450,
            showlegend=True,
        )
        cpu_frequency_figure.update_yaxes(rangemode="tozero")
        cpu_frequency_plot_view = mo.ui.plotly(cpu_frequency_figure)

    cpu_frequency_plot_view

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Results
    """)
    return


@app.cell(hide_code=True)
def _(
    compute_arithmetic_intensity_flops_per_byte,
    compute_theoretical_flops_per_cycle,
    compute_vector_compute_efficiency_percent,
    discovered_system,
    get_active_job,
    get_roofline_calibration,
    get_results,
    mo,
    pd,
):
    benchmark_results = get_results()

    if not benchmark_results:
        results_view = mo.md("No samples recorded yet.")
    else:
        results_df = pd.DataFrame(benchmark_results)
        if "monitoring_profile" not in results_df:
            results_df["monitoring_profile"] = "unknown"
        results_df = results_df.reset_index(drop=True)
        results_df.insert(0, "result_id", range(1, len(results_df) + 1))

        results_active_job = get_active_job()

        def results_row_dtype(row):
            row_dtype = row.get("dtype")
            if row_dtype:
                return row_dtype
            if results_active_job is not None:
                return results_active_job.dtype_name
            return None

        def results_row_cpu_ids(row):
            row_cpu_ids = row.get("cpu_affinity_cpu_ids")
            if isinstance(row_cpu_ids, tuple):
                return row_cpu_ids
            if isinstance(row_cpu_ids, list):
                return tuple(row_cpu_ids)
            if results_active_job is not None:
                return results_active_job.cpu_affinity_cpu_ids
            return None

        def results_row_cpu_thread_count(row, row_cpu_ids):
            row_cpu_thread_count = row.get("cpu_thread_count")
            if row_cpu_thread_count is not None and not pd.isna(
                row_cpu_thread_count
            ):
                return int(row_cpu_thread_count)
            if results_active_job is not None:
                return results_active_job.cpu_thread_count
            if row_cpu_ids is not None:
                return len(row_cpu_ids)
            return None

        results_vectorization_columns = [
            "theoretical_flops_per_cycle",
            "vector_compute_efficiency_percent",
        ]
        for results_vectorization_column in results_vectorization_columns:
            results_df[results_vectorization_column] = None

        if "flops_per_cycle" in results_df:
            results_vectorization_diagnostic_mask = (
                results_df["monitoring_profile"] == "diagnostic"
            )
            for (
                results_vectorization_index,
                results_vectorization_row,
            ) in results_df.loc[results_vectorization_diagnostic_mask].iterrows():
                results_vectorization_dtype = results_row_dtype(
                    results_vectorization_row
                )
                results_vectorization_cpu_ids = results_row_cpu_ids(
                    results_vectorization_row
                )
                results_vectorization_cpu_thread_count = (
                    results_row_cpu_thread_count(
                        results_vectorization_row,
                        results_vectorization_cpu_ids,
                    )
                )
                if (
                    results_vectorization_dtype is None
                    or results_vectorization_cpu_ids is None
                    or results_vectorization_cpu_thread_count is None
                ):
                    continue
                results_theoretical_flops_per_cycle = (
                    compute_theoretical_flops_per_cycle(
                        discovered_system["cpu"],
                        results_vectorization_dtype,
                        cpu_ids=results_vectorization_cpu_ids,
                        cpu_thread_count=results_vectorization_cpu_thread_count,
                    )
                )
                results_vectorization_efficiency_percent = (
                    compute_vector_compute_efficiency_percent(
                        results_vectorization_row["flops_per_cycle"],
                        results_theoretical_flops_per_cycle,
                    )
                )
                results_df.loc[
                    results_vectorization_index,
                    "theoretical_flops_per_cycle",
                ] = results_theoretical_flops_per_cycle
                results_df.loc[
                    results_vectorization_index,
                    "vector_compute_efficiency_percent",
                ] = results_vectorization_efficiency_percent

        results_roofline_columns = [
            "arithmetic_intensity_flops_per_byte",
        ]
        for results_roofline_column in results_roofline_columns:
            results_df[results_roofline_column] = None

        results_roofline_required_columns = {
            "monitoring_profile",
            "bytes_per_flop",
        }
        if results_roofline_required_columns.issubset(results_df.columns):
            results_roofline_diagnostic_mask = (
                results_df["monitoring_profile"] == "diagnostic"
            )
            for results_roofline_index, results_roofline_row in results_df.loc[
                results_roofline_diagnostic_mask
            ].iterrows():
                results_df.loc[
                    results_roofline_index,
                    "arithmetic_intensity_flops_per_byte",
                ] = compute_arithmetic_intensity_flops_per_byte(
                    results_roofline_row["bytes_per_flop"]
                )

        results_configuration_columns = [
            "m",
            "k",
            "n",
            "dtype",
            "monitoring_profile",
            "cpu_affinity_name",
            "cpu_affinity_cpu_ids",
            "cpu_thread_count",
            "warmup_repeats",
            "warmup_m",
            "warmup_k",
            "warmup_n",
            "timed_repeats",
            "aggregation_mode",
        ]
        results_metric_key_columns = ["result_id", "method"]

        def results_existing_columns(column_names):
            return [column for column in column_names if column in results_df]

        def results_format_table(table_df):
            formatted_table = table_df.copy()
            for column in ("elapsed_s", "cpu_user_s", "cpu_system_s", "cpu_total_s"):
                if column in formatted_table:
                    formatted_table[column] = formatted_table[column].map(
                        lambda value: "" if pd.isna(value) else f"{value:.6f}"
                    )
            if "gflops" in formatted_table:
                formatted_table["gflops"] = formatted_table["gflops"].map(
                    lambda value: "" if pd.isna(value) else f"{value:.3f}"
                )
            if "peak_rss_mb" in formatted_table:
                formatted_table["peak_rss_mb"] = formatted_table["peak_rss_mb"].map(
                    lambda value: "" if pd.isna(value) else f"{value:.2f}"
                )
            for column in (
                "avg_cpu_percent",
                "selected_cpu_util_percent",
                "vector_compute_efficiency_percent",
            ):
                if column in formatted_table:
                    formatted_table[column] = formatted_table[column].map(
                        lambda value: "" if pd.isna(value) else f"{value:.1f}"
                    )
            if "effective_cpu_cores" in formatted_table:
                formatted_table["effective_cpu_cores"] = formatted_table[
                    "effective_cpu_cores"
                ].map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
            for column in (
                "process_thread_peak",
                "active_thread_peak",
                "voluntary_ctx_switches",
                "involuntary_ctx_switches",
                "minor_page_faults",
                "major_page_faults",
                "perf_event_paranoid",
                "cycles",
                "instructions",
                "uops_executed",
                "uops_issued",
                "resource_stalls_scoreboard",
                "resource_stalls_store_buffer",
                "stall_cycles_l1d_miss",
                "stall_cycles_l2_miss",
                "cache_references",
                "cache_misses",
                "l1d_loads",
                "l1d_load_misses",
                "llc_loads",
                "llc_load_misses",
                "dtlb_loads",
                "dtlb_load_misses",
                "dram_read_bytes",
                "dram_write_bytes",
                "dram_total_bytes",
                "cpu_affinity_count",
                "cpu_thread_count",
                "warmup_repeats",
                "warmup_m",
                "warmup_k",
                "warmup_n",
                "timed_repeats",
            ):
                if column in formatted_table:
                    formatted_table[column] = formatted_table[column].map(
                        lambda value: "" if pd.isna(value) else f"{int(value)}"
                    )
            for column in (
                "voluntary_ctx_switches_per_s",
                "involuntary_ctx_switches_per_s",
                "minor_page_faults_per_s",
                "major_page_faults_per_s",
                "ipc",
                "cycles_per_flop",
                "flops_per_cycle",
                "instructions_per_flop",
                "uops_executed_per_cycle",
                "uops_issued_per_cycle",
                "uops_executed_per_flop",
                "uops_issued_per_flop",
                "scoreboard_stalls_per_cycle",
                "store_buffer_stalls_per_cycle",
                "l1d_miss_stall_cycles_per_cycle",
                "l2_miss_stall_cycles_per_cycle",
                "theoretical_flops_per_cycle",
                "cache_miss_rate",
                "l1d_miss_rate",
                "llc_miss_rate",
                "dtlb_miss_rate",
                "l1d_misses_per_gflop",
                "llc_misses_per_gflop",
                "dtlb_misses_per_gflop",
                "dram_read_gb_s",
                "dram_write_gb_s",
                "dram_total_gb_s",
                "bytes_per_flop",
                "arithmetic_intensity_flops_per_byte",
            ):
                if column in formatted_table:
                    formatted_table[column] = formatted_table[column].map(
                        lambda value: "" if pd.isna(value) else f"{value:.2f}"
                    )
            for column in (
                "run_min_selected_mhz",
                "run_avg_selected_mhz",
                "run_max_selected_mhz",
            ):
                if column in formatted_table:
                    formatted_table[column] = formatted_table[column].map(
                        lambda value: "" if pd.isna(value) else f"{value:.0f}"
                    )
            if "cpu_affinity_matches_expected" in formatted_table:
                formatted_table["cpu_affinity_matches_expected"] = formatted_table[
                    "cpu_affinity_matches_expected"
                ].map(lambda value: "" if pd.isna(value) else str(bool(value)))
            if "cpu_affinity_cpu_ids" in formatted_table:
                formatted_table["cpu_affinity_cpu_ids"] = formatted_table[
                    "cpu_affinity_cpu_ids"
                ].map(
                    lambda value: (
                        ", ".join(str(cpu_id) for cpu_id in value)
                        if isinstance(value, (list, tuple))
                        else value
                    )
                )
            for column in ("perf_available", "perf_stat_works"):
                if column in formatted_table:
                    formatted_table[column] = formatted_table[column].map(
                        lambda value: "" if pd.isna(value) else str(bool(value))
                    )
            if "max_abs_error" in formatted_table:
                formatted_table["max_abs_error"] = formatted_table[
                    "max_abs_error"
                ].map(lambda value: "" if pd.isna(value) else f"{value:.3e}")
            return formatted_table

        def results_table_markdown(title, table_df, column_names):
            table_columns = results_existing_columns(column_names)
            if table_df.empty or not table_columns:
                return ""
            return (
                f"**{title}**\n\n"
                + results_format_table(table_df[table_columns]).to_markdown(
                    index=False
                )
            )

        def results_roofline_calibration_markdown():
            calibration = get_roofline_calibration()
            if calibration is None:
                return "Roofline calibration: not available yet."
            if calibration.get("status") != "ok":
                return (
                    "Roofline calibration failed: "
                    f"`{calibration.get('message', 'unknown calibration error')}`"
                )
            calibration_df = pd.DataFrame(
                [
                    {
                        "calibration path/method": calibration.get(
                            "calibration_path",
                            "src.calibration.memory.calibrate_memory_bandwidth",
                        ),
                        "kernel": calibration.get("kernel", ""),
                        "calibrated bandwidth GB/s": (
                            f"{calibration['bandwidth_gb_s']:.2f}"
                        ),
                    }
                ]
            )
            return calibration_df.to_markdown(index=False)

        def results_roofline_analysis_markdown(table_df):
            table_columns = results_existing_columns(
                results_metric_key_columns
                + [
                    "gflops",
                    "dram_total_gb_s",
                    "arithmetic_intensity_flops_per_byte",
                ]
            )
            if table_df.empty or not table_columns:
                return ""
            return (
                results_roofline_calibration_markdown()
                + "\n\n"
                + results_format_table(table_df[table_columns]).to_markdown(
                    index=False
                )
            )

        results_sections = []
        results_sections.append(
            results_table_markdown(
                "Benchmark Summary",
                results_df,
                results_metric_key_columns
                + [
                    "elapsed_s",
                    "gflops",
                    "max_abs_error",
                    "status",
                ],
            )
        )

        standard_results_df = results_df[
            results_df["monitoring_profile"].isin(["standard", "diagnostic"])
        ]
        if not standard_results_df.empty:
            results_sections.append(
                results_table_markdown(
                    "Resource Usage",
                    standard_results_df,
                    results_metric_key_columns
                    + [
                        "peak_rss_mb",
                        "cpu_user_s",
                        "cpu_system_s",
                        "cpu_total_s",
                        "effective_cpu_cores",
                        "selected_cpu_util_percent",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Frequency Summary",
                    standard_results_df,
                    results_metric_key_columns
                    + [
                        "run_min_selected_mhz",
                        "run_avg_selected_mhz",
                        "run_max_selected_mhz",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Page Faults",
                    standard_results_df,
                    results_metric_key_columns
                    + [
                        "minor_page_faults",
                        "major_page_faults",
                        "minor_page_faults_per_s",
                        "major_page_faults_per_s",
                    ],
                )
            )

        diagnostic_results_df = results_df[
            results_df["monitoring_profile"] == "diagnostic"
        ]
        if not diagnostic_results_df.empty:
            results_sections.append(
                results_table_markdown(
                    "Thread Diagnostics",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "process_thread_peak",
                        "active_thread_peak",
                        "cpu_affinity_count",
                        "cpu_affinity_matches_expected",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Context-Switch Diagnostics",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "voluntary_ctx_switches",
                        "involuntary_ctx_switches",
                        "voluntary_ctx_switches_per_s",
                        "involuntary_ctx_switches_per_s",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Hardware Counters",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "cycles",
                        "instructions",
                        "ipc",
                        "cycles_per_flop",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Uop Counters",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "uops_executed",
                        "uops_issued",
                        "uops_executed_per_cycle",
                        "uops_issued_per_cycle",
                        "uops_executed_per_flop",
                        "uops_issued_per_flop",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Stall Counters",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "resource_stalls_scoreboard",
                        "resource_stalls_store_buffer",
                        "scoreboard_stalls_per_cycle",
                        "store_buffer_stalls_per_cycle",
                        "stall_cycles_l1d_miss",
                        "stall_cycles_l2_miss",
                        "l1d_miss_stall_cycles_per_cycle",
                        "l2_miss_stall_cycles_per_cycle",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Vectorization Diagnostics",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "flops_per_cycle",
                        "theoretical_flops_per_cycle",
                        "vector_compute_efficiency_percent",
                        "instructions_per_flop",
                        "ipc",
                        "cycles_per_flop",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Cache Counters",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "cache_references",
                        "cache_misses",
                        "cache_miss_rate",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Cache/TLB Behavior",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "l1d_loads",
                        "l1d_load_misses",
                        "l1d_miss_rate",
                        "llc_loads",
                        "llc_load_misses",
                        "llc_miss_rate",
                        "dtlb_loads",
                        "dtlb_load_misses",
                        "dtlb_miss_rate",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Cache/TLB Miss Density",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "l1d_misses_per_gflop",
                        "llc_misses_per_gflop",
                        "dtlb_misses_per_gflop",
                    ],
                )
            )
            results_sections.append(
                results_table_markdown(
                    "Memory Bandwidth",
                    diagnostic_results_df,
                    results_metric_key_columns
                    + [
                        "dram_read_bytes",
                        "dram_write_bytes",
                        "dram_total_bytes",
                        "dram_read_gb_s",
                        "dram_write_gb_s",
                        "dram_total_gb_s",
                        "bytes_per_flop",
                        "memory_bandwidth_status",
                    ],
                )
            )
            results_sections.append(
                "## Roofline Analysis \n\n"
            )
            results_sections.append(
                results_roofline_analysis_markdown(diagnostic_results_df)
            )

        results_view = mo.md(
            "\n\n".join(section for section in results_sections if section)
        )

    results_view
    return


@app.cell(hide_code=True)
def _(
    compute_arithmetic_intensity_flops_per_byte,
    compute_theoretical_peak_summary,
    discovered_system,
    get_active_job,
    get_roofline_calibration,
    get_results,
    go,
    math,
    mo,
    pd,
):
    roofline_plot_results = get_results()
    roofline_plot_active_job = get_active_job()

    if not roofline_plot_results:
            roofline_plot_view = mo.md(
                    "## Roofline Analysis \n\n"
                    "No results available yet. For roofline analysis run in diagnostic mode."
                )
    else:
        roofline_plot_df = pd.DataFrame(roofline_plot_results)
        roofline_plot_required_columns = {
            "monitoring_profile",
            "method",
            "gflops",
            "bytes_per_flop",
            "dram_total_gb_s",
        }
        if not roofline_plot_required_columns.issubset(roofline_plot_df.columns):
            roofline_plot_view = mo.md(
                "Run the diagnostic monitoring profile to collect roofline inputs."
            )
        else:
            roofline_plot_df = roofline_plot_df[
                roofline_plot_df["monitoring_profile"] == "diagnostic"
            ].copy()
            for roofline_plot_column in (
                "gflops",
                "bytes_per_flop",
                "dram_total_gb_s",
            ):
                roofline_plot_df[roofline_plot_column] = pd.to_numeric(
                    roofline_plot_df[roofline_plot_column],
                    errors="coerce",
                )
            roofline_plot_df = roofline_plot_df.dropna(
                subset=["gflops", "bytes_per_flop", "dram_total_gb_s"]
            )
            roofline_plot_df = roofline_plot_df[
                (roofline_plot_df["gflops"] > 0.0)
                & (roofline_plot_df["bytes_per_flop"] > 0.0)
                & (roofline_plot_df["dram_total_gb_s"] > 0.0)
            ].copy()

            if roofline_plot_df.empty:
                roofline_plot_view = mo.md(
                    "No complete diagnostic roofline inputs are available yet. For roofline analysis run in diagnostic mode."
                )
            else:
                def roofline_plot_row_cpu_ids(row):
                    row_cpu_ids = row.get("cpu_affinity_cpu_ids")
                    if isinstance(row_cpu_ids, tuple):
                        return row_cpu_ids
                    if isinstance(row_cpu_ids, list):
                        return tuple(row_cpu_ids)
                    if roofline_plot_active_job is not None:
                        return roofline_plot_active_job.cpu_affinity_cpu_ids
                    return None

                def roofline_plot_row_cpu_thread_count(row, row_cpu_ids):
                    row_cpu_thread_count = row.get("cpu_thread_count")
                    if row_cpu_thread_count is not None and not pd.isna(
                        row_cpu_thread_count
                    ):
                        return int(row_cpu_thread_count)
                    if roofline_plot_active_job is not None:
                        return roofline_plot_active_job.cpu_thread_count
                    if row_cpu_ids is not None:
                        return len(row_cpu_ids)
                    return None

                def roofline_plot_row_compute_ceiling(row):
                    row_dtype = row.get("dtype")
                    if not row_dtype and roofline_plot_active_job is not None:
                        row_dtype = roofline_plot_active_job.dtype_name
                    row_cpu_ids = roofline_plot_row_cpu_ids(row)
                    row_cpu_thread_count = roofline_plot_row_cpu_thread_count(
                        row,
                        row_cpu_ids,
                    )
                    if (
                        not row_dtype
                        or row_cpu_ids is None
                        or row_cpu_thread_count is None
                    ):
                        return None
                    return compute_theoretical_peak_summary(
                        discovered_system["cpu"],
                        row_dtype,
                        cpu_ids=row_cpu_ids,
                        cpu_thread_count=row_cpu_thread_count,
                    )["all_turbo"]

                def roofline_plot_calibration_bandwidth():
                    calibration = get_roofline_calibration()
                    if calibration is None:
                        return (
                            None,
                            "Roofline plot unavailable: memory bandwidth calibration has not completed.",
                        )
                    if calibration.get("status") != "ok":
                        return (
                            None,
                            "Roofline plot unavailable because memory bandwidth "
                            "calibration failed: "
                            f"`{calibration.get('message', 'unknown calibration error')}`",
                        )
                    try:
                        calibration_bandwidth_gb_s = float(
                            calibration.get("bandwidth_gb_s")
                        )
                    except (TypeError, ValueError):
                        return (
                            None,
                            "Roofline plot unavailable: memory bandwidth calibration did not return a numeric bandwidth.",
                        )
                    if (
                        not math.isfinite(calibration_bandwidth_gb_s)
                        or calibration_bandwidth_gb_s <= 0.0
                    ):
                        return (
                            None,
                            "Roofline plot unavailable: memory bandwidth calibration returned a non-positive bandwidth.",
                        )

                    calibration_cpu_ids = tuple(calibration.get("cpu_ids", ()))
                    calibration_thread_count = calibration.get("thread_count")
                    for _, row in roofline_plot_df.iterrows():
                        row_dtype = row.get("dtype")
                        if not row_dtype and roofline_plot_active_job is not None:
                            row_dtype = roofline_plot_active_job.dtype_name
                        row_cpu_ids = roofline_plot_row_cpu_ids(row)
                        row_cpu_thread_count = roofline_plot_row_cpu_thread_count(
                            row,
                            row_cpu_ids,
                        )
                        if (
                            row_dtype != calibration.get("dtype")
                            or tuple(row_cpu_ids or ()) != calibration_cpu_ids
                            or row_cpu_thread_count != calibration_thread_count
                        ):
                            return (
                                None,
                                "Roofline plot unavailable: memory bandwidth calibration does not match the diagnostic result set.",
                            )
                    return calibration_bandwidth_gb_s, None

                roofline_plot_df["roofline_compute_ceiling_gflops"] = (
                    roofline_plot_df.apply(
                        roofline_plot_row_compute_ceiling,
                        axis=1,
                    )
                )
                roofline_plot_df = roofline_plot_df.dropna(
                    subset=["roofline_compute_ceiling_gflops"]
                )
                if roofline_plot_df.empty:
                    roofline_plot_view = mo.md(
                        "Roofline ceilings are unavailable for the current result set."
                    )
                else:
                    (
                        roofline_plot_bandwidth_ceiling_gb_s,
                        roofline_plot_calibration_error,
                    ) = roofline_plot_calibration_bandwidth()
                    if roofline_plot_calibration_error is not None:
                        roofline_plot_view = mo.md(roofline_plot_calibration_error)
                    else:
                        roofline_plot_bandwidth_source_label = (
                            "Calibrated memory bandwidth ceiling"
                        )
                        roofline_plot_df[
                            "arithmetic_intensity_flops_per_byte"
                        ] = roofline_plot_df["bytes_per_flop"].map(
                            compute_arithmetic_intensity_flops_per_byte
                        )
                        roofline_plot_df = roofline_plot_df.dropna(
                            subset=["arithmetic_intensity_flops_per_byte"]
                        )

                        roofline_plot_ai_values = [
                            value
                            for value in roofline_plot_df[
                                "arithmetic_intensity_flops_per_byte"
                            ].tolist()
                            if value > 0.0
                        ]
                        if not roofline_plot_ai_values:
                            roofline_plot_view = mo.md(
                                "No positive arithmetic-intensity values are available."
                            )
                        else:
                            roofline_plot_compute_ceiling_values = sorted(
                                {
                                    float(value)
                                    for value in roofline_plot_df[
                                        "roofline_compute_ceiling_gflops"
                                    ].tolist()
                                    if value > 0.0
                                }
                            )
                            if not roofline_plot_compute_ceiling_values:
                                roofline_plot_view = mo.md(
                                    "No positive compute-ceiling values are available."
                                )
                            else:
                                roofline_plot_knee_ai_values = [
                                    value / roofline_plot_bandwidth_ceiling_gb_s
                                    for value in roofline_plot_compute_ceiling_values
                                ]
                                roofline_plot_min_ai = min(
                                    min(roofline_plot_ai_values),
                                    min(roofline_plot_knee_ai_values),
                                )
                                roofline_plot_max_ai = max(
                                    max(roofline_plot_ai_values),
                                    max(roofline_plot_knee_ai_values),
                                )
                                roofline_plot_min_ai = max(
                                    roofline_plot_min_ai / 4.0,
                                    1.0e-6,
                                )
                                roofline_plot_max_ai = max(
                                    roofline_plot_max_ai * 4.0,
                                    1.0e-5,
                                )
                                roofline_plot_start_log = math.log10(
                                    roofline_plot_min_ai
                                )
                                roofline_plot_end_log = math.log10(
                                    roofline_plot_max_ai
                                )
                                roofline_plot_line_x = [
                                    10
                                    ** (
                                        roofline_plot_start_log
                                        + index
                                        * (
                                            roofline_plot_end_log
                                            - roofline_plot_start_log
                                        )
                                        / 99
                                    )
                                    for index in range(100)
                                ]
                                roofline_plot_memory_line_y = [
                                    x_value * roofline_plot_bandwidth_ceiling_gb_s
                                    for x_value in roofline_plot_line_x
                                ]
                                roofline_plot_y_min = min(
                                    [
                                        value
                                        for value in roofline_plot_df[
                                            "gflops"
                                        ].tolist()
                                        + roofline_plot_memory_line_y
                                        if value > 0.0
                                    ]
                                )
                                roofline_plot_y_max = (
                                    max(roofline_plot_compute_ceiling_values)
                                    * 1.1
                                )

                                roofline_plot_figure = go.Figure()
                                roofline_plot_figure.add_trace(
                                    go.Scatter(
                                        x=roofline_plot_line_x,
                                        y=roofline_plot_memory_line_y,
                                        name=(
                                            f"{roofline_plot_bandwidth_source_label} "
                                            f"{roofline_plot_bandwidth_ceiling_gb_s:.2f} GB/s"
                                        ),
                                        mode="lines",
                                        line={"width": 1, "dash": "dash"},
                                    )
                                )
                                for roofline_plot_compute_ceiling_gflops in (
                                    roofline_plot_compute_ceiling_values
                                ):
                                    roofline_plot_figure.add_trace(
                                        go.Scatter(
                                            x=roofline_plot_line_x,
                                            y=[
                                                roofline_plot_compute_ceiling_gflops
                                                for _ in roofline_plot_line_x
                                            ],
                                            name=(
                                                "Theoretical all-turbo compute ceiling "
                                                f"{roofline_plot_compute_ceiling_gflops:.2f} GFLOP/s"
                                            ),
                                            mode="lines",
                                            line={"width": 1, "dash": "dot"},
                                        )
                                    )
                                    roofline_plot_figure.add_trace(
                                        go.Scatter(
                                            x=roofline_plot_line_x,
                                            y=[
                                                min(
                                                    y_value,
                                                    roofline_plot_compute_ceiling_gflops,
                                                )
                                                for y_value in roofline_plot_memory_line_y
                                            ],
                                            name=(
                                                "Roofline envelope "
                                                f"{roofline_plot_compute_ceiling_gflops:.2f} GFLOP/s"
                                            ),
                                            mode="lines",
                                            line={"width": 3},
                                        )
                                    )
                                roofline_plot_figure.add_trace(
                                    go.Scatter(
                                        x=roofline_plot_df[
                                            "arithmetic_intensity_flops_per_byte"
                                        ],
                                        y=roofline_plot_df["gflops"],
                                        name="Measured methods",
                                        mode="markers+text",
                                        text=roofline_plot_df["method"],
                                        textposition="top center",
                                        marker={"size": 10},
                                    )
                                )
                                roofline_plot_figure.update_layout(
                                    xaxis_title="Arithmetic intensity (FLOP/byte)",
                                    yaxis_title="Performance (GFLOP/s)",
                                    height=520,
                                    showlegend=True,
                                )
                                roofline_plot_figure.update_xaxes(type="log")
                                roofline_plot_figure.update_yaxes(
                                    type="log",
                                    range=[
                                        math.log10(roofline_plot_y_min),
                                        math.log10(roofline_plot_y_max),
                                    ],
                                )
                                roofline_plot_view = mo.ui.plotly(
                                    roofline_plot_figure
                                )

    roofline_plot_view
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Vectorization / Assembly Report
    """)
    return


@app.cell(hide_code=True)
def _(
    format_assembly_report_dataframe,
    format_method_display_name,
    get_results,
    get_running,
    job,
    job_error,
    method_cpp_naive,
    method_cpp_optimized,
    method_cpp_experimental,
    method_fortran_experimental,
    method_fortran_naive,
    method_fortran_optimized,
    method_numba_naive,
    method_numba_optimized,
    matching_vector_report_rows,
    mo,
    native_option_slug,
    os,
    pd,
    selected_affinity_profile_for_cpu_ids,
):
    asm_report_path = "scripts/asm_output/summary.json"
    cpp_report_path = ".build/cpp/vector_reports/summary.json"
    cpp_asm_report_path = ".build/cpp/asm_reports/summary.json"
    fortran_report_path = ".build/fortran/vector_reports/summary.json"
    fortran_asm_report_path = ".build/fortran/asm_reports/summary.json"
    report_sections = []
    _report_refresh_token = (len(get_results()), get_running())
    show_numba_reports = method_numba_naive.value or method_numba_optimized.value
    show_cpp_reports = (
        method_cpp_naive.value
        or method_cpp_optimized.value
        or method_cpp_experimental.value
    )
    show_fortran_reports = (
        method_fortran_naive.value
        or method_fortran_optimized.value
        or method_fortran_experimental.value
    )

    if show_fortran_reports or show_cpp_reports or show_numba_reports:
        report_sections.append(
            mo.md(
                "Region rows describe semantic compute areas, not only public "
                "wrapper symbols. `parallel_body` covers compiler/OpenMP outlined "
                "work, helper rows expose packers and cleanup paths, and "
                "`effective_hot_loop` uses FMA windows or vector arithmetic fallback."
            )
        )
    else:
        report_sections.append(
            mo.md(
                "Vectorization analysis is available for the compiled Numba, "
                "Fortran, and C++ kernels. Select at least one of them."
            )
        )

    def selected_profile_for_job(current_job):
        selected_affinity_profile = selected_affinity_profile_for_cpu_ids(
            current_job.cpu_affinity_cpu_ids
        )
        return {
            "p-nosmt_only": "p-nosmt",
            "p-smt_only": "p-smt",
            "e_only": "e",
            "p-nosmt_e_mixed": "p-nosmt_e_mixed",
            "p-smt_e_mixed": "p-smt_e_mixed",
        }[selected_affinity_profile]

    def compiled_fortran_report_targets(current_job):
        selected_reports = []
        if current_job is None:
            return selected_reports
        for method_name in current_job.methods:
            base_name = current_job.method_base_names.get(method_name, method_name)
            if base_name not in {
                "fortran_naive",
                "fortran_optimized",
                "fortran_experimental",
            }:
                continue
            method_options = dict(current_job.method_options.get(method_name, ()))
            compiler = method_options.get("compiler")
            if compiler is None:
                continue
            method_kind = base_name.removeprefix("fortran_")
            option_slug = native_option_slug(method_options)
            build_name = f"{method_kind}-{compiler}-{option_slug}"
            library_name = (
                f"libgemm_{method_kind}_{compiler.replace('-', '_')}_{option_slug}.so"
            )
            selected_reports.append(
                {
                    "compact_name": format_method_display_name(method_name),
                    "dtype": current_job.dtype_name,
                    "profile": (
                        selected_profile_for_job(current_job)
                        if method_kind in {"optimized", "experimental"}
                        else "n/a"
                    ),
                    "library_prefix": f".build/fortran/{build_name}/",
                    "library_suffix": f"/{library_name}",
                }
            )
        return selected_reports

    def compiled_cpp_report_targets(current_job):
        selected_reports = []
        if current_job is None:
            return selected_reports
        for method_name in current_job.methods:
            base_name = current_job.method_base_names.get(method_name, method_name)
            if base_name not in {"cpp_naive", "cpp_optimized", "cpp_experimental"}:
                continue
            method_options = dict(current_job.method_options.get(method_name, ()))
            compiler = method_options.get("compiler")
            if compiler is None:
                continue
            method_kind = base_name.removeprefix("cpp_")
            option_slug = native_option_slug(method_options)
            build_name = f"{method_kind}-{compiler}-{option_slug}"
            compiler_slug = compiler.replace("-", "_").replace("+", "x")
            library_name = f"libgemm_cpp_{method_kind}_{compiler_slug}_{option_slug}.so"
            selected_reports.append(
                {
                    "compact_name": format_method_display_name(method_name),
                    "dtype": current_job.dtype_name,
                    "profile": (
                        selected_profile_for_job(current_job)
                        if method_kind in {"optimized", "experimental"}
                        else "n/a"
                    ),
                    "library_prefix": f".build/cpp/{build_name}/",
                    "library_suffix": f"/{library_name}",
                }
            )
        return selected_reports

    def selected_numba_report_targets(current_job):
        selected_reports = []
        if current_job is None:
            return selected_reports
        dtype_suffix = {"float32": "f32", "float64": "f64"}.get(current_job.dtype_name)
        if dtype_suffix is None:
            return selected_reports
        profile = selected_profile_for_job(current_job)
        optimized_kernel_suffix = {
            "p-nosmt": "p_nosmt",
            "p-smt": "p_nosmt",
            "e": "e_only",
            "p-nosmt_e_mixed": "mixed",
            "p-smt_e_mixed": "mixed",
        }[profile]
        optimized_microkernel = {
            ("float32", "p-nosmt"): "_microkernel_4x4_f32",
            ("float32", "p-smt"): "_microkernel_4x4_f32",
            ("float32", "e"): "_microkernel_4x4_f32",
            ("float32", "p-nosmt_e_mixed"): "_microkernel_4x4_f32",
            ("float32", "p-smt_e_mixed"): "_microkernel_4x4_f32",
            ("float64", "p-nosmt"): "_microkernel_2x4_f64",
            ("float64", "p-smt"): "_microkernel_2x4_f64",
            ("float64", "e"): "_microkernel_4x4_f64",
            ("float64", "p-nosmt_e_mixed"): "_microkernel_2x4_f64",
            ("float64", "p-smt_e_mixed"): "_microkernel_2x4_f64",
        }
        for method_name in current_job.methods:
            if method_name == "numba_naive":
                selected_reports.append(
                    {
                        "compact_name": "numba_naive",
                        "dtype": current_job.dtype_name,
                        "profile": "n/a",
                        "region_role": "effective_hot_loop",
                        "name": f"_numba_naive_kernel_{dtype_suffix}",
                    }
                )
            elif method_name == "numba_optimized":
                for region_role, report_name in (
                    ("kernel", f"_kernel_{dtype_suffix}_{optimized_kernel_suffix}"),
                    (
                        "microkernel",
                        optimized_microkernel[(current_job.dtype_name, profile)],
                    ),
                ):
                    selected_reports.append(
                        {
                            "compact_name": "numba_optimized",
                            "dtype": current_job.dtype_name,
                            "profile": profile,
                            "region_role": region_role,
                            "name": report_name,
                        }
                    )
        return selected_reports

    def selected_build_rows(report_path, selected_reports):
        if not selected_reports:
            return pd.DataFrame(), []
        if not os.path.exists(report_path):
            return pd.DataFrame(), ["No compiler diagnostics summary found. Run the benchmark to regenerate reports."]
        report_df = pd.read_json(report_path)
        selected_rows = []
        messages = []
        for selected_report in selected_reports:
            matching_rows = matching_vector_report_rows(report_df, selected_report)
            if not matching_rows:
                messages.append(
                    f"Report not available for `{selected_report['compact_name']}`. Run benchmark to create it.\n"
                )
                continue
            row = max(
                matching_rows,
                key=lambda candidate_row: os.path.getmtime(candidate_row["report_path"])
                if os.path.exists(str(candidate_row.get("report_path", "")))
                else -1,
            )
            row["compact_name"] = selected_report["compact_name"]
            row["dtype"] = selected_report["dtype"]
            row["profile"] = selected_report["profile"]
            selected_rows.append(row)
        return pd.DataFrame(selected_rows), messages

    def selected_region_rows(asm_report_path, build_df, selected_reports):
        if not selected_reports:
            return pd.DataFrame(), []
        if build_df.empty:
            return pd.DataFrame(), []
        if not os.path.exists(asm_report_path):
            return pd.DataFrame(), ["No region assembly summary found. Run the benchmark to regenerate reports."]
        asm_df = pd.read_json(asm_report_path)
        selected_rows = []
        messages = []
        for _, build_row in build_df.iterrows():
            library_path = str(build_row.get("library_path", ""))
            compact_name = str(build_row.get("compact_name", ""))
            profile = str(build_row.get("profile", "n/a"))
            dtype = build_row.get("dtype", "")
            matching_rows = []
            if "library_path" in asm_df:
                for _, asm_row in asm_df.iterrows():
                    if str(asm_row.get("library_path", "")) != library_path:
                        continue
                    if asm_row.get("dtype") != dtype:
                        continue
                    if str(asm_row.get("profile", "n/a")) != profile:
                        continue
                    matching_rows.append(asm_row.copy())
            if not matching_rows:
                messages.append(
                    f"No region assembly rows are available for `{compact_name}`."
                )
                continue
            for asm_row in matching_rows:
                asm_row["compact_name"] = compact_name
                selected_rows.append(asm_row)
        return pd.DataFrame(selected_rows), messages

    def markdown_table(df, columns, formatter=None):
        available_columns = [column for column in columns if column in df.columns]
        if df.empty or not available_columns:
            return ""
        display_df = df[available_columns]
        if formatter is not None:
            display_df = formatter(df, available_columns)
        right_aligned_columns = {
            "vectorized_loop_count",
            "missed_loop_count",
            "vfmadd_count",
            "vmul_count",
            "vadd_count",
            "gather_count",
            "scatter_count",
            "stack_ref_count",
            "load_count",
            "store_count",
            "address_op_count",
            "hot_window_vfmadd_count",
            "hot_window_vmul_count",
            "hot_window_vadd_count",
            "hot_window_gather_count",
            "hot_window_scatter_count",
            "hot_window_stack_ref_count",
            "hot_window_load_count",
            "hot_window_store_count",
            "hot_window_address_op_count",
            "vector_register_width_bits",
        }
        return display_df.to_markdown(
            index=False,
            colalign=tuple(
                "right" if column in right_aligned_columns else "left"
                for column in display_df.columns
            ),
        )

    selected_fortran_reports = compiled_fortran_report_targets(job) if job_error is None else []
    selected_cpp_reports = compiled_cpp_report_targets(job) if job_error is None else []
    selected_numba_reports = selected_numba_report_targets(job) if job_error is None else []

    numba_source_paths = [
        "src/methods/python/numba_naive.py",
        "src/methods/python/numba_optimized.py",
        "src/methods/python/numba_asm.py",
    ]
    numba_asm_report_current = (
        os.path.exists(asm_report_path)
        and all(
            not os.path.exists(source_path)
            or os.path.getmtime(source_path) <= os.path.getmtime(asm_report_path)
            for source_path in numba_source_paths
        )
    )

    if show_numba_reports:
        report_sections.append(
            mo.md(
                "\n\n".join(
                    [
                        "## Numba",
                        "### Region Assembly Report"
                    ]
                )
            )
        )

    if show_numba_reports and numba_asm_report_current:
        asm_report_df = pd.read_json(asm_report_path)
        selected_asm_rows = []
        for selected_report in selected_numba_reports:
            matching_rows = []
            if "name" in asm_report_df:
                matching_rows = [
                    report_row.copy()
                    for _, report_row in asm_report_df.iterrows()
                    if report_row["name"] == selected_report["name"]
                ]
            if matching_rows:
                row = matching_rows[0]
                row["compact_name"] = selected_report["compact_name"]
                row["dtype"] = selected_report["dtype"]
                row["profile"] = selected_report["profile"]
                row["region_role"] = selected_report["region_role"]
            else:
                row = pd.Series(
                    {
                        "compact_name": selected_report["compact_name"],
                        "dtype": selected_report["dtype"],
                        "profile": selected_report["profile"],
                        "region_role": selected_report["region_role"],
                        "name": selected_report["name"],
                        "asm_path": "not inspected yet",
                        "hot_loop_path": "",
                    }
                )
            selected_asm_rows.append(row)
        asm_report_df = pd.DataFrame(selected_asm_rows)
        numba_report_markdown = markdown_table(
            asm_report_df,
            [
                "compact_name",
                "profile",
                "dtype",
                "region_role",
                "name",
                "vfmadd_count",
                "gather_count",
                "stack_ref_count",
                "hot_window_vfmadd_count",
                "hot_window_gather_count",
                "hot_window_stack_ref_count",
                "hot_window_load_count",
                "hot_window_address_op_count",
                "asm_path",
                "hot_loop_path",
            ],
        )
        report_sections.append(
            mo.md( numba_report_markdown )
        )
    elif show_numba_reports:
        report_sections.append(
            mo.md( "No current Numba assembly report available. Run the benchmark to regenerate it." )
        )

    for language, show_reports, selected_reports, report_path, asm_path in (
        ("C++", show_cpp_reports, selected_cpp_reports, cpp_report_path, cpp_asm_report_path),
        ("Fortran", show_fortran_reports, selected_fortran_reports, fortran_report_path, fortran_asm_report_path),
    ):
        if not show_reports:
            continue
        build_df, build_messages = selected_build_rows(report_path, selected_reports)
        region_df, region_messages = selected_region_rows(
            asm_path,
            build_df,
            selected_reports,
        )
        region_markdown = markdown_table(
            region_df,
            [
                "compact_name",
                "profile",
                "dtype",
                "region_role",
                "requested_symbol",
                "resolved_symbols",
                "resolution_kind",
                "vectorized_loop_count",
                "missed_loop_count",
                "vector_widths",
                "vfmadd_count",
                "vmul_count",
                "vadd_count",
                "gather_count",
                "scatter_count",
                "stack_ref_count",
                "hot_window_vfmadd_count",
                "hot_window_vmul_count",
                "hot_window_vadd_count",
                "hot_window_gather_count",
                "hot_window_stack_ref_count",
                "hot_window_load_count",
                "hot_window_address_op_count",
                "asm_path",
                "hot_loop_path",
            ],
            formatter=format_assembly_report_dataframe,
        )
        build_markdown = markdown_table(
            build_df,
            [
                "compact_name",
                "compiler_version",
                "compile_flags",
                "vectorized_loop_count",
                "missed_loop_count",
                "report_path",
            ],
        )
        messages = "\n".join([*build_messages, *region_messages])
        report_sections.append(
            mo.md(
                "\n\n".join(
                    part
                    for part in (
                        f"## {language}",
                        "### Region Analysis Report",
                        messages,
                        region_markdown
                    )
                    if part
                )
            )
        )
        report_sections.append(mo.md("### Compiler Diagnostics"))
        report_sections.append(
            mo.accordion(
                {
                    "Build Summary": build_markdown
                    or "No compiler diagnostics found for the currently selected compiled methods."
                }
            )
        )

    asm_report_view = mo.vstack(report_sections) if report_sections else mo.md("")

    asm_report_view
    return


if __name__ == "__main__":
    app.run()
