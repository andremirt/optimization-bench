from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.build.compiler_options import compiler_policy, native_build_flags
from src.system.compilers import (
    compiler_definitions,
    discover_compilers,
    host_architecture,
)
from src.system.libraries import discover_available_libraries
from src.system.runtimes import LLVM_OPENMP_MAJOR, require_openmp_runtime


PROFILE_VENDORS = {
    "base": ("gnu", "llvm"),
    "intel": ("gnu", "llvm", "intel"),
    "cuda": ("gnu", "llvm"),
}

INTEL_COMPILER_RELEASE = "2026.3.0"
INTEL_MKL_RELEASE = "2026.3.0"

INTEL_PACKAGES = {
    "intel-oneapi-compiler-dpcpp-cpp-2026.3": "2026.3.0-625",
    "intel-oneapi-dpcpp-cpp-2026.3": "2026.3.0-625",
    "intel-oneapi-compiler-fortran-2026.3": "2026.3.0-625",
    "intel-oneapi-openmp-2026.3": "2026.3.0-625",
    "intel-oneapi-mkl-core-devel-2026.3": "2026.3.0-543",
    "intel-oneapi-mkl-core-2026.3": "2026.3.0-543",
    "intel-oneapi-mkl-classic-include-2026.3": "2026.3.0-543",
}

RUNTIME_PATTERNS = {
    "gnu_openmp": r"libgomp\.so(?:\.\d+)*",
    "llvm_openmp": r"libomp\.so(?:\.\d+)*",
    "intel_openmp": r"libiomp5\.so(?:\.\d+)*",
}

CPP_PROBE = r"""
#include <omp.h>

extern "C" int ob_openmp_probe() {
    int count = 0;
    #pragma omp parallel num_threads(2) reduction(+:count)
    {
        if (omp_get_num_threads() > 0) {
            ++count;
        }
    }
    return count;
}
"""

FORTRAN_PROBE = """
function ob_openmp_probe() result(count) bind(C, name="ob_openmp_probe")
    use iso_c_binding, only: c_int
    use omp_lib, only: omp_get_num_threads
    implicit none
    integer(c_int) :: count

    count = 0
    !$omp parallel num_threads(2) reduction(+:count)
    if (omp_get_num_threads() > 0) count = count + 1
    !$omp end parallel
end function
"""

LOAD_PROBE = """
import ctypes
import sys

library = ctypes.CDLL(sys.argv[1])
probe = library.ob_openmp_probe
probe.argtypes = []
probe.restype = ctypes.c_int
observed = probe()
if observed != 2:
    raise RuntimeError(f"Expected two OpenMP threads, observed {observed}")
print("OpenMP compile, link, load, and execution succeeded")
"""

IMPORT_PROBE = """
import importlib
from importlib.metadata import version

for name in (
    "marimo", "numba", "numpy", "pandas",
    "plotly", "psutil", "tabulate",
):
    importlib.import_module(name)
    print(f"{name}=={version(name)}")

import src.methods.registry
print("Registry import succeeded")
"""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(
    command: list[str],
    *,
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> str:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command exited with status {result.returncode}: "
            f"{' '.join(command)}\n{result.stdout.strip()}"
        )
    return result.stdout.strip()


def installed_version(package: str, distro: str) -> str:
    if distro == "ubuntu":
        version = run(
            ["dpkg-query", "-W", "-f=${Version}", package]
        )
    else:
        version = run(
            ["rpm", "-q", "--qf", "%{VERSION}-%{RELEASE}", package]
        )
    return version.rsplit(":", maxsplit=1)[-1]


def artifact_version(path: Path, distro: str) -> str:
    actual_path = path.resolve(strict=True)
    if distro == "ubuntu":
        owner = run(
            ["dpkg-query", "-S", str(actual_path)]
        ).partition(": ")[0]
        return installed_version(owner, distro)

    return run(
        [
            "rpm", "-qf", "--qf", "%{VERSION}-%{RELEASE}",
            str(actual_path),
        ]
    )


def check_environment(profile: str) -> str:
    require(
        platform.system() == "Linux" and host_architecture() == "x86_64",
        "Stack images currently require linux/amd64.",
    )
    release = platform.freedesktop_os_release()
    distro = release.get("ID", "")
    expected = {"ubuntu": "26.04", "fedora": "45"}
    require(distro in expected, f"Unsupported image distribution: {distro!r}")
    require(
        release.get("VERSION_ID") == expected[distro],
        f"Expected {distro} {expected[distro]}, found {release.get('VERSION_ID')}.",
    )
    require(
        profile != "cuda" or distro == "ubuntu",
        "The CUDA profile requires the Ubuntu CUDA image.",
    )

    expected_python = (REPO_ROOT / ".python-version").read_text().strip()
    observed_python = ".".join(map(str, sys.version_info[:3]))
    require(
        observed_python == expected_python,
        f"Expected Python {expected_python}, found {observed_python}.",
    )
    require(
        Path(sys.base_prefix).resolve() == Path("/opt/python"),
        f"Expected the shared /opt/python runtime, found {sys.base_prefix}.",
    )
    require(
        run(["uv", "--version"]).split()[1] == "0.14.0",
        "Expected uv 0.14.0.",
    )

    for command, major in (
        ("gcc-15", 15),
        ("gcc-16", 16),
        ("clang-22", 22),
        ("clang-23", 23),
    ):
        version = run([command, "-dumpversion"])
        require(
            version.split(".", maxsplit=1)[0] == str(major),
            f"Expected {command} major {major}, found {version}.",
        )
        print(f"{command}: {version}")

    ninja_version = run(["ninja", "--version"])
    require(ninja_version.startswith("1."), f"Unexpected Ninja: {ninja_version}")
    print(f"ninja: {ninja_version}")
    print(run(["perf", "--version"]))
    print(f"pkg-config: {run(['pkg-config', '--version'])}")

    return distro


def check_libraries(profile: str, distro: str) -> None:
    libraries = discover_available_libraries()
    require(libraries["openblas"], "OpenBLAS pkg-config metadata is unavailable.")
    openblas_version = run(["pkg-config", "--modversion", "openblas"])
    require(
        openblas_version.startswith("0.3."),
        f"Expected OpenBLAS 0.3.x, found {openblas_version}.",
    )
    print(f"OpenBLAS: {openblas_version}")
    print(run(["pkg-config", "--cflags", "--libs", "openblas"]))

    require_openmp_runtime("gnu_openmp")
    llvm_runtime = require_openmp_runtime("llvm_openmp")
    require(
        llvm_runtime.library is not None
        and llvm_runtime.include_dir is not None,
        "LLVM OpenMP artifact paths are incomplete.",
    )
    for artifact in (
        Path(llvm_runtime.library),
        llvm_runtime.include_dir / "omp.h",
    ):
        version = artifact_version(artifact, distro)
        require(
            version.startswith(f"{LLVM_OPENMP_MAJOR}."),
            f"Expected OpenMP {LLVM_OPENMP_MAJOR} artifact, "
            f"found {version} at {artifact}.",
        )
        print(f"LLVM OpenMP: {version} [{artifact.resolve()}]")

    if profile != "intel":
        return

    require(libraries["mkl"], "MKL libraries are unavailable.")
    require_openmp_runtime("intel_openmp")

    for package, expected_version in INTEL_PACKAGES.items():
        version = installed_version(package, distro)
        require(
            version == expected_version,
            f"Expected {package}={expected_version}, found {version}.",
        )
        print(f"{package}: {version}")

    mklroot = Path(os.environ.get("MKLROOT", ""))
    require(
        mklroot.is_absolute(),
        "MKLROOT must identify the versioned MKL installation.",
    )
    header = (mklroot / "include" / "mkl_version.h").read_text()
    components = []
    # Modern MKL releases use year.update.patch; MINOR remains zero.
    for macro in (
        "__INTEL_MKL__",
        "__INTEL_MKL_UPDATE__",
        "__INTEL_MKL_PATCH__",
    ):
        match = re.search(
            rf"^\s*#\s*define\s+{macro}\s+(\d+)\b",
            header,
            re.MULTILINE,
        )
        require(match is not None, f"Missing MKL version macro {macro}.")
        components.append(match.group(1))
    version = ".".join(components)
    require(
        version == INTEL_MKL_RELEASE,
        f"Expected MKL {INTEL_MKL_RELEASE}, found {version}.",
    )


def check_imports() -> None:
    with tempfile.TemporaryDirectory(prefix="ob-stack-imports-") as directory:
        root = Path(directory)
        env = {
            **os.environ,
            "NUMBA_CACHE_DIR": str(root / "numba"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_CONFIG_HOME": str(root / "config"),
        }
        print(run([sys.executable, "-B", "-c", IMPORT_PROBE], env=env))


def smoke_compiler(status) -> None:
    definition = status.definition
    policy = compiler_policy(definition.identifier)
    flags = native_build_flags(
        definition.identifier,
        {"optimization": "O0", "cpu_target": "none"},
    )

    with tempfile.TemporaryDirectory(prefix="ob-stack-openmp-") as directory:
        root = Path(directory)
        source = root / (
            "probe.cpp" if definition.language == "cpp" else "probe.f90"
        )
        source.write_text(
            CPP_PROBE if definition.language == "cpp" else FORTRAN_PROBE
        )
        library = root / "libprobe.so"

        run(
            [
                str(status.path),
                *flags.compile_flags,
                *policy.vector_report_flags,
                str(source),
                *flags.link_flags,
                "-o", str(library),
            ],
            cwd=root,
        )

        dependencies = run(["ldd", str(library)], cwd=root)
        require(
            "not found" not in dependencies,
            f"Unresolved dependencies for {definition.identifier}:\n"
            f"{dependencies}",
        )

        found = {}
        for line in dependencies.splitlines():
            parts = line.split()
            if not parts:
                continue
            soname = Path(parts[0]).name
            for runtime_id, pattern in RUNTIME_PATTERNS.items():
                if re.fullmatch(pattern, soname):
                    path = (
                        parts[2]
                        if len(parts) >= 3 and parts[1] == "=>"
                        else parts[0]
                    )
                    found[runtime_id] = Path(path).resolve(strict=True)

        require(
            set(found) == {policy.openmp_runtime},
            f"{definition.identifier} selected unexpected OpenMP "
            f"dependencies: {found}.",
        )
        if policy.openmp_runtime == "llvm_openmp":
            selected = require_openmp_runtime("llvm_openmp")
            require(
                found["llvm_openmp"] == Path(selected.library).resolve(),
                f"{definition.identifier} did not select the configured libomp.",
            )

        env = {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "OMP_THREAD_LIMIT": "2",
            "OMP_DYNAMIC": "FALSE",
            "OMP_PROC_BIND": "FALSE",
        }
        env.pop("OMP_PLACES", None)
        print(
            f"{definition.identifier}: "
            + run(
                [sys.executable, "-B", "-c", LOAD_PROBE, str(library)],
                cwd=root,
                env=env,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=tuple(PROFILE_VENDORS), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    distro = check_environment(args.profile)
    definitions = compiler_definitions(vendors=PROFILE_VENDORS[args.profile])
    statuses = discover_compilers(
        definition.identifier for definition in definitions
    )
    for identifier, status in statuses.items():
        require(status.available, f"{identifier}: {status.reason}")
        if status.definition.vendor == "intel":
            require(
                status.version == INTEL_COMPILER_RELEASE,
                f"Expected {identifier} {INTEL_COMPILER_RELEASE}, "
                f"found {status.version}.",
            )
        print(f"{identifier}: {status.banner} [{status.path}]")

    check_libraries(args.profile, distro)

    if args.profile == "cuda":
        require(
            os.environ.get("CUDA_VERSION") == "13.3.1",
            "Expected the retained CUDA 13.3.1 image.",
        )
        nvcc = run(["nvcc", "--version"])
        require(
            re.search(r"\brelease 13\.3,", nvcc) is not None,
            f"Unexpected NVCC version:\n{nvcc}",
        )
        print(nvcc)

    check_imports()
    if args.smoke:
        require(shutil.which("ldd") is not None, "ldd is required.")
        for status in statuses.values():
            smoke_compiler(status)

    print(f"Stack guard passed: {args.profile}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Stack guard failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None