from __future__ import annotations

import os
from collections.abc import Iterable
from ctypes.util import find_library
from dataclasses import dataclass
from pathlib import Path


LLVM_OPENMP_MAJOR = 23

_DEFAULT_LLVM_OPENMP_ROOT = Path(
    f"/opt/optimization-bench/llvm-openmp-{LLVM_OPENMP_MAJOR}"
)

_RUNTIME_IDS = ("gnu_openmp", "llvm_openmp", "intel_openmp")

_SYSTEM_RUNTIME_LIBRARIES = {
    "gnu_openmp": (("gomp",), ("libgomp.so*",)),
    "intel_openmp": (("iomp5",), ("libiomp5.so*",)),
}


@dataclass(frozen=True, slots=True)
class OpenMPRuntimeStatus:
    identifier: str
    library: str | None = None
    include_dir: Path | None = None
    library_dir: Path | None = None
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.library is not None and not self.reason


def discover_openmp_runtimes(
    runtime_ids: Iterable[str] | None = None,
) -> dict[str, OpenMPRuntimeStatus]:
    """Locate runtime artifacts without loading their libraries."""
    identifiers = (
        _RUNTIME_IDS
        if runtime_ids is None
        else tuple(dict.fromkeys(runtime_ids))
    )
    unknown = set(identifiers) - set(_RUNTIME_IDS)
    if unknown:
        raise ValueError(
            "Unsupported OpenMP runtime(s): "
            + ", ".join(sorted(unknown))
            + "."
        )

    return {
        identifier: (
            _discover_llvm_runtime()
            if identifier == "llvm_openmp"
            else _discover_system_runtime(identifier)
        )
        for identifier in identifiers
    }


def require_openmp_runtime(runtime_id: str) -> OpenMPRuntimeStatus:
    status = discover_openmp_runtimes((runtime_id,))[runtime_id]
    if not status.available:
        raise RuntimeError(
            f"OpenMP runtime `{runtime_id}` is unavailable: {status.reason}"
        )
    return status


def _discover_llvm_runtime() -> OpenMPRuntimeStatus:
    raw_root = os.environ.get(
        "OB_LLVM_OPENMP_ROOT",
        str(_DEFAULT_LLVM_OPENMP_ROOT),
    )
    if not raw_root.strip():
        return OpenMPRuntimeStatus(
            "llvm_openmp",
            reason="OB_LLVM_OPENMP_ROOT must not be empty.",
        )

    try:
        root = Path(raw_root).expanduser().absolute()
        include_dir = root / "include"
        library_dir = root / "lib"
        header = include_dir / "omp.h"
        library = library_dir / "libomp.so"

        for artifact in (header, library):
            if not artifact.is_file() or not os.access(artifact, os.R_OK):
                return OpenMPRuntimeStatus(
                    "llvm_openmp",
                    include_dir=include_dir,
                    library_dir=library_dir,
                    reason=(
                        f"Required LLVM OpenMP artifact is not readable: "
                        f"`{artifact}`. Set OB_LLVM_OPENMP_ROOT to the "
                        f"selected OpenMP {LLVM_OPENMP_MAJOR} installation."
                    ),
                )

        resolved_library = library.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        return OpenMPRuntimeStatus(
            "llvm_openmp",
            reason=f"Cannot inspect LLVM OpenMP installation: {error}",
        )

    return OpenMPRuntimeStatus(
        "llvm_openmp",
        library=str(resolved_library),
        include_dir=include_dir,
        library_dir=library_dir,
    )


def _discover_system_runtime(runtime_id: str) -> OpenMPRuntimeStatus:
    library_names, filename_patterns = _SYSTEM_RUNTIME_LIBRARIES[runtime_id]

    for directory in _library_search_dirs():
        for pattern in filename_patterns:
            for candidate in sorted(directory.glob(pattern)):
                if candidate.is_file() and os.access(candidate, os.R_OK):
                    return OpenMPRuntimeStatus(
                        runtime_id,
                        library=str(candidate.absolute()),
                    )

    for library_name in library_names:
        library = find_library(library_name)
        if library:
            return OpenMPRuntimeStatus(runtime_id, library=library)

    return OpenMPRuntimeStatus(
        runtime_id,
        reason=(
            "No runtime library was found through the configured library "
            "paths or the system library lookup."
        ),
    )


def _library_search_dirs() -> tuple[Path, ...]:
    directories = []
    for variable in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        for value in os.environ.get(variable, "").split(os.pathsep):
            if value:
                directories.append(Path(value).expanduser().absolute())
    return tuple(dict.fromkeys(directories))