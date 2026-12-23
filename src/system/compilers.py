from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CompilerDefinition:
    identifier: str
    display_name: str
    language: str
    vendor: str
    driver_family: str
    command: str
    expected_major: int
    build_policy: str
    host_architectures: tuple[str, ...] = ("x86_64",)


@dataclass(frozen=True, slots=True)
class CompilerStatus:
    definition: CompilerDefinition
    path: Path | None = None
    version: str = ""
    banner: str = ""
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.path is not None and bool(self.version) and not self.reason


_DEFINITIONS = (
    CompilerDefinition(
        identifier="g++-15", display_name="g++-15", language="cpp",
        vendor="gnu", driver_family="gcc", command="g++-15",
        expected_major=15, build_policy="gnu_cpp",
    ),
    CompilerDefinition(
        identifier="g++-16", display_name="g++-16", language="cpp",
        vendor="gnu", driver_family="gcc", command="g++-16",
        expected_major=16, build_policy="gnu_cpp",
    ),
    CompilerDefinition(
        identifier="clang++-22", display_name="clang++-22", language="cpp",
        vendor="llvm", driver_family="clang", command="clang++-22",
        expected_major=22, build_policy="llvm_cpp",
    ),
    CompilerDefinition(
        identifier="clang++-23", display_name="clang++-23", language="cpp",
        vendor="llvm", driver_family="clang", command="clang++-23",
        expected_major=23, build_policy="llvm_cpp",
    ),
    CompilerDefinition(
        identifier="icpx", display_name="icpx", language="cpp",
        vendor="intel", driver_family="icx", command="icpx",
        expected_major=2026, build_policy="intel_cpp",
    ),
    CompilerDefinition(
        identifier="gfortran-15", display_name="gfortran-15", language="fortran",
        vendor="gnu", driver_family="gcc", command="gfortran-15",
        expected_major=15, build_policy="gnu_fortran",
    ),
    CompilerDefinition(
        identifier="gfortran-16", display_name="gfortran-16", language="fortran",
        vendor="gnu", driver_family="gcc", command="gfortran-16",
        expected_major=16, build_policy="gnu_fortran",
    ),
    CompilerDefinition(
        identifier="flang-23", display_name="flang-23", language="fortran",
        vendor="llvm", driver_family="flang", command="flang-23",
        expected_major=23, build_policy="llvm_fortran",
    ),
    CompilerDefinition(
        identifier="ifx", display_name="ifx", language="fortran",
        vendor="intel", driver_family="ifx", command="ifx",
        expected_major=2026, build_policy="intel_fortran",
    ),
)

_DEFINITIONS_BY_ID = {
    definition.identifier: definition for definition in _DEFINITIONS
}

_VERSION = r"(?P<version>\d+\.\d+(?:\.\d+)*)\b"
_VERSION_PATTERNS = {
    ("gnu", "gcc", "cpp"): re.compile(
        r"^(?:[\w.+-]+-)?(?:g\+\+|c\+\+)(?:-\d+)?\s+"
        rf"(?:\([^)]*\)\s*)?{_VERSION}"
    ),
    ("gnu", "gcc", "fortran"): re.compile(
        rf"^GNU Fortran\s+(?:\([^)]*\)\s*)?{_VERSION}"
    ),
    ("llvm", "clang", "cpp"): re.compile(
        rf"^(?:(?:Ubuntu|Debian|Fedora)\s+)?clang version\s+{_VERSION}"
    ),
    ("llvm", "flang", "fortran"): re.compile(
        rf"^(?:(?:Ubuntu|Debian|Fedora)\s+)?flang version\s+{_VERSION}"
    ),
    ("intel", "icx", "cpp"): re.compile(
        rf"^Intel\(R\) oneAPI DPC\+\+/C\+\+ Compiler\s+{_VERSION}"
    ),
    ("intel", "ifx", "fortran"): re.compile(
        rf"^ifx \(IFX\)\s+{_VERSION}"
    ),
}

_VERSION_TIMEOUT_SECONDS = 5.0


def compiler_definitions(
    *,
    language: str | None = None,
    vendors: tuple[str, ...] | None = None,
) -> tuple[CompilerDefinition, ...]:
    """Return compiler definitions in their stable presentation order."""
    if language is not None and language not in {"cpp", "fortran"}:
        raise ValueError(f"Unsupported compiler language `{language}`.")

    if vendors is not None:
        known_vendors = {definition.vendor for definition in _DEFINITIONS}
        unknown_vendors = set(vendors) - known_vendors
        if unknown_vendors:
            raise ValueError(
                "Unsupported compiler vendor(s): "
                + ", ".join(sorted(unknown_vendors))
                + "."
            )

    return tuple(
        definition
        for definition in _DEFINITIONS
        if (language is None or definition.language == language)
        and (vendors is None or definition.vendor in vendors)
    )


def compiler_definition(compiler_id: str) -> CompilerDefinition:
    try:
        return _DEFINITIONS_BY_ID[compiler_id]
    except KeyError:
        raise ValueError(f"Unsupported compiler `{compiler_id}`.") from None


def host_architecture() -> str:
    architecture = platform.machine().lower()
    return {"amd64": "x86_64"}.get(architecture, architecture)


def discover_compilers(
    compiler_ids: Iterable[str] | None = None,
) -> dict[str, CompilerStatus]:
    """Probe selected compilers without requiring every compiler to exist."""
    identifiers = (
        tuple(_DEFINITIONS_BY_ID)
        if compiler_ids is None
        else tuple(dict.fromkeys(compiler_ids))
    )
    definitions = tuple(
        compiler_definition(identifier) for identifier in identifiers
    )
    return {
        definition.identifier: _discover_compiler(definition)
        for definition in definitions
    }


def require_compiler(compiler_id: str) -> CompilerStatus:
    """Return a validated compiler or raise with its discovery failure."""
    status = _discover_compiler(compiler_definition(compiler_id))
    if not status.available:
        raise RuntimeError(
            f"Compiler `{compiler_id}` is unavailable: {status.reason}"
        )
    return status


def _discover_compiler(definition: CompilerDefinition) -> CompilerStatus:
    architecture = host_architecture()
    if architecture not in definition.host_architectures:
        return CompilerStatus(
            definition,
            reason=(
                f"Unsupported host architecture `{architecture}`; expected "
                + ", ".join(definition.host_architectures)
                + "."
            ),
        )

    executable = shutil.which(definition.command)
    if executable is None:
        return CompilerStatus(
            definition,
            reason=f"Executable `{definition.command}` was not found in PATH.",
        )

    # Preserve the invocation name: resolving clang++ symlinks to clang can
    # change the driver's language mode.
    path = Path(executable).absolute()

    try:
        result = subprocess.run(
            [str(path), "--version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_VERSION_TIMEOUT_SECONDS,
            env={**os.environ, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return CompilerStatus(
            definition,
            path=path,
            reason=(
                "Version probe timed out after "
                f"{_VERSION_TIMEOUT_SECONDS:g} seconds."
            ),
        )
    except OSError as error:
        return CompilerStatus(
            definition,
            path=path,
            reason=f"Version probe could not start: {error}",
        )

    output = result.stdout.strip()
    banner = next(
        (line.strip() for line in output.splitlines() if line.strip()),
        "",
    )

    if result.returncode != 0:
        details = " ".join(output.splitlines()[:3])[:500]
        return CompilerStatus(
            definition,
            path=path,
            banner=banner,
            reason=(
                f"Version probe exited with status {result.returncode}."
                + (f" {details}" if details else "")
            ),
        )

    if not banner:
        return CompilerStatus(
            definition,
            path=path,
            reason="Version probe returned no output.",
        )

    pattern = _VERSION_PATTERNS[
        (definition.vendor, definition.driver_family, definition.language)
    ]
    match = pattern.match(banner)
    if match is None:
        return CompilerStatus(
            definition,
            path=path,
            banner=banner,
            reason=(
                f"Unexpected {definition.vendor}/{definition.driver_family} "
                f"version banner: {banner!r}."
            ),
        )

    version = match.group("version")
    observed_major = int(version.partition(".")[0])
    if observed_major != definition.expected_major:
        return CompilerStatus(
            definition,
            path=path,
            version=version,
            banner=banner,
            reason=(
                f"Expected major version {definition.expected_major}, "
                f"found {version}."
            ),
        )

    return CompilerStatus(
        definition,
        path=path,
        version=version,
        banner=banner,
    )