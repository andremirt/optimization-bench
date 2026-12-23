# syntax=docker/dockerfile:1.7@sha256:a57df69d0ea827fb7266491f2813635de6f17269be881f696fbfdf2d83dda33e

FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd AS ubuntu-base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/optimization-bench-venv \
    UV_PYTHON=/opt/python/bin/python3.15 \
    UV_NO_MANAGED_PYTHON=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/python/bin:${PATH} \
    MARIMO_HOST=0.0.0.0 \
    MARIMO_PORT=2718 \
    APP_DIR=/app \
    NOTEBOOK_PATH=/app/optimization-bench.py

ENV OB_STACK_PROFILE=base \
    OB_LLVM_OPENMP_ROOT=/opt/optimization-bench/llvm-openmp-23

FROM ubuntu-base AS python-runtime

ARG TARGETARCH
ARG OB_UV_VERSION=0.14.0
ARG OB_UV_SHA256=faea6f7a44be208b108a0356a889cad02491e558920276c8622cf8c9d2caca08
ARG OB_PYTHON_BUILD=20261215
ARG OB_PYTHON_SHA256=8b24d2ebd7326059c68fabc9101526523421fc54b3a56e89e77b113111677da5

COPY .python-version /tmp/python-version

RUN set -eux; \
    test "${TARGETARCH}" = amd64; \
    OB_PYTHON_VERSION="$(cat /tmp/python-version)"; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        curl; \
    curl --fail --location --retry 3 \
        --output /tmp/uv.tar.gz \
        "https://github.com/astral-sh/uv/releases/download/${OB_UV_VERSION}/uv-x86_64-unknown-linux-musl.tar.gz"; \
    printf '%s  %s\n' "${OB_UV_SHA256}" /tmp/uv.tar.gz \
        | sha256sum --check; \
    mkdir -p /tmp/uv /opt/python; \
    tar -xzf /tmp/uv.tar.gz \
        --no-same-owner --strip-components=1 -C /tmp/uv; \
    install -m 0755 /tmp/uv/uv /tmp/uv/uvx /usr/local/bin/; \
    curl --fail --location --retry 3 \
        --output /tmp/python.tar.gz \
        "https://github.com/astral-sh/python-build-standalone/releases/download/${OB_PYTHON_BUILD}/cpython-${OB_PYTHON_VERSION}%2B${OB_PYTHON_BUILD}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"; \
    printf '%s  %s\n' "${OB_PYTHON_SHA256}" /tmp/python.tar.gz \
        | sha256sum --check; \
    tar -xzf /tmp/python.tar.gz \
        --no-same-owner --strip-components=1 -C /opt/python; \
    chmod -R a+rX /opt/python; \
    /opt/python/bin/python3.15 -c \
        'import pathlib, sys; expected = pathlib.Path("/tmp/python-version").read_text().strip(); assert ".".join(map(str, sys.version_info[:3])) == expected; print(sys.version)'; \
    test "$(uv --version | cut -d ' ' -f 2)" = "${OB_UV_VERSION}"; \
    uv --version; \
    rm -rf \
        /tmp/uv \
        /tmp/uv.tar.gz \
        /tmp/python.tar.gz \
        /tmp/python-version \
        /var/lib/apt/lists/*

FROM ubuntu-base AS ubuntu-toolchain

RUN set -eux; \
    install -d -m 1777 /work; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gnupg; \
    curl --fail --silent --show-error --location \
        https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/llvm-archive-keyring.gpg; \
    printf '%s\n' \
        'deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/resolute/ llvm-toolchain-resolute-22 main' \
        'deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/resolute/ llvm-toolchain-resolute-23 main' \
        > /etc/apt/sources.list.d/llvm.list; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git \
        pciutils \
        linux-perf \
        build-essential \
        binutils \
        gcc-15 \
        g++-15 \
        gfortran-15 \
        gcc-16 \
        g++-16 \
        gfortran-16 \
        clang-22 \
        clang-23 \
        flang-23 \
        libmlir-23 \
        libomp-23-dev \
        'libomp5=1:23.*' \
        'ninja-build=1.*' \
        pkg-config \
        'libopenblas-openmp-dev=0.3.*'; \
    printf '%s\n' /usr/lib/llvm-23/lib \
        > /etc/ld.so.conf.d/optimization-bench-llvm-23.conf; \
    ldconfig; \
    OB_LIBOMP="$(dpkg-query -L libomp-23-dev \
        | awk '/\/libomp\.so$/ && !found { print; found = 1 }')"; \
    test -n "${OB_LIBOMP}"; \
    test -r "${OB_LIBOMP}"; \
    test -r /usr/lib/llvm-23/lib/clang/23/include/omp.h \
        || test -r "$(clang-23 -print-resource-dir)/include/omp.h"; \
    OB_OMP_HEADER="$(clang-23 -print-resource-dir)/include/omp.h"; \
    test -r "${OB_OMP_HEADER}"; \
    install -d \
        "${OB_LLVM_OPENMP_ROOT}/include" \
        "${OB_LLVM_OPENMP_ROOT}/lib"; \
    ln -sf "${OB_OMP_HEADER}" \
        "${OB_LLVM_OPENMP_ROOT}/include/omp.h"; \
    ln -sf "${OB_LIBOMP}" \
        "${OB_LLVM_OPENMP_ROOT}/lib/libomp.so"; \
    rm -rf /var/lib/apt/lists/*

FROM ubuntu-toolchain AS ubuntu

COPY --from=python-runtime /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=python-runtime /opt/python/ /opt/python/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock .python-version ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked \
    && /opt/optimization-bench-venv/bin/python \
        scripts/check_stack.py --profile "${OB_STACK_PROFILE}"

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM ubuntu-toolchain AS ubuntu-intel-toolchain

ENV OB_STACK_PROFILE=intel \
    ONEAPI_ROOT=/opt/intel/oneapi \
    MKLROOT=/opt/intel/oneapi/mkl/2026.3 \
    PATH=/opt/intel/oneapi/compiler/2026.3/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.3/lib:/opt/intel/oneapi/mkl/2026.3/lib:/opt/intel/oneapi/mkl/2026.3/lib/intel64

RUN set -eux; \
    curl --fail --silent --show-error --location \
        https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        | gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg; \
    printf '%s\n' \
        'deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main' \
        > /etc/apt/sources.list.d/oneAPI.list; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        intel-oneapi-compiler-dpcpp-cpp-2026.3=2026.3.0-625 \
        intel-oneapi-dpcpp-cpp-2026.3=2026.3.0-625 \
        intel-oneapi-compiler-fortran-2026.3=2026.3.0-625 \
        intel-oneapi-openmp-2026.3=2026.3.0-625 \
        intel-oneapi-mkl-core-devel-2026.3=2026.3.0-543 \
        intel-oneapi-mkl-core-2026.3=2026.3.0-543 \
        intel-oneapi-mkl-classic-include-2026.3=2026.3.0-543; \
    rm -rf /var/lib/apt/lists/*; \
    icpx --version; \
    ifx --version; \
    test -d "${MKLROOT}"

FROM ubuntu-intel-toolchain AS ubuntu-intel

COPY --from=python-runtime /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=python-runtime /opt/python/ /opt/python/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock .python-version ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked \
    && /opt/optimization-bench-venv/bin/python \
        scripts/check_stack.py --profile "${OB_STACK_PROFILE}"

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM nvidia/cuda:13.3.1-devel-ubuntu26.04@sha256:8cf42b8dc4c34d47fb42ffb0923f8a5e363469a7149181c094da336d311bb466 AS ubuntu-cuda

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/optimization-bench-venv \
    UV_PYTHON=/opt/python/bin/python3.15 \
    UV_NO_MANAGED_PYTHON=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/python/bin:${PATH} \
    MARIMO_HOST=0.0.0.0 \
    MARIMO_PORT=2718 \
    APP_DIR=/app \
    NOTEBOOK_PATH=/app/optimization-bench.py

ENV OB_STACK_PROFILE=cuda \
    OB_LLVM_OPENMP_ROOT=/opt/optimization-bench/llvm-openmp-23

RUN set -eux; \
    install -d -m 1777 /work; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gnupg; \
    curl --fail --silent --show-error --location \
        https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/llvm-archive-keyring.gpg; \
    printf '%s\n' \
        'deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/resolute/ llvm-toolchain-resolute-22 main' \
        'deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/resolute/ llvm-toolchain-resolute-23 main' \
        > /etc/apt/sources.list.d/llvm.list; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git \
        pciutils \
        linux-perf \
        build-essential \
        binutils \
        gcc-15 \
        g++-15 \
        gfortran-15 \
        gcc-16 \
        g++-16 \
        gfortran-16 \
        clang-22 \
        clang-23 \
        flang-23 \
        libmlir-23 \
        libomp-23-dev \
        'libomp5=1:23.*' \
        'ninja-build=1.*' \
        pkg-config \
        'libopenblas-openmp-dev=0.3.*'; \
    printf '%s\n' /usr/lib/llvm-23/lib \
        > /etc/ld.so.conf.d/optimization-bench-llvm-23.conf; \
    ldconfig; \
    OB_LIBOMP="$(dpkg-query -L libomp-23-dev \
        | awk '/\/libomp\.so$/ && !found { print; found = 1 }')"; \
    test -n "${OB_LIBOMP}"; \
    test -r "${OB_LIBOMP}"; \
    test -r /usr/lib/llvm-23/lib/clang/23/include/omp.h \
        || test -r "$(clang-23 -print-resource-dir)/include/omp.h"; \
    OB_OMP_HEADER="$(clang-23 -print-resource-dir)/include/omp.h"; \
    test -r "${OB_OMP_HEADER}"; \
    install -d \
        "${OB_LLVM_OPENMP_ROOT}/include" \
        "${OB_LLVM_OPENMP_ROOT}/lib"; \
    ln -sf "${OB_OMP_HEADER}" \
        "${OB_LLVM_OPENMP_ROOT}/include/omp.h"; \
    ln -sf "${OB_LIBOMP}" \
        "${OB_LLVM_OPENMP_ROOT}/lib/libomp.so"; \
    rm -rf /var/lib/apt/lists/*

COPY --from=python-runtime /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=python-runtime /opt/python/ /opt/python/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock .python-version ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked \
    && /opt/optimization-bench-venv/bin/python \
        scripts/check_stack.py --profile "${OB_STACK_PROFILE}"

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM fedora:45@sha256:a7d72ba2745b100a3351087472e5ee7b2450af7cf331e7673007e3817612839c AS fedora-toolchain

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/optimization-bench-venv \
    UV_PYTHON=/opt/python/bin/python3.15 \
    UV_NO_MANAGED_PYTHON=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/python/bin:${PATH} \
    MARIMO_HOST=0.0.0.0 \
    MARIMO_PORT=2718 \
    APP_DIR=/app \
    NOTEBOOK_PATH=/app/optimization-bench.py

ENV OB_STACK_PROFILE=base \
    OB_LLVM_OPENMP_ROOT=/opt/optimization-bench/llvm-openmp-23

RUN set -eux; \
    install -d -m 1777 /work; \
    dnf -y update; \
    dnf -y install \
        curl \
        ca-certificates \
        gnupg2 \
        git \
        pciutils \
        perf \
        make \
        binutils \
        gcc15 \
        gcc15-c++ \
        gcc15-gfortran \
        'gcc-16.*' \
        'gcc-c++-16.*' \
        'gcc-gfortran-16.*' \
        clang22 \
        'clang-23.*' \
        'flang-23.*' \
        'libomp-23.*' \
        'libomp-devel-23.*' \
        'ninja-build-1.*' \
        pkgconf-pkg-config \
        'openblas-openmp-0.3.*' \
        'openblas-devel-0.3.*' \
        flexiblas-devel; \
    test "$(/usr/bin/gcc -dumpversion | cut -d. -f1)" = 16; \
    test "$(/usr/bin/g++ -dumpversion | cut -d. -f1)" = 16; \
    test "$(/usr/bin/gfortran -dumpversion | cut -d. -f1)" = 16; \
    test "$(/usr/bin/clang -dumpversion | cut -d. -f1)" = 23; \
    test "$(/usr/bin/clang++ -dumpversion | cut -d. -f1)" = 23; \
    ln -sf /usr/bin/gcc /usr/local/bin/gcc-16; \
    ln -sf /usr/bin/g++ /usr/local/bin/g++-16; \
    ln -sf /usr/bin/gfortran /usr/local/bin/gfortran-16; \
    ln -sf /usr/bin/clang /usr/local/bin/clang-23; \
    ln -sf /usr/bin/clang++ /usr/local/bin/clang++-23; \
    OB_LIBOMP="$(rpm -ql libomp libomp-devel \
        | awk '/\/libomp\.so$/ && !found { print; found = 1 }')"; \
    OB_OMP_HEADER="$(clang-23 -print-resource-dir)/include/omp.h"; \
    test -n "${OB_LIBOMP}"; \
    test -r "${OB_LIBOMP}"; \
    test -r "${OB_OMP_HEADER}"; \
    install -d \
        "${OB_LLVM_OPENMP_ROOT}/include" \
        "${OB_LLVM_OPENMP_ROOT}/lib"; \
    ln -sf "${OB_OMP_HEADER}" \
        "${OB_LLVM_OPENMP_ROOT}/include/omp.h"; \
    ln -sf "${OB_LIBOMP}" \
        "${OB_LLVM_OPENMP_ROOT}/lib/libomp.so"; \
    ldconfig; \
    dnf clean all; \
    rm -rf /var/cache/dnf

ENV PKG_CONFIG_PATH=/opt/optimization-bench/pkgconfig

RUN set -eux; \
    test -r /usr/lib64/libopenblaso.so; \
    test -r /usr/include/openblas/cblas.h; \
    OB_OPENBLAS_VERSION="$(rpm -q --qf '%{VERSION}' openblas-openmp)"; \
    install -d /opt/optimization-bench/pkgconfig; \
    printf '%s\n' \
        'prefix=/usr' \
        'libdir=${prefix}/lib64' \
        'includedir=${prefix}/include/openblas' \
        '' \
        'Name: OpenBLAS' \
        'Description: OpenBLAS OpenMP LP64 backend' \
        "Version: ${OB_OPENBLAS_VERSION}" \
        'Libs: -L${libdir} -lopenblaso' \
        'Cflags: -I${includedir}' \
        > /opt/optimization-bench/pkgconfig/openblas.pc; \
    pkg-config --print-errors --cflags --libs openblas

FROM fedora-toolchain AS fedora

COPY --from=python-runtime /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=python-runtime /opt/python/ /opt/python/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock .python-version ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked \
    && /opt/optimization-bench-venv/bin/python \
        scripts/check_stack.py --profile "${OB_STACK_PROFILE}"

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM fedora-toolchain AS fedora-intel-toolchain

ENV OB_STACK_PROFILE=intel \
    ONEAPI_ROOT=/opt/intel/oneapi \
    MKLROOT=/opt/intel/oneapi/mkl/2026.3 \
    PATH=/opt/intel/oneapi/compiler/2026.3/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.3/lib:/opt/intel/oneapi/mkl/2026.3/lib:/opt/intel/oneapi/mkl/2026.3/lib/intel64
    
RUN set -eux; \
    rpm --import \
        https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB; \
    printf '%s\n' \
        '[oneAPI]' \
        'name=Intel oneAPI repository' \
        'baseurl=https://yum.repos.intel.com/oneapi' \
        'enabled=1' \
        'gpgcheck=1' \
        'repo_gpgcheck=1' \
        'gpgkey=https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB' \
        > /etc/yum.repos.d/oneAPI.repo; \
    dnf -y install \
        intel-oneapi-compiler-dpcpp-cpp-2026.3-2026.3.0-625 \
        intel-oneapi-dpcpp-cpp-2026.3-2026.3.0-625 \
        intel-oneapi-compiler-fortran-2026.3-2026.3.0-625 \
        intel-oneapi-openmp-2026.3-2026.3.0-625 \
        intel-oneapi-mkl-core-devel-2026.3-2026.3.0-543 \
        intel-oneapi-mkl-core-2026.3-2026.3.0-543 \
        intel-oneapi-mkl-classic-include-2026.3-2026.3.0-543; \
    dnf clean all; \
    rm -rf /var/cache/dnf; \
    icpx --version; \
    ifx --version; \
    test -d "${MKLROOT}"

FROM fedora-intel-toolchain AS fedora-intel

COPY --from=python-runtime /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=python-runtime /opt/python/ /opt/python/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock .python-version ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked \
    && /opt/optimization-bench-venv/bin/python \
        scripts/check_stack.py --profile "${OB_STACK_PROFILE}"

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]
