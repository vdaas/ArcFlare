# Dockerfile
# ArcFlare standalone image: C++ CLI tools + Python nanobind SDK.
#
# CLI usage:
#   docker run --rm -v /data:/data arcflare:latest build_index \
#       /data/sift.hdf5 /data/idx 32 256 1.4 l2 gorder 128
#   docker run --rm -v /data:/data arcflare:latest arcflare bench \
#       /data/idx /data/sift.hdf5 10 24 80
# Python:
#   docker run --rm -it arcflare:latest python3

ARG UBUNTU_VERSION=24.04

# ── Stage 1: C++ build ───────────────────────────────────────────────────────
FROM ubuntu:${UBUNTU_VERSION} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/llvm-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-23 main" \
        > /etc/apt/sources.list.d/llvm-23.list \
    && apt-get update -qq && apt-get install -y --no-install-recommends \
        cmake ninja-build clang-23 lld-23 libomp-23-dev \
        libhdf5-dev libhdf5-serial-dev \
    && rm -rf /var/lib/apt/lists/*
ENV CC=clang-23 CXX=clang++-23 LDFLAGS="-fuse-ld=lld-23"

WORKDIR /arcflare
COPY CMakeLists.txt .
COPY cmake/   cmake/
COPY src/     src/
COPY include/ include/
COPY cmd/     cmd/
COPY tools/   tools/
COPY tests/   tests/

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DARCFLARE_BUILD_TESTS=ON \
    && cmake --build build -- -j$(nproc) \
    && cmake --install build --prefix /install \
    && mkdir -p /install/lib \
    && cp -L "$(find /usr/lib -name 'libomp.so.5' -print -quit)" /install/lib/libomp.so.5

# ── Stage 2: Python SDK wheel ─────────────────────────────────────────────────
FROM ubuntu:${UBUNTU_VERSION} AS python-sdk

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/llvm-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-23 main" \
        > /etc/apt/sources.list.d/llvm-23.list \
    && apt-get update -qq && apt-get install -y --no-install-recommends \
        cmake ninja-build clang-23 lld-23 libomp-23-dev \
        python3 python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*
ENV CC=clang-23 CXX=clang++-23 LDFLAGS="-fuse-ld=lld-23"

# sdks/python/CMakeLists.txt resolves ARCFLARE_ROOT as ../../ from its own dir,
# so the directory layout /arcflare/{src,include,sdks/python} must be preserved.
WORKDIR /arcflare
COPY cmake/   cmake/
COPY src/     src/
COPY include/ include/
COPY sdks/    sdks/

RUN pip3 install --break-system-packages --no-cache-dir \
        "scikit-build-core>=1.2.0" "nanobind>=3.1.0"

WORKDIR /arcflare/sdks/python
RUN pip3 wheel --no-cache-dir --no-build-isolation --wheel-dir /wheels .

# ── Stage 3: Runtime ──────────────────────────────────────────────────────────
FROM ubuntu:${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        libhdf5-dev libhdf5-serial-dev \
        python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Headers + static library (for downstream C++ embedding) + Clang 23 OpenMP runtime
COPY --from=builder /install/ /usr/local/
RUN ldconfig

# CLI tools
COPY --from=builder /arcflare/build/cmd/arcflare      /usr/local/bin/arcflare
COPY --from=builder /arcflare/build/tests/build_index /usr/local/bin/build_index

# Python SDK
COPY --from=python-sdk /wheels/ /tmp/wheels/
RUN pip3 install --break-system-packages --no-cache-dir numpy /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels

WORKDIR /data
LABEL org.opencontainers.image.description="ArcFlare ANN index: CLI + Python SDK"

CMD ["/bin/bash"]
