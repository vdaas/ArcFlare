# Dockerfile
# ArcFlare standalone image: C++ CLI tools + Python nanobind SDK.
# Default build flags: AF_FP16_BEAM=ON AF_BAPQ=ON AF_SAQ=ON
#
# CLI usage:
#   docker run --rm -v /data:/data arcflare:latest build_index \
#       /data/sift.hdf5 /data/idx 32 256 1.4 l2 gorder 128
#   docker run --rm -v /data:/data arcflare:latest ann_bench \
#       /data/idx /data/sift.hdf5 10 24 80
# Python:
#   docker run --rm -it arcflare:latest python3

ARG UBUNTU_VERSION=24.04

# ── Stage 1: C++ build ───────────────────────────────────────────────────────
FROM ubuntu:${UBUNTU_VERSION} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        cmake ninja-build g++ \
        libhdf5-dev libhdf5-serial-dev \
        libomp-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /arcflare
COPY CMakeLists.txt .
COPY src/     src/
COPY include/ include/
COPY tests/   tests/

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DAF_FP16_BEAM=ON \
        -DAF_BAPQ=ON \
        -DAF_SAQ=ON \
        -DARCFLARE_BUILD_TESTS=ON \
    && cmake --build build -- -j$(nproc) \
    && cmake --install build --prefix /install

# ── Stage 2: Python SDK wheel ─────────────────────────────────────────────────
FROM ubuntu:${UBUNTU_VERSION} AS python-sdk

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        cmake ninja-build g++ \
        libomp-dev \
        python3 python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

# sdks/python/CMakeLists.txt resolves ARCFLARE_ROOT as ../../ from its own dir,
# so the directory layout /arcflare/{src,include,sdks/python} must be preserved.
WORKDIR /arcflare
COPY src/     src/
COPY include/ include/
COPY sdks/    sdks/

RUN pip3 install --break-system-packages --no-cache-dir \
        "scikit-build-core>=0.3" "nanobind>=2.0"

WORKDIR /arcflare/sdks/python
RUN pip3 wheel --no-cache-dir --wheel-dir /wheels . \
        -C cmake.define.AF_FP16_BEAM=ON \
        -C cmake.define.AF_BAPQ=ON \
        -C cmake.define.AF_SAQ=ON

# ── Stage 3: Runtime ──────────────────────────────────────────────────────────
FROM ubuntu:${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
        libhdf5-dev libhdf5-serial-dev \
        python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Headers + static library (for downstream C++ embedding)
COPY --from=builder /install/ /usr/local/

# CLI tools
COPY --from=builder /arcflare/build/tests/ann_bench   /usr/local/bin/ann_bench
COPY --from=builder /arcflare/build/tests/build_index /usr/local/bin/build_index

# Python SDK
COPY --from=python-sdk /wheels/ /tmp/wheels/
RUN pip3 install --break-system-packages --no-cache-dir numpy /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels

WORKDIR /data
LABEL org.opencontainers.image.description="ArcFlare ANN index: CLI + Python SDK (AF_FP16_BEAM AF_BAPQ AF_SAQ)"

CMD ["/bin/bash"]
