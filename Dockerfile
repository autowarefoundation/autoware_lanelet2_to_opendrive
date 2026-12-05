# syntax=docker/dockerfile:1.7
# Python 3.10 matches the package's `requires-python` (>=3.10,<3.11) and the
# repository's .python-version. Every dependency, including the Lanelet2 Python
# API (simple-lanelet2), installs from a prebuilt wheel, so the image needs no
# Boost, no C++ toolchain and no LD_LIBRARY_PATH.
FROM ubuntu:22.04 AS base
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.10 python3.10-venv python3-pip \
      libgl1 \
      git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
# Avoid "dubious ownership" errors from git on the host-owned bind-mounted
# .git (see docs/docker.md#running-from-a-git-worktree).
RUN git config --system --add safe.directory '*'
COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /uvx /usr/local/bin/
WORKDIR /workspace

# Single deps stage: copy full workspace sources and run a single uv sync
# with --dev; convert reuses the same install.
FROM base AS deps
COPY pyproject.toml uv.lock .python-version ./
COPY autoware_lanelet2_to_opendrive/ autoware_lanelet2_to_opendrive/
RUN uv sync --frozen --dev --extra carla

FROM deps AS dev
ENV PATH="/workspace/.venv/bin:${PATH}"
CMD ["bash"]

# deps-nocarla mirrors `deps` above but installs without the `carla` extra,
# producing a venv that runs natively on the host architecture (no
# linux/amd64 pin needed).
FROM base AS deps-nocarla
COPY pyproject.toml uv.lock .python-version ./
COPY autoware_lanelet2_to_opendrive/ autoware_lanelet2_to_opendrive/
RUN uv sync --frozen --dev

FROM deps-nocarla AS dev-nocarla
ENV PATH="/workspace/.venv/bin:${PATH}"
CMD ["bash"]

FROM base AS convert
COPY --from=deps /workspace /workspace
ENV PATH="/workspace/.venv/bin:${PATH}"
WORKDIR /io
ENTRYPOINT ["convert"]
CMD ["--help"]
