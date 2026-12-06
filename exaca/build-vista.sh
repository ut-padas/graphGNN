#!/usr/bin/env bash
# Build ExaCA from the pinned submodule external/ExaCA for Vista CPUs (Kokkos OpenMP); run on a login node
# (configure downloads nlohmann_json).
# usage: bash exaca/build-vista.sh          -> external/ExaCA-install/bin/ExaCA
# Defaults are the modules that built the training campaigns; override with BUILD, PREFIX, KOKKOS_DIR, CMAKE, JOBS
# (1: login nodes limit processes; about 3 min).
set -Eeuo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/external/ExaCA"
BUILD="${BUILD:-${REPO_ROOT}/external/ExaCA-build}"
PREFIX="${PREFIX:-${REPO_ROOT}/external/ExaCA-install}"
KOKKOS_DIR="${KOKKOS_DIR:-/home1/apps/nvidia24/kokkos/4.5.01/omp/lib64/cmake/Kokkos}"
CMAKE="${CMAKE:-/home1/apps/cmake/4.1.1/bin/cmake}"

# the commit graphGNN records; one pack thread for the login-node thread limit
git -C "${REPO_ROOT}" -c pack.threads=1 -c index.threads=1 submodule update --init external/ExaCA
COMMIT="$(git -C "${SRC}" rev-parse HEAD)"

# build a local clone: ExaCA's CMake records the commit only when .git is a directory, which it is not in a submodule
rm -rf "${BUILD}/src"; mkdir -p "${BUILD}"
git -c pack.threads=1 -c index.threads=1 clone -q --no-checkout "${SRC}" "${BUILD}/src"
git -C "${BUILD}/src" checkout -q "${COMMIT}"
cd "${BUILD}"                                                       # compiler probes write here

"${CMAKE}" -S "${BUILD}/src" -B "${BUILD}/obj" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx \
    -DKokkos_DIR="${KOKKOS_DIR}" -DCMAKE_INSTALL_PREFIX="${PREFIX}" -DExaCA_ENABLE_TESTING=OFF \
    -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
"${CMAKE}" --build "${BUILD}/obj" -j "${JOBS:-1}"
"${CMAKE}" --install "${BUILD}/obj"

echo "ExaCA ${COMMIT:0:7} -> ${PREFIX}/bin/ExaCA"
