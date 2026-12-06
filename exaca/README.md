# ExaCA

`external/ExaCA` pins the ExaCA version used for GrainGNN data (MattRolchigo/ExaCA, branch `pipit`).

```
git submodule update --init external/ExaCA
```

Build it as in ExaCA's README (CMake with your Kokkos and MPI). Vista, Kokkos OpenMP:

```
module load kokkos/4.5.01-omp
cmake -S external/ExaCA -B external/ExaCA-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx \
      -DKokkos_DIR=$TACC_KOKKOS_DIR/lib64/cmake/Kokkos -DCMAKE_INSTALL_PREFIX=$PWD/external/ExaCA-install
cmake --build external/ExaCA-build && cmake --install external/ExaCA-build
```

Run `external/ExaCA-install/bin/ExaCA input.json` with the same Kokkos module loaded.

ExaCA records its commit in the output json only when built from a clone (`git clone external/ExaCA src`, then
`cmake -S src ...`); a submodule build reports "Not a git repository".

Keep `OMP_NUM_THREADS` fixed within a campaign: the grain field changes slightly with the thread count.
