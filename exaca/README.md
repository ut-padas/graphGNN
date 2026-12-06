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

## Runs

```
python exaca/make_runs.py extract/examples/input.json out/ --runs 168 --G 0.5 10 --V 0.2 2 --epsilon 0.001 0.004 --seed 1001
```

One value fixes a parameter, two give a log-uniform range; `--grid` takes lists and makes every combination
(`--repeats` per combination). Writes `out/<name>/input.json` (output `<name>.vtk`), `out/directory.csv`,
`out/tasks.txt` and `out/make_runs.json`; `python exaca/make_runs.py -h` for the options.

Runs are independent: run them in parallel on a compute node. Vista CPU node, 16 runs of 8 threads; a run whose VTK
exists is skipped, so a resubmitted job only redoes the missing ones:

```
#!/bin/bash
#SBATCH -p gg -N 1 -n 1 -t 01:00:00 -A <account>
module load kokkos/4.5.01-omp
export OMP_NUM_THREADS=8 OMPI_MCA_smsc=^knem EXACA=<graphGNN>/external/ExaCA-install/bin/ExaCA
run() { cd $1 && { [ -s $1.vtk ] || { $EXACA input.json > exaca.log 2>&1 && rm -f $1_layer0*; }; } || echo "$1 FAILED"; }
export -f run
cd out && xargs -P 16 -I{} bash -c 'run {}' < tasks.txt
```

Then the samples, from the table or from the run directories:

```
python -m extract --data $(sed 's|.*|out/&/&.vtk|' out/tasks.txt) dataset_exaca.pkl --directory out/directory.csv \
       --orientations external/ExaCA-install/share/ExaCA/GrainOrientationVectors.csv --features G,V,epsilon
python -m extract $(sed 's|.*|out/&|' out/tasks.txt) dataset_exaca.pkl \
       --orientations external/ExaCA-install/share/ExaCA/GrainOrientationVectors.csv --features G,V,epsilon
```
