# LAMMPS: PyTorch

## Requirements
- LAMMPS version of `stable_2Aug2023_update3`
- [`CUDA-aware OpenMPI`](https://www.open-mpi.org/faq/?category=buildcuda) for faster parallel MD (optional)

CUDA-aware OpenMPI is optional but recommended for parallel MD. If it is not available, GPUs will communicate via the CPU when running in parallel mode. It is still faster than using only one GPU, but its efficiency is lower.

:::{note}
CUDA-aware OpenMPI does not support NVIDIA gaming GPUs. Since the software is closely tied to hardware specifications, please consult your server administrator if CUDA-aware OpenMPI is unavailable.
:::

## Build

Ensure the LAMMPS version is `stable_2Aug2023_update3`. You can easily switch the version using Git. After switching the version, run `sevenn patch_lammps` with the LAMMPS directory path as an argument.

```bash
git clone https://github.com/lammps/lammps.git lammps_sevenn --branch stable_2Aug2023_update3 --depth=1
sevenn patch_lammps ./lammps_sevenn {--enable_flash} {--enable_oeq} {--jet} {--d3}
```
You can refer to `sevenn/pair_e3gnn/patch_lammps.sh` for details of the patch process.


:::{tip}
(Optional) Add `--enable_flash` option to accelerate SevenNet for LAMMPS using flashTP. You must preinstall [flashTP](accelerator.md#flashtp) before building LAMMPS with flashTP.

(Optional) Add `--enable_oeq` option to accelerate SevenNet for LAMMPS using OpenEquivariance. You must preinstall [OpenEquivariance](accelerator.md#openequivariance) before building LAMMPS with OpenEquivariance.

(Optional) Add `--jet` option to install the `jet/e3gnn` pair style for models deployed with JET. You must preinstall [JET](accelerator.md#jet) before building LAMMPS with JET.
:::

### (Optional) Build with GPU-D3 pair style
Add `--d3` option to install GPU-accelerated [Grimme's D3 method](https://doi.org/10.1063/1.3382344) pair style. You can manually select the target capability using the `TORCH_CUDA_ARCH_LIST` environment variable. For example, you can use: `export TORCH_CUDA_ARCH_LIST="6.1;7.0;8.0;8.6;8.9;9.0"`. For additional details, see the {doc}`../user_guide/d3`.


Then build the LAMMPS binary:

```bash
cd ./lammps_sevenn
mkdir build
cd build
cmake ../cmake -DCMAKE_PREFIX_PATH=`python -c 'import torch;print(torch.utils.cmake_prefix_path)'`
make -j4
```

---

If the error `MKL_INCLUDE_DIR NOT-FOUND` occurs, you can use a dummy directory.
```bash
-DMKL_INCLUDE_DIR=/tmp
```

“Undefined reference” errors can be caused by missing linked libraries, incorrect link order, ABI mismatches, or missing dependent shared libraries.
If the missing symbol lives in a shared library, ensure the library’s location is included in $LD_LIBRARY_PATH or CMake RPATH settings.

For other error cases, solution can be found in the [`pair-nequip`](https://github.com/mir-group/pair_nequip) repository, as we share the same architecture.

If the compilation is successful, the executable `lmp` can be found at `{path_to_lammps_dir}/build`.
To use this binary easily, create a soft link to your bin directory, which should be included in your `$PATH`.

```bash
ln -s {absolute_path_to_lammps_directory}/build/lmp $HOME/.local/bin/lmp
```

This allows you to run the binary using `lmp -in my_lammps_script.lmp`.

## Usage
### Potential deployment
Please check {ref}`sevenn graph_build<sevenn-graph-build>` for detail.

To deploy LAMMPS models from checkpoints for both serial and parallel execution, use {ref}`sevenn get_model<sevenn-get-model>`.

### Single-GPU MD

For single-GPU MD simulations, the `e3gnn` pair_style should be used. A minimal input script is provided below:
```text
units       metal
atom_style  atomic
pair_style  e3gnn
pair_coeff  * * {path to serial model} {space separated chemical species}
```

With one CUDA rank, `e3gnn` replays the model and its force derivative for
repeated input shapes. Use `pair_style e3gnn disable_cuda_graph` to run eagerly.
FlashTP models use eager execution.

:::{note}
If the LAMMPS is built with GPU-D3 pair style, you can combine SevenNet with D3 through the `pair/hybrid` command as the example below. For detailed instruction about parameters, supporting functionals and damping types, refer to {doc}`../user_guide/d3`.
```
pair_style hybrid/overlay e3gnn d3 9000 1600 damp_bj pbe
pair_coeff      * * e3gnn {path to serial model} {space separated chemical species}
pair_coeff      * * d3    {space separated chemical species}
```
:::

### JET

A model deployed with `sevenn get_model --enable_jet` runs with the `jet/e3gnn` pair style (LAMMPS patched with `--jet`):
```text
units       metal
atom_style  atomic
pair_style  jet/e3gnn
pair_coeff  * * {path to serial model} {space separated chemical species}
```

`jet/e3gnn` requires a CUDA GPU (on CPU, use `e3gnn` with a model deployed without JET). It replays the whole step (model, force and virial) as one CUDA graph and builds the edge list on the GPU (and the neighbor list on one rank, unless `neigh_modify exclude` is set). Use `pair_style jet/e3gnn disable_cuda_graph` to run eagerly. It combines with D3 like `e3gnn` (`pair_style hybrid/overlay jet/e3gnn d3 ...`), and on one MPI rank it also accepts models deployed without JET.

`jet/e3gnn` runs on several MPI ranks (`mpirun -np N lmp ...`): each rank evaluates its own atoms plus a halo of `num_conv` hops. This needs a serial model deployed with JET, an orthogonal box, `newton pair on`, and consecutive atom IDs. All ranks use the first visible GPU; use `e3gnn/parallel` for multi-GPU MD.

### Multi-GPU MD

For multi-GPU MD simulations, the `e3gnn/parallel` pair_style should be used. A minimal input script is provided below:

```text
units       metal
atom_style  atomic
pair_style  e3gnn/parallel
pair_coeff  * * {number of message-passing layers} {directory of parallel model} {space separated chemical species}
```

For example,

```text
pair_style e3gnn/parallel
pair_coeff * * 4 ./deployed_parallel Hf O
```

Use `pair_style e3gnn/parallel cuda_graph` to replay local model work on each
CUDA rank, or `pair_style e3gnn/parallel disable_cuda_graph` to run eagerly.
Replay is enabled by default on one CUDA rank. MPI ghost exchange runs between
the captured forward and backward calculations.

`e3gnn`, `jet/e3gnn`, and `e3gnn/parallel` all expose SevenNet per-atom virials
through `compute stress/atom NULL pair`.

The number of message-passing layers corresponds to the number of `*.pt` files in the `./deployed_parallel` directory.

It is expected that there is one GPU per MPI process. If the number of available GPUs is less than the number of MPI processes, the simulation may run inefficiently.

Subdomains may be empty as atoms move, are inserted, or are deleted.
Atom IDs can have gaps after deletion.

:::{caution}
Currently, our D3 algorithm is not supported by multi-GPU.
:::
