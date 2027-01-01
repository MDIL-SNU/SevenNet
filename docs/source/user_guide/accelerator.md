# Accelerators

This document describes available accelerator integrations in SevenNet and their installation guide.
For the fastest one, see [Performance](./performance.md).

:::{caution}
We do not support CuEquivariance and LunaTP for [LAMMPS: Torch](./lammps_torch.md). You must use [LAMMPS: ML-IAP](./lammps_mliap.md) for CuEquivariance and LunaTP.
:::

[FlashTP](https://openreview.net/forum?id=wiQe95BPaB), [CuEquivariance](https://github.com/NVIDIA/cuEquivariance), and [OpenEquivariance](https://github.com/PASSIONLab/OpenEquivariance) provide acceleration for both SevenNet training and inference.

:::{tip}
For small systems, FlashTP with [LAMMPS: Torch](./lammps_torch.md) shows performance advantage over cuEquivariance with [LAMMPS: ML-IAP](./lammps_mliap.md).
A performance crossover occurs at around 10³ atoms, beyond which cuEquivariance becomes more efficient.  (For more information, check section 2.7 of the [SevenNet-Omni paper](https://doi.org/10.1038/s41467-026-70195-8))

FlashTP with [LAMMPS: Torch](./lammps_mliap.md) is generally faster than FlashTP with [LAMMPS: ML-IAP](./lammps_mliap.md).
:::

## [CuEquivariance](https://github.com/NVIDIA/cuEquivariance)

CuEquivariance is an NVIDIA Python library designed to facilitate the construction of high-performance geometric neural networks using segmented polynomials and triangular operations. CuEquivariance accelerates SevenNet during training, inference with ASE and LAMMPS via ML-IAP.

### Requirements
- Python >= 3.10
- cuEquivariance >= 0.6.1

### Installation
After installation of SevenNet, install cuEquivariance via the pip extras:

```bash
pip install sevenn[cueq12]  # For CUDA 12.x
pip install sevenn[cueq13]  # For CUDA 13.x
```

This will install `cuequivariance`, `cuequivariance-torch`, and the corresponding `cuequivariance-ops-torch-cu{12,13}`.

Alternatively, you can install cuEquivariance manually following [their guideline](https://github.com/NVIDIA/cuEquivariance).

:::{note}
Some GeForce GPUs do not support `pynvml`,
causing `pynvml.NVMLError_NotSupported: Not Supported`.
Then try a lower cuEquivariance version, such as 0.6.1.
:::

Check your installation:
```bash
python -c 'from sevenn.nn.cue_helper import is_cue_available; print(is_cue_available())'
True
```

## [FlashTP](https://github.com/SNU-ARC/flashTP)

FlashTP, presented in [FlashTP: Fused, Sparsity-Aware Tensor Product for Machine Learning Interatomic Potentials](https://openreview.net/forum?id=wiQe95BPaB), is a high-performance Tensor-Product library for Machine Learning Interatomic Potentials (MLIPs).

FlashTP accelerates SevenNet during both training and inference, achieving up to ~4× speedup.

### Requirements
- Python >= 3.10
- flashTP >= 0.1.0
- CUDA toolkit >= 12.0

### Installation
Choose `CUDA_ARCH_LIST` for your GPU(s) (see [compute compatibility](https://developer.nvidia.com/cuda/gpus))

```bash
git clone https://github.com/SNU-ARC/flashTP.git
cd flashTP
pip install -r requirements.txt
CUDA_ARCH_LIST="80;90" pip install . --no-build-isolation
```

:::{note}
During installation of FlashTP,
`subprocess.CalledProcessError: ninja ... exit status 137`
typically indicates out-of-memory during compilation.
Try reducing the build parallelism:
```bash
export MAX_JOBS=1
```
:::

Check your installation:
```bash
python -c 'from sevenn.nn.flash_helper import is_flash_available; print(is_flash_available())'
True
```

For more information, see [FlashTP](https://github.com/SNU-ARC/flashTP).

## [OpenEquivariance](https://github.com/PASSIONLab/OpenEquivariance)

OpenEquivariance (oEq) is a library for acceleration of equivariant tensor products. Unlike cuEquivariance, its kernels are compiled once per irreps configuration, eliminating runtime recompilation overhead during training on diverse datasets.

### Requirements
- Python >= 3.10
- openequivariance

### Installation
```bash
pip install sevenn[oeq]
```

Check your installation:
```bash
python -c 'from sevenn.nn.oeq_helper import is_oeq_available; print(is_oeq_available())'
True
```

For more information, see [OpenEquivariance](https://github.com/PASSIONLab/OpenEquivariance).

## [LunaTP (experimental)](https://github.com/HPC-AI-Team/LunaEquivariance)

:::{caution}
LunaTP support in SevenNet is currently experimental.
:::

LunaTP (LunaEquivariance package) replaces the tensor product convolution with a fused kernel that accumulates the messages of each destination atom in registers before one store to global memory. SevenNet also replaces the linear layers, the self-connection tensor product, and the gate nonlinearity with their LunaEquivariance counterparts.

### Requirements
- Python >= 3.10, PyTorch >= 2.8
- NVIDIA GPU with compute capability 8.0 or later, CUDA toolkit with `nvcc`
- LunaEquivariance 0.3.0

### Installation
```bash
pip install sevenn[lunatp]
```

Check your installation:
```bash
python -c 'from sevenn.nn.lunatp_helper import is_lunatp_available; print(is_lunatp_available())'
True
```

### Kernel compilation
A LunaTP calculator or ML-IAP potential compiles the kernels it uses in parallel (default: min(16, available CPUs) compilers): those of its options when the model is prepared, and those of its modules at the first structure when fused inference specializes the model for the species. It also builds the standalone CUDA radial table when CuPy is installed. The cache (`LUNAEQ_CACHE_DIR`) depends on the Python and PyTorch versions, the compilers, and the GPU architecture. Kernels built with `python` are reused by LAMMPS.

`SEVENNET_LUNATP_PRECOMPILE_WORKERS` sets the number of compilers. Set it to `0` to compile kernels at first use. `sevenn train` also compiles the kernels for training with force and stress losses.

`sevenn lunatp_precompile` compiles the kernels of a checkpoint ahead of time, for example on a node other than the one of the later calculations. It covers every inference option: plain LunaTP, fusion with exact or tabulated radial weights, and ML-IAP CUDA Graph preparation.
```bash
sevenn lunatp_precompile 7net-omni           # kernels for inference (energy, forces, stress)
sevenn lunatp_precompile 7net-omni --train   # also the kernels for training with force and stress losses
```
`--max_workers` sets the number of compilers. `--wide` also builds the fused kernels with 64-bit offsets, which are otherwise compiled when a system needs them.

`sevenn get_model --use_mliap --enable_lunatp` compiles the kernels of the deployed potential, with its options, for one and for several MPI ranks.

For tensor-product self-connections, fused inference builds kernels in parallel
the first time it sees a new number of species. Later calculations reuse those
kernels for any combination of the same size. Use `--species_widths 3 6` with
either command to prepare widths ahead of simulation, or `--all_species_widths`
with `sevenn lunatp_precompile` to prepare all of them.

### Fused inference and radial interpolation

The fused LunaTP kernels combine tensor products with radial weight lookup
and force backpropagation. They can use exact radial MLP weights or cubic
Hermite interpolation. Interpolation also works as a separate radial operation.
The default grid starts at 0 Å and uses 0.002 Å spacing.
With a positive first knot, shorter distances use cubic extrapolation.

ASE, LAMMPS ML-IAP, TorchSim and ALCHEMI share these defaults:

- Radial interpolation for compatible models built from a checkpoint.
- Fused kernels for LunaTP checkpoints on CUDA.

CUDA Graph replay in ASE and single-rank LAMMPS is off by default, see
[ASE](./ase_calculator.md) and [ML-IAP](./lammps_mliap.md).

On CUDA, a radial table outside the fused kernels uses a CuPy kernel when
CuPy is installed.

See the [ASE](./ase_calculator.md#accelerating-inference) and
[ML-IAP](./lammps_mliap.md) options for disabling or configuring these paths.

For more information, see [LunaEquivariance](https://github.com/HPC-AI-Team/LunaEquivariance).

## Usage
After the installation, you can leverage the accelerator with appropriate flag (`--enable_cueq`), (`--enable_flash`), (`--enable_oeq`), or (`--enable_lunatp`) options

- [Training](./cli.md#sevenn-train)
- [ASE Calculator](./ase_calculator.md)
- {ref}`LAMMPS<sevenn-get-model>`
