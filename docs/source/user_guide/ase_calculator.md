(ase_calculator)=
# ASE calculator

## `SevenNetCalculator`

SevenNet provides an ASE interface via the ASE calculator. Models can be loaded using the following Python code:
```python
from sevenn.calculator import SevenNetCalculator
# The 'task' argument is required if the model is trained with multi-fidelity learning enabled.
calc_omni = SevenNetCalculator(model='7net-omni', task='mpa')
```

## D3 dispersion correction

SevenNet also supports a CUDA-accelerated Grimme D3 van der Waals corrections through ASE calculators.
For the method, units, supported functionals/damping types, and limitations, see {doc}`./d3`.

### `SevenNetD3Calculator` (SevenNet + D3)

It sums a `SevenNetCalculator` and a `D3Calculator`, returning combined energy, forces, and stress.

```python
# To obtain 7net-0 + D3(BJ) results
from sevenn.calculator import SevenNetD3Calculator
calc = SevenNetD3Calculator(
           model='7net-0',
           device='cuda',
           functional_name='pbe',  # 7net-0 is trained with PBE results
           damping_type='damp_bj',
       )
```

It accepts every `SevenNetCalculator` argument (`model`, `task`, `enable_cueq`/`enable_flash`/`enable_oeq`, ...) plus the D3 parameters listed below.

### `D3Calculator` (D3 only)

`D3Calculator` computes only the D3 dispersion term. Use it directly when you want the dispersion contribution on its own, or combine it with another calculator via ASE's `SumCalculator` (this is exactly what `SevenNetD3Calculator` does internally):

```python
from ase.calculators.mixing import SumCalculator
from sevenn.calculator import SevenNetCalculator, D3Calculator

calc = SumCalculator([SevenNetCalculator(model='7net-0'), D3Calculator()])
```

### D3 parameters

Both calculators share the same D3 knobs:

| Parameter | Default | Description |
| --- | --- | --- |
| `damping_type` | `'damp_bj'` | Becke-Johnson damping |
| `functional_name` | `'pbe'` | XC functional where the D3 parameters are fitted to |
| `vdw_cutoff` | `9000` | Squared energy/force cutoff in Bohr² (≈ 50.20 Å) |
| `cn_cutoff` | `1600` | Squared coordination-number cutoff in Bohr² (≈ 21.17 Å) |

See {doc}`./d3` for the full explanation of each option and the list of supported functionals.

:::{caution}
The D3 calculators require a CUDA GPU (compute capability ≥ 6.0); CPU + D3 is not supported. There is also a hard limit of 46,340 atoms per call. See the Cautions section of {doc}`./d3`.
:::

## Accelerating inference

Select one tensor-product backend with `enable_cueq`, `enable_flash`,
`enable_oeq`, or `enable_lunatp`. See [accelerator setup](./accelerator.md).
```python
from sevenn.calculator import SevenNetCalculator
calc = SevenNetCalculator(model='7net-0', enable_lunatp=True)
```

On CUDA, the calculator replays compatible calls by default and runs eagerly
when it cannot reuse a capture. Pass `cuda_graph=False` to disable replay.
FlashTP uses eager execution.

Compatible checkpoint radial MLPs use Hermite interpolation by default
with any TP backend. Pass `radial_table=False` to evaluate the original
MLP. Set `radial_knots` and `radial_r_min` to change the grid. For a
`model_instance`, set `radial_table=True` to convert its radial networks.

With `enable_lunatp=True`, compatible CUDA checkpoints also use fused kernels
by default. Pass `fused=False` to disable fusion.

If you encounter the error `CUDA is not installed or nvcc is not available`, please ensure the `nvcc` compiler is available. Currently, CPU + D3 is not supported.

Various pretrained SevenNet models can be accessed by setting the model variable to predefined keywords like `7net-omni`, `7net-nano-5.5`, `7net-mf-ompa`, `7net-omat`, `7net-l3i5`, and `7net-0`.

User-trained models can be applied with the ASE calculator. In this case, the `model` parameter should be set to the checkpoint path from training.

:::{tip}
When 'auto' is passed to the `device` parameter (the default setting), SevenNet utilizes GPU acceleration if available.
:::

## Custom neighbor lists

Pass a callable as `neighbor_list_fn` to select a neighbor builder for one
calculator. It receives the ASE atoms, cutoff in Å and calculator device.
Return two PyTorch tensors on that device. The first is an int64 index of
shape `(2, E)` with both directions of each pair. The second is a float32
tensor of shape `(E, 3)` containing the displacement from the first atom to
the periodic image of the second atom in Å. Include every image within the
cutoff, including nonzero images of the same atom. Omit zero-shift self pairs.

Custom edges are sorted on the device and evaluated eagerly. Returning
`None` delegates that structure to the usual builder, including CUDA Graph
replay when enabled. Without a callback the calculator behaves as before.

### Triton example

With CUDA and Triton available, use the bundled cell list for large periodic
systems. The first call compiles the kernels.

```python
from sevenn.calculator import SevenNetCalculator
from sevenn.triton_neighbors import triton_neighbor_list

calc = SevenNetCalculator('7net-0', device='cuda', neighbor_list_fn=triton_neighbor_list)
```

This builder requires all three periodic directions and cell heights of at
least three cutoffs. It returns `None` for unsupported cells, sparse grids,
more than 256 atoms per bin or neighbors per atom, CPU devices, or missing
Triton. The calculator then builds the complete list as usual.
