(nvalchemi)=
# NVIDIA ALCHEMI Toolkit

Install the SevenNet wrapper on Python 3.11 or newer.

```bash
pip install 'sevenn[nvalchemi]'
```

In the [Toolkit inference and dynamics examples](https://nvidia.github.io/nvalchemi-toolkit/examples/index.html),
replace the example's `model` with a `SevenNetWrapper` instance.

```python
from sevenn.nvalchemi import SevenNetWrapper

model = SevenNetWrapper('7net-nano-5.5', device='cuda')
```

When loading a checkpoint, select a [tensor product accelerator](./accelerator.md)
with `enable_cueq=True`, `enable_flash=True`, `enable_oeq=True`, or
`enable_lunatp=True`.

For supported LunaTP checkpoints on CUDA, pass `fused=True` to opt in to
fused inference. The default is `False`. The first call and later batches
that introduce new elements may take longer while kernels are prepared.
Fusion folds the selected task into the weights. To switch tasks, create a
new wrapper.

```python
model = SevenNetWrapper(
    '7net-nano-5.5', device='cuda', enable_lunatp=True, fused=True
)
```
