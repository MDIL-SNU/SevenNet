# Performance

Molecular dynamics (MD) speed of SevenNet with each [accelerator](./accelerator.md).

````{admonition} Recommendation
:class: important

For MD simulations, use **LunaTP (fused)** with [LAMMPS ML-IAP](./lammps_mliap.md) whenever possible. It is the fastest at every system size.

Requires an NVIDIA GPU with compute capability ≥ 8.0, PyTorch ≥ 2.8, and `nvcc` ([installation](./accelerator.md#lunatp-experimental)).

SevenNet currently does not select LunaTP by itself, so turn it on:

```bash
# LAMMPS (ML-IAP)
sevenn get_model 7net-omni --task mpa --use_mliap --enable_lunatp
```

```python
# ASE
SevenNetCalculator('7net-omni', task='mpa', enable_lunatp=True)
```

This also enables the fused kernels, CUDA Graph, ghost folding (LAMMPS), and the radial table.
````

## Benchmark result

Measured in December 2026 with the latest release of each backend at that time, except LunaEquivariance, where SevenNet requires 0.3.0.

| Backend | Version |
|---|---|
| LunaTP (LunaEquivariance) | 0.3.0 |
| cuEquivariance | 0.14.1 |
| OpenEquivariance | 0.8.3 |
| FlashTP | commit `d52e414` |
| e3nn | 0.6.0 |

![MD speed of each backend against the number of atoms](backend_benchmark/speed.png)

**SevenNet-Omni**

| Backend | 512 atoms (ns/day) | 4,096 atoms (ns/day) | 32,768 atoms (ns/day) | Largest system (atoms) |
|---|---:|---:|---:|---:|
| LunaTP (fused) | 21.7 | 5.28 | 0.720 | 438,976 |
| LunaTP (vanilla) | 1.89 | 0.893 | 0.199 | 32,768 |
| cuEquivariance | 1.20 | 0.684 | 0.144 | 32,768 |
| OpenEquivariance | 1.38 | 0.559 | OOM | 27,000 |
| FlashTP | 1.23 | 0.420 | OOM | 21,952 |
| e3nn | 0.561 | 0.103 | OOM | 4,096 |

**SevenNet-Nano-5.5**

| Backend | 512 atoms (ns/day) | 4,096 atoms (ns/day) | 32,768 atoms (ns/day) | Largest system (atoms) |
|---|---:|---:|---:|---:|
| LunaTP (fused) | 61.0 | 36.6 | 8.85 | 3,241,792 |
| LunaTP (vanilla) | 8.29 | 6.14 | 2.14 | 373,248 |
| cuEquivariance | 4.58 | 4.03 | 1.87 | 373,248 |
| OpenEquivariance | 5.78 | 4.78 | 1.68 | 314,432 |
| FlashTP | 5.49 | 4.15 | 1.22 | 373,248 |
| e3nn | 4.22 | 2.50 | 0.478 | 85,184 |

OOM: out of memory.

Only LunaTP (fused) used CUDA Graph, ghost folding, and the radial table ([options](./lammps_mliap.md)).

## Conditions

| Item | Setting |
|---|---|
| Interface | LAMMPS ML-IAP |
| Hardware | One NVIDIA H100 SXM 80 GB, one MPI rank |
| Software | SevenNet 0.13.0 (`d44db6a`), PyTorch 2.15.0, CUDA 13.2, LAMMPS `stable_22Jul2025_update4` |
| Models | SevenNet-Omni (`mpa` task), SevenNet-Nano-5.5 |
| System | Diamond Si, a = 5.43 Å, the 8-atom cell repeated n × n × n, periodic |
| Ensemble | NVT (Nosé–Hoover), 600 K, damping time 0.1 ps, 1 fs timestep |
| Neighbor list | 2 Å skin, checked every step |
| Warm-up | 100 steps, not timed |
| Timed run | 1,000 steps. Large systems use fewer, down to 200, to stay near 240 s |
| Speed | From the LAMMPS loop time of the whole timed run |
| Largest system | n grows until the run fails, then is narrowed to a step of 2 |

The LAMMPS input, run script, and data are in [`backend_benchmark`](https://github.com/MDIL-SNU/SevenNet/tree/main/docs/source/user_guide/backend_benchmark).

## Reference

LunaTP
```bib
@misc{zhou2026lunatp,
    title = {LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs},
    author = {Yuanchang Zhou and Mingzhen Li and Chen Wang and Xiangyu Zhang and Guangming Tan and Weile Jia},
    year = {2026},
    eprint = {2610.18393},
    archivePrefix = {arXiv},
    url = {https://arxiv.org/abs/2610.18393},
}
```

Radial table of LunaTP (fused)
```bib
@misc{fu2026trainaccuracyexecutescale,
    title = {Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models},
    author = {Lei Fu and Zihui Feng and Yongheng Li and Hongwei Du and Xin He and Junyi Wu and Kejie Bao and Yueyu Zhang and Zeyu Deng and Ziheng Lu and Bonan Zhu},
    year = {2026},
    eprint = {2610.01036},
    archivePrefix = {arXiv},
    primaryClass = {cond-mat.mtrl-sci},
    url = {https://arxiv.org/abs/2610.01036},
}
```

cuEquivariance
```bib
@misc{cuequivariance,
    title = {cuEquivariance},
    author = {{NVIDIA}},
    url = {https://github.com/NVIDIA/cuEquivariance},
}
```

OpenEquivariance
```bib
@inbook{openequivariance,
    title = {An Efficient Sparse Kernel Generator for O(3)-Equivariant Deep Networks},
    author = {Vivek Bharadwaj and Austin Glover and Aydin Buluc and James Demmel},
    booktitle = {SIAM Conference on Applied and Computational Discrete Algorithms (ACDA25)},
    publisher = {Society for Industrial and Applied Mathematics},
    year = {2025},
    url = {https://arxiv.org/abs/2501.13986},
}
```

FlashTP
```bib
@inproceedings{leeflashtp,
    title = {FlashTP: Fused, Sparsity-Aware Tensor Product for Machine Learning Interatomic Potentials},
    author = {Lee, Seung Yul and Kim, Hojoon and Park, Yutack and Jeong, Dawoon and Han, Seungwu and Park, Yeonhong and Lee, Jae W},
    booktitle = {Forty-second International Conference on Machine Learning},
    year = {2025},
    url = {https://openreview.net/forum?id=wiQe95BPaB},
}
```

LAMMPS ML-IAP
```bib
@misc{nvidia2025mliap,
    title = {Enabling Scalable AI-Driven Molecular Dynamics Simulations},
    author = {Smith, Justin S. and Bettencourt, Matthew and Pellegrini, Franco and Glines, Forrest and Kucukbenli, Emine},
    howpublished = {NVIDIA Technical Blog},
    year = {2025},
    url = {https://developer.nvidia.com/blog/enabling-scalable-ai-driven-molecular-dynamics-simulations/},
}
```
