# Changelog
All notable changes to this project will be documented in this file.

## [0.13.1.dev]
### Added
- NVIDIA ALCHEMI Toolkit wrapper for batched SevenNet inference and dynamics.
- Training features used for SevenNet-Omni: batch training, `OrderedSampler`, `grad_clip`, `onecyclelr`
- Loss: MAE, L2MAE
- Dataset type: `aselmdb`, `custom`
- SevenNet-Nano checkpoints for `7net-nano-4.5`, `7net-nano-5.0`, `7net-nano-5.5`, and `7net-nano-6.0`
- Support LunaTP (`enable_lunatp`, LunaEquivariance 0.3.0). LAMMPS through ML-IAP only.
- LunaTP kernels compile in parallel before the first calculation (`SEVENNET_LUNATP_PRECOMPILE_WORKERS`, `0` to turn off). A calculator or ML-IAP potential builds the kernels of its own options, and `sevenn get_model --use_mliap --enable_lunatp` those of the deployed potential (`--species_widths` for the numbers of elements of the runs). Kernels built with `python` are reused by LAMMPS.
- Hybrid Muon optimizer (`optimizer: muon`): Muon for e3nn linear and radial weight matrices, auxiliary Adam for the rest
- CUDA Graph replay defaults on for compatible CUDA runs in ASE and single-rank ML-IAP. FlashTP uses eager execution.
- Supported CUDA LunaTP models use fused inference kernels by default in ASE and in both single- and multi-rank ML-IAP.
- Compatible radial MLPs in ASE and ML-IAP use cubic Hermite interpolation on a 0.002 Å grid by default. Interpolation is independent of the tensor-product backend and fusion.
- `SEVENN_MLIAP_MEMORY_REPORT=1` reports peak Torch GPU memory. `SEVENN_CUDA_MEMORY_FRACTION` limits per-process allocation.

### Changed
- "modal" is renamed to "task" (the multi-fidelity channel of a database) in every name: `task=` and `--task` select the task, and the config keys are `use_task`, `use_task_wise_shift`, `use_task_wise_scale`, `use_task_{node_embedding,self_inter_intro,self_inter_outro,output_block}`, `data_task` and `regularization_param: {task: ...}`. The error types are `L2_task` and `Task_cos`, the preset is `multi_task`, and `sevenn cp` takes `--get_yaml continue_task`, `--append_task_yaml` and `--original_task_name` and writes `checkpoint_task_appended.pth`. Old names in input.yaml files, checkpoints, ML-IAP potentials, `modal=` keywords and `--modal` options are still read, with a `DeprecationWarning`.
- ASE, ML-IAP, TorchSim and ALCHEMI prepare models for inference through `sevenn.nn.inference_prepare`, with the same options and defaults.
- ML-IAP ghost handling follows the number of MPI ranks. One rank always folds ghost atoms onto their local owners, now also on CPU, and several ranks always exchange ghost features. `--ghost_folding`, `--disable_ghost_folding`, `SEVENN_MLIAP_GHOST_FOLDING` and `SEVENN_MLIAP_FOLD_EAGER` are removed, and a `use_ghost_folding` saved in a potential is ignored.
- A single-rank ML-IAP run that meets a ghost atom of another rank raises an error instead of switching to ghost exchange.
- On CUDA with CuPy installed, ASE evaluates standalone radial tables with the CuPy kernel that ML-IAP uses.
- `fused=True` warns in ASE when no convolution is covered, and an unsupported `--fused` potential warns in ML-IAP instead of being ignored silently.
- The default dtype of the rescale layer is changed to double precision. Use the `SEVENN_SHIFT_SCALE_DTYPE` environment variable for backward single-precision compatibility.
- The recommended LAMMPS ML-IAP version is bumped to `stable_22Jul2025_update4`.

### Fixed
- Fix incorrect `e3gnn/parallel` results on MPI grids with an unsplit middle axis (e.g., `2 1 2`).
- `D3Calculator()` segfault bug when reusing the calculator within different sized `Atoms`.
- Fix incorrect LAMMPS species mapping when checkpoint type map keys are out of index order. Redeploy affected models.
- Fix FlashTP shared library loading in LAMMPS.


## [0.13.0]
### Added
- reEWC fine-tuning with forgetting prevention for single-modal models: optional experience replay (`rehearsal`, `load_memory_path`, `mem_batch_size`, `mem_ratio`) and an Elastic Weight Consolidation penalty from a precomputed Fisher matrix (`continue.fisher_information`, `continue.opt_params`, `continue.ewc_lambda`), plus a `cosineannealingwarmuplr` scheduler
- Support OpenEquivariance
- Per-atom stress (atomic virial) support in LAMMPS pair_e3gnn and ASE calculator
- `compute_atomic_virial` option in `SevenNetCalculator`
- Add Batch D3 and SevenNetD3Model in Torch-Sim interface

### Changed
- **[Breaking]** Rename optional dependency group `mliap` into `mliap12` (reflecting its CUDA 12.x dependency).
- Add `cueq13` and `mliap13` optional dependency groups for CUDA 13.x.
- **[Breaking]** `torchscript` file_type is no longer supported in `SevenNetCalculator`.
- LAMMPS pair_e3gnn refactored to use pair-wise force (dE/dr) instead of position-based gradient.
- Deploy no longer replaces force_output with ForceStressOutput; force/stress computed in LAMMPS C++ side.
- **[Breaking]** Accelerator None options (use the same setting as checkpoint) are removed and default is changed to False.

### Fixed
- Omni (flash TP trained checkpoint) loads w/o an error for flashTP disabled environment.
- Load FlashTP-saved checkpoints (e.g. SevenNet-Nano) when FlashTP is unavailable by falling back to the e3nn backend, so they work for inference and fine-tuning without FlashTP installed. An explicit `enable_flash=True` still fails loud.

## [0.12.1]
### Fixed
- FlashTP with LAMMPS parallel in torch
- Single-atom inference failure with ASE+flashTP, LAMMPS-Torch and LAMMPS ML-IAP
- CI/CD bugs
- inconsistent argument namings of flashTP

### Changed
- ninja dependency added for FlashTP compile
- all CLI argument name of enabling flashTP is now 'enable_flash', not 'enable_flashTP'

### Added
- TorchSim interface and docs
- SevenNet-Omni-i8, SevenNet-Omni-i12

## [0.12.0]
### Added
- Documentation moved to RTD
- LAMMPS-MLIAP integration with GhostExchangeOp
- SevenNet-Omni
- Example config for fine-tuning the SevenNet-MF-ompa model
- FlashTP support (https://github.com/SNU-ARC/flashTP)

### Changed
- ninja dependency added

### Fixed
- Multi modal model finetuning: Pass modal_map into config during multi-fidelity continual training #232
- omat deploy parallel fixed


## [0.11.2]
### Changed
- change cueq default config
- assign cell volume 0 instead of eps for non-pbc system
- remove redundant CELL and CELL_SHIFT

### Fixed
- Circular import in error_recorder


## [0.11.1]
From here, the version of 'main' branch has 'devX' after it diverges from the latest stable version

CLI interface changed in backward-compatible manner. Now `sevenn` has subcommands for
inference, train, etc

### Added
- subcommand with some aliases
- strict e3nn version requirement from __init__.py

### Changed
- pre-commit uses python3.11
- cuequivaraiance optional libraries
- some gitignores

### Fixed
- Circular import in sevenn.checkpoint (dev0)
- Fix typing issues
- Added missing typings (especially return type)


## [0.11.0]

Multi-fidelity learning implemented & New pretrained-models

### Added
- Build multi-fidelity model, SevenNet-MF, based on given modality in the yaml
- Modality support for sevenn_inference, sevenn_get_modal, and SevenNetCalculator
- sevenn_cp tool for checkpoint summary, input generation, multi-modal routines
- Modality append / assign using sevenn_cp
- Loss weighting for energy, force and stress for corresponding data label
- Ignore unlabelled data when calculating loss. (e.g. stress data for non-pbc structure)
- Dict style dataset input for multi-modal and data-weight
- (experimental) cuEquivariance support
- Downloading large checkpoints from url (7net-MF-ompa, 7net-omat)
- D3 wB97M param

### Changed
- Sort instructions of tensor product in convolution (+ fix flipped w3j coeff of old model)
- Lazy initialization for `IrrepsLinear` and `SelfConnection*`
- Checkpoint things using `sevenn/checkpoint.py`
- e3nn >= 0.5.0, to ensure changed CG coeff later on
- pandas as dependency
- old v1 presets are removed, liquid electrolyte fine-tune yaml is added

### Fixed
- More refactor for shift scale things + few bug fixes
- Correctly shuffle training set when distributed training is enabled
- D3 calculator system swap memory error fixed
- D3 compile uses $HOME/.cache if package directory is not writable


## [0.10.4]
### Added
- feats: D3 calculator
### Fixed
- bug: info dict sharing (therefore energy stress) when structure_list used
- torch >= 2.5.0 works
- numpy >= 2.0 works (need more testing)
### Changed
- sevennet_calculator.py => calculator
- fine tunine preset to use original loss function (Huber) and loss weights


## [0.10.3]
### Added
- SevenNet-l3i5, checkpoint, preset. (keywords: 7net-l3i5, sevennet-l3i5)
- SevenNet-l3i5 test
### Changed
- Now --help do not load unnecessary imports (fast!)
- README


## [0.10.2]
### Added
- Accelerated graph build routine if matscipy is installed  @hexagonerose
- matscipy vs. ase neighborlist unit test
- If valid set is not given but data_divide_ratio is given, validaset is created using random split. (shift, scale, and conv_denoiminator uses original whole statistics)
### Changed
- matscipy is included as dependency
- data_divide_ration defaults to 0.0 (not used)
### Fixed
- For torch version >= 2.4.0, Loading graph dataset no more raises warnings.
- Raise error when unknown element is found (SevenNetCalculator)

## [0.10.1]
### Added
- experimental `SevenNetAtomsDataset` which is memory efficient, can be enabled with `dataset_type='atoms'`
- Save meta data & statistics when the `SevenNetGraphDataset` saves its data.
### Changed
- Save checkpoint_0.pth (model before any training)
- `SevenNetGraphDataset._file_to_graph_list` -> `SevenNetGraphDataset.file_to_graph_list`
- Refactoring `SevenNetGraphDataset`, skips computing statistics if it is loaded, more detailed logging
- Prefer use .get when accessing config dict
### Fixed
- Fix error when loading `SevenNetGraphDataset` with other types of data (ex: extxyz) in one dataset


## [0.10.0]
SevenNet now have CI workflows using pytest and its coverage is 78%!
Substantial changes in cli apps and some outputs.

### Added
- [train_v2]: train_v2, with lots of refactoring + support `load_testset_path`. Original routine is accessible: `sevenn -m train_v1`.
- [train_v2]: `SevenNetGraphDataset` replaces old `AtomGrpahDataset`, which extends `InMemoryDataset` of PyG.
- [train_v2]: `sevenn_graph_build` for SevenNetGraphDataset. Previous .sevenn_data is accessible with --legacy option
- [train_v2]: Any number of additional datasets will be evaluated and recorded if it is given as 'load_{NAME}set_path' key (input.yaml).
- 'Univ' keyword for 'chemical_species'
- energy_key, force_key, stress_key options for `sevenn_graph_build`, @thangckt
- OpenMPI distributed training @thangckt
### Changed
- Read EFS of atoms from y_* keys of .info or .arrays dict, instead of caclculator results
- Now `type_map` and requires_grad is hidden inside `AtomGraphSequential`, and don't need to care about it.
- `log.sevenn` and `lc.csv` automatically find a safe filename (log0.sevenn, log1.sevenn, ...) to avoid overwriting.
- [train_v2]: train_v2 loads its training set via `load_trainset_path`, rather than previous `load_dataset_path`.
- [train_v2]: log.csv -> lc.csv, and columns have no units, (easier to postprocess with it) but still on `log.sevenn`.
### Fixed
- [e3gnn_serial]: can continue simulation even when atom tag becomes not consecutive (removing atom dynamically), @gasplant64
- [e3gnn_parallel]: undefined behavior when there is no atoms to send/recv (for non pbc system)
- [e3gnn_parallel]: incorrect force/stress in some edge cases (too small simulation cell & 2 process)
- [e3gnn_parallel]: revert commit 14851ef, now e3gnn_parallel is sane.
- [e3gnn_*]: += instead of = when saving virial stress and forces @gasplant64
- Now Logger correctly closes a file.
- ... and lots of small bugs I found during writing `pytest`.

## [0.9.5]
### Note
This version is not stable, but I tag it as v0.9.5 before making further changes.
LAMMPS `pair_e3gnn_parallel.*` should be re-compiled for the below changes regarding LAMMPS parallel.
This is the first changelog and may not reflect all the changes.
### Added
- Stress compute for LAMMPS sevennet parallel
- `sevenn_inference` now takes .extxyz input
- `sevenn_inference` gives MAE error
- Experimental `sevenn_inference` on the fly graph build option
### Changed
- **[Breaking]** Parallel LAMMPS model changed, old deployed parallel models will not work
- **[Breaking]** Parallel LAMMPS takes the directory of potentials as input. Accordingly, `sevenn_get_model -p` creates a folder with potentials.
- **[Breaking]** Except for serial LAMMPS models, force and stress are computed from gradients of edge vectors, not positions.
- Separate interaction block from model build
- Add typing for most of functions
- Remove clang pre-commit hook as it breaks lammps pair files
- `torch.load` with `weights_only=False`
- Line length limit 80 -> 85
- Refactor
### Fixed
- Correct batch size for SevenNet-0(11July2024)

## [0.9.4] - 2024-08-26
### Added
- D3 correction (contributed from dambi3613) for LAMMPS serial
