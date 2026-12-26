from __future__ import annotations

import os
import warnings
from typing import Any

import torch
import torch.nn as nn
from ase.data import chemical_symbols

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified

except ModuleNotFoundError:
    raise ImportError(
        'LAMMPS package supporting ML-IAP should be installed. '
        'Please refer to the instruction in issue #246. '
        'https://github.com/MDIL-SNU/SevenNet/issues/246#issuecomment-3500546381'
    )

import sevenn._keys as KEY
from sevenn._const import DEFAULT_RADIAL_TABLE_R_MIN, AtomGraphDataType
from sevenn.nn import kernels, lunatp_helper
from sevenn.nn._ghost_exchange import MLIAPGhostExchangeModule
from sevenn.nn._mliap_ghost_folding import GhostFolding, is_single_rank
from sevenn.nn.inference_prepare import (
    InferenceOptions,
    PreparedModel,
    prepare_inference,
    species_modules,
)
from sevenn.scripts.backward_compatibility import reject_modal
from sevenn.util import load_checkpoint, pretrained_name_to_path

_ALL_ATOM_TYPES = '_mliap_all_atom_types'
_LOCAL_ATOM_KEYS = (
    KEY.NODE_FEATURE, KEY.NODE_ATTR, KEY.ATOM_TYPE, KEY.ATOMIC_NUMBERS,
)


class MLIAPWrappedConvolution(nn.Module):
    def __init__(self, conv):
        super().__init__()

        self.conv = conv
        self.ghost_exchange = MLIAPGhostExchangeModule(field=KEY.NODE_FEATURE)

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        nlocal = data[KEY.LAMMPS_DATA].nlocal

        data[KEY.NODE_FEATURE] = torch.narrow(data[KEY.NODE_FEATURE], 0, 0, nlocal)
        data = self.ghost_exchange(data)

        exchanged = (
            data[KEY.NODE_FEATURE] if data[self.conv.key_edge_idx].numel() == 0
            else None
        )
        data = self.conv(data)
        if exchanged is not None:
            # Empty local graphs still participate in reverse ghost exchange.
            data[KEY.NODE_FEATURE] = data[KEY.NODE_FEATURE] + exchanged[:0].sum()

        for k in _LOCAL_ATOM_KEYS:
            values = data[k]
            if values.size(0) != nlocal:
                data[k] = values.narrow(0, 0, nlocal)

        return data


class MLIAPWrappedFirstLayer(nn.Module):
    """Evaluate first-layer messages from local and ghost species."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        nlocal = data[KEY.LAMMPS_DATA].nlocal
        local_types = data[KEY.ATOM_TYPE]
        data[KEY.ATOM_TYPE] = data.pop(_ALL_ATOM_TYPES)
        data = self.layer(data)
        data[KEY.ATOM_TYPE] = local_types
        data[KEY.NODE_FEATURE] = data[KEY.NODE_FEATURE][:nlocal]
        return data


class MLIAPWrappedIrrepsLinear(nn.Module):
    def __init__(self, linear, keep_atom_types=False):
        super().__init__()

        self.linear = linear
        self.keep_atom_types = keep_atom_types

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        nlocal = data[KEY.LAMMPS_DATA].nlocal

        if self.keep_atom_types:
            data[_ALL_ATOM_TYPES] = data[KEY.ATOM_TYPE]
        for k in _LOCAL_ATOM_KEYS:
            data[k] = torch.narrow(data[k], 0, 0, nlocal)

        return self.linear(data)


def apply_ghost_exchange(prepared: PreparedModel) -> None:
    """Wrap the modules of a prepared model for per-layer ghost exchange."""
    model = prepared.model
    first_layer = None
    if prepared.fused:
        from sevenn.nn.lunatp_fused import FusedFirstLayer

        first_layer = next(
            (module for module in model if isinstance(module, FusedFirstLayer)),
            None,
        )
    for name, module in model._modules.items():
        if first_layer is not None and module is first_layer:
            model._modules[name] = MLIAPWrappedFirstLayer(module)
        elif name.endswith('_convolution'):
            model._modules[name] = MLIAPWrappedConvolution(module)
        elif name == 'onehot_to_feature_x':
            model._modules[name] = MLIAPWrappedIrrepsLinear(
                module, keep_atom_types=first_layer is not None,
            )


# Referred Nequip-MLIAP impl.
class SevenNetMLIAPWrapper(MLIAPUnified):
    """LAMMPS-MLIAP interface for SevenNet framework models."""

    def __init__(
        self,
        model_path: str,
        **kwargs: Any,
    ):
        """Load a checkpoint for ML-IAP inference.

        Compatible models use radial interpolation, and CUDA LunaTP uses fused
        kernels by default. Single-rank CUDA enables replay except with FlashTP.
        """

        reject_modal(kwargs)
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # load checkpoint
        self.model_path = model_path
        if os.path.isfile(self.model_path):
            checkpoint_path = self.model_path
        else:
            try:
                checkpoint_path = pretrained_name_to_path(self.model_path)
            except Exception:
                raise ValueError(
                    f'{self.model_path} is not a model path '
                    'and a pretrained model name.'
                )
        self.cp = load_checkpoint(checkpoint_path).compact_for_inference()
        print(f'[INFO] Loaded checkpoint from {checkpoint_path}', flush=True)
        self.model = None  # lazy init

        # calc_kwargs
        self.use_cueq = kwargs.get('use_cueq', False)
        self.use_flash = kwargs.get('use_flash', False)
        self.use_oeq = kwargs.get('use_oeq', False)
        self.use_lunatp = kwargs.get('use_lunatp', False)
        self.task = kwargs.get('task')
        self.use_cuda_graph = kwargs.get('use_cuda_graph')
        self.use_radial_table = kwargs.get('use_radial_table')
        self.use_fused = kwargs.get('use_fused')
        self.radial_knots = kwargs.get('radial_knots')
        self.radial_r_min = kwargs.get('radial_r_min')
        if self.radial_r_min is None:
            self.radial_r_min = DEFAULT_RADIAL_TABLE_R_MIN
        if kwargs.get('use_ghost_folding') is not None:
            warnings.warn(
                'use_ghost_folding is ignored: one MPI rank folds ghost atoms '
                'and several ranks exchange ghost features'
            )
        self.graph = None  # lazy init

        # extract configs
        config = self.cp.config
        if self.task is None:
            assert config.get(KEY.TASK_MAP, None) is None, (
                'Task not given but model has task_map: '
                f'{list(config[KEY.TASK_MAP].keys())}'
            )
        else:
            assert self.task in config[KEY.TASK_MAP], (
                f'Task {self.task} not found in model.task_map: '
                f'{list(config[KEY.TASK_MAP].keys())}'
            )

        self.cutoff = float(config[KEY.CUTOFF])
        self.rcutfac = self.cutoff * 0.5

        chemical_species = config[KEY.CHEMICAL_SPECIES]  # must present
        syms = chemical_symbols.copy()
        for i, sym in enumerate(syms):
            if sym not in chemical_species:
                syms[i] = 'X'  # not supported
        self.element_types = syms

        # dummy
        self.ndescriptors = int(kwargs.get('ndescriptors', 1))
        self.nparams = int(kwargs.get('nparams', 1))

    def __setattr__(self, name: str, value: Any) -> None:
        if name == 'task' and getattr(self, 'model', None) is not None:
            raise AttributeError('task is fixed once the model is initialized')
        super().__setattr__(name, value)

    def _memory_options(self) -> None:
        """Set the per-process Torch memory limit and optional peak report."""
        if self.device.type != 'cuda' or getattr(self, '_memory_set', False):
            return
        self._memory_set = True
        fraction = os.getenv('SEVENN_CUDA_MEMORY_FRACTION')
        if fraction:
            torch.cuda.set_per_process_memory_fraction(float(fraction))
        if os.getenv('SEVENN_MLIAP_MEMORY_REPORT') == '1':
            import atexit

            def report():
                gb = torch.cuda.max_memory_allocated() / 2**30
                res = torch.cuda.max_memory_reserved() / 2**30
                print(
                    f'[SevenNet] peak GPU memory: {gb:.2f} GiB allocated, '
                    f'{res:.2f} GiB reserved', flush=True,
                )

            atexit.register(report)

    def _prepare(self, single_rank: bool):
        options = InferenceOptions.from_mliap(self)
        prepared = prepare_inference(
            self.cp, options, self.device, force_output=False,
        )
        folding = graph = None
        if single_rank:
            folding = GhostFolding(self.device)
            if prepared.cuda_graph:
                from sevenn.nn._mliap_cuda_graph import MLIAPCudaGraph

                graph = MLIAPCudaGraph(prepared, folding)
        else:
            apply_ghost_exchange(prepared)
        return prepared, folding, graph

    def precompile(self, species_widths=()) -> None:
        """Build the kernels of this potential for one and for several ranks."""
        modules: list[nn.Module] = []
        try:
            with lunatp_helper.no_auto_precompile(), kernels.collect() as requests:
                for single_rank in (True, False):
                    prepared = self._prepare(single_rank)[0]
                    modules += species_modules(prepared, species_widths)
        except (RuntimeError, OSError) as error:
            lunatp_helper.warn_not_built(error)
            return
        lunatp_helper.auto_precompile_modules(
            modules, plans=requests, device=self.device
        )

    def _initialize(self, lmp_data) -> None:
        elems = lmp_data.elems
        if elems is not None:
            self.device = torch.as_tensor(elems).device
        self._memory_options()
        options = InferenceOptions.from_mliap(self)
        print('[INFO] Lazy initializing SevenNet model...', flush=True)
        print(f'[INFO] cueq={options.enable_cueq}, flashTP={options.enable_flash}, oeq={options.enable_oeq}, lunatp={options.enable_lunatp}', flush=True)  # noqa: E501
        with lunatp_helper.no_auto_precompile(), kernels.collect() as requests:
            prepared, self._folding, self.graph = self._prepare(self._single_rank)
        prepared.precompile(requests)
        for line in prepared.summary():
            print(f'[INFO] {line}', flush=True)
        if self._single_rank:
            mode = 'eager' if self.graph is None else 'CUDA Graph replay'
            print(f'[INFO] SevenNet ML-IAP {mode} on one rank', flush=True)
        else:
            print('[INFO] SevenNet ML-IAP ghost exchange on MPI ranks', flush=True)
        self.prepared = prepared
        self.model = prepared.model

    def compute_forces(self, lmp_data):
        if not hasattr(self, '_single_rank'):
            self._single_rank = is_single_rank()
        if lmp_data.nlocal == 0 and self._single_rank:
            lmp_data.energy = 0.0
            return
        if self.model is None:
            self._initialize(lmp_data)
        if self._folding is None:
            self._compute_exchange(lmp_data)
        elif self.graph is None or not self.graph.compute(lmp_data):
            self._compute_folded(lmp_data)

    def _compute_folded(self, lmp_data) -> None:
        nlocal, dev = lmp_data.nlocal, self.device
        no_pairs = lmp_data.npairs == 0
        if no_pairs:
            edge_index = torch.zeros((2, 0), dtype=torch.int64, device=dev)
            edge_vectors = torch.zeros((0, 3), dtype=torch.float32, device=dev)
        else:
            edge_index = self._folding.edge_index(lmp_data)
            # edge_vectors should be f32 in 7net
            edge_vectors = torch.as_tensor(
                lmp_data.rij, dtype=torch.float32, device=dev
            )
        elems = torch.as_tensor(lmp_data.elems, device=dev)[:nlocal]
        data = {
            KEY.EDGE_IDX: edge_index,
            KEY.EDGE_VEC: edge_vectors,
            KEY.ATOMIC_NUMBERS: elems.to(torch.int64),
            KEY.NUM_ATOMS: torch.tensor(nlocal, dtype=torch.int64, device=dev),
        }
        self._evaluate(lmp_data, data, no_pairs)

    def _compute_exchange(self, lmp_data) -> None:
        nlocal, ntotal, dev = lmp_data.nlocal, lmp_data.ntotal, self.device
        no_pairs = lmp_data.npairs == 0
        if no_pairs:
            edge_index = torch.zeros((2, 0), dtype=torch.int64, device=dev)
            edge_vectors = torch.zeros((0, 3), dtype=torch.float32, device=dev)
        else:
            edge_index = torch.vstack([
                torch.as_tensor(lmp_data.pair_i, dtype=torch.int64, device=dev),
                torch.as_tensor(lmp_data.pair_j, dtype=torch.int64, device=dev),
            ])
            edge_vectors = torch.as_tensor(
                lmp_data.rij, dtype=torch.float32, device=dev
            )
        elems = (
            torch.as_tensor(lmp_data.elems, dtype=torch.int64, device=dev)
            if ntotal else torch.empty(0, dtype=torch.int64, device=dev)
        )
        data = {
            KEY.EDGE_IDX: edge_index,
            KEY.EDGE_VEC: edge_vectors,
            KEY.ATOMIC_NUMBERS: elems,
            KEY.NUM_ATOMS: torch.as_tensor(nlocal, dtype=torch.int64, device=dev),
            KEY.LAMMPS_DATA: lmp_data,
            KEY.USE_MLIAP: torch.as_tensor(True, dtype=torch.bool),
        }
        # Equal neighbor counts indicate that LAMMPS has no ghost centers.
        if self.prepared.fused and getattr(lmp_data, 'natomneigh', None) == getattr(
            lmp_data, 'nlistatoms', -1,
        ):
            data[KEY.MLIAP_OWNED_OUTPUT] = nlocal
        self._evaluate(lmp_data, data, no_pairs)

    def _evaluate(self, lmp_data, data, no_pairs: bool) -> None:
        nlocal = lmp_data.nlocal
        prepared = self.prepared
        edge_vectors = data[KEY.EDGE_VEC].requires_grad_(True)
        if prepared.on_species(data[KEY.ATOMIC_NUMBERS]) and self.graph is not None:
            self.graph.invalidate()  # captured with the replaced weights
        if prepared.task is not None:
            data[KEY.DATA_TASK] = prepared.task

        output = prepared.model(data)
        pred_atomic_energies = output[KEY.ATOMIC_ENERGY].view(-1)
        if pred_atomic_energies.numel() != nlocal:
            pred_atomic_energies = pred_atomic_energies[:nlocal]
        pred_total_energy = pred_atomic_energies.sum()
        edge_forces = torch.autograd.grad(
            pred_total_energy,
            [edge_vectors],
            allow_unused=True,
        )[0]
        if nlocal:
            torch.as_tensor(lmp_data.eatoms).copy_(pred_atomic_energies.detach())
        lmp_data.energy = pred_total_energy.detach()
        if no_pairs:
            return
        if edge_forces is None:
            edge_forces = torch.zeros_like(edge_vectors)
        edge_forces = edge_forces.to(torch.float64)
        if self.device.type == 'cuda':
            lmp_data.update_pair_forces_gpu(edge_forces)
        else:
            lmp_data.update_pair_forces(edge_forces.detach().numpy())

    def compute_descriptors(self, lmp_data):
        pass

    def compute_gradients(self, lmp_data):
        pass
