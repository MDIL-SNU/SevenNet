import ctypes
import dataclasses
import math
import os
import pathlib
import warnings
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
from ase.atoms import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import SumCalculator

import sevenn._keys as KEY
import sevenn.util as util
from sevenn._const import DEFAULT_RADIAL_TABLE_R_MIN
from sevenn.atom_graph_data import AtomGraphData
from sevenn.nn.inference_prepare import InferenceOptions, prepare_inference
from sevenn.nn.sequential import AtomGraphSequential
from sevenn.scripts.backward_compatibility import modal_attribute, reject_modal
from sevenn.train.dataload import unlabeled_atoms_to_graph

_Edges = Tuple[torch.Tensor, torch.Tensor]
_NeighborListFn = Optional[Callable[[Atoms, float, torch.device], Optional[_Edges]]]

_OUTPUT_KEYS = (
    KEY.PRED_TOTAL_ENERGY,
    KEY.ATOMIC_ENERGY,
    KEY.PRED_FORCE,
    KEY.PRED_STRESS,
    KEY.PRED_ATOMIC_VIRIAL,  # only with compute_atomic_virial
)


def _sort_edges(data):
    """Stably sort by destination and source to recognize unchanged topology."""
    ei = data[KEY.EDGE_IDX]
    num_atoms = len(data[KEY.ATOMIC_NUMBERS])
    order = torch.argsort(ei[0] * num_atoms + ei[1], stable=True)
    # index_select: CPU advanced indexing costs ~0.5 ms at 3k edges
    data[KEY.EDGE_IDX] = ei.index_select(1, order)
    data[KEY.EDGE_VEC] = data[KEY.EDGE_VEC].index_select(0, order)
    if KEY.EDGE_PADDED in data:
        data[KEY.EDGE_PADDED] = data[KEY.EDGE_PADDED].index_select(0, order)


def _to_device_packed(data, device):
    """Transfer CPU tensors in one non-blocking copy per dtype."""
    groups: Dict[torch.dtype, list] = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            groups.setdefault(v.dtype, []).append(k)
    for keys in groups.values():
        flat = torch.cat([data[k].reshape(-1) for k in keys])
        dev = flat.pin_memory().to(device, non_blocking=True)
        offset = 0
        for k in keys:
            n = data[k].numel()
            data[k] = dev[offset:offset + n].view(data[k].shape)
            offset += n


def _segments_per_source(edge_index, num_atoms: int, segment: int):
    """Return the segment count (at least one) and degree of each source."""
    deg = np.bincount(edge_index[1].numpy(), minlength=num_atoms)
    return np.maximum((deg + segment - 1) // segment, 1), deg


def _num_segments(edge_index, num_atoms: int, segment: int) -> int:
    """Count LunaTP source segments in the edge index."""
    return int(_segments_per_source(edge_index, num_atoms, segment)[0].sum())


def _pad_edges(tensors, num_edges: int, length: float, segment: Optional[int]):
    """Pad with cutoff-length self-loops, keeping LunaTP segment counts fixed.

    The calculator checks that the added edges preserve energy and forces.
    """
    edge_index, edge_vec = tensors[KEY.EDGE_IDX], tensors[KEY.EDGE_VEC]
    num_atoms = tensors[KEY.ATOMIC_NUMBERS].shape[0]
    k = num_edges - edge_index.shape[1]
    if segment is None:
        nodes = torch.zeros(k, dtype=edge_index.dtype)
    else:
        nseg, deg = _segments_per_source(edge_index, num_atoms, segment)
        room = segment * nseg - deg
        before = np.cumsum(room) - room
        take = np.clip(np.minimum(room, k - before), 0, None)
        nodes = torch.from_numpy(np.repeat(np.arange(num_atoms), take))
    pad_vec = edge_vec.new_zeros(k, 3)
    pad_vec[:, 0] = length
    out = dict(tensors)
    out[KEY.EDGE_IDX] = torch.cat([edge_index, torch.stack([nodes, nodes])], 1)
    out[KEY.EDGE_VEC] = torch.cat([edge_vec, pad_vec])
    if KEY.EDGE_PADDED in tensors:
        mask = tensors[KEY.EDGE_PADDED]
        out[KEY.EDGE_PADDED] = torch.cat([mask, mask.new_ones(k)])
    _sort_edges(out)
    return out


def _with_topology(data, topology):
    """Attach any prepared LunaTP topology for the next model call."""
    if topology is not None:
        from sevenn.nn.lunatp_helper import PREPARED_GRAPH_KEY

        data[PREPARED_GRAPH_KEY] = topology
    return data


def _tensor_pairs(a, b, out: list) -> bool:
    """Collect matching tensor leaves and reject incompatible graph metadata."""
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor):
            return False
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        out.append((a, b))
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(
            _tensor_pairs(x, y, out) for x, y in zip(a, b)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            _tensor_pairs(a[k], b[k], out) for k in a
        )
    if dataclasses.is_dataclass(a):
        return all(
            _tensor_pairs(getattr(a, f.name), getattr(b, f.name), out)
            for f in dataclasses.fields(a)
        )
    return a == b


def _pack_outputs(output):
    """Pack outputs into one tensor and return the metadata to unpack them."""
    keys = [k for k in _OUTPUT_KEYS if k in output]
    tensors = [output[k].detach() for k in keys]
    flat = torch.cat([t.reshape(-1) for t in tensors])
    return flat, [(k, t.shape, t.dtype) for k, t in zip(keys, tensors)]


def _unpack_outputs(flat: np.ndarray, meta, num_atoms: int, num_edges: int):
    out = {}
    offset = 0
    for k, shape, dtype in meta:
        n = shape.numel()
        np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
        out[k] = flat[offset:offset + n].astype(np_dtype).reshape(shape)
        offset += n
    energy = out[KEY.PRED_TOTAL_ENERGY].reshape(-1)[0].item()
    results: Dict[str, Any] = {
        'free_energy': energy,
        'energy': energy,
        'energies': out[KEY.ATOMIC_ENERGY].flatten(),
        'forces': out[KEY.PRED_FORCE][:num_atoms, :],
        'stress': -out[KEY.PRED_STRESS][[0, 1, 2, 4, 5, 3]],  # as voigt notation
        'num_edges': num_edges,
    }
    if KEY.PRED_ATOMIC_VIRIAL in out:
        results['stresses'] = out[KEY.PRED_ATOMIC_VIRIAL][:num_atoms, :]
    return results


class SevenNetCalculator(Calculator):
    """Supporting properties:
    'free_energy', 'energy', 'forces', 'stress', 'energies'
    free_energy equals energy. 'energies' stores atomic energy.

    Multi-GPU acceleration is not supported with ASE calculator.
    You should use LAMMPS for the acceleration.
    """

    modal = modal_attribute

    def __init__(
        self,
        model: Union[str, pathlib.PurePath, AtomGraphSequential] = '7net-0',
        file_type: str = 'checkpoint',
        device: Union[torch.device, str] = 'auto',
        task: Optional[str] = None,
        enable_cueq: bool = False,
        enable_flash: bool = False,
        enable_oeq: bool = False,
        enable_lunatp: bool = False,
        compute_atomic_virial: bool = False,
        sevennet_config: Optional[Dict] = None,  # Not used in logic, just meta info
        fused: Optional[bool] = None,
        cuda_graph: Optional[bool] = None,
        radial_table: Optional[bool] = None,
        radial_knots: Optional[int] = None,
        radial_r_min: float = DEFAULT_RADIAL_TABLE_R_MIN,
        neighbor_list_fn: _NeighborListFn = None,
        **kwargs,
    ) -> None:
        """Initialize SevenNetCalculator.

        Parameters
        ----------
        model: str | Path | AtomGraphSequential, default='7net-0'
            Name of pretrained models (7net-omni, 7net-nano-5.5, 7net-mf-ompa,
            7net-omat, 7net-l3i5, 7net-0), a checkpoint path, or a model instance.
        file_type: str, default='checkpoint'
            one of 'checkpoint' | 'model_instance'
        device: str | torch.device, default='auto'
            if not given, use CUDA if available
        task: str | None, default=None
            task (fidelity) if given model is multi-task model. for 7net-mf-ompa,
            it should be one of 'mpa' (MPtrj + sAlex) or 'omat24' (OMat24)
            for 7net-omni, use one of 'mpa', 'omat24', 'matpes_pbe', 'matpes_r2scan',
            'mp_r2scan', 'oc20', 'oc22', 'odac23', 'omol25_low', 'omol25_high',
            'spice', 'qcml', 'pet_mad'
        enable_cueq: bool, default=False
            Use cuEquivariance to accelerate inference.
        enable_flash: bool, default=False
            if True, use FlashTP to accelerate inference.
        enable_oeq: bool, default=False
            if True, use OpenEquivariance to accelerate inference.
        enable_lunatp: bool, default=False
            if True, use LunaTP to accelerate inference.
        sevennet_config: dict | None, default=None
            Not used, but can be used to carry meta information of this calculator
        compute_atomic_virial: bool, default=False
            If True, request per-atom virial output (`stresses`) at runtime.
        fused: bool | None, default=None
            Use fused kernels for supported LunaTP checkpoints on CUDA.
            Enabled by default for those checkpoints.
        cuda_graph: bool | None, default=None
            Replay compatible CUDA calls by default. Set False to run eagerly.
        radial_table: bool | None, default=None
            Use Hermite interpolation by default for compatible checkpoints.
        radial_knots: int | None, default=None
            Set the number of Hermite knots. The default uses 0.002 Å spacing.
        radial_r_min: float, default=0.0
            First Hermite knot in angstroms.
        neighbor_list_fn: callable, optional
            Called with (atoms, cutoff, device). Return directed edge indices
            (2, E) and displacement vectors (E, 3) on device for eager inference,
            or None to use the standard ASE neighbor and replay path.
        """
        reject_modal(kwargs)
        super().__init__(**kwargs)
        self.neighbor_list_fn = neighbor_list_fn
        self.sevennet_config = None
        self.compute_atomic_virial = compute_atomic_virial

        if isinstance(model, pathlib.PurePath):
            model = str(model)

        allowed_file_types = ['checkpoint', 'model_instance']
        file_type = file_type.lower()
        if file_type not in allowed_file_types:
            if file_type == 'torchscript':
                raise ValueError(
                    'torchscript file_type is no longer supported. '
                    'Use checkpoint or model_instance instead.'
                )
            raise ValueError(f'file_type not in {allowed_file_types}')

        options = InferenceOptions.from_ase(
            enable_cueq=enable_cueq,
            enable_flash=enable_flash,
            enable_oeq=enable_oeq,
            enable_lunatp=enable_lunatp,
            task=task,
            fused=fused,
            radial_table=radial_table,
            radial_knots=radial_knots,
            radial_r_min=radial_r_min,
            cuda_graph=cuda_graph,
        )
        if not (
            options.enable_cueq or options.enable_flash
            or options.enable_oeq or options.enable_lunatp
        ):
            util.warn_no_tp_accelerator('SevenNetCalculator')
        if file_type == 'model_instance':
            for name in ('cueq', 'oeq', 'lunatp'):
                if getattr(options, f'enable_{name}'):
                    warnings.warn(
                        f'file_type should be checkpoint to enable {name}. '
                        f'{name} set to False'
                    )
                    setattr(options, f'enable_{name}', False)

        if not (
            isinstance(model, AtomGraphSequential)
            or (file_type == 'checkpoint' and isinstance(model, str))
        ):
            raise ValueError('Unexpected input combinations')

        self.prepared = prepare_inference(model, options, device)
        self.model = self.prepared.model
        self.device = self.prepared.device
        self.type_map = self.prepared.type_map
        self.cutoff = self.prepared.cutoff
        self.sevennet_config = self.prepared.config
        if self.sevennet_config is None and sevennet_config is not None:
            self.sevennet_config = sevennet_config

        if self.compute_atomic_virial:
            force_output = self.model._modules.get('force_output')
            if force_output is None or not hasattr(
                force_output, 'use_atomic_virial'
            ):
                raise ValueError(
                    'compute_atomic_virial=True but model does not have '
                    'a force_output module with use_atomic_virial support.'
                )
            force_output.use_atomic_virial = True

        self._cuda_graph_supported = self.prepared.cuda_graph_supported
        self.cuda_graph = self.prepared.cuda_graph
        self._graphs: OrderedDict = OrderedDict()  # topology -> entry or None
        self._graphs_seen: OrderedDict = OrderedDict()  # topologies seen once
        self._capture_stream = None  # one stream: cuBLAS keeps a workspace each
        self._n_captures = 0  # captures tried (failed ones included)
        self._n_replays = 0  # replays of a kept graph (capture calls excluded)
        self._n_refreshes = 0  # replays with another edge index copied in
        self._pad = None  # padded edges: None unchecked, True, False (off)
        self._segment = -1  # LunaTP source segment size, None (e3nn); -1 unknown
        # Last eager call's atom count, host and device edge indices, and topology.
        self._last_edge_index = (-1, None, None, None)
        self._has_lunatp: Optional[bool] = None
        self.implemented_properties = [
            'free_energy',
            'energy',
            'forces',
            'stress',
            'stresses',
            'energies',
        ]

    def set_atoms(self, atoms: Atoms) -> None:
        # called by ase, when atoms.calc = calc
        zs = tuple(set(atoms.get_atomic_numbers()))
        for z in zs:
            if z not in self.type_map:
                sp = list(self.type_map.keys())
                raise ValueError(
                    f'Model do not know atomic number: {z}, (knows: {sp})'
                )

    def output_to_results(self, output: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        flat, meta = _pack_outputs(output)
        return _unpack_outputs(
            flat.cpu().numpy(),
            meta,
            output[KEY.ATOMIC_NUMBERS].shape[0],  # = num_atoms, no device read
            output[KEY.EDGE_IDX].shape[1],
        )

    @property
    def task(self) -> Optional[str]:
        """Task of a multi-task model, fixed at creation."""
        return self.prepared.task

    @property
    def fused(self):
        """Names of the modules that run fused kernels."""
        return self.prepared.fused

    @property
    def _fused_exact(self) -> bool:
        return bool(self.fused) and not self.prepared.options.radial_table

    _MAX_GRAPHS = 16
    _MAX_SEEN = 64
    # thrash guard: after _FREE_CAPTURES captures, capture only while replays
    # >= _REPLAYS_PER_CAPTURE * captures. A capture call costs ~2-3 eager calls
    # and a replay saves ~0.8 eager call (A5000, LunaTP, dimer/Si64).
    _FREE_CAPTURES = 8
    _REPLAYS_PER_CAPTURE = 2

    def _graph_results(self, data: AtomGraphData) -> Optional[Dict[str, Any]]:
        """Replay a compatible capture or return None for eager evaluation."""
        if self._segment == -1:
            self._segment = self._lunatp_segment()
        if self._pad is None and float(np.float32(self.cutoff)) != self.cutoff:
            self._pad = False
        pad = self._pad is not False
        tensors = {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}
        edge_index = tensors[KEY.EDGE_IDX]
        num_atoms = tensors[KEY.ATOMIC_NUMBERS].shape[0]
        num_edges = edge_index.shape[1]
        if pad and self.fused and not self._fused_exact:
            tensors[KEY.EDGE_PADDED] = tensors[KEY.EDGE_VEC].new_zeros(num_edges)
        floats = [k for k, v in tensors.items() if v.is_floating_point()]
        segments = (
            _num_segments(edge_index, num_atoms, self._segment)
            if self._segment else None
        )
        edge_keys = (KEY.EDGE_IDX, KEY.EDGE_VEC, KEY.EDGE_PADDED)
        # Capture fixes non-tensor inputs, integer data other than the edge
        # index, and the shapes of the tensors and LunaTP segments.
        key = tuple(
            (k, None if pad and k in edge_keys else v.shape,
             None if k in floats or k == KEY.EDGE_IDX else v.numpy().tobytes())
            for k, v in tensors.items()
        ) + tuple((k, repr(v)) for k, v in data.items() if k not in tensors)
        key += (('segments', segments),)

        entry = self._graphs.get(key, False)  # False: no kept graph
        if entry is not False:
            self._graphs.move_to_end(key)
            if entry is None:  # capture failed
                return None
            if num_edges > entry['num_edges']:  # more edges than the graph
                del self._graphs[key]
                self._mark_seen(key, num_edges)
                entry = False
        if entry is False:
            if key not in self._graphs_seen or not self._capture_pays():
                self._mark_seen(key, num_edges)  # first call, or guard: eager
                return None
            e_pad = num_edges
            if pad:
                e_max = max(self._graphs_seen[key], num_edges)
                e_pad = e_max + max(16, e_max // 8)
                if self._segment:
                    e_pad = min(e_pad, self._segment * segments)
            del self._graphs_seen[key]  # second call: capture
            padded = self._padded(tensors, e_pad)
            if self._pad is None and e_pad > num_edges:
                self._pad = self._pads_neutral(data, tensors, padded)
                if not self._pad:
                    return None  # the next calls key on the number of edges
            self._n_captures += 1
            entry = self._capture(data, padded, floats)
            self._graphs[key] = entry
            if len(self._graphs) > self._MAX_GRAPHS:
                self._graphs.popitem(last=False)
            if entry is None:
                return None
            entry['num_edges'] = e_pad
        else:
            padded = self._padded(tensors, entry['num_edges'])
            new_edge_index = padded[KEY.EDGE_IDX]
            if not torch.equal(entry['edge_index'], new_edge_index):
                if not self._refresh(entry, new_edge_index):
                    # backend topology of other shapes (LunaTP segments)
                    del self._graphs[key]
                    self._mark_seen(key, num_edges)
                    return None
                entry['edge_index'] = new_edge_index
                self._n_refreshes += 1
            self._n_replays += 1
        tensors = padded

        graph, dev_in, host_in = entry['graph'], entry['dev_in'], entry['host_in']
        dev_out, host_out = entry['dev_out'], entry['host_out']
        torch.cat([tensors[k].reshape(-1) for k in floats], out=host_in)
        dev_in.copy_(host_in, non_blocking=True)
        graph.replay()
        host_out.copy_(dev_out, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return _unpack_outputs(
            host_out.numpy(),  # astype copies: results outlive host_out
            entry['meta'],
            num_atoms,
            num_edges,
        )

    def _lunatp_segment(self) -> Optional[int]:
        """source segment size (edges) of the LunaTP graph, None without LunaTP"""
        from sevenn.nn.lunatp_helper import LunaTPConvolution

        if not any(isinstance(m, LunaTPConvolution) for m in self.model.modules()):
            return None
        from LunaEquivariance.lunatp.uvu_conv.kernels.utils import (
            _SOURCE_SEGMENT_EDGES,
        )

        return int(_SOURCE_SEGMENT_EDGES)

    def _padded(self, tensors, num_edges: int):
        if num_edges == tensors[KEY.EDGE_IDX].shape[1]:
            return tensors
        return _pad_edges(tensors, num_edges, self.cutoff, self._segment)

    def _pads_neutral(self, data, tensors, padded) -> bool:
        """Check once that cutoff-length self-loops preserve energy and forces."""
        energies, pad_grads, finite = [], 0.0, True
        for t in (tensors, padded):
            d = AtomGraphData(**{k: v.to(self.device) for k, v in t.items()})
            for k, v in data.items():
                if k not in t:
                    d[k] = v
            vec = d[KEY.EDGE_VEC].requires_grad_(True)
            grads = []
            vec.register_hook(grads.append)  # dE/dr_ij (force output)
            energies.append(
                float(self.model(d)[KEY.PRED_TOTAL_ENERGY].sum().detach())
            )
            if t is padded:
                if KEY.EDGE_PADDED in t:
                    pad = t[KEY.EDGE_PADDED].bool()
                else:
                    ei, ev = t[KEY.EDGE_IDX], t[KEY.EDGE_VEC]
                    pad = (ei[0] == ei[1]) & (ev.norm(dim=1) >= self.cutoff)
                g = grads[0] if grads else torch.zeros_like(vec)
                pad_grads = g[pad.to(self.device)].abs().sum().item()
                finite = bool(torch.isfinite(g).all())
        e0, e1 = energies
        finite = finite and math.isfinite(e0) and math.isfinite(e1)
        if (
            not finite
            or pad_grads != 0.0
            or abs(e1 - e0) > 1e-5 + 1e-6 * abs(e0)
        ):
            warnings.warn(
                'padded edges change the model outputs (sum |dE/dr_ij| '
                f'{pad_grads:.2e}, energy {e1 - e0:+.2e}); the CUDA graphs of '
                'this calculator key on the number of edges'
            )
            return False
        return True

    def _mark_seen(self, key, num_edges: int) -> None:
        self._graphs_seen[key] = max(num_edges, self._graphs_seen.get(key, 0))
        self._graphs_seen.move_to_end(key)
        if len(self._graphs_seen) > self._MAX_SEEN:
            self._graphs_seen.popitem(last=False)

    def _refresh(self, entry, edge_index) -> bool:
        """Update the capture's topology in place if its buffer shapes match."""
        static_edge_index = entry['static'][KEY.EDGE_IDX]
        new = edge_index.pin_memory().to(self.device, non_blocking=True)
        topology = self._lunatp_topology(new, entry['num_atoms'])
        captured = entry['topology']
        if self.fused and captured is not None and topology is not None:
            from sevenn.nn.lunatp_fused import prepare_fused_refresh

            prepare_fused_refresh(captured[1], topology[1])
        pairs: list = []
        if not _tensor_pairs(captured, topology, pairs):
            return False
        static_edge_index.copy_(new)
        copied = set()
        for dst, src in pairs:  # graph._tables holds the same tensors again
            if id(dst) not in copied:
                copied.add(id(dst))
                dst.copy_(src)
        return True

    def _capture_pays(self) -> bool:
        return (
            self._n_captures < self._FREE_CAPTURES
            or self._n_replays >= self._REPLAYS_PER_CAPTURE * self._n_captures
        )

    def _capture(self, data, tensors, floats):
        """Capture with static inputs and return its entry, or None on failure."""
        flat_in = torch.cat([tensors[k].reshape(-1) for k in floats])
        host_in = flat_in.pin_memory()
        dev_in = flat_in.to(self.device)
        static = {}
        offset = 0
        for k, v in tensors.items():
            if k in floats:
                static[k] = dev_in[offset:offset + v.numel()].view(v.shape)
                offset += v.numel()
            else:
                static[k] = v.to(self.device)
        extra = {k: v for k, v in data.items() if k not in tensors}
        num_atoms = static[KEY.ATOMIC_NUMBERS].shape[0]
        topology = self._lunatp_topology(static[KEY.EDGE_IDX], num_atoms)

        def run():
            d = AtomGraphData(**static)
            for k, v in extra.items():
                d[k] = v
            return _pack_outputs(self.model(_with_topology(d, topology)))

        # one memory pool for the kept graphs; a pool whose graphs are all freed
        # is gone, so its handle is not kept: a new pool if no graph is kept
        pool = next((e['graph'].pool() for e in self._graphs.values() if e), None)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(self.device)
        current = torch.cuda.current_stream(self.device)
        side = self._capture_stream
        side.wait_stream(current)
        if self._fused_exact:
            from sevenn.nn.lunatp_fused import set_unique_cap

            num_edges = static[KEY.EDGE_IDX].shape[1]
            set_unique_cap(self.model, num_edges + num_edges % 2)
        try:
            with torch.cuda.stream(side):
                run()  # warm-up: lazy inits and caches of the static inputs
                graph.capture_begin(pool=pool)
                try:
                    dev_out, meta = run()
                finally:
                    graph.capture_end()
        except Exception as e:
            current.wait_stream(side)
            warnings.warn(
                f'CUDA graph capture failed ({type(e).__name__}: {e}); '
                'this topology runs eagerly'
            )
            return None
        finally:
            if self._fused_exact:
                set_unique_cap(self.model, None)
        current.wait_stream(side)
        host_out = torch.empty_like(dev_out, device='cpu').pin_memory()
        return {
            'graph': graph, 'dev_in': dev_in, 'host_in': host_in,
            'dev_out': dev_out, 'host_out': host_out, 'meta': meta,
            'static': static, 'edge_index': tensors[KEY.EDGE_IDX],
            'topology': topology, 'num_atoms': num_atoms,
        }

    def _lunatp_topology(self, edge_index, num_atoms: int):
        """Prepare the edge order and graph for a nonempty LunaTP topology."""
        from sevenn.nn.lunatp_helper import LunaTPConvolution, prepare_graph

        if self._has_lunatp is None:
            self._has_lunatp = any(
                isinstance(m, LunaTPConvolution) for m in self.model.modules()
            )
        if not self._has_lunatp or edge_index.numel() == 0:
            return None
        return prepare_graph(edge_index, num_atoms)

    def _calculate_from_edges(self, atoms: Atoms, edges: _Edges) -> None:
        index, vec = edges
        z = torch.tensor(atoms.numbers, dtype=torch.long, device=self.device)
        if index.device != z.device or vec.device != z.device:
            raise ValueError('Neighbor tensors must be on the calculator device')
        if index.dtype != torch.long or index.ndim != 2 or index.shape[0] != 2:
            raise ValueError('Expected int64 edge indices of shape (2, E)')
        if vec.dtype != torch.float32 or vec.shape != (index.shape[1], 3):
            raise ValueError('Expected float32 edge vectors of shape (E, 3)')
        if index.numel():
            lo, hi = torch.aminmax(index)
            if lo < 0 or hi >= len(atoms):
                raise ValueError('Neighbor index out of bounds')

        data = {
            KEY.NODE_FEATURE: z,
            KEY.NODE_ATTR: z,
            KEY.ATOMIC_NUMBERS: z,
            KEY.POS: vec.new_tensor(atoms.positions),
            KEY.NUM_ATOMS: z.new_tensor(len(atoms)),
            KEY.CELL_VOLUME: vec.new_tensor(atoms.cell.volume),
            KEY.EDGE_IDX: index,
            KEY.EDGE_VEC: vec.detach(),
        }
        if self.task:
            data[KEY.DATA_TASK] = self.task
        _sort_edges(data)
        topology = self._lunatp_topology(data[KEY.EDGE_IDX], len(atoms))
        output = self.model(_with_topology(data, topology))
        self.results = self.output_to_results(output)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        # call parent class to set necessary atom attributes
        Calculator.calculate(self, atoms, properties, system_changes)
        if atoms is None:
            raise ValueError('No atoms to evaluate')
        if self.prepared.on_species(atoms.get_atomic_numbers()):
            self._graphs.clear()  # captured with the replaced weights
            self._graphs_seen.clear()
        if self.neighbor_list_fn is not None:
            edges = self.neighbor_list_fn(atoms, self.cutoff, self.device)
            if edges is not None:
                self._calculate_from_edges(atoms, edges)
                return
        data = AtomGraphData.from_numpy_dict(
            unlabeled_atoms_to_graph(atoms, self.cutoff, with_shift=False)
        )
        if self.task:
            data[KEY.DATA_TASK] = self.task
        _sort_edges(data)

        if self.cuda_graph and self._cuda_graph_supported:
            results = self._graph_results(data)
            if results is not None:
                self.results = results
                return

        # same topology as the previous eager call: its device edge index and
        # LunaTP topology
        ei = data[KEY.EDGE_IDX]
        num_atoms = data[KEY.ATOMIC_NUMBERS].shape[0]
        last = self._last_edge_index
        reuse = last[0] == num_atoms and torch.equal(last[1], ei)
        if reuse:
            del data[KEY.EDGE_IDX]
        if self.device.type == 'cuda':
            _to_device_packed(data, self.device)
        else:
            data.to(self.device)  # type: ignore
        if reuse:
            data[KEY.EDGE_IDX] = last[2]
        else:
            topology = self._lunatp_topology(data[KEY.EDGE_IDX], num_atoms)
            last = (num_atoms, ei, data[KEY.EDGE_IDX], topology)
            self._last_edge_index = last

        # a plain dict: the ~110 writes and ~210 reads of a forward skip the
        # torch_geometric Data storage layer (same tensors)
        output = self.model(_with_topology(data.to_dict(), last[3]))
        self.results = self.output_to_results(output)


class SevenNetD3Calculator(SumCalculator):
    def __init__(
        self,
        model: Union[str, pathlib.PurePath, AtomGraphSequential] = '7net-0',
        file_type: str = 'checkpoint',
        device: Union[torch.device, str] = 'auto',
        task: Optional[str] = None,
        enable_cueq: bool = False,
        enable_flash: bool = False,
        enable_oeq: bool = False,
        enable_lunatp: bool = False,
        sevennet_config: Optional[Any] = None,
        damping_type: str = 'damp_bj',
        functional_name: str = 'pbe',
        vdw_cutoff: float = 9000,  # au^2, 0.52917726 angstrom = 1 au
        cn_cutoff: float = 1600,  # au^2, 0.52917726 angstrom = 1 au
        fused: Optional[bool] = None,
        cuda_graph: Optional[bool] = None,
        radial_table: Optional[bool] = None,
        radial_knots: Optional[int] = None,
        radial_r_min: float = DEFAULT_RADIAL_TABLE_R_MIN,
        neighbor_list_fn: _NeighborListFn = None,
        **kwargs,  # pass extra kwargs to both calculators
    ) -> None:
        """Initialize SevenNetD3Calculator. CUDA required.

        Parameters
        ----------
        model: str | Path | AtomGraphSequential
            Name of pretrained models (7net-omni, 7net-nano-5.5, 7net-mf-ompa,
            7net-omat, 7net-l3i5, 7net-0), a checkpoint path, or a model instance.
        file_type: str, default='checkpoint'
            one of 'checkpoint' | 'model_instance'
        device: str | torch.device, default='auto'
            if not given, use CUDA if available
        task: str | None, default=None
            task (fidelity) if given model is multi-task model.
            for 7net-mf-ompa, it should be one of 'mpa' or 'omat24'.
            for 7net-omni, use one of 'mpa', 'omat24', 'matpes_pbe',
            'matpes_r2scan', 'mp_r2scan', 'oc20', 'oc22', 'odac23',
            'omol25_low', 'omol25_high', 'spice', 'qcml', 'pet_mad'
        enable_cueq: bool, default=False
            if True, use cuEquivariance backend.
        enable_flash: bool, default=False
            if True, use flashTP backend.
        enable_oeq: bool, default=False
            if True, use OpenEquivariance backend.
        enable_lunatp: bool, default=False
            if True, use LunaTP backend.
        sevennet_config: dict | None, default=None
            hold meta information
        damping_type: str, default='damp_bj'
            Damping type of D3, one of 'damp_bj' | 'damp_zero'
        functional_name: str, default='pbe'
            Target functional name of D3 parameters.
        vdw_cutoff: float, default=9000
            vdw cutoff of D3 calculator in au^2
        cn_cutoff: float, default=1600
            cn cutoff of D3 calculator in au^2
        fused, cuda_graph, radial_table, radial_knots, radial_r_min, neighbor_list_fn
            Acceleration options passed to SevenNetCalculator.
        """
        if kwargs.get('compute_atomic_virial', False):
            warnings.warn(
                'D3Calculator does not support per-atom stress. '
                'Atomic stress from SevenNetD3Calculator will not '
                'include D3 contributions.'
            )

        d3_calc = D3Calculator(
            damping_type=damping_type,
            functional_name=functional_name,
            vdw_cutoff=vdw_cutoff,
            cn_cutoff=cn_cutoff,
            **kwargs,
        )

        sevennet_calc = SevenNetCalculator(
            model=model,
            file_type=file_type,
            device=device,
            task=task,
            enable_cueq=enable_cueq,
            enable_flash=enable_flash,
            enable_oeq=enable_oeq,
            enable_lunatp=enable_lunatp,
            sevennet_config=sevennet_config,
            fused=fused,
            cuda_graph=cuda_graph,
            radial_table=radial_table,
            radial_knots=radial_knots,
            radial_r_min=radial_r_min,
            neighbor_list_fn=neighbor_list_fn,
            **kwargs,
        )

        super().__init__([sevennet_calc, d3_calc])

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        # To match the precision of SevenNetCalculator output
        super().calculate(atoms, properties, system_changes)
        for key in ('forces', 'stress', 'stresses'):
            if key in self.results:
                self.results[key] = np.asarray(self.results[key], dtype=np.float32)


def _load(name: str) -> ctypes.CDLL:
    from torch.utils.cpp_extension import LIB_EXT, _get_build_directory, load

    # Load the library from the candidate locations

    package_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        return ctypes.CDLL(os.path.join(package_dir, f'{name}{LIB_EXT}'))
    except OSError:
        pass

    cache_dir = _get_build_directory(name, verbose=False)
    try:
        return ctypes.CDLL(os.path.join(cache_dir, f'{name}{LIB_EXT}'))
    except OSError:
        pass

    # Compile the library if it is not found

    if os.access(package_dir, os.W_OK):
        compile_dir = package_dir
    else:
        print('Warning: package directory is not writable. Using cache directory.')
        compile_dir = cache_dir

    # Matching CUDA architectures
    # If TORCH_CUDA_ARCH_LIST is set, we respect the user setting but warn if
    # it does not include the detected architecture.
    # If not set, we set it to a reasonable default including the detected arch.
    # We do not worry about CPU-only setup (not implemented yet).

    import torch
    major, minor = torch.cuda.get_device_capability()
    detected_arch = f'{major}.{minor}'

    if os.environ.get('TORCH_CUDA_ARCH_LIST'):
        base_archs = os.environ['TORCH_CUDA_ARCH_LIST']
        if detected_arch not in base_archs:
            print(
                f'Warning: TORCH_CUDA_ARCH_LIST={base_archs} does not include '
                f'detected GPU architecture {detected_arch}. '
                f'It may lead to compile error or NoKernelImageForDevice error.'
            )
    else:
        base_archs = '6.1;7.0;7.5;8.0;8.6;8.9;9.0'
        if detected_arch not in base_archs:
            base_archs += f';{detected_arch}'
        os.environ['TORCH_CUDA_ARCH_LIST'] = base_archs
        print(
            f'Info: TORCH_CUDA_ARCH_LIST is not set. '
            f'Detected GPU architecture {detected_arch}, '
            f'setting TORCH_CUDA_ARCH_LIST={base_archs} for compilation.'
        )

    load(
        name=name,
        sources=[os.path.join(package_dir, 'pair_e3gnn', 'pair_d3_for_ase.cu')],
        extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '-fmad=false'],
        build_directory=compile_dir,
        verbose=True,
        is_python_module=False,
    )

    return ctypes.CDLL(os.path.join(compile_dir, f'{name}{LIB_EXT}'))


class PairD3(ctypes.Structure):
    pass  # Opaque structure; only used as a pointer


class D3Calculator(Calculator):
    """ASE calculator for accelerated D3 van der Waals (vdW) correction.

    Example:
        from ase.calculators.mixing import SumCalculator
        calc_1 = SevenNetCalculator()
        calc_2 = D3Calculator()
        return SumCalculator([calc_1, calc_2])

    This calculator interfaces with the `libpaird3.so` library,
    which is compiled by nvcc during the package installation.
    If you encounter any errors, please verify
    the installation process and the compilation options in `setup.py`.
    Note: Multi-GPU parallel MD is not supported in this mode.
    Note: Cffi could be used, but it was avoided to reduce dependencies.
    """

    # Here, free_energy = energy
    implemented_properties = ['free_energy', 'energy', 'forces', 'stress']

    def __init__(
        self,
        damping_type: str = 'damp_bj',  # damp_bj, damp_zero
        functional_name: str = 'pbe',  # check the source code
        vdw_cutoff: float = 9000,  # au^2, 0.52917726 angstrom = 1 au
        cn_cutoff: float = 1600,  # au^2, 0.52917726 angstrom = 1 au
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        if not torch.cuda.is_available():
            raise NotImplementedError('CPU + D3 is not implemented yet')

        self.rthr = vdw_cutoff
        self.cnthr = cn_cutoff
        self.damp_name = damping_type.lower()
        self.func_name = functional_name.lower()

        if self.damp_name not in ['damp_bj', 'damp_zero']:
            raise ValueError('Error: Invalid damping type.')

        self._lib = _load('pair_d3')

        self._lib.pair_init.restype = ctypes.POINTER(PairD3)
        self.pair = self._lib.pair_init()

        self._lib.pair_set_atom.argtypes = [
            ctypes.POINTER(PairD3),  # PairD3* pair
            ctypes.c_int,  # int natoms
            ctypes.c_int,  # int ntypes
            ctypes.POINTER(ctypes.c_int),  # int* types
            ctypes.POINTER(ctypes.c_double),  # double* x
        ]
        self._lib.pair_set_atom.restype = None

        self._lib.pair_set_domain.argtypes = [
            ctypes.POINTER(PairD3),  # PairD3* pair
            ctypes.c_int,  # int xperiodic
            ctypes.c_int,  # int yperiodic
            ctypes.c_int,  # int zperiodic
            ctypes.POINTER(ctypes.c_double),  # double* boxlo
            ctypes.POINTER(ctypes.c_double),  # double* boxhi
            ctypes.c_double,  # double xy
            ctypes.c_double,  # double xz
            ctypes.c_double,  # double yz
        ]
        self._lib.pair_set_domain.restype = None

        self._lib.pair_run_settings.argtypes = [
            ctypes.POINTER(PairD3),  # PairD3* pair
            ctypes.c_double,  # double rthr
            ctypes.c_double,  # double cnthr
            ctypes.c_char_p,  # const char* damp_name
            ctypes.c_char_p,  # const char* func_name
        ]
        self._lib.pair_run_settings.restype = None

        self._lib.pair_run_coeff.argtypes = [
            ctypes.POINTER(PairD3),  # PairD3* pair
            ctypes.POINTER(ctypes.c_int),  # int* atomic_numbers
        ]
        self._lib.pair_run_coeff.restype = None

        self._lib.pair_run_compute.argtypes = [ctypes.POINTER(PairD3)]
        self._lib.pair_run_compute.restype = None

        self._lib.pair_get_energy.argtypes = [ctypes.POINTER(PairD3)]
        self._lib.pair_get_energy.restype = ctypes.c_double

        self._lib.pair_get_force.argtypes = [ctypes.POINTER(PairD3)]
        self._lib.pair_get_force.restype = ctypes.POINTER(ctypes.c_double)

        self._lib.pair_get_stress.argtypes = [ctypes.POINTER(PairD3)]
        self._lib.pair_get_stress.restype = ctypes.POINTER(ctypes.c_double * 6)

        self._lib.pair_fin.argtypes = [ctypes.POINTER(PairD3)]
        self._lib.pair_fin.restype = None

    def _idx_to_numbers(self, Z_of_atoms):
        unique_numbers = list(dict.fromkeys(Z_of_atoms))
        return unique_numbers

    def _idx_to_types(self, Z_of_atoms):
        unique_numbers = list(dict.fromkeys(Z_of_atoms))
        mapping = {num: idx + 1 for idx, num in enumerate(unique_numbers)}
        atom_types = [mapping[num] for num in Z_of_atoms]
        return atom_types

    def _convert_domain_ase2lammps(self, cell):
        qtrans, ltrans = np.linalg.qr(cell.T, mode='complete')
        lammps_cell = ltrans.T
        signs = np.sign(np.diag(lammps_cell))
        lammps_cell = lammps_cell * signs
        qtrans = qtrans * signs
        lammps_cell = lammps_cell[(0, 1, 2, 1, 2, 2), (0, 1, 2, 0, 0, 1)]
        rotator = qtrans.T
        return lammps_cell, rotator

    def _stress2tensor(self, stress):
        tensor = np.array(
            [
                [stress[0], stress[3], stress[4]],
                [stress[3], stress[1], stress[5]],
                [stress[4], stress[5], stress[2]],
            ]
        )
        return tensor

    def _tensor2stress(self, tensor):
        stress = -np.array(
            [
                tensor[0, 0],
                tensor[1, 1],
                tensor[2, 2],
                tensor[1, 2],
                tensor[0, 2],
                tensor[0, 1],
            ]
        )
        return stress

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        if atoms is None:
            raise ValueError('No atoms to evaluate')

        has_pbc = atoms.get_pbc().any()

        if atoms.get_cell().sum() == 0:
            print(
                'Warning: D3Calculator requires a cell.\n'
                'Warning: An orthogonal cell large enough is generated.'
            )
            positions = atoms.get_positions()
            min_pos = positions.min(axis=0)
            max_pos = positions.max(axis=0)
            max_cutoff = np.sqrt(max(self.rthr, self.cnthr)) * 0.52917726

            cell_lengths = max_pos - min_pos + max_cutoff + 1.0  # extra margin
            cell = np.eye(3) * cell_lengths

            atoms.set_cell(cell)
            atoms.set_pbc([True, True, True])  # for minus positions

        cell, rotator = self._convert_domain_ase2lammps(atoms.get_cell())

        Z_of_atoms = atoms.get_atomic_numbers()
        natoms = len(atoms)
        ntypes = len(set(Z_of_atoms))
        types = (ctypes.c_int * natoms)(*self._idx_to_types(Z_of_atoms))

        positions = atoms.get_positions() @ rotator.T
        x_flat = (ctypes.c_double * (natoms * 3))(*positions.flatten())

        atomic_numbers = (ctypes.c_int * ntypes)(*self._idx_to_numbers(Z_of_atoms))

        boxlo = (ctypes.c_double * 3)(0.0, 0.0, 0.0)
        boxhi = (ctypes.c_double * 3)(cell[0], cell[1], cell[2])
        xy = cell[3]
        xz = cell[4]
        yz = cell[5]
        xperiodic, yperiodic, zperiodic = atoms.get_pbc()

        lib = self._lib
        assert lib is not None
        lib.pair_set_atom(self.pair, natoms, ntypes, types, x_flat)

        xperiodic = xperiodic.astype(int)
        yperiodic = yperiodic.astype(int)
        zperiodic = zperiodic.astype(int)
        lib.pair_set_domain(
            self.pair, xperiodic, yperiodic, zperiodic, boxlo, boxhi, xy, xz, yz
        )

        lib.pair_run_settings(
            self.pair,
            self.rthr,
            self.cnthr,
            self.damp_name.encode('utf-8'),
            self.func_name.encode('utf-8'),
        )

        lib.pair_run_coeff(self.pair, atomic_numbers)
        lib.pair_run_compute(self.pair)

        result_E = lib.pair_get_energy(self.pair)

        result_F_ptr = lib.pair_get_force(self.pair)
        result_F_size = natoms * 3
        result_F = np.ctypeslib.as_array(
            result_F_ptr, shape=(result_F_size,)
        ).reshape((natoms, 3))
        result_F = np.array(result_F)
        result_F = result_F @ rotator

        result_S = lib.pair_get_stress(self.pair)
        result_S = np.array(result_S.contents)
        if has_pbc:
            result_S = (
                self._tensor2stress(
                    rotator.T @ self._stress2tensor(result_S) @ rotator
                )
                / atoms.get_volume()
            )
        else:
            result_S = np.zeros(6)

        self.results = {
            'free_energy': result_E,
            'energy': result_E,
            'forces': result_F,
            'stress': result_S,
        }

    def __del__(self):
        if self._lib is not None:
            self._lib.pair_fin(self.pair)
            self._lib = None
            self.pair = None
