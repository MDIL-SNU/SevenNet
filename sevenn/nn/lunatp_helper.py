import fcntl
import functools
import hashlib
import itertools
import json
import os
import sys
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Union

import torch
from e3nn.o3 import FullyConnectedTensorProduct

import sevenn
import sevenn._keys as KEY
from sevenn._const import (
    DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG,
    MODEL_CONFIG_CONDITION,
    AtomGraphDataType,
)

from .convolution import IrrepsConvolution, IrrepsScatterGatterFusedConvolution
from .equivariant_gate import EquivariantGate
from .linear import IrrepsLinear
from .self_connection import SelfConnectionIntro, SelfConnectionLinearIntro

_WORKERS_ENV = 'SEVENNET_LUNATP_PRECOMPILE_WORKERS'
_AUTO_PRECOMPILE = threading.local()  # ML-IAP ranks may be threads
PREPARED_GRAPH_KEY = '_lunatp_prepared_graph'
_SHARED_GRAPH_KEY = '_lunatp_graph'

try:
    from LunaEquivariance import (
        LunaEqGate,
        LunaEqLinear,
        TensorProduct,
        TensorProductConv,
    )
    from LunaEquivariance.utils.extension import (
        find_cutlass_include as _find_cutlass_include,
    )

    from . import _lunaeq_compat, kernels

    _lunaeq_compat.install()

    class LunaTPFullyConnectedTensorProduct(TensorProduct):
        """
        e3nn FullyConnectedTensorProduct computed by LunaTP (uvw mode).
        TensorProduct registers the e3nn module as the submodule tp. The e3nn
        module is kept outside the module tree and its weight and output_mask
        are registered here, so the parameter and state dict names are those of
        e3nn and checkpoints and reEWC Fisher information match across backends.
        """

        def __init__(self, irreps_in1, irreps_in2, irreps_out, **kwargs):
            tp = FullyConnectedTensorProduct(
                irreps_in1, irreps_in2, irreps_out, **kwargs
            )
            super().__init__(tp)
            del self._modules['tp']
            object.__setattr__(self, 'tp', tp)
            self._parameters['weight'] = tp.weight
            self._buffers['output_mask'] = tp.output_mask

        @property
        def weight(self):
            return self._parameters['weight']

    _LUNATP_AVAILABLE = True
    _UNAVAILABLE = ''
except ImportError as e:
    _LUNATP_AVAILABLE = False
    _UNAVAILABLE = str(e)
    if e.__class__.__name__ == 'UnsupportedLunaEquivariance':
        warnings.warn(f'LunaTP is disabled: {e}')


def is_lunatp_available() -> bool:
    return _LUNATP_AVAILABLE and torch.cuda.is_available()


def lunatp_needed(func):
    def wrapper(*args, **kwargs):
        if is_lunatp_available():
            return func(*args, **kwargs)
        raise ImportError(
            'LunaTP is not available (no GPU found or import fail'
            + (f': {_UNAVAILABLE})' if _UNAVAILABLE else ')')
        )

    return wrapper


def _make_graph(edge_src, edge_dst, num_nodes, segment_edges=0):
    return _lunaeq_compat.make_graph(edge_src, edge_dst, num_nodes, segment_edges)


def prepare_graph(edge_index: torch.Tensor, num_nodes: int, segment_edges=0):
    """Return the edge permutation and LunaTP graph for this topology."""
    edge_dst, edge_src = edge_index
    try:
        return None, _make_graph(edge_src, edge_dst, num_nodes, segment_edges)
    except ValueError:
        if bool(torch.all(edge_dst[1:] >= edge_dst[:-1])):
            raise
        order = torch.argsort(edge_dst, stable=True)
        return order, _make_graph(
            edge_src[order], edge_dst[order], num_nodes, segment_edges
        )


class LunaTPConvolution(torch.nn.Module):
    """
    Wrapper around LunaEquivariance.TensorProductConv to match
    IrrepsScatterGatterFusedConvolution.convolution_cls interface.
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        shared_weights: bool = False,
        internal_weights: bool = False,
    ):
        super().__init__()
        if not is_lunatp_available():
            raise ImportError('LunaTP is not available')
        self.tp_conv = TensorProductConv(
            irreps_in1,
            irreps_in2,
            irreps_out,
            instructions,
            shared_weights=shared_weights,
            internal_weights=internal_weights,
        )

    def forward(self, x, edge_filter, weight, topology):
        order, graph = topology
        if order is not None:
            edge_filter, weight = edge_filter[order], weight[order]
        return self.tp_conv(x, edge_filter, weight, graph=graph)


class LunaTPSharedGraphConvolution(IrrepsScatterGatterFusedConvolution):
    starts_graph = True
    ends_graph = False

    def _begin_graph(self, data: AtomGraphDataType) -> None:
        if self.starts_graph:
            if _SHARED_GRAPH_KEY in data:
                del data[_SHARED_GRAPH_KEY]
            # The supplied graph must match the edge order, node count and device.
            if PREPARED_GRAPH_KEY in data:
                topology = data[PREPARED_GRAPH_KEY]
                del data[PREPARED_GRAPH_KEY]
                if data[self.key_edge_idx].numel():
                    data[_SHARED_GRAPH_KEY] = topology

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        self._begin_graph(data)
        return super().forward(data)

    def _prepare_graph(self, edge_index, num_nodes):
        return prepare_graph(edge_index, num_nodes)

    def _take_graph(self, data, num_nodes):
        if self.starts_graph and _SHARED_GRAPH_KEY not in data:
            data[_SHARED_GRAPH_KEY] = self._prepare_graph(
                data[self.key_edge_idx], num_nodes
            )
        topology = data[_SHARED_GRAPH_KEY]
        if self.ends_graph:
            del data[_SHARED_GRAPH_KEY]
        return topology

    def _convolve(self, data, x, edge_filter, weight):
        topology = self._take_graph(data, x.shape[0])
        return self.convolution(x, edge_filter, weight, topology)


@lunatp_needed
def patch_convolution(
    irreps_convolution: IrrepsConvolution, starts_graph: bool = True
):
    assert not irreps_convolution.layer_instantiated, (
        'Convolution layer already instantiated; cannot patch'
    )
    ret = LunaTPSharedGraphConvolution.from_irreps_convolution(irreps_convolution)
    ret.convolution_cls = LunaTPConvolution
    ret.starts_graph = starts_graph
    ret.ends_graph = True
    return ret


@lunatp_needed
def patch_linear(module: Union[IrrepsLinear, SelfConnectionLinearIntro]):
    assert not module.layer_instantiated, (
        'Linear layer already instantiated; cannot patch'
    )
    module.linear_cls = LunaEqLinear
    return module


@lunatp_needed
def patch_fully_connected(module: SelfConnectionIntro):
    assert not module.layer_instantiated, (
        'Fully connected tensor product already instantiated; cannot patch'
    )
    module.fc_tensor_product_cls = LunaTPFullyConnectedTensorProduct
    return module


@lunatp_needed
def patch_gate(module: EquivariantGate):
    # EquivariantGate builds its e3nn Gate in __init__, so the instance is replaced
    module.gate = LunaEqGate(gate=module.gate)
    return module


def _exercises(module, device: torch.device, dtype: torch.dtype, order: int):
    """
    Run no-grad first to build the forward-only kernel before the fused one.
    For linear double backward, 65 rows exercise the kernel for n > 64.
    """
    if isinstance(module, LunaTPConvolution):
        tp = module.tp_conv
        dims = [tp.irreps_in1.dim, tp.irreps_in2.dim, tp.weight_numel]

        def extra():
            edges = torch.tensor([[0, 1], [1, 0]], device=device)
            return [prepare_graph(edges.to(torch.int32), 2)]
    elif isinstance(module, LunaTPFullyConnectedTensorProduct):
        dims = [module.irreps_in1.dim]

        def extra():
            width = module.irreps_in2.dim
            onehot = torch.zeros(2, width, device=device, dtype=dtype)
            onehot[:, 0] = 1.0
            return [onehot]
    else:
        dims = [module.irreps_in.dim]
        extra = list
    sizes = (2, 65) if order >= 2 and isinstance(module, LunaEqLinear) else (2,)
    params = [p for p in module.parameters() if p.numel() > 0]
    train_params = order >= 2 and bool(params)

    def call(flags, n, second=None):
        trainable = [p.requires_grad for p in params]
        try:
            for p in params:
                p.requires_grad_(train_params and flags[-1])
            inputs = [
                torch.randn(n, d, device=device, dtype=dtype, requires_grad=f)
                for d, f in zip(dims, flags)
            ]
            wrt = [t for t in inputs + params if t.requires_grad]
            out = module(*inputs, *extra())
            if not wrt or not out.requires_grad:
                return
            if second is None:
                torch.autograd.grad(out.sum(), wrt, allow_unused=True)
                return
            grad_out_flag, requested = second
            grad_out = torch.randn_like(out, requires_grad=bool(grad_out_flag))
            grads = torch.autograd.grad(
                out, [wrt[i] for i in requested], grad_out,
                allow_unused=True, create_graph=True,
            )
            loss = sum(
                g.square().sum() for g in grads if g is not None and g.requires_grad
            )
            if isinstance(loss, torch.Tensor):
                targets = wrt + [grad_out] * grad_out_flag
                torch.autograd.grad(loss, targets, allow_unused=True)
        finally:
            for p, f in zip(params, trainable):
                p.requires_grad_(f)

    flag_sets = itertools.product((False, True), repeat=len(dims) + train_params)
    for flags, n in itertools.product(flag_sets, sizes):
        yield functools.partial(call, flags, n)
        if order < 2:
            continue
        num_wrt = sum(flags[:len(dims)])
        if train_params and flags[-1]:
            num_wrt += len(params)
        requests = [
            c for r in range(1, num_wrt + 1)
            for c in itertools.combinations(range(num_wrt), r)
        ]
        for second in itertools.product((1, 0), requests):
            yield functools.partial(call, flags, n, second)


@lunatp_needed
def precompile_modules(
    modules,
    order: int = 1,
    jobs: Optional[int] = None,
    *,
    plans=(),
    device: Optional[torch.device] = None,
) -> int:
    """Build the kernels LunaEquivariance modules load at their first calls."""
    from .lunatp_fused import LunaTPFusedRadialConvolution

    luna_types = (
        LunaTPConvolution,
        LunaTPFullyConnectedTensorProduct,
        LunaEqLinear,
        LunaEqGate,
    )
    if device is None or device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    dtype = torch.get_default_dtype()
    roots = [modules] if isinstance(modules, torch.nn.Module) else list(modules)
    calls, seen = [], set()
    for root in roots:
        for module in root.modules():
            if id(module) in seen:
                continue
            seen.add(id(module))
            if isinstance(module, LunaTPFusedRadialConvolution):
                seen.add(id(module.convolution))
                edges = torch.tensor([[0, 1], [1, 0]], device=device)
                calls.append(functools.partial(module._prepare_graph, edges, 2))
            elif isinstance(module, luna_types):
                calls.extend(_exercises(module, device, dtype, order))
    plans = list(plans)
    if not calls and not plans:
        return 0

    def report(count, jobs):
        print(
            f'LunaTP: building {count} kernel(s), {jobs} at a time '
            f'({_WORKERS_ENV}=0 leaves them to the first call)',
            file=sys.stderr, flush=True,
        )

    # callers may run under no_grad, and keep their random state
    with torch.random.fork_rng(devices=[device.index]), torch.inference_mode(
        False
    ), torch.enable_grad():
        return kernels.build_for(calls, jobs, plans, report)


def _precompile_marker(config: dict, order: int) -> str:
    from importlib.metadata import version

    defaults = DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG
    model_keys = defaults.keys() | MODEL_CONFIG_CONDITION.keys() | {
        KEY.MODEL_TYPE, KEY.DTYPE, KEY.NUM_SPECIES,
        KEY.USE_MODALITY, KEY.NUM_MODALITIES,
    }
    model = {
        key: config.get(key, defaults.get(key))
        for key in model_keys - {KEY.CONV_DENOMINATOR}
    }
    if not model[KEY.DROP_UNUSED_TP_IRREPS]:
        del model[KEY.DROP_UNUSED_TP_IRREPS]

    cutlass = None
    try:
        include = _find_cutlass_include()
    except RuntimeError:
        pass
    else:
        header = include / 'cutlass' / 'version.h'
        cutlass = (str(include), header.read_text() if header.is_file() else None)

    key = [
        7,
        model,
        order,
        torch.get_default_dtype(),
        sevenn.__version__,
        version('e3nn'),
        version('LunaEquivariance'),
        [
            torch.cuda.get_device_capability(i)
            for i in range(torch.cuda.device_count())
        ],
        cutlass,
        kernels.environment(),
    ]
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, default=str).encode()
    ).hexdigest()[:24]
    return str(kernels.cache_root() / 'sevenn_precompiled' / digest)


def _read_precompiled(marker):
    try:
        manifest = json.loads(Path(marker).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or 'libraries' not in manifest:
        return None
    if all(Path(library).is_file() for library in manifest['libraries']):
        return manifest
    return None


def _lunatp_config(config):
    return {
        **config,
        KEY.USE_LUNATP: True,
        KEY.USE_OEQ: False,
        KEY.USE_FLASH_TP: False,
        KEY.CUEQUIVARIANCE_CONFIG: {'use': False},
    }


@contextmanager
def no_auto_precompile():
    """Leave the kernels of models built in the block to the caller."""
    previous = getattr(_AUTO_PRECOMPILE, 'off', False)
    _AUTO_PRECOMPILE.off = True
    try:
        yield
    finally:
        _AUTO_PRECOMPILE.off = previous


def _precompile(config, order, jobs):
    from sevenn.model_build import build_E3_equivariant_model

    device = torch.device('cuda', torch.cuda.current_device())
    with no_auto_precompile(), kernels.collect() as requests:
        model = build_E3_equivariant_model(config, parallel=False)
    model.to(device).eval()
    precompile_modules(model, order, jobs, plans=requests, device=device)


def _precompile_model(config, order, jobs, skip_done):
    config = _lunatp_config(config)
    marker = _precompile_marker(config, order)
    if skip_done and _read_precompiled(marker):
        return
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker + '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if skip_done and _read_precompiled(marker):
            return
        # the model is built here: keep the random state of the caller
        with kernels.collect(defer=False) as used, torch.random.fork_rng(
            devices=[torch.cuda.current_device()]
        ):
            _precompile(config, order, jobs)
        pending = Path(marker + '.tmp')
        pending.write_text(json.dumps({
            'libraries': sorted(str(plan.library) for plan in used),
        }))
        pending.replace(marker)


def precompile(
    model: Union[str, dict],
    order: int = 1,
    max_workers: Optional[int] = None,
    skip_done: bool = True,
    *,
    species_widths=(),
    all_species_widths: bool = False,
    wide: bool = False,
) -> bool:
    """
    Build kernels for a checkpoint, pretrained model name, or model config.
    order=1 with a checkpoint covers every inference path, also for the given
    species counts and, with wide, for 64-bit offsets. A model config, or
    order=2 (adds second derivatives), covers the model as it is built, and
    skip_done returns at once if the same call has finished before.
    """
    if not is_lunatp_available():
        return False
    inference = order == 1 and not isinstance(model, dict)
    if not inference and (species_widths or all_species_widths or wide):
        raise ValueError('species widths and wide need a checkpoint and order=1')
    jobs = max_workers if max_workers is not None and max_workers > 0 else None
    try:
        if inference:
            from sevenn.util import load_checkpoint

            from .inference_prepare import precompile_inference

            checkpoint = load_checkpoint(model).compact_for_inference()
            if all_species_widths:
                species_widths = range(1, checkpoint.config[KEY.NUM_SPECIES])
            precompile_inference(
                checkpoint, jobs=jobs, species_widths=species_widths, wide=wide
            )
        else:
            if not isinstance(model, dict):
                from sevenn.util import load_checkpoint

                model = load_checkpoint(model).config
            _precompile_model(model, order, jobs, skip_done)
    except (RuntimeError, OSError) as error:
        warnings.warn(
            f'LunaTP precompile failed; the kernels left build at the first '
            f'call.\n{error}'
        )
        return False
    return True


def _auto_jobs():
    workers = int(os.environ.get(_WORKERS_ENV, -1))
    enabled = workers != 0 and not getattr(_AUTO_PRECOMPILE, 'off', False)
    return enabled, workers if workers > 0 else None


def auto_precompile(config: dict) -> None:
    """
    precompile for a model about to be built, skipped if already done.
    SEVENNET_LUNATP_PRECOMPILE_WORKERS sets the number of compilers (0: off),
    SEVENNET_LUNATP_PRECOMPILE_ORDER=2 adds the kernels for training.
    """
    enabled, jobs = _auto_jobs()
    if not enabled:
        return
    order = int(os.environ.get('SEVENNET_LUNATP_PRECOMPILE_ORDER', 1))
    precompile(config, order, jobs, skip_done=True)


def auto_precompile_modules(modules, plans, device: torch.device) -> None:
    """precompile_modules with the settings of auto_precompile."""
    enabled, jobs = _auto_jobs()
    if not enabled or device.type != 'cuda' or not is_lunatp_available():
        return
    try:
        precompile_modules(modules, jobs=jobs, plans=plans, device=device)
    except (RuntimeError, OSError) as error:
        warnings.warn(
            f'LunaTP precompile failed; the kernels left build at the first '
            f'call.\n{error}'
        )
