import fcntl
import functools
import hashlib
import itertools
import json
import os
import sys
import warnings
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Optional, Union

import torch
from e3nn.o3 import FullyConnectedTensorProduct

import sevenn._keys as KEY
from sevenn._const import (
    DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG,
    DEFAULT_RADIAL_TABLE_R_MIN,
    MODEL_CONFIG_CONDITION,
    AtomGraphDataType,
)

from .convolution import IrrepsConvolution, IrrepsScatterGatterFusedConvolution
from .equivariant_gate import EquivariantGate
from .linear import IrrepsLinear
from .self_connection import SelfConnectionIntro, SelfConnectionLinearIntro

_WORKERS_ENV = 'SEVENNET_LUNATP_PRECOMPILE_WORKERS'
_AUTO_PRECOMPILE = True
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
    dtype: Optional[torch.dtype] = None,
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
    if dtype is None:
        dtype = torch.get_default_dtype()
    roots = [modules] if isinstance(modules, torch.nn.Module) else list(modules)
    calls, seen = [], set()
    for root in roots:
        for module in root.modules():
            if isinstance(module, LunaTPFusedRadialConvolution):
                seen.add(id(module.convolution))
                edges = torch.tensor([[0, 1], [1, 0]], device=device)
                calls.append(functools.partial(module._prepare_graph, edges, 2))
            if isinstance(module, luna_types) and id(module) not in seen:
                seen.add(id(module))
                calls.extend(_exercises(module, device, dtype, order))
    # callers may run under no_grad, and keep their random state
    with torch.random.fork_rng(devices=[device.index]), torch.inference_mode(
        False
    ), torch.enable_grad():
        return kernels.build_for(calls, jobs, plans)


def _precompile_marker(config: dict, order: int) -> str:
    from importlib.metadata import PackageNotFoundError, version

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
        6 if order == 1 else 5,
        model,
        order,
        torch.get_default_dtype(),
        version('e3nn'),
        version('LunaEquivariance'),
        [
            torch.cuda.get_device_capability(i)
            for i in range(torch.cuda.device_count())
        ],
        cutlass,
        kernels.environment(),
    ]
    if order == 1:
        cupy_versions = []
        for package in ('cupy', 'cupy-cuda12x', 'cupy-cuda13x'):
            try:
                cupy_versions.append(version(package))
            except PackageNotFoundError:
                pass
        key.extend((os.environ.get('CUPY_CACHE_DIR'), cupy_versions))
        for name in (
            'lunatp_fused.py', 'radial_table.py', 'inference_specialization.py',
            '_mliap_cuda_graph.py',
        ):
            source = Path(__file__).with_name(name).read_bytes()
            key.append(hashlib.sha256(source).hexdigest())
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, default=str).encode()
    ).hexdigest()[:24]
    return str(kernels.cache_root() / 'sevenn_precompiled' / digest)


def _read_precompiled(marker):
    try:
        manifest = json.loads(Path(marker).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or not {'libraries', 'species_widths'} <= set(
        manifest
    ):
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
    """Skip the precompile of patch_lunatp for models built in the block."""
    global _AUTO_PRECOMPILE
    previous, _AUTO_PRECOMPILE = _AUTO_PRECOMPILE, False
    try:
        yield
    finally:
        _AUTO_PRECOMPILE = previous


def _precompile(config, order, jobs, base, widths, wide):
    from sevenn.model_build import build_E3_equivariant_model

    from ._mliap_cuda_graph import _load_prep_kernel
    from .inference_specialization import _self_connection_for_species
    from .lunatp_fused import LunaTPFusedRadialConvolution, prepare_fused_inference

    device = torch.device('cuda', torch.cuda.current_device())

    def build(use_lunatp=True):
        with no_auto_precompile():
            model = build_E3_equivariant_model(
                {**config, KEY.USE_LUNATP: use_lunatp}, parallel=False
            )
        return model.to(device).eval() if use_lunatp else model

    fused = order == 1 and torch.get_default_dtype() == torch.float32
    with kernels.collect() as requests:
        plain = build()
        models = [plain]
        # the kernels do not depend on the number of knots
        for knots in (0, 2) if fused and (base or wide) else ():
            model = build()
            modal = next(iter(model.modal_map), None) if model.modal_map else None
            if not prepare_fused_inference(
                model, functools.partial(build, False), modal, knots,
                DEFAULT_RADIAL_TABLE_R_MIN,
            ):
                break
            models.append(model)
            for module in model.modules() if wide else ():
                if isinstance(module, LunaTPFusedRadialConvolution):
                    module._kernels(wide=True)
        if order == 1 and base:
            _load_prep_kernel()

    targets = models if base else []
    seen = set()
    for layer in plain if widths else ():
        if type(layer) is not SelfConnectionIntro:
            continue
        key = (
            layer.irreps_in1, layer.irreps_in2, layer.irreps_out,
            repr(layer.fc_tensor_product_kwargs),
        )
        if key in seen:
            continue
        seen.add(key)
        targets = targets + [
            _self_connection_for_species(layer, width).to(device)
            for width in widths if width < layer.irreps_in2.dim
        ]
    precompile_modules(targets, order, jobs, plans=requests, device=device)
    if order == 1 and base and find_spec('cupy') is not None:
        from .radial_table import _kernels

        _, fwd, bwd = _kernels()
        fwd.compile()
        bwd.compile()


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
    order=1 covers plain, fused (64-bit offsets with wide) and radially
    tabulated inference. order=2 uses the checkpoint layout and builds
    second derivatives.
    skip_done returns at once if an earlier call finished for the same model,
    order and environment.
    """
    if not is_lunatp_available():
        return False
    if isinstance(model, dict):
        config = dict(model)
    else:
        from sevenn.util import load_checkpoint

        checkpoint = load_checkpoint(model)
        if order == 1:
            checkpoint = checkpoint.compact_for_inference()
        config = checkpoint.config
    config = _lunatp_config(config)
    requested = set()
    if order == 1:
        full_width = config[KEY.NUM_SPECIES]
        if any(width < 1 or width > full_width for width in species_widths):
            raise ValueError(f'species widths must be in [1, {full_width}]')
        widths = range(1, full_width) if all_species_widths else species_widths
        requested.update(width for width in widths if width < full_width)
    wide = wide and order == 1

    def done(manifest):
        return (
            manifest is not None
            and requested.issubset(manifest['species_widths'])
            and (not wide or manifest.get('wide', False))
        )

    marker = _precompile_marker(config, order)
    manifest = _read_precompiled(marker) if skip_done else None
    if done(manifest):
        return True
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    jobs = max_workers if max_workers is not None and max_workers > 0 else None
    with open(marker + '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = _read_precompiled(marker) if skip_done else None
        if done(manifest):
            return True
        cached = set(manifest['species_widths']) if manifest else set()
        missing = sorted(requested - cached)
        if manifest and missing:
            print(
                'LunaTP fusion: building self-connection kernels for species '
                f'width {", ".join(map(str, missing))}. This may take a minute.',
                file=sys.stderr,
            )
        elif skip_done:
            print(
                f'LunaTP: building kernels, {jobs or kernels.default_jobs()} at a '
                f'time (once per model; {_WORKERS_ENV}=0 disables)',
                file=sys.stderr,
            )
        # models are built here: keep the random state of the caller
        try:
            with kernels.collect(defer=False) as used, torch.random.fork_rng(
                devices=[torch.cuda.current_device()]
            ):
                _precompile(config, order, jobs, manifest is None, missing, wide)
        except (RuntimeError, OSError) as error:
            warnings.warn(
                f'LunaTP precompile failed; the kernels left build at the first '
                f'call.\n{error}'
            )
            return False
        libraries = {str(plan.library) for plan in used}
        if manifest:
            libraries.update(manifest['libraries'])
        pending = Path(marker + '.tmp')
        pending.write_text(json.dumps({
            'libraries': sorted(libraries),
            'species_widths': sorted(cached | requested),
            'wide': wide or bool(manifest and manifest.get('wide', False)),
        }))
        pending.replace(marker)
        return True


def _auto_jobs():
    workers = int(os.environ.get(_WORKERS_ENV, -1))
    return workers != 0, workers if workers > 0 else None


def auto_precompile(config: dict) -> None:
    """
    precompile for a model about to be built, skipped if already done.
    SEVENNET_LUNATP_PRECOMPILE_WORKERS sets the number of compilers (0: off),
    SEVENNET_LUNATP_PRECOMPILE_ORDER=2 adds the kernels for training.
    """
    enabled, jobs = _auto_jobs()
    if not enabled or not _AUTO_PRECOMPILE:
        return
    order = int(os.environ.get('SEVENNET_LUNATP_PRECOMPILE_ORDER', 1))
    precompile(config, order, jobs, skip_done=True)


def auto_precompile_modules(modules, order: int = 1, plans=()) -> None:
    """precompile_modules with the settings of auto_precompile."""
    enabled, jobs = _auto_jobs()
    if not enabled or not is_lunatp_available():
        return
    try:
        precompile_modules(modules, order, jobs, plans=plans)
    except (RuntimeError, OSError) as error:
        warnings.warn(
            f'LunaTP precompile failed; the kernels left build at the first '
            f'call.\n{error}'
        )
