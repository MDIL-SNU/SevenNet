"""Inference preparation shared by ASE, ML-IAP, TorchSim and ALCHEMI."""
from __future__ import annotations

import dataclasses
import inspect
import itertools
import os
import warnings
import weakref
from collections.abc import Callable, Sequence
from pathlib import PurePath
from typing import Any

import numpy as np
import torch
from torch import nn

import sevenn._keys as KEY
from sevenn._const import DEFAULT_RADIAL_TABLE_R_MIN

from . import kernels
from .radial_table import _convolutions, supports_radial_table, tabulate_radial
from .sequential import AtomGraphSequential

_MAX_ATOMIC_NUMBER = 256


def _env_flag(name: str, value: bool | None) -> bool | None:
    override = os.getenv(name)
    if override in ('0', '1'):
        return override == '1'
    return value


@dataclasses.dataclass
class InferenceOptions:
    """Inference options; None follows the default rule of resolve()."""

    enable_cueq: bool = False
    enable_flash: bool = False
    enable_oeq: bool = False
    enable_lunatp: bool = False
    modal: str | None = None
    fused: bool | None = None
    radial_table: bool | None = None
    radial_knots: int | None = None
    radial_r_min: float = DEFAULT_RADIAL_TABLE_R_MIN
    cuda_graph: bool | None = None
    fused_first_layer: bool = True
    # potentials saved before radial_knots tabulated whenever they fused
    legacy_table_with_fused: bool = False

    @classmethod
    def from_ase(
        cls,
        *,
        enable_cueq: bool = False,
        enable_flash: bool = False,
        enable_oeq: bool = False,
        enable_lunatp: bool = False,
        modal: str | None = None,
        fused: bool | None = None,
        radial_table: bool | None = None,
        radial_knots: int | None = None,
        radial_r_min: float = DEFAULT_RADIAL_TABLE_R_MIN,
        cuda_graph: bool | None = None,
    ) -> InferenceOptions:
        """Options from calculator arguments and SEVENNET_ENABLE_* variables."""
        if fused is None and os.getenv('SEVENNET_ENABLE_FUSED') is not None:
            fused = os.getenv('SEVENNET_ENABLE_FUSED') == '1'
        return cls(
            enable_cueq=os.getenv('SEVENNET_ENABLE_CUEQ') == '1' or enable_cueq,
            enable_flash=os.getenv('SEVENNET_ENABLE_FLASH') == '1' or enable_flash,
            enable_oeq=os.getenv('SEVENNET_ENABLE_OEQ') == '1' or enable_oeq,
            enable_lunatp=(
                os.getenv('SEVENNET_ENABLE_LUNATP') == '1' or enable_lunatp
            ),
            modal=modal,
            fused=fused,
            radial_table=radial_table,
            radial_knots=radial_knots,
            radial_r_min=radial_r_min,
            cuda_graph=cuda_graph,
        )

    @classmethod
    def from_mliap(cls, potential: Any) -> InferenceOptions:
        """Options from a saved ML-IAP potential and SEVENN_MLIAP_* variables."""

        def stored(name: str, default=None):
            return getattr(potential, name, default)

        table = stored('use_radial_table', False)
        r_min = stored('radial_r_min')
        legacy = not hasattr(potential, 'radial_knots')
        if legacy:
            knots = os.getenv('SEVENN_MLIAP_FUSED_KNOTS', stored('fused_knots'))
            knots = None if knots is None else int(knots)
            r_min = stored('fused_r_min')
            table = bool(table)
            legacy = not table and knots != 0
            knots = knots or None
        else:
            knots = potential.radial_knots
        if os.getenv('SEVENN_MLIAP_RADIAL_TABLE') in ('0', '1'):
            legacy = False
        return cls(
            enable_cueq=bool(stored('use_cueq', False)),
            enable_flash=bool(stored('use_flash', False)),
            enable_oeq=bool(stored('use_oeq', False)),
            enable_lunatp=bool(stored('use_lunatp', False)),
            modal=stored('modal'),
            fused=_env_flag('SEVENN_MLIAP_FUSED', stored('use_fused', False)),
            radial_table=_env_flag('SEVENN_MLIAP_RADIAL_TABLE', table),
            radial_knots=knots,
            radial_r_min=(
                DEFAULT_RADIAL_TABLE_R_MIN if r_min is None else float(r_min)
            ),
            cuda_graph=_env_flag(
                'SEVENN_MLIAP_CUDA_GRAPH', stored('use_cuda_graph', False)
            ),
            fused_first_layer=os.getenv('SEVENN_MLIAP_FUSED_FIRST', '1') != '0',
            legacy_table_with_fused=legacy,
        )

    def supports_cuda_graph(
        self, model: nn.Module, device: torch.device, from_checkpoint: bool
    ) -> bool:
        flash = (from_checkpoint and self.enable_flash) or any(
            type(module).__module__.startswith('flashTP_e3nn.')
            for module in model.modules()
        )
        return device.type == 'cuda' and not flash

    def resolve(
        self,
        model: nn.Module,
        device: torch.device,
        from_checkpoint: bool,
        convert_instance: bool = False,
    ) -> InferenceOptions:
        """Decide fused, radial_table and cuda_graph for a model."""
        supports_fused = (
            self.enable_lunatp and from_checkpoint and device.type == 'cuda'
        )
        fused = supports_fused if self.fused is None else self.fused
        if fused and not supports_fused:
            warnings.warn(
                'fused needs enable_lunatp, a checkpoint and CUDA: ignored'
            )
            fused = False

        radial_table = self.radial_table
        if radial_table is None:
            radial_table = (
                (from_checkpoint or convert_instance)
                and supports_radial_table(model)
            )
        if self.legacy_table_with_fused:
            radial_table = radial_table or fused
        if (
            radial_table and self.radial_knots is not None
            and self.radial_knots < 2
        ):
            raise ValueError('radial_knots must be at least 2')

        supports_graph = self.supports_cuda_graph(model, device, from_checkpoint)
        if self.cuda_graph is True and device.type == 'cuda' and not supports_graph:
            warnings.warn('FlashTP runs eagerly because CUDA Graph replay is unsafe')
        cuda_graph = self.cuda_graph is not False and supports_graph
        return dataclasses.replace(
            self, fused=fused, radial_table=radial_table, cuda_graph=cuda_graph,
            legacy_table_with_fused=False,
        )


@dataclasses.dataclass
class PrepareContext:
    """What a radial strategy may read while it converts the model."""

    model: AtomGraphSequential
    device: torch.device
    options: InferenceOptions
    requested: InferenceOptions
    modal: str | None
    checkpoint: Any = None
    batch: bool = False
    claimed: set[str] = dataclasses.field(default_factory=set)

    @property
    def config(self) -> dict[str, Any] | None:
        return None if self.checkpoint is None else self.checkpoint.config

    def build_reference(self) -> AtomGraphSequential:
        return self.checkpoint.build_model()

    def unclaimed_convolutions(self) -> list[str]:
        return [
            name for name, _ in _convolutions(self.model)
            if name not in self.claimed
        ]


class RadialStrategy:
    """How the radial weights of the convolutions it claims are produced."""

    name = ''
    species_dependent = False

    def __init__(self) -> None:
        self.modules: Sequence[str] = ()
        self.fused: Sequence[str] = ()

    def apply(self, context: PrepareContext) -> bool:
        """Convert the model in place; return whether anything is covered."""
        raise NotImplementedError

    def on_species(
        self, numbers: Sequence[int], before_change: Callable[[], None]
    ) -> bool:
        """Call before_change, then specialize; return whether it changed."""
        return False


class FusedRadial(RadialStrategy):
    """LunaTP kernels that evaluate the radial weights themselves."""

    name = 'fused'

    def apply(self, context: PrepareContext) -> bool:
        options = context.options
        if not options.fused:
            return False
        from .lunatp_fused import prepare_fused_inference

        self.model = context.model
        self.species: set[int] = set()
        names = prepare_fused_inference(
            context.model, context.build_reference, context.modal,
            options.radial_knots if options.radial_table else 0,
            options.radial_r_min, first=options.fused_first_layer,
        )
        if not names:
            if context.requested.fused:
                warnings.warn('fused: no convolution of this model is covered')
            return False
        self.modules = self.fused = list(names)
        self.species_dependent = True
        context.claimed.update(names)
        return True

    def on_species(self, numbers, before_change) -> bool:
        if self.species.issuperset(numbers):
            return False
        from .lunatp_fused import specialize_fused_species

        before_change()
        self.species.update(numbers)
        type_map = self.model.type_map
        specialize_fused_species(
            self.model, [type_map[z] for z in sorted(self.species)]
        )
        return True


def _cuda_table_kernel(device: torch.device) -> bool:
    if device.type != 'cuda':
        return False
    try:
        from cupy.cuda.compiler import CompileException

        from .radial_table import _kernels

        cupy, *table_kernels = _kernels()
    except (ImportError, OSError):
        return False
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    try:
        # the kernels launch on CuPy's current device
        if cupy.cuda.Device().id != index:
            return False
        for kernel in table_kernels:
            kernel.compile()
    except (OSError, RuntimeError, CompileException):
        return False
    return True


class HermiteTable(RadialStrategy):
    """Cubic Hermite tables for radial networks that depend only on length."""

    name = 'table'

    def apply(self, context: PrepareContext) -> bool:
        options = context.options
        if not options.radial_table or not context.unclaimed_convolutions():
            return False
        self.modules = tabulate_radial(
            context.model, options.radial_knots, options.radial_r_min,
            kernel=_cuda_table_kernel(context.device), exclude=context.claimed,
        )
        context.claimed.update(self.modules)
        return bool(self.modules)


def _weak(callback: Callable[[], None]):
    if inspect.ismethod(callback):
        return weakref.WeakMethod(callback)
    return lambda: callback


class PreparedModel:
    """A model ready for inference and what its callers need to know."""

    def __init__(
        self,
        model: AtomGraphSequential,
        device: torch.device,
        options: InferenceOptions,
        modal: str | None = None,
        config: dict[str, Any] | None = None,
        strategies: Sequence[RadialStrategy] = (),
        cuda_graph_supported: bool = False,
    ) -> None:
        self.model = model
        self.device = device
        self.options = options
        self.cuda_graph_supported = cuda_graph_supported
        self.modal = modal
        self.config = config
        self.cutoff = float(model.cutoff)
        self.type_map = model.type_map
        self.strategies = list(strategies)
        self.species: set[int] = set()
        self._species_mask: torch.Tensor | None = None
        self._listeners: list = []
        self._precompiled = False

    @property
    def fused(self) -> list[str]:
        """Names of the modules that run fused kernels."""
        return [name for s in self.strategies for name in s.fused]

    @property
    def fused_exact(self) -> bool:
        return bool(self.fused) and not self.options.radial_table

    @property
    def cuda_graph(self) -> bool:
        return bool(self.options.cuda_graph)

    @property
    def prune_species(self) -> bool:
        return any(s.species_dependent for s in self.strategies)

    @property
    def species_mask(self) -> torch.Tensor:
        if self._species_mask is None:
            self._species_mask = torch.zeros(
                _MAX_ATOMIC_NUMBER, dtype=torch.bool, device=self.device
            )
        return self._species_mask

    def summary(self) -> list[str]:
        lines = []
        if self.fused:
            lines.append(f'fused LunaTP: {" ".join(self.fused)}')
        if self.options.radial_table:
            knots = self.options.radial_knots
            grid = '0.002 A spacing' if knots is None else f'{knots} knots'
            lines.append(
                f'radial table: {grid} from {self.options.radial_r_min} A'
            )
        return lines

    def add_invalidation_listener(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` before weights or modules of the model change."""
        self._listeners.append(_weak(callback))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state['_listeners'] = []  # weak methods cannot be pickled
        return state

    def _before_change(self) -> None:
        for ref in self._listeners:
            callback = ref()
            if callback is not None:
                callback()

    def precompile(self, plans=()) -> None:
        """Build ``plans`` and the kernels the modules load when they are called."""
        from . import lunatp_helper

        # on_species replaces modules: they are final once the species are known
        self._precompiled = not self.prune_species or bool(self.species)
        lunatp_helper.auto_precompile_modules(
            self.model if self._precompiled else (), plans=plans,
            device=self.device,
        )

    def on_species(self, atomic_numbers) -> bool:
        """Offer the species of the next input; return True if the model changed."""
        if not self.prune_species:
            return False
        if isinstance(atomic_numbers, torch.Tensor):
            numbers = atomic_numbers.to(torch.int64)
            if bool(self.species_mask[numbers].all()):
                return False
            numbers = torch.unique(numbers).tolist()
        else:
            numbers = np.unique(np.asarray(atomic_numbers)).tolist()
            if self.species.issuperset(numbers):
                return False
        changed = False
        with kernels.collect() as requests:
            for strategy in self.strategies:
                if strategy.species_dependent:
                    changed |= bool(
                        strategy.on_species(tuple(numbers), self._before_change)
                    )
        self.species.update(numbers)
        self.species_mask[numbers] = True
        if changed or not self._precompiled:
            self.precompile(requests)
        return changed


def _prepare(source, options, device, batch, force_output, convert_instance):
    checkpoint = None
    if isinstance(source, AtomGraphSequential):
        model = source
        if not model.type_map:
            raise ValueError('type_map is missing')
        if model.cutoff == 0.0:
            raise ValueError('Model cutoff seems not initialized')
        model.eval_type_map = True
    else:
        if isinstance(source, (str, PurePath)):
            from sevenn.util import load_checkpoint

            checkpoint = load_checkpoint(str(source)).compact_for_inference()
        else:
            checkpoint = source
        model = checkpoint.build_model(
            enable_cueq=options.enable_cueq,
            enable_flash=options.enable_flash,
            enable_oeq=options.enable_oeq,
            enable_lunatp=options.enable_lunatp,
        )
        # forces are edge gradients: frozen weights only skip dE/dW
        model.requires_grad_(False)
    model.set_is_batch_data(batch)

    modal = options.modal
    if model.modal_map:
        available = list(model.modal_map)
        if not modal:
            raise ValueError(f'modal argument missing (avail: {available})')
        if modal not in available:
            raise ValueError(f'unknown modal {modal} (not in {available})')
    elif modal:
        warnings.warn(
            f'modal={modal} is ignored as model has no modal_map', stacklevel=4
        )
        modal = None

    if not force_output:
        model.delete_module_by_key('force_output')
    model.to(device)
    model.eval()

    context = PrepareContext(
        model=model,
        device=device,
        options=options.resolve(
            model, device, checkpoint is not None, convert_instance
        ),
        requested=options,
        modal=modal,
        checkpoint=checkpoint,
        batch=batch,
    )
    strategies = []
    for strategy_cls in (FusedRadial, HermiteTable):
        strategy = strategy_cls()
        if strategy.apply(context):
            strategies.append(strategy)
    return PreparedModel(
        model, device, context.options, modal, context.config, strategies,
        options.supports_cuda_graph(model, device, checkpoint is not None),
    )


def prepare_inference(
    source: str | PurePath | AtomGraphSequential | Any,
    options: InferenceOptions | None = None,
    device: torch.device | str = 'auto',
    *,
    batch: bool = False,
    force_output: bool = True,
    convert_instance: bool = False,
) -> PreparedModel:
    """Build (or take) a model and prepare it for inference on ``device``."""
    from . import lunatp_helper

    options = InferenceOptions() if options is None else options
    if isinstance(device, str):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        device = torch.device(device)
    with lunatp_helper.no_auto_precompile(), kernels.collect() as requests:
        prepared = _prepare(
            source, options, device, batch, force_output, convert_instance
        )
    prepared.precompile(requests)
    return prepared


def species_modules(prepared: PreparedModel, widths: Sequence[int] = ()) -> list:
    """Modules that run with each number of species; all species if none given."""
    numbers = sorted(prepared.type_map)
    if any(width < 1 or width > len(numbers) for width in widths):
        raise ValueError(f'species widths must be in [1, {len(numbers)}]')
    if not (widths and prepared.prune_species):
        return list(prepared.model.modules())
    modules: list[nn.Module] = []
    for width in sorted(set(widths)):
        prepared.on_species(numbers[:width])
        modules.extend(prepared.model.modules())
    return modules


def precompile_inference(
    source: str | PurePath | Any,
    modal: str | None = None,
    jobs: int | None = None,
    *,
    species_widths: Sequence[int] = (),
    wide: bool = False,
) -> int:
    """Build the kernels of every LunaTP inference path of a checkpoint."""
    from . import lunatp_helper
    from ._mliap_cuda_graph import MLIAPCudaGraph
    from ._mliap_ghost_folding import GhostFolding
    from .lunatp_fused import request_wide_kernels

    if isinstance(source, (str, PurePath)):
        from sevenn.util import load_checkpoint

        source = load_checkpoint(str(source)).compact_for_inference()
    if modal is None:
        modal = next(iter(source.config.get(KEY.MODAL_MAP) or ()), None)
    device = torch.device('cuda', torch.cuda.current_device())
    modules: list[nn.Module] = []
    with lunatp_helper.no_auto_precompile(), kernels.collect() as requests:
        for fused, radial_table in itertools.product((None, False), repeat=2):
            prepared = prepare_inference(
                source,
                InferenceOptions(
                    enable_lunatp=True, modal=modal, fused=fused,
                    radial_table=radial_table,
                ),
                device,
            )
            modules += species_modules(prepared, species_widths)
            if wide:
                request_wide_kernels(prepared.model)
            if fused is None and radial_table is None:
                MLIAPCudaGraph(prepared, GhostFolding(device))
    return lunatp_helper.precompile_modules(
        modules, jobs=jobs, plans=requests, device=device
    )
