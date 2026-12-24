"""Inference preparation shared by ASE, ML-IAP, TorchSim and ALCHEMI."""
from __future__ import annotations

import dataclasses
import itertools
import os
import warnings
from collections.abc import Sequence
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
_BACKENDS = ('cueq', 'flash', 'oeq', 'lunatp')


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
    task: str | None = None
    fused: bool | None = None
    radial_table: bool | None = None
    radial_knots: int | None = None
    radial_r_min: float = DEFAULT_RADIAL_TABLE_R_MIN
    cuda_graph: bool | None = None
    fused_first_layer: bool = True
    # potentials saved before radial_knots tabulated whenever they fused
    legacy_table_with_fused: bool = False

    @classmethod
    def from_ase(cls, **options) -> InferenceOptions:
        """Options from calculator arguments and SEVENNET_ENABLE_* variables."""
        self = cls(**options)
        for name in _BACKENDS:
            if os.getenv(f'SEVENNET_ENABLE_{name.upper()}') == '1':
                setattr(self, f'enable_{name}', True)
        fused = os.getenv('SEVENNET_ENABLE_FUSED')
        if self.fused is None and fused is not None:
            self.fused = fused == '1'
        return self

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
            **{f'enable_{name}': bool(stored(f'use_{name}')) for name in _BACKENDS},
            task=stored('task', stored('modal')),  # 'modal' before the rename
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


class PreparedModel:
    """A model ready for inference and what its callers need to know."""

    def __init__(
        self,
        model: AtomGraphSequential,
        device: torch.device,
        options: InferenceOptions,
        task: str | None,
        config: dict[str, Any] | None,
        fused: list[str],
        cuda_graph_supported: bool,
    ) -> None:
        self.model = model
        self.device = device
        self.options = options
        self.cuda_graph_supported = cuda_graph_supported
        self.task = task
        self.config = config
        self.cutoff = float(model.cutoff)
        self.type_map = model.type_map
        self.fused = fused  # names of the modules that run fused kernels
        self.species: set[int] = set()
        self.species_mask = torch.zeros(
            _MAX_ATOMIC_NUMBER, dtype=torch.bool, device=device
        )

    @property
    def cuda_graph(self) -> bool:
        return bool(self.options.cuda_graph)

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

    def precompile(self, plans=()) -> None:
        """Build ``plans`` and the kernels the modules load when they are called."""
        from . import lunatp_helper

        # on_species replaces modules: they are final once the species are known
        final = not self.fused or self.species
        lunatp_helper.auto_precompile_modules(
            self.model if final else (), plans=plans, device=self.device,
        )

    def on_species(self, atomic_numbers) -> bool:
        """Specialize fused modules for new species; return True if any is new."""
        if not self.fused:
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
        from .lunatp_fused import specialize_fused_species

        species = self.species.union(numbers)
        with kernels.collect() as requests:
            specialize_fused_species(
                self.model, [self.type_map[z] for z in sorted(species)]
            )
        self.species = species
        self.species_mask[numbers] = True
        self.precompile(requests)
        return True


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

    task = options.task
    if model.task_map:
        available = list(model.task_map)
        if not task:
            raise ValueError(f'task argument missing (avail: {available})')
        if task not in available:
            raise ValueError(f'unknown task {task} (not in {available})')
    elif task:
        warnings.warn(
            f'task={task} is ignored as model has no task_map', stacklevel=4
        )
        task = None

    if not force_output:
        model.delete_module_by_key('force_output')
    model.to(device)
    model.eval()

    resolved = options.resolve(
        model, device, checkpoint is not None, convert_instance
    )
    knots, r_min = resolved.radial_knots, resolved.radial_r_min
    fused = []
    if resolved.fused:
        from .lunatp_fused import prepare_fused_inference

        fused = prepare_fused_inference(
            model, checkpoint.build_model, task,
            knots if resolved.radial_table else 0, r_min,
            first=resolved.fused_first_layer,
        )
        if not fused and options.fused:
            warnings.warn('fused: no convolution of this model is covered')
    if resolved.radial_table and any(
        name not in fused for name, _ in _convolutions(model)
    ):
        tabulate_radial(
            model, knots, r_min, kernel=_cuda_table_kernel(device), exclude=fused
        )
    return PreparedModel(
        model, device, resolved, task,
        None if checkpoint is None else checkpoint.config, fused,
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
    if not (widths and prepared.fused):
        return list(prepared.model.modules())
    modules: list[nn.Module] = []
    for width in sorted(set(widths)):
        prepared.on_species(numbers[:width])
        modules.extend(prepared.model.modules())
    return modules


def precompile_inference(
    checkpoint: Any,
    jobs: int | None = None,
    species_widths: Sequence[int] = (),
    wide: bool = False,
) -> int:
    """Build the kernels of every LunaTP inference path of a checkpoint."""
    from . import lunatp_helper
    from ._mliap_cuda_graph import MLIAPCudaGraph
    from ._mliap_ghost_folding import GhostFolding
    from .lunatp_fused import request_wide_kernels

    task = next(iter(checkpoint.config.get(KEY.TASK_MAP) or ()), None)
    device = torch.device('cuda', torch.cuda.current_device())
    modules: list[nn.Module] = []
    with lunatp_helper.no_auto_precompile(), kernels.collect() as requests:
        for fused, radial_table in itertools.product((None, False), repeat=2):
            prepared = prepare_inference(
                checkpoint,
                InferenceOptions(
                    enable_lunatp=True, task=task, fused=fused,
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
