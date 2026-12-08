"""NVIDIA ALCHEMI Toolkit interface for SevenNet."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

import sevenn._keys as key
from sevenn.nn.radial_table import supports_radial_table, tabulate_radial
from sevenn.util import load_checkpoint

try:
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.models.base import (
        BaseModelMixin,
        ModelConfig,
        ModelOutputs,
        NeighborConfig,
        NeighborListFormat,
    )
except ImportError as exc:
    raise ImportError(
        "Install NVIDIA ALCHEMI Toolkit with pip install 'sevenn[nvalchemi]'"
    ) from exc

if TYPE_CHECKING:
    from sevenn.nn.sequential import AtomGraphSequential


class SevenNetWrapper(nn.Module, BaseModelMixin):
    """Evaluate a SevenNet model on Toolkit data with full COO neighbors.

    Pass a pretrained name, a checkpoint path, or an existing SevenNet model.
    The accelerator options apply when building a model from a checkpoint.
    Radial tables are enabled for compatible models. Existing model instances
    are configured in place.
    The model and the input data must be on the same device.
    """

    def __init__(
        self,
        model: AtomGraphSequential | str | Path,
        *,
        modal: str | None = None,
        enable_cueq: bool = False,
        enable_flash: bool = False,
        enable_oeq: bool = False,
        enable_lunatp: bool = False,
        radial_table: bool = True,
        device: torch.device | str = 'auto',
    ) -> None:
        super().__init__()
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if isinstance(model, (str, Path)):
            checkpoint = load_checkpoint(model).compact_for_inference()
            model = checkpoint.build_model(
                enable_cueq=enable_cueq,
                enable_flash=enable_flash,
                enable_oeq=enable_oeq,
                enable_lunatp=enable_lunatp,
            )
            model.requires_grad_(False)

        if not model.type_map:
            raise ValueError('type_map is missing')
        if model.cutoff == 0.0:
            raise ValueError('Model cutoff seems not initialized')
        if model.modal_map:
            available = list(model.modal_map)
            if not modal:
                raise ValueError(f'modal argument missing (avail: {available})')
            if modal not in model.modal_map:
                raise ValueError(f'unknown modal {modal} (not in {available})')
        elif modal:
            warnings.warn(
                f'modal={modal} is ignored as model has no modal_map', stacklevel=2
            )

        model.eval_type_map = True
        model.set_is_batch_data(True)
        self.model = model.to(device)
        self.modal = modal if model.modal_map else None
        if radial_table and supports_radial_table(self.model):
            tabulate_radial(self.model)

        self.model_config = ModelConfig(
            outputs=frozenset({'energy', 'forces', 'stress'}),
            active_outputs={'energy', 'forces'},
            autograd_outputs=frozenset({'forces', 'stress'}),
            # SevenNet differentiates the edge vectors inside its forward pass.
            autograd_inputs=frozenset(),
            supports_pbc=True,
            neighbor_config=NeighborConfig(
                cutoff=float(model.cutoff),
                format=NeighborListFormat.COO,
                half_list=False,
            ),
        )
        self.eval()

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return {}

    def compute_embeddings(self, data: AtomicData | Batch, **kwargs) -> None:
        raise NotImplementedError('SevenNetWrapper does not expose embeddings')

    def adapt_input(self, data: AtomicData | Batch, **kwargs) -> dict:
        if isinstance(data, AtomicData):
            data = Batch.from_data_list([data])

        positions = data.positions
        if positions.dtype != torch.float32:
            raise ValueError('SevenNet requires float32 positions')
        n_atoms = positions.shape[0]
        if n_atoms == 0:
            raise ValueError('SevenNet requires at least one atom')
        neighbors = getattr(data, 'neighbor_list', None)
        if neighbors is None:
            raise ValueError('SevenNet requires a full COO neighbor list')

        batch_idx = data.batch_idx
        edge_idx = neighbors.long().T
        src, dst = edge_idx.clamp(0, n_atoms - 1)
        edge_vec = positions[dst] - positions[src]
        cell = getattr(data, 'cell', None)
        shifts = getattr(data, 'neighbor_list_shifts', None)
        if cell is None:
            volume = positions.new_zeros(data.num_graphs)
        else:
            a, b, c = cell.unbind(dim=1)
            volume = (a * torch.linalg.cross(b, c)).sum(dim=-1).abs()
            if shifts is not None:
                edge_cell = cell[batch_idx[src]]
                edge_vec = edge_vec + torch.einsum(
                    'ei,eij->ej', shifts.to(positions.dtype), edge_cell
                )

        # A Verlet list can contain pairs beyond the model's cutoff and padding.
        valid = ((edge_idx >= 0) & (edge_idx < n_atoms)).all(dim=0)
        valid &= edge_vec.square().sum(dim=-1) < self.model.cutoff**2
        keep = valid.nonzero(as_tuple=True)[0]
        graph = {
            key.ATOMIC_NUMBERS: data.atomic_numbers.long(),
            key.EDGE_IDX: edge_idx[:, keep].contiguous(),
            key.EDGE_VEC: edge_vec[keep],
            key.BATCH: batch_idx,
            key.CELL_VOLUME: volume,
        }
        if self.modal is not None:
            graph[key.DATA_MODALITY] = [self.modal] * data.num_graphs
        return graph

    def adapt_output(
        self, model_output: dict, data: AtomicData | Batch
    ) -> ModelOutputs:
        output = {'energy': model_output[key.PRED_TOTAL_ENERGY]}
        if 'forces' in self.model_config.active_outputs:
            forces = model_output.get(key.PRED_FORCE)
            output['forces'] = (
                torch.zeros_like(data.positions) if forces is None else forces
            )
        if 'stress' in self.model_config.active_outputs:
            stress = model_output.get(key.PRED_STRESS)
            pbc = getattr(data, 'pbc', None)
            if stress is None or pbc is None:
                stress = data.positions.new_zeros((output['energy'].numel(), 3, 3))
            else:
                # Convert SevenNet's virial convention to Toolkit Cauchy stress.
                stress = -stress[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3)
                periodic = pbc.reshape(-1, 3).any(dim=-1)
                stress = stress.masked_fill(~periodic[:, None, None], 0)
            output['stress'] = stress
        return super().adapt_output(output, data)

    @torch.enable_grad()
    def forward(self, data: AtomicData | Batch) -> ModelOutputs:
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                'SevenNet requires autograd. Use torch.no_grad() for inference.'
            )
        return self.adapt_output(self.model(self.adapt_input(data)), data)
