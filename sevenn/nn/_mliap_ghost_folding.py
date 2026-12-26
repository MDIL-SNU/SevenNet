"""Fold ML-IAP ghost atoms onto their local owners on one MPI rank."""
from __future__ import annotations

import os

import torch

RANK_ENVIRONMENT = (
    'OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'MV2_COMM_WORLD_SIZE',
    'PMIX_UNIV_SIZE', 'SLURM_STEP_NUM_TASKS',
)


def is_single_rank() -> bool:
    """Whether the MPI launcher started LAMMPS on one rank."""
    return all(os.getenv(key, '1') == '1' for key in RANK_ENVIRONMENT)


class GhostFolding:
    """Replace the ghost atoms of the LAMMPS pair list with their owners."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        # a value the owner of a ghost must return: another rank has another one
        self.token = float(int.from_bytes(os.urandom(6), 'little'))
        self._buffers = None

    def owners(self, lmp_data) -> torch.Tensor:
        """(ntotal, 2) float64: the owner index and rank token of each atom."""
        nlocal, ntotal = lmp_data.nlocal, lmp_data.ntotal
        buffers = self._buffers
        if buffers is None or buffers[0] != (nlocal, ntotal):
            send = torch.full(
                (ntotal, 2), -1.0, dtype=torch.float64, device=self.device
            )
            send[:nlocal, 0] = torch.arange(
                nlocal, dtype=torch.float64, device=self.device
            )
            send[:nlocal, 1] = self.token
            buffers = self._buffers = (
                (nlocal, ntotal), send, torch.empty_like(send),
            )
        _, send, recv = buffers
        if ntotal == nlocal:
            return send
        exchange = getattr(lmp_data, 'forward_exchange', None)
        if exchange is None:
            raise RuntimeError(
                'SevenNet ML-IAP needs the LAMMPS KOKKOS ML-IAP interface '
                '(pair_style mliap/kk): this LAMMPS data has ghost atoms but '
                'no forward_exchange'
            )
        exchange(send, recv, 2)
        return recv

    @staticmethod
    def foreign_ghost_error() -> RuntimeError:
        return RuntimeError(
            'SevenNet ML-IAP folds ghost atoms onto local atoms on one MPI '
            'rank, but a ghost atom is owned by another rank. LAMMPS runs on '
            'several ranks, but the MPI launcher sets none of '
            + ', '.join(RANK_ENVIRONMENT)
            + '. Export OMPI_COMM_WORLD_SIZE with the number of ranks.'
        )

    def edge_index(self, lmp_data) -> torch.Tensor:
        """(2, npairs) int64 edges between local atoms: [pair_i, owner(pair_j)]."""
        recv = self.owners(lmp_data)
        if bool((recv[:, 1] != self.token).any()):
            raise self.foreign_ghost_error()
        owner = recv[:, 0].to(torch.int64)
        pair_i = torch.as_tensor(lmp_data.pair_i, device=self.device)
        pair_j = torch.as_tensor(lmp_data.pair_j, device=self.device)
        return torch.stack([
            pair_i.to(torch.int64), owner.index_select(0, pair_j.to(torch.int64)),
        ])
