import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

import sevenn._keys as KEY
from sevenn import triton_neighbors as tn
from sevenn.train.dataload import unlabeled_atoms_to_graph

cuda = torch.device('cuda')
requires_gpu = pytest.mark.skipif(
    tn.triton is None or not torch.cuda.is_available(),
    reason='requires CUDA and Triton',
)


def test_triton_fallback(monkeypatch):
    atoms = Atoms('Cu', cell=[20] * 3, pbc=True)
    assert tn.triton_neighbor_list(atoms, 5.0, torch.device('cpu')) is None
    atoms.pbc[2] = False
    assert tn.triton_neighbor_list(atoms, 5.0, cuda) is None
    atoms.pbc[2] = True
    assert tn.triton_neighbor_list(atoms, 7.0, cuda) is None
    monkeypatch.setattr(tn, 'triton', None)
    assert tn.triton_neighbor_list(atoms, 5.0, cuda) is None


@requires_gpu
@pytest.mark.parametrize('cutoff', [5.0, 5.5, 6.0])
def test_triton_periodic_edges(cutoff):
    atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((6,) * 3)
    cell = atoms.cell.copy()
    cell[1, 0] += 3.2
    atoms.set_cell(cell, scale_atoms=True)
    atoms.rattle(stdev=0.03, seed=17)
    atoms.positions[::7] += 2 * cell[0] - cell[1]
    ref = unlabeled_atoms_to_graph(atoms, cutoff)
    index, vec = tn.triton_neighbor_list(atoms, cutoff, cuda)
    assert index.is_cuda and vec.is_cuda
    assert index.dtype == torch.long and vec.dtype == torch.float32
    ij = index.cpu().numpy()
    order = np.lexsort(ij)
    expected = np.lexsort(ref[KEY.EDGE_IDX])
    np.testing.assert_array_equal(ij[:, order], ref[KEY.EDGE_IDX][:, expected])
    np.testing.assert_allclose(
        vec.cpu().numpy()[order], ref[KEY.EDGE_VEC][expected], atol=1e-6
    )


@requires_gpu
def test_triton_strict_cutoff():
    atoms = Atoms('Cu2', cell=[20] * 3, pbc=True)
    for x, n_edges in [(5.0 - 1e-9, 2), (5.0, 0), (5.0 + 1e-9, 0)]:
        atoms.positions[1, 0] = x
        index, vec = tn.triton_neighbor_list(atoms, 5.0, cuda)
        assert index.shape == (2, n_edges)
        assert vec.shape == (n_edges, 3)


@requires_gpu
def test_triton_overflow():
    atoms = Atoms('Cu258', cell=[20] * 3, pbc=True)
    assert tn.triton_neighbor_list(atoms, 5.0, cuda) is None
    # Split over two bins to exercise neighbor overflow after the search.
    atoms.positions[::2, 0] = -0.1
    assert tn.triton_neighbor_list(atoms, 5.0, cuda) is None
