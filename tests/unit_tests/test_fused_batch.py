"""Check fused inference across changes in batch size and chemical species."""

import numpy as np
import pytest
import torch
from ase.build import bulk

from sevenn.calculator import SevenNetCalculator
from sevenn.nn.lunatp_helper import is_lunatp_available

MODEL = '7net-0'


def _torchsim(model, systems):
    from torch_sim.io import atoms_to_state

    return model(atoms_to_state(systems, device=model.device, dtype=model.dtype))


def _nvalchemi(model, systems):
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.neighbors import compute_neighbors

    batch = Batch.from_data_list(
        [
            AtomicData(
                positions=torch.tensor(a.positions, dtype=torch.float32),
                atomic_numbers=torch.tensor(a.numbers, dtype=torch.int32),
                cell=torch.tensor(a.cell.array, dtype=torch.float32)[None],
                pbc=torch.tensor(a.pbc)[None],
            )
            for a in systems
        ],
        device='cuda',
    )
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    with model.narrowed_outputs({'energy', 'forces', 'stress'}), torch.no_grad():
        return model(batch)


@pytest.fixture(params=['torch_sim', 'nvalchemi'])
def backend(request):
    pytest.importorskip(request.param)
    if request.param == 'torch_sim':
        from sevenn.torchsim import SevenNetModel

        return SevenNetModel, _torchsim
    from sevenn.nvalchemi import SevenNetWrapper

    return SevenNetWrapper, _nvalchemi


def test_fused_batch_cpu(backend):
    cls, _ = backend
    assert cls(MODEL, device='cpu')._fused_prepared is None
    with pytest.warns(UserWarning, match='fused needs enable_lunatp'):
        model = cls(MODEL, device='cpu', fused=True)
    assert model._fused_prepared is None


@pytest.mark.skipif(not is_lunatp_available(), reason='needs CUDA and LunaTP')
def test_fused_batch_species(backend):
    cls, predict = backend
    options = dict(device='cuda', enable_lunatp=True, fused=True)
    model = cls(MODEL, **options)
    calc = SevenNetCalculator(MODEL, cuda_graph=False, **options)
    assert model._fused_prepared is not None and calc.fused
    cu = bulk('Cu', 'fcc', a=3.61, cubic=True) * (3, 3, 3)
    ni = bulk('Ni', 'fcc', a=3.52, cubic=True) * (3, 3, 4)
    si = bulk('Si', 'diamond', a=5.43, cubic=True) * (2, 2, 2)
    mgo = bulk('MgO', 'rocksalt', a=4.21, cubic=True) * (3, 3, 3)
    systems = [cu, ni, si, mgo]
    for atoms in systems:
        atoms.rattle(stdev=0.02, seed=17)
        atoms.calc = calc

    first = predict(model, [cu])
    assert model._fused_prepared.species == {29}
    model.task = 'other'
    with pytest.raises(ValueError, match='fused task is fixed'):
        predict(model, [ni])
    assert model._fused_prepared.species == {29}
    model.task = None
    mixed = predict(model, systems)
    assert model._fused_prepared.species == {8, 12, 14, 28, 29}
    singles = [predict(model, [a]) for a in systems]
    for key, atol in [('energy', 1e-4), ('forces', 1e-4), ('stress', 1e-6)]:
        torch.testing.assert_close(singles[0][key], first[key], rtol=0, atol=atol)
        expected = torch.cat([s[key] for s in singles])
        torch.testing.assert_close(mixed[key], expected, rtol=0, atol=atol)

    for atoms, result in zip(systems, singles):
        np.testing.assert_allclose(
            result['energy'].item(), atoms.get_potential_energy(), rtol=0, atol=1e-4
        )
        np.testing.assert_allclose(
            result['forces'].detach().cpu(), atoms.get_forces(), rtol=0, atol=1e-4
        )
        np.testing.assert_allclose(
            result['stress'][0].detach().cpu(), atoms.get_stress(voigt=False),
            rtol=0, atol=1e-6,
        )
