"""SevenNet integration tests against NVIDIA ALCHEMI Toolkit."""

from importlib.util import find_spec

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk, molecule

from sevenn.calculator import SevenNetCalculator
from sevenn.nn.radial_table import RadialTable

if find_spec('nvalchemi') is None:
    pytest.skip('requires nvalchemi-toolkit', allow_module_level=True)
else:
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics.hooks import EnergyDriftMonitorHook
    from nvalchemi.dynamics.integrators import NVE
    from nvalchemi.neighbors import compute_neighbors

    from sevenn.nvalchemi import SevenNetWrapper

MODEL = '7net-nano-5.5'
OUTPUTS = {'energy', 'forces', 'stress'}


@pytest.fixture(scope='module')
def wrapper():
    return SevenNetWrapper(MODEL, device='cpu', radial_table=False)


@pytest.fixture(scope='module')
def calculator():
    return SevenNetCalculator(
        MODEL, device='cpu', radial_table=False, fused=False,
        cuda_graph=False,
    )


def _silicon(cubic):
    atoms = bulk('Si', 'diamond', a=5.43, cubic=cubic).repeat((2, 2, 2))
    atoms.rattle(stdev=0.05, seed=42)
    return atoms


def _atomic_data(atoms, include_cell=False, **kwargs):
    data = {
        'positions': torch.tensor(atoms.positions, dtype=torch.float32),
        'atomic_numbers': torch.tensor(atoms.numbers, dtype=torch.int32),
    }
    if atoms.pbc.any() or include_cell:
        data['cell'] = torch.tensor(atoms.cell.array, dtype=torch.float32)[None]
        data['pbc'] = torch.tensor(atoms.pbc)[None]
    return AtomicData(**data, **kwargs)


def _batch(systems, include_cell=False):
    return Batch.from_data_list(
        [_atomic_data(atoms, include_cell=include_cell) for atoms in systems],
    )


def _assert_matches_calculator(result, systems, calculator):
    assert result['energy'].shape == (len(systems), 1)
    assert result['forces'].shape == (sum(map(len, systems)), 3)
    forces_by_system = result['forces'].detach().split([len(a) for a in systems])
    if 'stress' in result:
        assert result['stress'].shape == (len(systems), 3, 3)
    for idx, (atoms, atom_forces) in enumerate(zip(systems, forces_by_system)):
        atoms.calc = calculator
        np.testing.assert_allclose(
            result['energy'][idx, 0].item(), atoms.get_potential_energy(),
            rtol=0, atol=1e-4,
        )
        np.testing.assert_allclose(
            atom_forces.numpy(), atoms.get_forces(), rtol=0, atol=1e-4,
        )
        if 'stress' in result:
            stress = atoms.get_stress(voigt=False) if atoms.pbc.any() else 0.0
            np.testing.assert_allclose(
                result['stress'][idx].detach().numpy(), stress, rtol=0, atol=1e-6,
            )


def test_mixed_batch(wrapper, calculator):
    cubic = _silicon(cubic=True)
    triclinic = _silicon(cubic=False)
    left_handed = cubic.copy()
    left_handed.set_cell(cubic.cell[[1, 0, 2]])
    systems = [cubic, triclinic, left_handed, molecule('CH3CH2OH')]
    batch = _batch(systems, include_cell=True)
    compute_neighbors(batch, config=wrapper.model_config.neighbor_config)
    with wrapper.narrowed_outputs(OUTPUTS), torch.no_grad():
        result = wrapper(batch)
    _assert_matches_calculator(result, systems, calculator)
    assert not batch.positions.requires_grad


def test_nonperiodic_atomic_data(wrapper, calculator):
    ethanol = molecule('CH3CH2OH')
    batch = _batch([ethanol])
    compute_neighbors(batch, config=wrapper.model_config.neighbor_config)
    data = _atomic_data(ethanol, neighbor_list=batch.neighbor_list)
    result = wrapper(data)
    assert set(result) == {'energy', 'forces'}
    _assert_matches_calculator(result, [ethanol], calculator)


def test_cutoff_and_padding(wrapper):
    atoms = _silicon(cubic=False)
    batch = _batch([atoms])
    config = wrapper.model_config.neighbor_config
    compute_neighbors(batch, config=config)
    near_count = batch.neighbor_list.shape[0]
    with wrapper.narrowed_outputs(OUTPUTS):
        reference = wrapper(batch)
        compute_neighbors(batch, cutoff=config.cutoff + 1.0, format=config.format)
        assert batch.neighbor_list.shape[0] > near_count
        padding = torch.tensor([[-1, 0], [0, len(atoms)]], dtype=torch.int32)
        data = _atomic_data(
            atoms,
            neighbor_list=torch.cat((batch.neighbor_list, padding)),
            neighbor_list_shifts=torch.cat((
                batch.neighbor_list_shifts, torch.zeros((2, 3), dtype=torch.int32),
            )),
        )
        result = wrapper(data)
    for name in OUTPUTS:
        torch.testing.assert_close(result[name], reference[name], atol=1e-6, rtol=0)


def test_isolated_atom(wrapper):
    atoms = Atoms('Si', positions=[(0.0, 0.0, 0.0)])
    batch = _batch([atoms])
    compute_neighbors(batch, config=wrapper.model_config.neighbor_config)
    result = wrapper(batch)
    assert torch.isfinite(result['energy']).all()
    torch.testing.assert_close(result['forces'], torch.zeros((1, 3)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_nve_energy_drift():
    atoms = _silicon(cubic=True)
    masses = torch.tensor(atoms.get_masses(), dtype=torch.float32)
    generator = torch.Generator().manual_seed(40)
    velocities = torch.randn((len(atoms), 3), generator=generator)
    velocities *= (300 * units.kB / masses).sqrt()[:, None]
    velocities -= velocities.mean(dim=0)
    data = _atomic_data(atoms, atomic_masses=masses, velocities=velocities)
    batch = Batch.from_data_list([data], device='cuda')
    model = SevenNetWrapper(MODEL, device='cuda')
    assert any(isinstance(module, RadialTable) for module in model.modules())
    initial_positions = batch.positions.clone()

    drift_monitor = EnergyDriftMonitorHook(
        threshold=1e-3 * len(atoms), metric='absolute', action='raise'
    )
    hooks = [*model.make_neighbor_hooks(), drift_monitor]
    dynamics = NVE(model=model, dt=1.0, n_steps=100, hooks=hooks)
    final = dynamics.run(batch)

    assert torch.isfinite(final.energy).all()
    assert (final.positions - initial_positions).abs().max() > 0.01
