import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _mliap_fixture import (
    FakeLmpData,
    assert_efs,
    atoms_with_ghosts,
    evaluate,
    moved,
    reference,
    save_checkpoint,
)

from sevenn.calculator import SevenNetCalculator
from sevenn.nn._mliap_ghost_folding import GhostFolding, is_single_rank
from sevenn.nn.inference_prepare import (
    InferenceOptions,
    RadialStrategy,
    get_module,
    prepare_inference,
    radial_strategies,
    register_radial_strategy,
    set_module,
    unregister_radial_strategy,
)
from sevenn.nn.lunatp_helper import is_lunatp_available
from sevenn.nn.radial_table import RadialTable

_RANK_VARIABLES = (
    'OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'MV2_COMM_WORLD_SIZE',
    'PMIX_UNIV_SIZE', 'SLURM_STEP_NUM_TASKS',
)
_MLIAP_VARIABLES = (
    'SEVENN_MLIAP_FUSED', 'SEVENN_MLIAP_RADIAL_TABLE', 'SEVENN_MLIAP_CUDA_GRAPH',
    'SEVENN_MLIAP_FUSED_KNOTS', 'SEVENN_MLIAP_FUSED_FIRST',
)


@pytest.fixture
def ranks(monkeypatch):
    for name in _RANK_VARIABLES + _MLIAP_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    def set_ranks(count):
        monkeypatch.setenv('OMPI_COMM_WORLD_SIZE', str(count))

    return set_ranks


def _wrapper(path, **options):
    pytest.importorskip('lammps.mliap.mliap_unified_abc')
    from sevenn.mliap import SevenNetMLIAPWrapper

    return SevenNetMLIAPWrapper(str(path), **options)


def _fake_data(atoms, device, **kwargs):
    lmp = FakeLmpData(atoms, **kwargs)
    if device == 'cuda':
        lmp.elems = torch.as_tensor(lmp.elems, device='cuda')
    return lmp


def _module_types(model):
    return {
        name: type(get_module(model, name)).__name__
        for name in model._modules if name != 'force_output'
    }


def test_options_from_ase(monkeypatch):
    for name in ('CUEQ', 'FLASH', 'OEQ', 'LUNATP', 'FUSED'):
        monkeypatch.delenv(f'SEVENNET_ENABLE_{name}', raising=False)
    options = InferenceOptions.from_ase(radial_knots=512, cuda_graph=False)
    assert options == InferenceOptions(radial_knots=512, cuda_graph=False)
    assert options.fused is None and options.radial_table is None

    monkeypatch.setenv('SEVENNET_ENABLE_LUNATP', '1')
    monkeypatch.setenv('SEVENNET_ENABLE_FUSED', '0')
    options = InferenceOptions.from_ase()
    assert options.enable_lunatp and options.fused is False
    assert InferenceOptions.from_ase(fused=True).fused is True


def test_options_from_mliap_attributes(monkeypatch):
    for name in _MLIAP_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    saved = SimpleNamespace(
        use_cueq=False, use_flash=False, use_oeq=False, use_lunatp=True,
        modal='mpa', use_cuda_graph=None, use_radial_table=None, use_fused=None,
        radial_knots=1024, radial_r_min=0.2, use_ghost_folding=False,
    )
    options = InferenceOptions.from_mliap(saved)
    assert options == InferenceOptions(
        enable_lunatp=True, modal='mpa', radial_knots=1024, radial_r_min=0.2,
    )

    monkeypatch.setenv('SEVENN_MLIAP_FUSED', '0')
    monkeypatch.setenv('SEVENN_MLIAP_CUDA_GRAPH', '1')
    monkeypatch.setenv('SEVENN_MLIAP_RADIAL_TABLE', '0')
    monkeypatch.setenv('SEVENN_MLIAP_FUSED_FIRST', '0')
    saved.use_fused, saved.use_cuda_graph = True, False
    options = InferenceOptions.from_mliap(saved)
    assert options.fused is False and options.cuda_graph is True
    assert options.radial_table is False and not options.fused_first_layer


def test_options_from_old_mliap_pickles(monkeypatch):
    for name in _MLIAP_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    plain = InferenceOptions.from_mliap(
        SimpleNamespace(use_cueq=True, use_flash=False, modal=None)
    )
    assert plain.enable_cueq and not plain.enable_lunatp
    assert plain.fused is False and plain.cuda_graph is False
    assert plain.radial_table is False and plain.legacy_table_with_fused
    assert plain.radial_knots is None and plain.radial_r_min == 0.0

    fused = SimpleNamespace(
        use_lunatp=True, use_fused=True, fused_knots=512, fused_r_min=0.2,
    )
    options = InferenceOptions.from_mliap(fused)
    assert options.fused is True and options.legacy_table_with_fused
    assert (options.radial_knots, options.radial_r_min) == (512, 0.2)
    fused.fused_knots = 0
    options = InferenceOptions.from_mliap(fused)
    assert not options.legacy_table_with_fused and options.radial_knots is None
    monkeypatch.setenv('SEVENN_MLIAP_FUSED_KNOTS', '256')
    assert InferenceOptions.from_mliap(fused).radial_knots == 256


def test_calculator_copies_and_pickles(tmp_path):
    path = save_checkpoint(tmp_path / 'cp.pth')
    calc = SevenNetCalculator(str(path), device='cpu')
    atoms = atoms_with_ghosts()
    expected = evaluate(calc, atoms)
    try:
        copies = copy.deepcopy(calc), pickle.loads(pickle.dumps(calc))
    except pickle.PickleError as error:
        if 'ScriptFunction' not in str(error):
            raise
        pytest.skip('this PyTorch cannot copy scripted functions')
    for other in copies:
        assert other.prepared is not calc.prepared
        assert other.prepared.model is other.model
        assert not other.prepared._listeners and calc.prepared._listeners
        assert_efs(evaluate(other, atoms), expected)


class _SpeciesTables(RadialStrategy):
    name = 'test_species_tables'
    species_dependent = True

    def apply(self, context):
        self.model = context.model
        self.modules = context.unclaimed_convolutions()
        context.claimed.update(self.modules)
        self.original = {
            name: get_module(self.model, name) for name in self.modules
        }
        self.species = ()
        self.offered = []
        return True

    def on_species(self, numbers, before_change):
        self.offered.append(numbers)
        species = (
            tuple(sorted(set(self.species) | set(numbers)))
            if self.grow_only else numbers
        )
        if species == self.species:
            return False
        before_change()
        self.species = species
        for name, module in self.original.items():
            set_module(self.model, name, module)
        return True


@pytest.mark.parametrize('grow_only', [True, False])
def test_species_hook(tmp_path, monkeypatch, grow_only):
    monkeypatch.setattr(_SpeciesTables, 'grow_only', grow_only)
    register_radial_strategy(_SpeciesTables, before='table')
    try:
        assert radial_strategies() == ['fused', 'test_species_tables', 'table']
        prepared = prepare_inference(
            str(save_checkpoint(tmp_path / 'cp.pth')), device='cpu'
        )
    finally:
        unregister_radial_strategy(_SpeciesTables.name)
    assert radial_strategies() == ['fused', 'table']
    (strategy,) = prepared.strategies
    assert not any(isinstance(m, RadialTable) for m in prepared.model.modules())
    assert prepared.prune_species and prepared.species_grow_only == grow_only

    events = []
    prepared.add_invalidation_listener(lambda: events.append(strategy.species))
    assert prepared.on_species([17, 11, 17])
    assert events == [()]
    assert strategy.species == (11, 17) and prepared.species == {11, 17}

    assert prepared.on_species(np.array([17])) == (not grow_only)
    assert len(strategy.offered) == (1 if grow_only else 2)
    assert prepared.on_species(torch.tensor([17], dtype=torch.int32)) is False
    assert len(events) == (1 if grow_only else 2)

    assert prepared.on_species(torch.tensor([1, 17]))
    assert strategy.species == ((1, 11, 17) if grow_only else (1, 17))
    assert prepared.species == {1, 11, 17}
    assert prepared.species_mask.nonzero().flatten().tolist() == [1, 11, 17]


def test_single_rank_decision(monkeypatch):
    for name in _RANK_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert is_single_rank()
    monkeypatch.setenv('SLURM_STEP_NUM_TASKS', '1')
    assert is_single_rank()
    monkeypatch.setenv('OMPI_COMM_WORLD_SIZE', '4')
    assert not is_single_rank()
    monkeypatch.setenv('OMPI_COMM_WORLD_SIZE', '1')
    assert is_single_rank()


def test_ghost_folding_transform():
    atoms = atoms_with_ghosts()
    lmp = FakeLmpData(atoms)
    assert lmp.ntotal > lmp.nlocal
    folding = GhostFolding(torch.device('cpu'))
    edge_index = folding.edge_index(lmp)
    owners = np.concatenate((np.arange(lmp.nlocal), lmp.ghost_owner))
    np.testing.assert_array_equal(edge_index[0], lmp.pair_i)
    np.testing.assert_array_equal(edge_index[1], owners[lmp.pair_j])
    assert edge_index.dtype == torch.int64 and int(edge_index.max()) < lmp.nlocal

    with pytest.raises(RuntimeError, match='owned by another rank'):
        folding.edge_index(FakeLmpData(atoms, foreign=True))

    atoms.pbc = False
    lmp = SimpleNamespace(**vars(FakeLmpData(atoms)))
    edge_index = GhostFolding(torch.device('cpu')).edge_index(lmp)
    np.testing.assert_array_equal(edge_index[1], lmp.pair_j)
    lmp = SimpleNamespace(**vars(FakeLmpData(atoms_with_ghosts())))
    with pytest.raises(RuntimeError, match='KOKKOS'):
        folding.edge_index(lmp)


_DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('replay', [False, True])
def test_single_rank_always_folds(tmp_path, ranks, device, replay):
    from sevenn.nn.inference_prepare import PreparedModel

    ranks(1)
    path = save_checkpoint(tmp_path / 'cp.pth')
    model = _wrapper(path, use_radial_table=False, use_cuda_graph=replay)
    ref = reference(path)
    atoms = atoms_with_ghosts()
    isolated = atoms[:2]
    isolated.set_cell([30.0, 30.0, 30.0])
    isolated.positions[:] = [[5, 5, 5], [25, 25, 25]]
    for structure in (atoms, atoms, isolated, atoms, moved(atoms, 3)):
        lmp = _fake_data(structure, device)
        model.compute_forces(lmp)
        if lmp.npairs:
            assert_efs(lmp.efs(structure), evaluate(ref, structure))
        else:
            np.testing.assert_allclose(
                float(lmp.energy), evaluate(ref, structure)[0], rtol=1e-6
            )

    assert isinstance(model.prepared, PreparedModel)
    assert model.model is model.prepared.model
    assert model.prepared.device.type == device
    assert not any(
        hasattr(module, 'layout_inner') for module in model.model.children()
    )
    assert (model.graph is not None) == (replay and device == 'cuda')
    if model.graph is not None:
        assert model.graph.enabled and model.graph.n_replays > 0


@pytest.mark.parametrize('device', _DEVICES)
def test_single_rank_foreign_ghost_raises(tmp_path, ranks, device):
    ranks(1)
    model = _wrapper(save_checkpoint(tmp_path / 'cp.pth'))
    atoms = atoms_with_ghosts()
    for _ in range(2):
        lmp = _fake_data(atoms, device, foreign=True)
        with pytest.raises(RuntimeError, match='another rank.*Export OMPI_COMM'):
            model.compute_forces(lmp)
        assert lmp.energy is None and not lmp.eatoms.any()


def test_old_pickle_keeps_loading(tmp_path, ranks):
    ranks(1)
    path = save_checkpoint(tmp_path / 'cp.pth')
    model = _wrapper(path)
    for name in (
        'use_oeq', 'use_lunatp', 'use_cuda_graph', 'use_radial_table',
        'use_fused', 'radial_knots', 'radial_r_min',
    ):
        delattr(model, name)
    model.use_ghost_folding = False
    old = pickle.loads(pickle.dumps(model))
    assert type(old).__module__ == 'sevenn.mliap' and old.model is None

    atoms = atoms_with_ghosts()
    lmp = FakeLmpData(atoms)
    old.compute_forces(lmp)
    assert_efs(lmp.efs(atoms), evaluate(reference(path), atoms))
    assert old.graph is None and not old.prepared.options.radial_table
    assert not any(isinstance(m, RadialTable) for m in old.model.modules())
    assert not any(hasattr(m, 'layout_inner') for m in old.model.children())
