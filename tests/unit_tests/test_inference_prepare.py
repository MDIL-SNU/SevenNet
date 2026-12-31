import argparse
import copy
import pickle
import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from _mliap_fixture import (
    TASK,
    FakeLmpData,
    assert_efs,
    atoms_with_ghosts,
    evaluate,
    moved,
    reference,
    save_checkpoint,
)

from sevenn.calculator import SevenNetCalculator
from sevenn.main import sevenn_get_model
from sevenn.nn import _lunaeq_compat, lunatp_helper
from sevenn.nn._mliap_ghost_folding import GhostFolding, is_single_rank
from sevenn.nn.inference_prepare import InferenceOptions, prepare_inference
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


def _is_wrapper(module):
    return type(module).__name__.startswith('MLIAPWrapped')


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
        task='mpa', use_cuda_graph=None, use_radial_table=None, use_fused=None,
        radial_knots=1024, radial_r_min=0.2, use_ghost_folding=False,
    )
    options = InferenceOptions.from_mliap(saved)
    assert options == InferenceOptions(
        enable_lunatp=True, task='mpa', radial_knots=1024, radial_r_min=0.2,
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
        SimpleNamespace(use_cueq=True, use_flash=False, task=None)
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


def test_task_is_fixed(tmp_path, ranks):
    path = save_checkpoint(tmp_path / 'cp.pth', task=True)
    calc = SevenNetCalculator(str(path), device='cpu', task=TASK)
    with pytest.raises(AttributeError):
        calc.task = 'pbe'
    assert calc.task == TASK

    ranks(1)
    potential = _wrapper(path, task='pbe')
    potential.task = TASK
    atoms = atoms_with_ghosts()
    lmp = FakeLmpData(atoms)
    potential.compute_forces(lmp)
    assert_efs(lmp.efs(atoms), evaluate(calc, atoms))
    with pytest.raises(AttributeError, match='task is fixed'):
        potential.task = 'pbe'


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
        assert_efs(evaluate(other, atoms), expected)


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


def test_cpu_model_builds_no_cuda_kernels(tmp_path, monkeypatch):
    precompile = Mock()
    monkeypatch.setattr(lunatp_helper, '_LUNATP_AVAILABLE', True)
    monkeypatch.setattr(lunatp_helper, 'precompile_modules', precompile)
    prepare_inference(str(save_checkpoint(tmp_path / 'cp.pth')), device='cpu')
    assert not precompile.called


def test_deploy_survives_a_failed_build(tmp_path, ranks, monkeypatch):
    potential = _wrapper(save_checkpoint(tmp_path / 'cp.pth'))
    monkeypatch.setattr(potential, '_prepare', Mock(side_effect=RuntimeError('no')))
    with pytest.warns(UserWarning, match='precompile failed'):
        potential.precompile()


def test_deploy_checks_species_widths_first(tmp_path, monkeypatch):
    path, output = save_checkpoint(tmp_path / 'cp.pth'), tmp_path / 'out.pt'
    prepared = prepare_inference(str(path), device='cpu')
    wrapper = type(_wrapper(path))
    monkeypatch.setattr(wrapper, '_prepare', lambda *args: (prepared,))
    monkeypatch.setattr(lunatp_helper, 'is_lunatp_available', lambda: True)
    parser = argparse.ArgumentParser()
    sevenn_get_model.add_args(parser)
    with pytest.raises(ValueError, match='species widths'):
        sevenn_get_model.run(parser.parse_args([
            str(path), '--use_mliap', '--enable_lunatp', '--species_widths', '99',
            '--output_prefix', str(output),
        ]))
    assert not output.exists()


def test_unsupported_lunatp_warns_only_on_request(tmp_path, monkeypatch):
    _lunaeq_compat.check_version('0.3.0+cu128')
    with pytest.raises(ImportError, match='supports only') as error:
        _lunaeq_compat.check_version('0.4.0')
    monkeypatch.setattr(lunatp_helper, '_LUNATP_AVAILABLE', False)
    monkeypatch.setattr(lunatp_helper, '_UNAVAILABLE', str(error.value))
    path = str(save_checkpoint(tmp_path / 'cp.pth'))
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='LunaTP is disabled')
        SevenNetCalculator(path, device='cpu')
    with pytest.warns(UserWarning, match='LunaTP is disabled'):
        with pytest.raises(ImportError):
            SevenNetCalculator(path, device='cpu', enable_lunatp=True)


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
    assert not any(_is_wrapper(module) for module in model.model.children())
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
    assert not any(_is_wrapper(m) for m in old.model.children())


@pytest.mark.skipif(not is_lunatp_available(), reason='needs CUDA and LunaTP')
@pytest.mark.parametrize('fused', [None, False])
def test_prepare_calls_no_kernel(tmp_path, monkeypatch, fused):
    cache = tmp_path / 'cache'
    monkeypatch.setenv('LUNAEQ_CACHE_DIR', str(cache))
    monkeypatch.setenv('SEVENNET_LUNATP_PRECOMPILE_WORKERS', '0')
    path = save_checkpoint(tmp_path / 'cp.pth', task=True, use_bias_in_linear=True)
    prepared = prepare_inference(
        str(path),
        InferenceOptions(enable_lunatp=True, task=TASK, fused=fused),
        'cuda',
    )
    assert bool(prepared.fused) == (fused is None)
    assert not list(cache.rglob('*.so'))


@pytest.mark.skipif(not is_lunatp_available(), reason='needs CUDA and LunaTP')
def test_mliap_precompile_covers_a_run(tmp_path, ranks, monkeypatch):
    from sevenn.nn import kernels

    monkeypatch.setenv('SEVENNET_LUNATP_PRECOMPILE_WORKERS', '2')
    path = save_checkpoint(tmp_path / 'cp.pth')
    atoms = atoms_with_ghosts()
    three_species = atoms[atoms.numbers != 1]

    ranks(1)
    options = {'use_lunatp': True, 'use_cuda_graph': True}
    with kernels.collect(defer=False) as built:
        _wrapper(path, **options).precompile(species_widths=(3, 4))
    assert not built.missing()
    assert 'sevenn_mliap_prep' in {plan.spec.name for plan in built}

    for count in (1, 2):
        ranks(count)
        model = _wrapper(path, **options)
        with kernels.collect(defer=False) as used:
            for structure in (three_species, moved(three_species, 2), atoms):
                if count > 1:
                    structure = structure.copy()
                    structure.pbc = False
                lmp = _fake_data(structure, 'cuda')
                lmp.reverse_exchange = lambda send, recv, width: recv.copy_(send)
                model.compute_forces(lmp)
        assert (model.graph is not None) == (count == 1)
        assert len(used) > 10
        missed = sorted(
            plan.spec.name for plan in used
            if plan.digest not in {item.digest for item in built}
        )
        assert not missed, f'kernels requested by the run only: {missed}'
