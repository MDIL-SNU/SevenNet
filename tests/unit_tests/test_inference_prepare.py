import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _mliap_fixture import (
    assert_efs,
    atoms_with_ghosts,
    evaluate,
    save_checkpoint,
)

from sevenn.calculator import SevenNetCalculator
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
from sevenn.nn.radial_table import RadialTable

_MLIAP_VARIABLES = (
    'SEVENN_MLIAP_FUSED', 'SEVENN_MLIAP_RADIAL_TABLE', 'SEVENN_MLIAP_CUDA_GRAPH',
    'SEVENN_MLIAP_FUSED_KNOTS', 'SEVENN_MLIAP_FUSED_FIRST',
)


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
