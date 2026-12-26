"""Old 'modal' names are read from files of earlier versions, but not accepted."""

import argparse
import pickle
import warnings

import numpy as np
import pytest
import torch
from ase.build import bulk

import sevenn.util as util
from sevenn.atom_graph_data import AtomGraphData
from sevenn.calculator import SevenNetCalculator
from sevenn.main import (
    sevenn_cp,
    sevenn_get_model,
    sevenn_inference,
    sevenn_preset,
)
from sevenn.parse_input import read_config_yaml
from sevenn.scripts.deploy import deploy, deploy_parallel
from sevenn.scripts.inference import inference
from sevenn.train.dataload import unlabeled_atoms_to_graph
from sevenn.train.dataset import AtomGraphDataset

# SevenNet-MF-0 was written with the old names
mf_0_path = util.pretrained_name_to_path('7net-mf-0')

NEW_NAMES = {
    'use_modality': 'use_task',
    'default_modal': 'default_task',
    'modal_list': 'task_list',
    '_number_of_modalities': '_number_of_tasks',
    '_modal_map': '_task_map',
    'use_modal_node_embedding': 'use_task_node_embedding',
    'use_modal_self_inter_intro': 'use_task_self_inter_intro',
    'use_modal_self_inter_outro': 'use_task_self_inter_outro',
    'use_modal_output_block': 'use_task_output_block',
    'use_modal_wise_shift': 'use_task_wise_shift',
    'use_modal_wise_scale': 'use_task_wise_scale',
    'use_statistic_values_for_cp_modal_only': (
        'use_statistic_values_for_cp_task_only'
    ),
    'data_modality': 'data_task',
    'modal': 'task',
    'L2_modal': 'L2_task',
    'Modal_cos': 'Task_cos',
}


def _new_key_checkpoint(path, tmp_path):
    cp = torch.load(path, weights_only=False, map_location='cpu')
    config = {}
    for key, value in cp['config'].items():
        base = key[:-3] if key.endswith('_cp') else key
        new = NEW_NAMES.get(base, base)
        config[new + ('_cp' if key.endswith('_cp') else '')] = value
    config['continue'] = {
        NEW_NAMES.get(k, k): v for k, v in config['continue'].items()
    }
    cp['config'] = config
    new_path = tmp_path / 'new_keys.pth'
    torch.save(cp, new_path)
    return str(new_path)


def _canonical(obj):
    if isinstance(obj, dict):
        return sorted(((k, _canonical(v)) for k, v in obj.items()), key=str)
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    return obj.tolist() if isinstance(obj, (torch.Tensor, np.ndarray)) else obj


def _has_modal(obj):
    if isinstance(obj, dict):
        return any('modal' in str(k) or _has_modal(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_has_modal(v) for v in obj)
    return isinstance(obj, str) and 'modal' in obj


@pytest.mark.parametrize(
    'text, new',
    [
        ('model: {use_modal_output_block: true}', 'use_task_output_block'),
        ('train: {use_modality: true}', 'use_task'),
        ('train: {continue: {use_statistic_values_for_cp_modal_only: true}}',
         'use_statistic_values_for_cp_task_only'),
        ('train: {regularization_param: {modal: {}}}', 'task'),
        ('train: {error_record: [[L2_modal, Loss]]}', 'L2_task'),
        ('train: {best_metric: Modal_cos}', 'Task_cos'),
        ('data: {default_modal: PBE}', 'default_task'),
        ('data: {load_trainset_path: [{data_modality: PBE}]}', 'data_task'),
    ],
)
def test_old_yaml_keys(tmp_path, text, new):
    path = tmp_path / 'input.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match=f"renamed to 'task'.*: '{new}'"):
        read_config_yaml(str(path))


@pytest.mark.parametrize(
    'text, message',
    [
        ('foo: 3', 'Unexpected input foo'),
        ('train: {error_record: [[]]}', 'error_record'),
        ('train: {error_record: [[[L2_modal], Loss]]}', 'error_record'),
    ],
)
def test_malformed_yaml(tmp_path, text, message):
    path = tmp_path / 'input.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_config_yaml(str(path))


def test_old_checkpoint_keys(tmp_path):
    new_path = _new_key_checkpoint(mf_0_path, tmp_path)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*modal')
        old_cp = util.load_checkpoint(mf_0_path)
        old_config = old_cp.config
        new_cp = util.load_checkpoint(new_path)
        new_config = new_cp.config
    assert not _has_modal(old_config)
    assert old_config['_task_map'] == {'R2SCAN': 0, 'PBE': 1}
    assert _canonical(old_config) == _canonical(new_config)

    old_state = old_cp.build_model().state_dict()
    new_state = new_cp.build_model().state_dict()
    assert old_state.keys() == new_state.keys()
    assert all(torch.equal(old_state[k], new_state[k]) for k in old_state)


def test_old_pickled_checkpoint():  # as in an ML-IAP potential
    cp = util.load_checkpoint(mf_0_path)
    new_config = cp.config
    cp._config = torch.load(mf_0_path, weights_only=False, map_location='cpu')[
        'config'
    ]
    config = pickle.loads(pickle.dumps(cp)).config
    assert not _has_modal(config)
    assert config['_task_map'] == new_config['_task_map']


def test_old_muon_state(tmp_path):
    cp = torch.load(mf_0_path, weights_only=False, map_location='cpu')
    step = torch.tensor(3.0)
    cp['optimizer_state_dict'] = {
        'state': {0: {'modal_exp_avg': step, 'modal_step': 3, 'exp_avg': step}},
        'param_groups': [],
    }
    path = tmp_path / 'muon.pth'
    torch.save(cp, path)
    state = util.load_checkpoint(str(path)).optimizer_state_dict['state'][0]
    assert sorted(state) == ['exp_avg', 'task_exp_avg', 'task_step']


@pytest.mark.parametrize(
    'command, args, new',
    [
        (sevenn_get_model, ['cp', '--modal', 'PBE'], '--task'),
        (sevenn_inference, ['cp', 'xyz', '--modal', 'PBE'], '--task'),
        (sevenn_cp, ['cp', '--append_modal_yaml', 'a'], '--append_task_yaml'),
        (sevenn_cp, ['cp', '--original_modal_name', 'a'], '--original_task_name'),
        (sevenn_cp, ['cp', '--get_yaml', 'continue_modal'], 'continue_task'),
        (sevenn_preset, ['multi_modal'], 'multi_task'),
    ],
)
def test_old_options(command, args, new, capsys):
    parser = argparse.ArgumentParser(usage='')
    command.add_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(args)
    assert new in capsys.readouterr().err


@pytest.mark.parametrize(
    'function', [SevenNetCalculator, inference, deploy, deploy_parallel]
)
def test_modal_keyword(function):
    args = (mf_0_path, 'unused', 'unused')[: 3 if function is inference else 2]
    with pytest.raises(TypeError, match='modal'):
        function(*args, modal='PBE')


def test_modal_attribute():
    calc = SevenNetCalculator(mf_0_path, device='cpu', task='PBE')
    with pytest.raises(AttributeError, match="renamed to 'task'"):
        calc.modal = 'R2SCAN'


def test_old_sevenn_data(tmp_path):
    graph = unlabeled_atoms_to_graph(bulk('NaCl', 'rocksalt', a=5.63), 4.0)
    graph = AtomGraphData.from_numpy_dict(graph)
    graph['data_modality'] = 'pbe'
    path = tmp_path / 'old.sevenn_data'
    torch.save(AtomGraphDataset({'label': [graph]}, 4.0), path)

    dataset = torch.load(path, weights_only=False)
    assert dataset.get_tasks() == ['pbe']
    assert 'data_modality' not in dataset.to_list()[0]
