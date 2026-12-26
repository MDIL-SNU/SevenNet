"""
Debt
keep old pre-trained checkpoints unchanged.
"""

import argparse
import copy

import torch

import sevenn._keys as KEY

# names before the multi-fidelity channel 'modal' was renamed to 'task'
_OLD_TASK_NAMES = {
    'use_modality': KEY.USE_TASK,
    'default_modal': KEY.DEFAULT_TASK,
    'modal_list': KEY.TASK_LIST,
    '_number_of_modalities': KEY.NUM_TASKS,
    '_modal_map': KEY.TASK_MAP,
    'use_modality_cp': KEY.USE_TASK + '_cp',
    '_number_of_modalities_cp': KEY.NUM_TASKS + '_cp',
    '_modal_map_cp': KEY.TASK_MAP + '_cp',
    'use_modal_node_embedding': KEY.USE_TASK_NODE_EMBEDDING,
    'use_modal_self_inter_intro': KEY.USE_TASK_SELF_INTER_INTRO,
    'use_modal_self_inter_outro': KEY.USE_TASK_SELF_INTER_OUTRO,
    'use_modal_output_block': KEY.USE_TASK_OUTPUT_BLOCK,
    'use_modal_wise_shift': KEY.USE_TASK_WISE_SHIFT,
    'use_modal_wise_scale': KEY.USE_TASK_WISE_SCALE,
    'use_statistic_values_for_cp_modal_only': (
        KEY.USE_STATISTIC_VALUES_FOR_CP_TASK_ONLY
    ),
    'data_modality': KEY.DATA_TASK,
    'modal': 'task',  # regularization_param
    'L2_modal': 'L2_task',
    'Modal_cos': 'Task_cos',
}


def rename_modal_config(config):
    """Rename the old names in a config in place and return them as {old: new}."""
    if not isinstance(config, dict):  # rejected by the input parser
        return {}
    sections = [config, config.get(KEY.CONTINUE), config.get(KEY.REG_PARAM)]
    for key, value in config.items():
        if str(key).startswith('load_') and isinstance(value, list):
            sections.extend(value)

    renamed = {}
    for section in sections:
        for old in list(section) if isinstance(section, dict) else []:
            if old in _OLD_TASK_NAMES:
                renamed[old] = _OLD_TASK_NAMES[old]
                section[renamed[old]] = section.pop(old)

    records = config.get(KEY.ERROR_RECORD)
    for old in ('L2_modal', 'Modal_cos'):
        for record in records if isinstance(records, list) else []:
            if isinstance(record, list) and record[:1] == [old]:
                record[0] = renamed[old] = _OLD_TASK_NAMES[old]
        if str(config.get(KEY.BEST_METRIC)).startswith(old):
            new = renamed[old] = _OLD_TASK_NAMES[old]
            config[KEY.BEST_METRIC] = config[KEY.BEST_METRIC].replace(old, new)
    return renamed


def rename_modal_optimizer_state(optimizer_state_dict):
    """Muon state of a task block: 'modal_exp_avg' -> 'task_exp_avg', ..."""
    for state in (optimizer_state_dict or {}).get('state', {}).values():
        for old in [k for k in state if k.startswith('modal_')]:
            state['task' + old[len('modal'):]] = state.pop(old)
    return optimizer_state_dict


def reject_modal(kwargs):
    if 'modal' in kwargs:
        raise TypeError("keyword 'modal' is renamed to 'task'")


def _raise_modal(*_):
    raise AttributeError("'modal' is renamed to 'task', which is set at creation")


modal_attribute = property(_raise_modal, _raise_modal)


def renamed_to(new):
    """argparse type of an old option: exit with its new name."""

    def reject(_):
        raise argparse.ArgumentTypeError(f'renamed to {new}')

    return reject


def version_tuple(v1):
    v1 = tuple(map(int, v1.split('.')))
    return v1


def patch_old_config(config):
    rename_modal_config(config)
    version = config.get('version', None)
    if not version:
        raise ValueError('No version found in config')

    major, minor, _ = version.split('.')[:3]
    major, minor = int(major), int(minor)

    if major == 0 and minor <= 9:
        if config[KEY.CUTOFF_FUNCTION][KEY.CUTOFF_FUNCTION_NAME] == 'XPLOR':
            config[KEY.CUTOFF_FUNCTION].pop('poly_cut_p_value', None)
        if KEY.TRAIN_DENOMINTAOR not in config:
            config[KEY.TRAIN_DENOMINTAOR] = config.pop('train_avg_num_neigh', False)
        _opt = config.pop('optimize_by_reduce', None)
        if _opt is False:
            raise ValueError(
                'This checkpoint(optimize_by_reduce: False) is no longer supported'
            )
        if KEY.CONV_DENOMINATOR not in config:
            config[KEY.CONV_DENOMINATOR] = 0.0
        if KEY._NORMALIZE_SPH not in config:
            config[KEY._NORMALIZE_SPH] = False

    return config


def map_old_model(old_model_state_dict):
    """
    For compatibility with old namings (before 'correct' branch merged 2404XX)
    Map old model's module names to new model's module names
    """
    _old_module_name_mapping = {
        'EdgeEmbedding': 'edge_embedding',
        'reducing nn input to hidden': 'reduce_input_to_hidden',
        'reducing nn hidden to energy': 'reduce_hidden_to_energy',
        'rescale atomic energy': 'rescale_atomic_energy',
    }
    for i in range(10):
        _old_module_name_mapping[f'{i} self connection intro'] = (
            f'{i}_self_connection_intro'
        )
        _old_module_name_mapping[f'{i} convolution'] = f'{i}_convolution'
        _old_module_name_mapping[f'{i} self interaction 2'] = (
            f'{i}_self_interaction_2'
        )
        _old_module_name_mapping[f'{i} equivariant gate'] = f'{i}_equivariant_gate'

    new_model_state_dict = {}
    for k, v in old_model_state_dict.items():
        key_name = k.split('.')[0]
        follower = '.'.join(k.split('.')[1:])
        if 'denumerator' in follower:
            follower = follower.replace('denumerator', 'denominator')
        if key_name in _old_module_name_mapping:
            new_key_name = _old_module_name_mapping[key_name] + '.' + follower
            new_model_state_dict[new_key_name] = v
        else:
            new_model_state_dict[k] = v
    return new_model_state_dict


def sort_old_convolution(model_now, state_dict):
    from e3nn.o3 import wigner_3j

    """
    Reason1: we have to sort instructions of convolution to be compatible with
    cuEquivariance. (therefore, sort weight)
    Reason2: some of old convolution module's w3j coeff has flipped sign. This also
    has to be fixed to be compatible with cuEquivarinace.
    """

    def patch(stct):
        inst_old = copy.copy(conv._instructions_before_sort)
        inst_old = [(inst[0], inst[1], inst[2]) for inst in inst_old]
        del conv._instructions_before_sort

        conv_args = conv.convolution_kwargs
        irreps_in1 = conv_args['irreps_in1']
        irreps_in2 = conv_args['irreps_in2']
        irreps_out = conv_args.get('irreps_out', conv_args.get('filter_irreps_out'))

        inst_sorted = sorted(inst_old, key=lambda x: x[2])

        inst_sorted = [
            # in1, in2, out, weights
            (inst[0], inst[1], inst[2], irreps_in1[inst[0]].mul)
            for inst in inst_sorted
        ]

        n = len(weight_nn.hs) - 2
        ww_key = f'{conv_key}.weight_nn.layer{n}.weight'
        ww = stct[ww_key]
        ww_sorted = [None] * len(inst_old)

        _prev_idx = 0
        for ist_src in inst_old:
            for j, ist_dst in enumerate(inst_sorted):
                if not all(ist_src[ii] == ist_dst[ii] for ii in range(3)):
                    continue

                numel = ist_dst[3]  # weight num
                ww_src = ww[:, _prev_idx : _prev_idx + numel]
                l1, l2, l3 = (
                    irreps_in1[ist_src[0]].ir.l,
                    irreps_in2[ist_src[1]].ir.l,
                    irreps_out[ist_src[2]].ir.l,
                )
                if l1 > 0 and l2 > 0 and l3 > 0:
                    w3j_key = f'_w3j_{l1}_{l2}_{l3}'
                    conv_w3j_key = (
                        f'{conv_key}.convolution._compiled_main_left_right.{w3j_key}'
                    )
                    w3j_old = stct[conv_w3j_key]
                    w3j_now = wigner_3j(l1, l2, l3)
                    if not torch.allclose(w3j_old.to(w3j_now.device), w3j_now):
                        assert torch.allclose(
                            w3j_old.to(w3j_now.device), -1 * w3j_now
                        )
                        ww_src = -1 * ww_src
                        stct[conv_w3j_key] *= -1  # stct updated
                _prev_idx += numel
                ww_sorted[j] = ww_src
        ww_sorted = torch.cat(ww_sorted, dim=1)  # type: ignore
        stct[ww_key] = ww_sorted.clone()  # stct updated

    conv_dicts = {}
    for k, v in state_dict.items():
        key_name = k.split('.')[0]
        if key_name.split('_')[1] == 'convolution':
            if key_name not in conv_dicts:
                conv_dicts[key_name] = {}
            conv_dicts[key_name].update({k: v})

    new_state_dict = {}
    new_state_dict.update(state_dict)
    for conv_key, conv_state_dict in conv_dicts.items():
        conv = model_now._modules[conv_key]
        weight_nn = conv.weight_nn
        patch(conv_state_dict)
        new_state_dict.update(conv_state_dict)

    return new_state_dict


def patch_state_dict_if_old(state_dict, config_cp, now_model):
    version = config_cp.get('version', None)
    if not version:
        raise ValueError('No version found in config')
    vs = version.split('.')
    vsuffix = ''
    if len(vs) == 4:
        vsuffix = vs[-1]
        vs = version_tuple('.'.join(vs[:3]))
    else:
        vs = version_tuple('.'.join(vs))

    if vs < version_tuple('0.10.0'):
        state_dict = map_old_model(state_dict)

    # TODO: change version criteria before release!!!
    #       it causes problem if model is sorted but this function is called
    #       ... more robust way? idk
    if vs < version_tuple('0.11.0') or (
        vs == version_tuple('0.11.0') and vsuffix == 'dev0'
    ):
        state_dict = sort_old_convolution(now_model, state_dict)
    return state_dict
