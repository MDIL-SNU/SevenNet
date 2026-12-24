import math
from typing import Any, Dict, List

import torch
import torch.nn as nn
from e3nn.o3 import Irreps, Linear

import sevenn._const as CONST
import sevenn._keys as KEY
from sevenn.model_build import build_E3_equivariant_model

task_module_dict = CONST.IMPLEMENTED_TASK_MODULE_DICT


def _get_scalar_index(irreps: Irreps) -> List[int]:
    scalar_indices = []
    for idx, (_, (l, p)) in enumerate(irreps):  # noqa
        if (
            l == 0 and p == 1
        ):  # get index of parameter for scalar (0e), which is used for task
            scalar_indices.append(idx)

    return scalar_indices


def _linear_with_weight(
    irreps_in: Irreps, irreps_out: Irreps, weight: torch.Tensor
) -> Linear:
    linear = Linear(irreps_in, irreps_out)
    linear.weight = nn.Parameter(weight)
    return linear


def _erase_linear_task_params(
    model_state_dct: Dict[str, torch.Tensor],
    erase_task_indices: List[int],
    key: str,
    irreps_in: Irreps,
    irreps_out: Irreps,
) -> torch.Tensor:
    orig_input_dim = irreps_in.count('0e')
    new_input_dim = orig_input_dim - len(erase_task_indices)

    orig_weight = model_state_dct[key + '.linear.weight']
    scalar_idx = _get_scalar_index(irreps_in)
    linear = _linear_with_weight(irreps_in, irreps_out, orig_weight)

    new_weight_list = []
    for _, instruction, weight in linear.weight_views(yield_instruction=True):
        if instruction.i_in == len(irreps_in) - 1:
            continue
        new_weight = weight.flatten()
        if instruction.i_in in scalar_idx:
            new_weight = new_weight * math.sqrt(new_input_dim / orig_input_dim)
        new_weight_list.append(new_weight)

    return torch.cat(new_weight_list)


def _get_bias_or_zeros(
    model_state_dct: Dict[str, torch.Tensor],
    key: str,
    output_dim: int,
) -> torch.Tensor:
    orig_bias = model_state_dct.get(key + '.linear.bias')
    if orig_bias is not None and orig_bias.numel() != 0:
        return orig_bias
    orig_weight = model_state_dct[key + '.linear.weight']
    return torch.zeros(
        output_dim, dtype=orig_weight.dtype, device=orig_weight.device
    )


def _get_task_weight_as_bias(
    model_state_dct: Dict[str, torch.Tensor],
    key: str,
    ref_index: int,
    irreps_in: Irreps,
    irreps_out: Irreps,
) -> torch.Tensor:
    assert ref_index != -1
    input_dim = irreps_in.count('0e')
    output_dim = irreps_out.count('0e')
    orig_weight = model_state_dct[key + '.linear.weight']
    orig_bias = _get_bias_or_zeros(model_state_dct, key, output_dim)

    linear = _linear_with_weight(irreps_in, irreps_out, orig_weight)
    task_weight = list(linear.weight_views())[-1]

    new_bias = orig_bias + task_weight[ref_index] / math.sqrt(input_dim)

    return new_bias


def _append_task_weight(
    model_state_dct: Dict[str, torch.Tensor],  # state dict to be targeted
    key: str,  # linear weight modune name
    irreps_in: Irreps,  # irreps_in before task append
    irreps_out: Irreps,
    append_number: int,
) -> torch.Tensor:
    # This works for normalization = `element`, default in SEVENNet.
    # (normalization = `path` is curruently deprecated in SEVENNet.)
    input_dim = irreps_in.count('0e')
    output_dim = irreps_out.count('0e')
    new_input_dim = input_dim + append_number
    orig_weight = model_state_dct[key + '.linear.weight']
    scalar_idx = _get_scalar_index(irreps_in)
    linear = _linear_with_weight(irreps_in, irreps_out, orig_weight)
    linear_weight_list = list(linear.weight_views())

    new_weight_list = []

    # TODO: combine following as function with _erase_linear_task_params

    for idx, l_p_weight in enumerate(linear_weight_list):
        new_weight = torch.reshape(l_p_weight, (1, -1)).squeeze()
        if idx in scalar_idx:
            new_weight = new_weight * math.sqrt(new_input_dim / input_dim)

        new_weight_list.append(new_weight)

    flattened_weight_list = []
    for l_p_weight in new_weight_list:
        flattened_weight_list.append(
            torch.reshape(l_p_weight, (1, -1)).squeeze()
        )
    flattened_weight = torch.cat(flattened_weight_list)

    append_weight = torch.cat([
        flattened_weight,
        torch.zeros(append_number * output_dim, dtype=flattened_weight.dtype),
    ])  # zeros: starting from common model

    return append_weight


def get_single_task_model_dct(
    model_state_dct: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    ref_task: str,
    from_processing_cp: bool = False,
    is_deploy: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Convert multitask model state dictionary to single task model.
    Task is selected by `ref_task`
    Learned linear biases are retained when task weights are folded away.
    Task-specific shifts and scales are selected independently.

    `model_state_dct`: model state dictionary from multitask checkpoint file
    `config`: dictionary containing configuration of the checkpoint model
    `ref_task`: task that are going to be converted
    `from_processing_cp`: if True, use task_map of the checkpoint file
    `is_deploy`: if True, model is build with single-task shift and scale
    """
    if (
        not from_processing_cp and not config[KEY.USE_TASK]
    ):  # model is already single task
        return model_state_dct

    config[KEY.USE_BIAS_IN_LINEAR] = True
    config['_deploy'] = is_deploy

    model = build_E3_equivariant_model(config)
    del config['_deploy']
    key_add = '_cp' if from_processing_cp else ''
    task_type_dict = config[KEY.TASK_MAP + key_add]
    erase_task_indices = range(len(task_type_dict.keys()))  # starts with 0

    if ref_task != 'common':
        try:
            ref_task_index = task_type_dict[ref_task]
        except:
            raise KeyError(
                f'{ref_task} not in task type. Use one of'
                f' {task_type_dict.keys()}.'
            )

    for module_key in model._modules.keys():
        for (
            use_task_module_key,
            task_module_name,
        ) in task_module_dict.items():
            irreps_out = Irreps(model.get_irreps_in(module_key, 'irreps_out'))
            # TODO: directly using "irreps_in" might not be compatible
            # when changing `nn/linear.py`
            output_dim = irreps_out.count('0e')
            if (
                config[use_task_module_key]
                and task_module_name in module_key
            ):  # this module is used for giving task

                irreps_in = Irreps(
                    model.get_irreps_in(module_key, 'irreps_in')
                )

                new_bias = (
                    _get_bias_or_zeros(model_state_dct, module_key, output_dim)
                    if ref_task == 'common'
                    else _get_task_weight_as_bias(
                        model_state_dct,
                        module_key,
                        ref_task_index,
                        irreps_in,  # type: ignore
                        irreps_out,  # type: ignore
                    )
                )
                erased_task_weight = _erase_linear_task_params(
                    model_state_dct,
                    erase_task_indices,
                    module_key,
                    irreps_in,  # type: ignore
                    irreps_out,  # type: ignore
                )

                model_state_dct[module_key + '.linear.weight'] = (
                    erased_task_weight
                )
                model_state_dct[module_key + '.linear.bias'] = new_bias
            elif task_module_name in module_key:
                model_state_dct[module_key + '.linear.bias'] = (
                    _get_bias_or_zeros(model_state_dct, module_key, output_dim)
                )

    final_block_key = 'reduce_hidden_to_energy'
    model_state_dct[final_block_key + '.linear.bias'] = _get_bias_or_zeros(
        model_state_dct, final_block_key, 1
    )

    if config[KEY.USE_TASK_WISE_SHIFT] or config[KEY.USE_TASK_WISE_SCALE]:
        rescaler_names = []
        if config[KEY.USE_TASK_WISE_SHIFT]:
            rescaler_names.append('shift')
        if config[KEY.USE_TASK_WISE_SCALE]:
            rescaler_names.append('scale')
        config[KEY.USE_TASK_WISE_SHIFT] = False
        config[KEY.USE_TASK_WISE_SCALE] = False
        for rescaler_name in rescaler_names:
            rescaler_key = 'rescale_atomic_energy.' + rescaler_name
            rescaler = model_state_dct[rescaler_key][ref_task_index]
            model_state_dct.update({rescaler_key: rescaler})
            config.update({rescaler_name: rescaler})

    config[KEY.USE_TASK] = False
    config.pop(KEY.TASK_MAP, None)
    config.pop(KEY.NUM_TASKS, None)

    return model_state_dct


def append_task_to_model_dct(
    model_state_dct: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    orig_num_task: int,
    append_task_length: int,
) -> Dict[str, torch.Tensor]:
    """
    Append task-wise parameters to the original linear layers.
    This enables expanding task to single/multi task model checkpoint.

    `model_state_dct`: model state dictionary from multitask checkpoint file
    `config`: dictionary containing configuration of the checkpoint model
            + task appended
    `orig_num_task`: Number of task used in original checkpoint
    `append_task_length`: Number of task to be appended in new checkpoint.
    """
    config_num_task = config[KEY.NUM_TASKS]
    config.update({KEY.NUM_TASKS: orig_num_task, KEY.USE_TASK: True})

    model = build_E3_equivariant_model(config)

    for module_key in model._modules.keys():
        for (
            use_task_module_key,
            task_module_name,
        ) in task_module_dict.items():
            if (
                config[use_task_module_key]
                and task_module_name in module_key
            ):  # this module is used for giving task
                irreps_in = model.get_irreps_in(
                    module_key, 'irreps_in'
                )
                # TODO: directly using "irreps_in" might not be compatible
                # when changing `nn/linear.py`
                irreps_out = model.get_irreps_in(module_key, 'irreps_out')
                irreps_in, irreps_out = Irreps(irreps_in), Irreps(irreps_out)

                append_weight = _append_task_weight(
                    model_state_dct,
                    module_key,
                    irreps_in,  # type: ignore
                    irreps_out,  # type: ignore
                    append_task_length,
                )
                model_state_dct[module_key + '.linear.weight'] = append_weight
    config[KEY.NUM_TASKS] = config_num_task

    return model_state_dct
