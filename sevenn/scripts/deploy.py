import os
import pathlib
from datetime import datetime
from typing import Optional, Union

import e3nn.util.jit
import torch
from ase.data import chemical_symbols

import sevenn._keys as KEY
from sevenn import __version__
from sevenn.model_build import build_E3_equivariant_model
from sevenn.util import load_checkpoint, warn_no_tp_accelerator


def _load_checkpoint(checkpoint, use_jet: bool):
    if use_jet:
        import jet_mlip

        jet_mlip.library_path()  # scripting needs the compiled ops: fail early
    cp = load_checkpoint(checkpoint)
    # jet prunes the unused convolution outputs itself, and jet_mlip's compiled
    # kernels are keyed by the original layout
    return cp if use_jet else cp.compact_for_inference()


def _prepare_jet(model) -> None:
    """jet radial tables and folded weights are built from the trained weights:
    after the state dict is loaded, before the model is scripted / frozen."""
    from sevenn.nn.jet_helper import optimize_for_inference

    coeffs = [
        m.basis_function.coeffs
        for m in model.modules()
        if hasattr(m, 'basis_function')
    ]
    # a parallel segment without its own edge embedding keeps the exact path
    if coeffs:
        for mod in model.modules():
            if hasattr(mod, 'build_radial_table'):
                mod.build_radial_table(coeffs[0])
    optimize_for_inference(model)


def deploy(
    checkpoint: Union[pathlib.Path, str],
    fname='deployed_serial.pt',
    modal: Optional[str] = None,
    use_flash: bool = False,
    use_oeq: bool = False,
    use_jet: bool = False,
    radial_table: bool = True,
    exact_backward: str = 'split',
) -> None:
    if not (use_flash or use_oeq or use_jet):
        warn_no_tp_accelerator('LAMMPS TorchScript deployment')

    cp = _load_checkpoint(checkpoint, use_jet)
    model, config = (
        cp.build_model(
            enable_cueq=False,
            enable_flash=use_flash,
            enable_oeq=use_oeq,
            enable_jet=use_jet,
            radial_table=radial_table,
            exact_backward=exact_backward,
            _flash_lammps=use_flash,
        ),
        cp.config,
    )

    if 'force_output' in model._modules:
        model.delete_module_by_key('force_output')
    if hasattr(model, 'eval_type_map'):
        setattr(model, 'eval_type_map', False)

    if modal:
        model.prepare_modal_deploy(modal)
    elif model.modal_map is not None and len(model.modal_map) >= 1:
        raise ValueError(
            f'Modal is not given. It has: {list(model.modal_map.keys())}'
        )

    model.set_is_batch_data(False)
    model.eval()
    if use_jet:
        _prepare_jet(model)

    model = e3nn.util.jit.script(model)
    model = torch.jit.freeze(model)

    # make some config need for md
    md_configs = {}
    type_map = config[KEY.TYPE_MAP]
    chem_list = ' '.join(
        chemical_symbols[z] for z in sorted(type_map, key=type_map.__getitem__)
    )
    md_configs.update({'chemical_symbols_to_index': chem_list})
    md_configs.update({'cutoff': str(config[KEY.CUTOFF])})
    md_configs.update({'num_species': str(config[KEY.NUM_SPECIES])})
    # convolution layers L: pair_e3gnn's multi-rank halo (L*cutoff ghost depth)
    md_configs.update({'num_conv': str(config[KEY.NUM_CONVOLUTION])})
    md_configs.update({'flashTP': 'yes' if use_flash else 'no'})
    md_configs.update({'oeq': 'yes' if use_oeq else 'no'})
    md_configs.update({'jet': 'yes' if use_jet else 'no'})
    # the convolutions reuse a CSR given in the input dict: pair_e3gnn may build
    # the edge list on the GPU (jet_mlip::edge_build) instead of on the host
    md_configs.update({'jet_csr': 'yes' if use_jet else 'no'})
    md_configs.update(
        {'model_type': config.pop(KEY.MODEL_TYPE, 'E3_equivariant_model')}
    )
    md_configs.update({'version': __version__})
    md_configs.update({'dtype': config.pop(KEY.DTYPE, 'single')})
    md_configs.update({'time': datetime.now().strftime('%Y-%m-%d')})

    if fname.endswith('.pt') is False:
        fname += '.pt'
    torch.jit.save(model, fname, _extra_files=md_configs)


# TODO: build model only once
def deploy_parallel(
    checkpoint: Union[pathlib.Path, str],
    fname='deployed_parallel',
    modal: Optional[str] = None,
    use_flash: bool = False,
    use_oeq: bool = False,
    use_jet: bool = False,
    radial_table: bool = True,
    exact_backward: str = 'split',
) -> None:
    if not (use_flash or use_oeq or use_jet):
        warn_no_tp_accelerator(
            'LAMMPS parallel TorchScript deployment',
        )

    # Additional layer for ghost atom (and copy parameters from original)
    GHOST_LAYERS_KEYS = ['onehot_to_feature_x', '0_self_interaction_1']

    cp = _load_checkpoint(checkpoint, use_jet)

    model, config = (
        cp.build_model(
            enable_cueq=False,
            enable_flash=use_flash,
            enable_oeq=use_oeq,
            enable_jet=use_jet,
            radial_table=radial_table,
            exact_backward=exact_backward,
            _flash_lammps=use_flash,
        ),
        cp.config,
    )
    config[KEY.CUEQUIVARIANCE_CONFIG] = {'use': False}
    config[KEY.USE_FLASH_TP] = use_flash
    config[KEY.USE_OEQ] = use_oeq
    config[KEY.USE_JET] = use_jet
    if use_jet:
        from sevenn.nn.jet_helper import table_size

        config[KEY.JET_RADIAL_TABLE] = table_size(radial_table)
    else:
        config[KEY.JET_RADIAL_TABLE] = 0
    config[KEY.JET_EXACT_BACKWARD] = exact_backward
    config['_flash_lammps'] = use_flash
    model_state_dct = model.state_dict()

    model_list = build_E3_equivariant_model(config, parallel=True)
    dct_temp = {}
    copy_counter = {gk: 0 for gk in GHOST_LAYERS_KEYS}
    for ghost_layer_key in GHOST_LAYERS_KEYS:
        for key, val in model_state_dct.items():
            if not key.startswith(ghost_layer_key):
                continue
            dct_temp.update({f'ghost_{key}': val})
            copy_counter[ghost_layer_key] += 1
    # Ensure reference weights are copied from state dict
    assert all(x > 0 for x in copy_counter.values())

    model_state_dct.update(dct_temp)

    for model_part in model_list:
        missing, _ = model_part.load_state_dict(model_state_dct, strict=False)
        if hasattr(model_part, 'eval_type_map'):
            setattr(model_part, 'eval_type_map', False)
        # Ensure all values are inserted
        assert len(missing) == 0 or use_flash or use_oeq, missing

    if modal:
        model_list[0].prepare_modal_deploy(modal)
    elif model.modal_map is not None and len(model.modal_map) >= 1:
        raise ValueError(
            f'Modal is not given. It has: {list(model_list[0].modal_map.keys())}'
        )

    # prepare some extra information for MD
    md_configs = {}
    type_map = config[KEY.TYPE_MAP]

    chem_list = ' '.join(
        chemical_symbols[z] for z in sorted(type_map, key=type_map.__getitem__)
    )

    comm_size = max(
        [
            seg._modules[f'{t}_convolution']._comm_size  # type: ignore
            for t, seg in enumerate(model_list)
        ]
    )

    md_configs.update({'chemical_symbols_to_index': chem_list})
    md_configs.update({'cutoff': str(config[KEY.CUTOFF])})
    md_configs.update({'num_species': str(config[KEY.NUM_SPECIES])})
    md_configs.update({'comm_size': str(comm_size)})
    md_configs.update({'flashTP': 'yes' if use_flash else 'no'})
    md_configs.update({'oeq': 'yes' if use_oeq else 'no'})
    md_configs.update({'jet': 'yes' if use_jet else 'no'})
    md_configs.update(
        {'model_type': config.pop(KEY.MODEL_TYPE, 'E3_equivariant_model')}
    )
    md_configs.update({'version': __version__})
    md_configs.update({'dtype': config.pop(KEY.DTYPE, 'single')})
    md_configs.update({'time': datetime.now().strftime('%Y-%m-%d')})

    os.makedirs(fname, exist_ok=True)
    for idx, model in enumerate(model_list):
        fname_full = f'{fname}/deployed_parallel_{idx}.pt'
        model.set_is_batch_data(False)
        model.eval()
        if use_jet:
            _prepare_jet(model)

        model = e3nn.util.jit.script(model)
        model = torch.jit.freeze(model)

        torch.jit.save(model, fname_full, _extra_files=md_configs)
