import zipfile
from unittest import mock

import numpy as np
import pytest
import torch
from ase.build import bulk

import sevenn._keys as KEY
from sevenn.atom_graph_data import AtomGraphData
from sevenn.checkpoint import _solve_accelerator
from sevenn.main.sevenn_get_model import main as get_model_main
from sevenn.nn.jet_helper import JetConvolution, is_jet_available
from sevenn.train.dataload import unlabeled_atoms_to_graph
from sevenn.util import load_checkpoint, pretrained_name_to_path

needs_jet = pytest.mark.skipif(not is_jet_available(), reason='jet not available')


def _has_compiled_ops():
    if not is_jet_available():
        return False
    import jet_mlip

    return jet_mlip._C_PATH is not None


def test_no_fallback(monkeypatch):
    import sevenn.nn.jet_helper as jet_helper

    monkeypatch.setattr(jet_helper, 'is_jet_available', lambda: False)
    with pytest.raises(ImportError):
        _solve_accelerator(False, False, False, False, True)
    with pytest.raises(ValueError):
        _solve_accelerator(False, False, True, False, True)


@pytest.mark.parametrize(
    'cli_args',
    [
        ['7net-0', '--exact_backward', 'recompute'],  # jet only
        ['7net-0', '--radial_table'],  # jet or ML-IAP only
    ],
)
def test_get_model_options_need_jet(cli_args):
    with mock.patch('sys.argv', ['sevenn_get_model'] + cli_args):
        with pytest.raises(ValueError):
            get_model_main()


@needs_jet
def test_get_model_jet_not_in_mliap():
    with mock.patch('sys.argv', ['sevenn_get_model', '7net-0', '-jet', '-mliap']):
        with pytest.raises(ValueError, match='LAMMPS Torch'):
            get_model_main()


def _predict(model, cutoff, device):
    atoms = bulk('NaCl', 'rocksalt', a=5.6) * (2, 2, 2)
    atoms.rattle(0.1, seed=1)
    model.set_is_batch_data(False)
    model.to(device).eval()
    data = AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(atoms, cutoff))
    out = model(data.to(device))
    return [
        out[k].detach().cpu().numpy()
        for k in (KEY.PRED_TOTAL_ENERGY, KEY.PRED_FORCE, KEY.PRED_STRESS)
    ]


@needs_jet
@pytest.mark.filterwarnings('ignore')
# exact radial MLP, then jet_mlip's default radial table
@pytest.mark.parametrize('radial_table,atol', [(0, 1e-4), (True, 5e-3)])
def test_model_output(radial_table, atol):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    path = pretrained_name_to_path('7net-0')
    cp = load_checkpoint(path)
    ref = _predict(cp.build_model(), cp.config[KEY.CUTOFF], device)
    model = load_checkpoint(path).build_model(
        enable_jet=True, radial_table=radial_table
    )
    assert sum(isinstance(m, JetConvolution) for m in model.modules()) == 5
    jet = _predict(model, cp.config[KEY.CUTOFF], device)
    for a, b in zip(ref, jet):
        assert np.allclose(a, b, rtol=1e-5, atol=atol)


@needs_jet
@pytest.mark.filterwarnings('ignore')
def test_load_state_dict_in_eval():
    """what jet folds from the weights follows a load_state_dict() in eval mode"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    path = pretrained_name_to_path('7net-0')
    cutoff = load_checkpoint(path).config[KEY.CUTOFF]
    model = load_checkpoint(path).build_model(enable_jet=True)
    old = _predict(model, cutoff, device)  # builds the tables
    state = {
        k: v * 1.02 if 'weight' in k else v for k, v in model.state_dict().items()
    }
    model.load_state_dict(state)
    new = _predict(model, cutoff, device)
    fresh = load_checkpoint(path).build_model(enable_jet=True)
    fresh.load_state_dict(state)
    ref = _predict(fresh, cutoff, device)
    assert not np.allclose(old[1], ref[1], atol=1e-3)  # the weights did change
    for a, b in zip(new, ref):
        assert np.allclose(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not _has_compiled_ops(), reason='jet_mlip._C not built')
@pytest.mark.filterwarnings('ignore')
def test_deploy(tmp_path, monkeypatch):
    from sevenn.scripts.deploy import deploy

    # a deploy without a visible GPU (login node) must give the same model
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    output = tmp_path / 'jet.pt'
    deploy(pretrained_name_to_path('7net-0'), str(output), use_jet=True)
    extra = {'jet': '', 'jet_csr': '', 'num_conv': ''}
    torch.jit.load(str(output), _extra_files=extra, map_location='cpu')
    assert {k: v.decode() for k, v in extra.items()} == {
        'jet': 'yes', 'jet_csr': 'yes', 'num_conv': '5',
    }
    with zipfile.ZipFile(output) as z:
        code = b''.join(z.read(n) for n in z.namelist() if n.endswith('.py'))
    for op in (b'conv_fused', b'species_linear', b'gate'):
        assert b'ops.jet_mlip.' + op + b'(' in code, op
