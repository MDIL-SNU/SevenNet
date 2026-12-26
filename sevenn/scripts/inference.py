import csv
import glob
import os
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
from ase import Atoms
from torch_geometric.loader import DataLoader
from tqdm import tqdm

import sevenn._keys as KEY
import sevenn.train.dataload as dataload
import sevenn.util as util
from sevenn.atom_graph_data import AtomGraphData
from sevenn.scripts.backward_compatibility import reject_modal
from sevenn.train.graph_dataset import SevenNetGraphDataset
from sevenn.train.task_dataset import SevenNetMultiTaskDataset


def write_inference_csv(output_list, out):
    for i, output in enumerate(output_list):
        output = output.fit_dimension()
        output[KEY.STRESS] = output[KEY.STRESS] * 1602.1766208
        output[KEY.PRED_STRESS] = output[KEY.PRED_STRESS] * 1602.1766208
        # atomic virial: keep model units (energy-like)
        output_list[i] = output.to_numpy_dict()

    per_graph_keys = [
        KEY.NUM_ATOMS,
        KEY.USER_LABEL,
        KEY.ENERGY,
        KEY.PRED_TOTAL_ENERGY,
        KEY.STRESS,
        KEY.PRED_STRESS,
    ]

    per_atom_keys = [
        KEY.ATOMIC_NUMBERS,
        KEY.ATOMIC_ENERGY,
        KEY.POS,
        KEY.FORCE,
        KEY.PRED_FORCE,
        KEY.PRED_ATOMIC_VIRIAL,
    ]

    def unfold_dct_val(dct, keys, suffix_list=None):
        res = {}
        if suffix_list is None:
            suffix_list = range(100)
        for k in keys:
            if k not in dct:
                res[k] = '-'
            elif isinstance(dct[k], np.ndarray) and dct[k].ndim != 0:
                res.update(
                    {f'{k}_{suffix_list[i]}': v for i, v in enumerate(dct[k])}
                )
            else:
                res[k] = dct[k]
        return res

    def per_atom_dct_list(dct, keys):
        res = []
        natoms = int(dct[KEY.NUM_ATOMS])
        for i in range(natoms):
            entry = {}
            for k in keys:
                if k not in dct:
                    continue
                v = dct[k]
                if isinstance(v, np.ndarray):
                    if v.ndim == 0:
                        entry[k] = v.item()
                    elif v.ndim == 1:
                        entry[k] = v[i]
                    elif v.ndim == 2:
                        d = v.shape[1]
                        if k in (KEY.POS, KEY.FORCE, KEY.PRED_FORCE):
                            sfx = ['x', 'y', 'z']
                        elif k == KEY.PRED_ATOMIC_VIRIAL:
                            sfx = ['xx', 'yy', 'zz', 'xy', 'yz', 'zx']
                        else:
                            sfx = [str(j) for j in range(d)]
                        for j in range(d):
                            entry[f'{k}_{sfx[j]}'] = v[i, j]
                    else:
                        flat = v[i].ravel()
                        for j, val in enumerate(flat):
                            entry[f'{k}_{j}'] = val
                else:
                    entry[k] = v
            res.append(entry)
        return res

    try:
        with open(f'{out}/info.csv', 'w', newline='') as f:
            header = output_list[0][KEY.INFO].keys()
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            for output in output_list:
                writer.writerow(output[KEY.INFO])
    except (KeyError, TypeError, AttributeError, csv.Error) as e:
        print(e)
        print('failed to write meta data, info.csv is not written')

    with open(f'{out}/per_graph.csv', 'w', newline='') as f:
        sfx_list = ['xx', 'yy', 'zz', 'xy', 'yz', 'zx']  # for stress
        writer = None
        for output in output_list:
            data = unfold_dct_val(output, per_graph_keys, sfx_list)

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=data.keys())
                writer.writeheader()
            writer.writerow(data)

    with open(f'{out}/per_atom.csv', 'w', newline='') as f:
        writer = None
        for i, output in enumerate(output_list):
            list_of_dct = per_atom_dct_list(output, per_atom_keys)
            for j, dct in enumerate(list_of_dct):
                idx_dct = {'stct_id': i, 'atom_id': j}
                data = {**idx_dct, **dct}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=data.keys())
                    writer.writeheader()
                writer.writerow(data)


def _patch_data_info(
    graph_list: Iterable[AtomGraphData], full_file_list: List[str]
) -> None:
    keys = set()
    for graph, path in zip(graph_list, full_file_list):
        if KEY.INFO not in graph:
            graph[KEY.INFO] = {}
        graph[KEY.INFO].update({'file': os.path.abspath(path)})
        keys.update(graph[KEY.INFO].keys())

    # save only safe subset of info (for batching)
    for graph in graph_list:
        info_dict = graph[KEY.INFO]
        info_dict.update({k: '' for k in keys if k not in info_dict})


def _expand_aselmdb_dir(target: str) -> List[str]:
    """Files of a directory of .aselmdb or .lmdb files, else the target itself"""
    files = glob.glob(f'{glob.escape(target)}/**/*', recursive=True)
    files = [f for f in files if f.endswith(dataload.ASELMDB_EXTENSIONS)]
    return sorted(files) or [target]


def _read_aselmdb_sequence(
    files: List[str], sequence: str, **label_keys
) -> Tuple[List[Atoms], List[str]]:
    """Rows `sequence` (.npy) of the concatenated files, and the file of each"""
    from sevenn.train.aselmdb_dataset import AseDBDataset

    if not all(f.endswith(dataload.ASELMDB_EXTENSIONS) for f in files):
        raise ValueError('sequence supports .aselmdb and .lmdb targets only')
    dataset = AseDBDataset(files)
    rows = np.arange(len(dataset))[np.load(sequence)]
    db_idx = np.searchsorted(dataset._idlen_cumulative, rows, side='right')
    atoms_list = [dataset.get_atoms(int(i)) for i in rows]
    row_files = [str(dataset.dbs[i].filename) for i in db_idx]
    return dataload._set_atoms_y(atoms_list, **label_keys), row_files


def inference(
    checkpoint: str,
    targets: Union[str, List[str]],
    output_dir: str,
    num_workers: int = 1,
    device: str = 'cpu',
    batch_size: int = 4,
    save_graph: bool = False,
    allow_unlabeled: bool = False,
    task: Optional[str] = None,
    enable_cueq: bool = False,
    enable_flash: bool = False,
    enable_oeq: bool = False,
    enable_lunatp: bool = False,
    sequence: Optional[str] = None,
    **data_kwargs,
) -> None:
    """
    Inference model on the target dataset, writes
    per_graph, per_atom inference results in csv format
    to the output_dir
    If a given target doesn't have EFS key, it puts dummy
    values.

    Args:
        checkpoint: model checkpoint path,
        target: path, or list of path to evaluate. Supports
            ASE readable, sevenn_data/*.pt, .sevenn_data, and
            structure_list, .aselmdb, .lmdb, and directories of the last two
        output_dir: directory to write results
        num_workers: number of workers to build graph
        device: device to evaluate, defaults to 'auto'
        batch_size: batch size for inference
        save_grpah: if True, save preprocessed graph to output dir
        sequence: .npy file of the rows of .aselmdb targets to evaluate
        data_kwargs: keyword arguments used when reading targets,
            for example, given index='-1', only the last snapshot
            will be evaluated if it was ASE readable.
            While this function can handle different types of targets
            at once, it will not work smoothly with data_kwargs

    """
    reject_modal(data_kwargs)
    # TODO: False as default, priority?
    model = util.load_checkpoint(checkpoint).compact_for_inference().build_model(
        enable_cueq=enable_cueq,
        enable_flash=enable_flash,
        enable_oeq=enable_oeq,
        enable_lunatp=enable_lunatp,
    )
    cutoff = model.cutoff

    if task:
        if model.task_map is None:
            raise ValueError('Task given, but model has no task_map')
        if task not in model.task_map:
            _tasks = list(model.task_map.keys())
            raise ValueError(f'Unknown task {task} (not in {_tasks})')

    if isinstance(targets, str):
        targets = [targets]

    full_file_list = []
    targets = [f for t in targets for f in _expand_aselmdb_dir(t)]
    if sequence is not None:
        if save_graph:
            raise ValueError('sequence and save_graph are mutually exclusive')
        atoms_list, full_file_list = _read_aselmdb_sequence(
            targets, sequence, **data_kwargs
        )
        dataset = dataload.graph_build(
            atoms_list,
            cutoff,
            num_workers,
            transfer_info=False,
            allow_unlabeled=allow_unlabeled,
        )
    elif save_graph:
        dataset = SevenNetGraphDataset(
            cutoff=cutoff,
            root=output_dir,
            files=targets,
            process_num_cores=num_workers,
            processed_name='saved_graph.pt',
            **data_kwargs,
        )
        full_file_list = dataset.full_file_list  # TODO: not used currently
    else:
        dataset = []
        for file in targets:
            tmplist = SevenNetGraphDataset.file_to_graph_list(
                file,
                cutoff=cutoff,
                num_cores=num_workers,
                allow_unlabeled=allow_unlabeled,
                **data_kwargs,
            )
            dataset.extend(tmplist)
            full_file_list.extend([os.path.abspath(file)] * len(tmplist))
    if (
        full_file_list is not None
        and len(full_file_list) == len(dataset)
        and not isinstance(dataset, SevenNetGraphDataset)
    ):
        _patch_data_info(dataset, full_file_list)  # type: ignore

    if task:
        dataset = SevenNetMultiTaskDataset({task: dataset})  # type: ignore

    loader = DataLoader(dataset, batch_size, shuffle=False)  # type: ignore

    model.to(device)
    model.set_is_batch_data(True)
    model.eval()

    rec = util.get_error_recorder()
    output_list = []

    for batch in tqdm(loader):
        batch = batch.to(device)
        output = model(batch).detach().cpu()
        rec.update(output)
        output_list.extend(util.to_atom_graph_list(output))

    errors = rec.epoch_forward()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    with open(os.path.join(output_dir, 'errors.txt'), 'w', encoding='utf-8') as f:
        for key, val in errors.items():
            f.write(f'{key}: {val}\n')

    write_inference_csv(output_list, output_dir)
