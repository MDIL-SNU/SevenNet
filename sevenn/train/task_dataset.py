import bisect
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np
from torch.utils.data import ConcatDataset, Dataset

import sevenn._keys as KEY
import sevenn.util as util
from sevenn.logger import Logger


def _arrange_paths_by_task(paths: List[dict]):
    task_dct = {}
    for path in paths:
        if isinstance(path, dict):
            if KEY.DATA_TASK not in path:
                raise ValueError(f'{KEY.DATA_TASK} is missing')
            task = path.pop(KEY.DATA_TASK)
        else:
            raise TypeError(f'{path} is not dict or str')
        if task not in task_dct:
            task_dct[task] = []
        task_dct[task].append(path)
    return task_dct


def combined_variance(
    means: np.ndarray, stds: np.ndarray, sample_sizes: np.ndarray, ddof: int = 0
) -> float:
    """
    Calculate the combined variance for multiple datasets.
    """
    assert len(means) == len(stds) and len(stds) == len(sample_sizes)
    # Total number of samples
    total_samples = np.sum(sample_sizes)

    # Combined mean
    combined_mean = np.sum(sample_sizes * means) / total_samples

    # Combined variance calculation
    variance_terms = (sample_sizes - ddof) * (stds**2)
    mean_diff_terms = sample_sizes * ((means - combined_mean) ** 2)
    combined_variance = (np.sum(variance_terms) + np.sum(mean_diff_terms)) / (
        total_samples - ddof
    )

    return combined_variance


def combined_std(
    means: List[float], stds: List[float], sample_sizes: List[int]
) -> float:
    """
    Calculate the combined std for multiple datasets.
    """
    assert len(means) == len(stds) and len(stds) == len(sample_sizes)
    means_arr = np.array(means)
    stds_arr = np.array(stds)
    sample_sizes_arr = np.array(sample_sizes)

    cv = combined_variance(means_arr, stds_arr, sample_sizes_arr)
    return np.sqrt(cv)


def combined_mean(means: List[float], sample_sizes: List[int]) -> float:
    """
    Calculate the combined mean for multiple datasets.
    """
    assert len(means) == len(sample_sizes)
    means_arr = np.array(means)
    sample_sizes_arr = np.array(sample_sizes)

    return np.sum(sample_sizes_arr * means_arr) / np.sum(sample_sizes_arr)


def combined_rms(
    means: List[float], stds: List[float], sample_sizes: List[int]
) -> float:
    """
    Calculate the combined RMS for multiple datasets.
    """
    assert len(means) == len(stds) and len(stds) == len(sample_sizes)
    means_arr = np.array(means)
    stds_arr = np.array(stds)
    sample_sizes_arr = np.array(sample_sizes)

    cm = combined_mean(means, sample_sizes)
    cv = combined_variance(means_arr, stds_arr, sample_sizes_arr)

    # Combined RMS calculation
    return np.sqrt(cm**2 + cv)


class SevenNetMultiTaskDataset(ConcatDataset):
    def __init__(
        self,
        task_dataset_dict: Dict[str, Dataset],
    ) -> None:
        datasets = []
        tasks = []
        for task, dataset in task_dataset_dict.items():
            tasks.append(task)
            datasets.append(dataset)
        self.tasks = tasks
        super().__init__(datasets)

    def __getitem__(self, idx):
        graph = super().__getitem__(idx)
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        task = self.tasks[dataset_idx]
        graph[KEY.DATA_TASK] = task
        return graph

    def _task_wise_property(self, attribute_name: str) -> Dict[str, Any]:
        dct = {}
        for task, dataset in zip(self.tasks, self.datasets):
            try:
                if hasattr(dataset, attribute_name):
                    dct[task] = getattr(dataset, attribute_name)
            except AttributeError:
                dct[task] = None
        return dct

    @property
    def dataset_dict(self) -> Dict[str, Dataset]:
        arr = {}
        for idx, task in enumerate(self.tasks):
            arr[task] = self.datasets[idx]
        return arr

    @property
    def species(self) -> Dict[str, Any]:
        dct = self._task_wise_property('species')
        tot = set()
        for sp in dct.values():
            tot.update(sp)
        dct['total'] = list(tot)
        return dct

    @property
    def natoms(self) -> Dict[str, Any]:
        return self._task_wise_property('natoms')

    @property
    def per_atom_energy_mean(self) -> Dict[str, float]:
        dct = self._task_wise_property('per_atom_energy_mean')
        try:
            means = []
            sample_sizes = []
            for task, mean in dct.items():
                means.append(mean)
                sample_sizes.append(
                    self.statistics[task][KEY.PER_ATOM_ENERGY]['count']
                )
            cm = combined_mean(means, sample_sizes)
            dct['total'] = cm
        except KeyError:
            pass
        return dct

    @property
    def elemwise_reference_energies(self) -> Dict[str, List[float]]:
        # total is not supported (it is expensive and complex, but useless)
        return self._task_wise_property('elemwise_reference_energies')

    @property
    def force_rms(self) -> Dict[str, float]:
        dct = self._task_wise_property('force_rms')
        try:
            means = []
            sample_sizes = []
            stds = []
            for task in dct:
                means.append(self.statistics[task][KEY.FORCE]['mean'])
                sample_sizes.append(self.statistics[task][KEY.FORCE]['count'])
                stds.append(self.statistics[task][KEY.FORCE]['std'])
            cm = combined_rms(means, stds, sample_sizes)
            dct['total'] = cm
        except KeyError:
            pass
        return dct

    @property
    def per_atom_energy_std(self) -> Dict[str, float]:
        dct = self._task_wise_property('per_atom_energy_std')
        try:
            means = []
            sample_sizes = []
            stds = []
            for task in dct:
                means.append(self.statistics[task][KEY.PER_ATOM_ENERGY]['mean'])
                sample_sizes.append(
                    self.statistics[task][KEY.PER_ATOM_ENERGY]['count']
                )
                stds.append(self.statistics[task][KEY.PER_ATOM_ENERGY]['std'])
            cm = combined_std(means, stds, sample_sizes)
            dct['total'] = cm
        except KeyError:
            pass
        return dct

    @property
    def avg_num_neigh(self) -> Dict[str, float]:
        dct = self._task_wise_property('avg_num_neigh')
        try:
            means = []
            sample_sizes = []
            for task, mean in dct.items():
                means.append(mean)
                sample_sizes.append(
                    self.statistics[task]['num_neighbor']['count']
                )
            cm = combined_mean(means, sample_sizes)
            dct['total'] = cm
        except KeyError:
            pass
        return dct

    @property
    def sqrt_avg_num_neigh(self) -> Dict[str, float]:
        avg_nn = self.avg_num_neigh
        return {k: v**0.5 for k, v in avg_nn.items()}

    @property
    def statistics(self) -> Dict[str, Dict[str, Any]]:
        return self._task_wise_property('statistics')

    @staticmethod
    def as_graph_dataset(
        paths: List[dict],
        **graph_dataset_kwargs,
    ) -> 'SevenNetMultiTaskDataset':
        import sevenn.train.graph_dataset as gd

        task_paths = _arrange_paths_by_task(paths)
        dataset_dct = {}
        for task, paths in task_paths.items():
            kwargs = deepcopy(graph_dataset_kwargs)
            if (dataset := gd.from_single_path(paths, **kwargs)) is None:
                pname = kwargs.pop('processed_name', 'graph').replace('.pt', '')
                dataset = gd.SevenNetGraphDataset(
                    files=paths,
                    processed_name=f'{pname}_{task}.pt',
                    **kwargs,
                )
            dataset_dct[task] = dataset
        return SevenNetMultiTaskDataset(dataset_dct)


def from_config(
    config: Dict[str, Any],
    working_dir: str = os.getcwd(),
    dataset_keys: Optional[List[str]] = None,
) -> Dict[str, SevenNetMultiTaskDataset]:
    log = Logger()
    if dataset_keys is None:
        dataset_keys = [
            k for k in config if (k.startswith('load_') and k.endswith('_path'))
        ]

    if KEY.LOAD_TRAINSET not in dataset_keys:
        raise ValueError(f'{KEY.LOAD_TRAINSET} must be present in config')

    dataset_args = {
        'cutoff': config[KEY.CUTOFF],
        'root': working_dir,
        'process_num_cores': config.get(KEY.PREPROCESS_NUM_CORES, 1),
        'use_data_weight': config.get(KEY.USE_WEIGHT, False),
        **config[KEY.DATA_FORMAT_ARGS],
    }

    datasets = {}
    for dk in dataset_keys:
        if not (paths := config[dk]):
            continue
        if isinstance(paths, str):
            paths = [paths]
        name = '_'.join([nn.strip() for nn in dk.split('_')[1:-1]])
        dataset_args.update({'processed_name': name})
        datasets[name] = SevenNetMultiTaskDataset.as_graph_dataset(
            paths,  # type: ignore
            **dataset_args,
        )

    train_set = datasets['trainset']

    tasks_dataset = set()
    chem_species = set()
    # print statistics of each dataset
    for name, dataset in datasets.items():
        for idx, task in enumerate(dataset.tasks):
            log.bar()
            log.writeline(f'{name} - {task} distribution:')
            log.statistic_write(dataset.statistics[task])
            log.format_k_v(
                '# structures (graph)', len(dataset.datasets[idx]), write=True
            )
            tasks_dataset.update([task])
        chem_species.update(dataset.species['total'])
    log.bar()

    if (task_map := config.get(KEY.TASK_MAP, None)) is None:
        tasks = sorted(list(tasks_dataset))
        task_map = {task: i for i, task in enumerate(tasks)}
        config[KEY.TASK_MAP] = task_map

    tasks = list(task_map.keys())
    if not tasks_dataset.issubset(task_map):
        raise ValueError(
            f'Found tasks in datasets: {tasks_dataset} are not subset of'
            + f' {tasks}. Use sevenn_cp tool to append/assign task'
        )

    log.writeline(f'Tasks of this model: {tasks}')

    config[KEY.NUM_TASKS] = len(task_map)

    # initialize known species from dataset if 'auto'
    # sorted to alphabetical order (which is same as before)
    chem_keys = [KEY.CHEMICAL_SPECIES, KEY.NUM_SPECIES, KEY.TYPE_MAP]
    if all([config[ck] == 'auto' for ck in chem_keys]):  # see parse_input.py
        log.writeline('Known species are obtained from the dataset')
        config.update(util.chemical_species_preprocess(sorted(list(chem_species))))

    # retrieve shift, scale, conv_denominaotrs from user input (keyword)
    init_from_stats_candid = [KEY.SHIFT, KEY.SCALE, KEY.CONV_DENOMINATOR]
    init_from_stats = [
        k for k in init_from_stats_candid if isinstance(config[k], str)
    ]

    for k in init_from_stats:
        input = config[k]
        if not hasattr(train_set, input):
            raise NotImplementedError(input)
        task_stat = getattr(train_set, input)
        try:
            if k == KEY.CONV_DENOMINATOR and 'total' in task_stat:
                # conv_denominator is not task-wise
                var = task_stat['total']
            elif k == KEY.SHIFT and config[KEY.USE_TASK_WISE_SHIFT]:
                task_stat.pop('total', None)
                var = task_stat
            elif k == KEY.SHIFT and not config[KEY.USE_TASK_WISE_SHIFT]:
                var = task_stat['total']
            elif k == KEY.SCALE and config[KEY.USE_TASK_WISE_SCALE]:
                task_stat.pop('total', None)
                var = task_stat
            elif k == KEY.SCALE and not config[KEY.USE_TASK_WISE_SCALE]:
                var = task_stat['total']
            else:
                raise NotImplementedError(f'Failed to init {k} from statistics')
        except KeyError as e:
            if e.args[0] == 'total':
                raise NotImplementedError(
                    f'{k}: {input} does not support total statistics. '
                    + f'Set use_task_wise_{k} True or specify numbers manually'
                )
            else:
                raise e
        config.update({k: var})
        log.writeline(f'{k} is obtained from statistics')

    return datasets
