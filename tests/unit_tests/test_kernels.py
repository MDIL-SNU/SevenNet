import _thread
import shutil
import sys
import threading
import time

import pytest
import torch
from torch.utils import cpp_extension

from sevenn.nn import kernels

_SOURCE = """
#include <pybind11/pybind11.h>
int value() { return VALUE; }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("value", &value); }
"""


def _spec(value=1, name='sevenn_test_kernel'):
    return kernels.KernelSpec(
        name, cpp_source=_SOURCE, cflags=('-O0', f'-DVALUE={value}')
    )


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    if shutil.which(cpp_extension.get_cxx_compiler()) is None:
        pytest.skip('needs a C++ compiler')
    monkeypatch.setenv('LUNAEQ_CACHE_DIR', str(tmp_path / 'cache'))
    return tmp_path / 'cache'


@pytest.fixture
def ninja():
    if not cpp_extension.is_ninja_available():
        pytest.skip('needs ninja')


def test_plan_build_bind(ninja, cache):
    first, second = kernels.plan(_spec(1)), kernels.plan(_spec(2))
    assert not first.is_built()
    kernels.build([first, second, first], jobs=1)
    assert first.is_built() and second.is_built()
    assert kernels.bind(first).value() == 1
    assert kernels.bind(second).value() == 2
    assert kernels.bind(first) is kernels.load(_spec(1))
    assert sorted(p.name for p in cache.rglob('*.so')) == sorted(
        [first.library.name, second.library.name]
    )
    assert not [p for p in cache.rglob('*') if p.is_dir() and p.parent != cache]


def test_builds_run_concurrently_and_once(ninja, monkeypatch):
    spans, run_ninja = [], kernels._run_ninja

    def timed(plan, source, directory):
        start = time.monotonic()
        result = run_ninja(plan, source, directory)
        spans.append((plan.digest, start, time.monotonic()))
        return result

    monkeypatch.setattr(kernels, '_run_ninja', timed)
    plans = [kernels.plan(_spec(value)) for value in (3, 4)]
    threads = [
        threading.Thread(target=kernels.build, args=(plans,), kwargs={'jobs': 2})
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(digest for digest, _, _ in spans) == sorted(
        plan.digest for plan in plans
    )
    (_, start_a, end_a), (_, start_b, end_b) = spans
    assert start_a < end_b and start_b < end_a
    assert [kernels.bind(plan).value() for plan in plans] == [3, 4]


def test_failed_build_is_retryable(ninja, cache, monkeypatch):
    broken = kernels.KernelSpec('sevenn_test_broken', cpp_source='#error no\n')
    with pytest.raises(kernels.BuildError, match='#error no'):
        kernels.load(broken)
    assert not list(cache.rglob('*.so'))

    good = kernels.plan(_spec(5))
    with monkeypatch.context() as patch:
        patch.setattr(kernels, '_run_ninja', lambda *args: (False, 'killed'))
        with pytest.raises(kernels.BuildError, match='killed') as error:
            kernels.build([good, kernels.plan(broken)], jobs=2)
    assert len(error.value.failures) == 2
    assert not good.is_built()
    assert not [p for p in good.directory.iterdir() if p.suffix != '.lock']
    kernels.build([good])
    assert kernels.bind(good).value() == 5


def test_collect_is_limited_to_its_thread(ninja):
    values = []
    with kernels.collect() as requests:
        thread = threading.Thread(
            target=lambda: values.append(kernels.load(_spec(16)).value())
        )
        thread.start()
        thread.join()
        assert values == [16] and not len(requests)

        # a thread that Python did not start, as those of autograd
        done = threading.Event()

        def backward():
            values.append(kernels.deferring())
            done.set()

        _thread.start_new_thread(backward, ())
        assert done.wait(60) and values[-1]


def test_build_for_finds_kernels_by_running(ninja):
    done = []

    def call(values):
        def run():
            total = sum(kernels.load(_spec(v)).value() for v in values)
            done.append(total)
        return run

    rounds = []
    with kernels.collect(defer=False) as recorded:
        assert kernels.build_for(
            [call((9, 10)), call((10, 11))], jobs=2,
            report=lambda *counts: rounds.append(counts),
        ) == 3
    assert rounds == [(2, 2), (1, 1)]
    assert sorted(done) == [19, 21]
    assert len(recorded) == 3
    assert kernels.build_for([call((9,))]) == 0
    with kernels.collect() as declared:
        kernels.load(_spec(12))
    assert kernels.build_for([call((13,))], plans=declared) == 2
    assert not declared.missing()
    assert kernels.build_for([], plans=declared) == 0
