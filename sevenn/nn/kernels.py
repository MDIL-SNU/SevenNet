"""Plan, build and bind JIT-compiled kernels (torch C++/CUDA extensions)."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch.utils import cpp_extension

_KEY_VERSION = 1
_BUILD_ENV = (
    'NVCC_CCBIN', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS',
    'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'CUDA_INC_PATH',
)
_LOCK_TIMEOUT = 3600.0
_MAX_DEFAULT_JOBS = 16

_BOUND: dict[str, ModuleType] = {}
_BIND_LOCK = threading.Lock()
_NINJA_FILE_LOCK = threading.Lock()
_COLLECTORS: list[Requests] = []


@dataclass(frozen=True)
class KernelSpec:
    """Sources and flags of one extension module."""

    name: str
    cuda_source: str = ''
    cpp_source: str = ''
    cflags: tuple[str, ...] = ()
    cuda_cflags: tuple[str, ...] = ()
    include_dirs: tuple[str, ...] = ()
    cuda_source_lean: str = ''  # equivalent source, tried first, not keyed
    fingerprint: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f'kernel name must be an identifier: {self.name!r}')
        if not (self.cuda_source or self.cpp_source):
            raise ValueError(f'kernel {self.name} has no source')


@dataclass(frozen=True)
class Plan:
    """A KernelSpec resolved for this environment."""

    spec: KernelSpec
    digest: str
    cuda_cflags: tuple[str, ...]
    include_dirs: tuple[str, ...]
    directory: Path

    @property
    def module_name(self) -> str:
        return f'{self.spec.name}_{self.digest}'

    @property
    def library(self) -> Path:
        return self.directory / f'{self.module_name}{cpp_extension.LIB_EXT}'

    def is_built(self) -> bool:
        return self.library.is_file()


class BuildError(RuntimeError):
    """Compilation failed; nothing is cached."""

    def __init__(self, failures: list[tuple[Plan, str]]) -> None:
        self.failures = failures
        names = ', '.join(plan.spec.name for plan, _ in failures)
        super().__init__(
            f'building kernel(s) {names} failed:\n{failures[0][1][-4000:]}'
        )


class Unbuilt(Exception):
    """A kernel deferred by collect() was used before it was built."""

    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        super().__init__(
            f'kernel {plan.spec.name} ({plan.library}) is not built yet: '
            'build the collected requests before using it'
        )


class Requests:
    """Plans requested inside a collect() block."""

    def __init__(self, defer: bool = True) -> None:
        self.defer = defer
        self.thread = threading.current_thread()
        self._plans: dict[str, Plan] = {}

    def __iter__(self) -> Iterator[Plan]:
        return iter(list(self._plans.values()))

    def __len__(self) -> int:
        return len(self._plans)

    @property
    def digests(self) -> set[str]:
        return set(self._plans)

    def missing(self) -> list[Plan]:
        return [plan for plan in self if not plan.is_built()]


class _Deferred:
    def __init__(self, plan: Plan, setup: Callable[[ModuleType], Any] | None):
        self.__dict__.update(
            _plan=plan, _setup=setup, _module=None, _lock=threading.Lock()
        )

    def _bind(self) -> ModuleType:
        with self._lock:
            if self._module is None:
                plan = self._plan
                _record(plan)
                if not plan.is_built() and deferring():
                    raise Unbuilt(plan)
                module = _load(plan, self._setup)
                self.__dict__.update(
                    (k, v) for k, v in vars(module).items()
                    if not k.startswith('__')
                )
                self.__dict__['_module'] = module
            return self._module

    def __getattr__(self, name: str):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)  # protocol probes must not bind
        return getattr(self._bind(), name)

    def __repr__(self) -> str:
        state = 'bound' if self._module is not None else 'deferred'
        return f'<{state} kernel {self._plan.module_name}>'


@lru_cache(maxsize=None)
def _compiler_identity(command: str, search_path: str) -> tuple[str, str]:
    executable = shutil.which(command, path=search_path)
    if executable is None:
        raise RuntimeError(f'Compiler not found: {command}')
    version = subprocess.check_output(
        [executable, '--version'], text=True, stderr=subprocess.STDOUT
    )
    return os.path.realpath(executable), version


def environment(with_cuda: bool = True) -> dict[str, Any]:
    """Facts outside a KernelSpec that the binary depends on."""
    # no sys.version, sys.prefix or LD_LIBRARY_PATH: embedded Python differs
    search = os.environ.get('PATH', '')
    facts: dict[str, Any] = {
        'python': [
            '{}.{}'.format(*sys.version_info[:2]),
            sysconfig.get_config_var('SOABI'),
        ],
        'torch': [
            torch.__version__,
            torch.version.git_version,
            bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        ],
        'cxx': _compiler_identity(cpp_extension.get_cxx_compiler(), search),
        'env': {name: os.environ.get(name, '') for name in _BUILD_ENV},
    }
    if with_cuda:
        home = cpp_extension.CUDA_HOME
        if home is None:
            raise RuntimeError(
                'CUDA toolkit not found; set CUDA_HOME to compile CUDA kernels'
            )
        nvcc = os.environ.get('PYTORCH_NVCC') or os.path.join(home, 'bin', 'nvcc')
        facts['cuda'] = [
            torch.version.cuda,
            os.path.realpath(home),
            _compiler_identity(nvcc, search),
        ]
        if os.environ.get('CC'):
            facts['cc'] = _compiler_identity(os.environ['CC'], search)
    return facts


def cache_root() -> Path:
    root = os.environ.get('LUNAEQ_CACHE_DIR')
    if not root:
        extensions = os.environ.get(
            'TORCH_EXTENSIONS_DIR'
        ) or cpp_extension.get_default_build_root()
        root = os.path.join(extensions, 'lunaeq')
    return Path(root).expanduser().resolve()


def plan(spec: KernelSpec) -> Plan:
    cuda_cflags = list(spec.cuda_cflags)
    if spec.cuda_source:
        # resolved here so that the target architectures are part of the key
        cuda_cflags += cpp_extension._get_cuda_arch_flags(cuda_cflags)
    include_dirs = [str(Path(path).resolve()) for path in spec.include_dirs]
    key = [
        _KEY_VERSION, spec.name, spec.cpp_source, spec.cuda_source,
        list(spec.cflags), cuda_cflags, include_dirs, list(spec.fingerprint),
        environment(with_cuda=bool(spec.cuda_source)),
    ]
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True).encode()
    ).hexdigest()[:24]
    return Plan(
        spec, digest, tuple(cuda_cflags), tuple(include_dirs),
        cache_root() / digest,
    )


def default_jobs() -> int:
    """Compilers to run at a time: the CPUs of this process, at most 16."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    for name in ('SLURM_CPUS_PER_TASK', 'MAX_JOBS'):
        if os.environ.get(name, '').isdigit():
            cpus = min(cpus, int(os.environ[name]))
    return max(1, min(_MAX_DEFAULT_JOBS, cpus))


def _supported(function: Callable, **kwargs):
    # torch 2.7 added the SYCL arguments
    known = inspect.signature(function).parameters
    return {name: value for name, value in kwargs.items() if name in known}


def _run_ninja(plan: Plan, cuda_source: str, directory: str) -> tuple[bool, str]:
    spec = plan.spec
    sources = []
    files = (('main.cpp', spec.cpp_source), ('cuda.cu', cuda_source))
    for filename, source in files:
        if source:
            path = os.path.join(directory, filename)
            with open(path, 'w') as f:
                f.write(source)
            sources.append(path)
    with_cuda = bool(cuda_source)
    # torch's writer reads os.environ: one thread at a time
    with _NINJA_FILE_LOCK:
        prepare_ldflags = cpp_extension._prepare_ldflags
        ldflags = prepare_ldflags(**_supported(
            prepare_ldflags, extra_ldflags=[], with_cuda=with_cuda,
            with_sycl=False, verbose=False, is_standalone=False,
        ))
        write = cpp_extension._write_ninja_file_to_build_library
        write(**_supported(
            write,
            path=os.path.join(directory, 'build.ninja'),
            name=plan.module_name,
            sources=sources,
            extra_cflags=list(spec.cflags),
            extra_cuda_cflags=list(plan.cuda_cflags),
            extra_sycl_cflags=[],
            extra_ldflags=ldflags,
            extra_include_paths=list(plan.include_dirs),
            with_cuda=with_cuda,
            with_sycl=False,
            is_standalone=False,
        ))
    done = subprocess.run(
        ['ninja', '-v', '-j', '1'], cwd=directory, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False,
    )
    return done.returncode == 0, done.stdout.decode(errors='replace')


def _compile(plan: Plan, force: bool = False) -> None:
    timeout = float(os.environ.get('LUNAEQ_BUILD_TIMEOUT', _LOCK_TIMEOUT))
    deadline = time.monotonic() + timeout
    plan.directory.mkdir(parents=True, exist_ok=True)
    # never unlink the lock file: two processes could lock different inodes
    with open(plan.directory / f'{plan.module_name}.lock', 'a') as lock:
        delay = 0.05
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f'Timed out waiting for the build lock of {plan.library}'
                    ) from None
                time.sleep(delay)
                delay = min(1.0, 1.5 * delay)
        if plan.is_built():
            if not force:
                return
            plan.library.unlink()
        spec = plan.spec
        candidates = [spec.cuda_source]
        if spec.cuda_source_lean and spec.cuda_source_lean != spec.cuda_source:
            candidates.insert(0, spec.cuda_source_lean)
        # the cache may be on a shared file system: compile in the local tmp
        with tempfile.TemporaryDirectory(prefix='sevenn-kernel-') as scratch:
            for index, cuda_source in enumerate(candidates):
                directory = os.path.join(scratch, str(index))
                os.mkdir(directory)
                ok, output = _run_ninja(plan, cuda_source, directory)
                if ok:
                    break
            else:
                raise BuildError([(plan, output)])
            pending = plan.directory / f'.{plan.library.name}.{os.getpid()}'
            try:
                shutil.copyfile(os.path.join(directory, plan.library.name), pending)
                os.replace(pending, plan.library)
            finally:
                pending.unlink(missing_ok=True)


def build(
    plans: Iterable[Plan], jobs: int | None = None, *, force: bool = False
) -> None:
    """Compile the missing libraries of plans, jobs compilers at a time."""
    pending: dict[str, Plan] = {}
    for item in plans:
        if force or not item.is_built():
            pending.setdefault(item.digest, item)
    if not pending:
        return
    cpp_extension.verify_ninja_availability()
    jobs = max(1, min(jobs or default_jobs(), len(pending)))
    failures: list[tuple[Plan, str]] = []

    def run(item: Plan) -> None:
        try:
            _compile(item, force)
        except BuildError as error:
            failures.extend(error.failures)

    if jobs == 1:
        for item in pending.values():
            run(item)
    else:
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(run, pending.values()))
    if failures:
        raise BuildError(failures)


def bind(plan: Plan) -> ModuleType:
    """Import the built library of plan."""
    key = str(plan.library)
    with _BIND_LOCK:
        module = _BOUND.get(key)
        if module is None:
            spec = importlib.util.spec_from_file_location(plan.module_name, key)
            if spec is None or spec.loader is None:
                raise ImportError(f'cannot load kernel library {key}')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _BOUND[key] = module
    return module


def _collectors() -> list[Requests]:
    thread = threading.current_thread()
    # autograd loads the backward kernels in threads that Python did not start
    if isinstance(thread, threading._DummyThread):
        return list(_COLLECTORS)
    return [requests for requests in _COLLECTORS if requests.thread is thread]


def _record(item: Plan) -> None:
    for requests in _collectors():
        requests._plans.setdefault(item.digest, item)


def _load(plan: Plan, setup: Callable[[ModuleType], Any] | None) -> ModuleType:
    build([plan], jobs=1)
    try:
        module = bind(plan)
    except (ImportError, OSError):
        build([plan], jobs=1, force=True)
        module = bind(plan)
    if setup is not None:
        setup(module)
    return module


def load(
    spec: KernelSpec,
    setup: Callable[[ModuleType], Any] | None = None,
    *,
    declare: bool = True,
):
    """plan, build and bind spec; inside collect() only record the plan."""
    item = plan(spec)
    if not deferring():
        _record(item)
        return _load(item, setup)
    if str(item.library) in _BOUND or item.is_built():
        _record(item)
        try:
            return _load(item, setup)
        except Unbuilt:  # raised by setup
            pass
    if declare:
        _record(item)
    return _Deferred(item, setup)


def declare(kernel) -> None:
    """Record a kernel that load(declare=False) returned."""
    if isinstance(kernel, _Deferred) and kernel._module is None:
        _record(kernel._plan)


def deferring() -> bool:
    return any(requests.defer for requests in _collectors())


@contextmanager
def collect(defer: bool = True) -> Iterator[Requests]:
    """Record the plans of every load() in the block; defer their builds."""
    requests = Requests(defer)
    _COLLECTORS.append(requests)
    try:
        yield requests
    finally:
        _COLLECTORS.remove(requests)


def build_for(
    calls: Iterable[Callable[[], Any]],
    jobs: int | None = None,
    plans: Iterable[Plan] = (),
    report: Callable[[int, int], Any] | None = None,
) -> int:
    """Build the kernels that calls request, rerunning the stopped calls."""
    pending, extra = list(calls), list(plans)
    built, idle = 0, False
    while pending or extra:
        stopped = []
        with collect() as requests:
            for call in pending:
                try:
                    call()
                except Unbuilt:
                    stopped.append(call)
            missing = {item.digest: item for item in requests.missing()}
        for item in extra:
            if not item.is_built():
                missing.setdefault(item.digest, item)
        extra = []
        if stopped and not missing:
            # another process may have built them meanwhile
            if idle:
                raise RuntimeError('calls stop at kernels that are built')
            idle = True
            continue
        idle = False
        if report is not None and missing:
            report(len(missing), min(jobs or default_jobs(), len(missing)))
        build(missing.values(), jobs)
        built += len(missing)
        pending = stopped
    return built
