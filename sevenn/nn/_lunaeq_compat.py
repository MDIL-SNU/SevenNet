"""The one place where SevenNet patches LunaEquivariance (see install)."""
from __future__ import annotations

import functools
import inspect
import sys
import threading
from importlib.metadata import version
from pathlib import Path

from . import kernels

SUPPORTED_VERSIONS = ('0.3.0',)

_LOAD_EXTENSION_PARAMETERS = (
    'name', 'cpp_sources', 'cuda_sources', 'extra_cflags', 'extra_cuda_cflags',
    'extra_include_paths', 'no_implicit_headers',
)
_EXTENSION_HEADER = '#include <torch/extension.h>'
_LEAN_HEADERS = '#include <torch/types.h>\n#include <torch/csrc/utils/pybind.h>'
_GRAPH_BUILD_LOCK = threading.Lock()
_PROBING = threading.local()


class UnsupportedLunaEquivariance(ImportError):
    pass


def kernel_spec(
    name,
    *,
    cpp_sources='',
    cuda_sources='',
    extra_cflags=(),
    extra_cuda_cflags=(),
    extra_include_paths=(),
    no_implicit_headers=False,
) -> kernels.KernelSpec:
    """KernelSpec of a jit.load_extension request."""
    if not no_implicit_headers:
        cpp_sources = _EXTENSION_HEADER + '\n' + cpp_sources
        if cuda_sources:
            cuda_sources = (
                '#include <torch/types.h>\n#include <cuda.h>\n'
                '#include <cuda_runtime.h>\n' + cuda_sources
            )
    if cuda_sources and cpp_sources.strip() in ('', _EXTENSION_HEADER):
        cpp_sources = ''
    lean = cuda_sources.replace(_EXTENSION_HEADER, _LEAN_HEADERS)
    fingerprint = []
    for include in extra_include_paths:
        header = Path(include) / 'cutlass' / 'version.h'
        if header.is_file():
            fingerprint.append(header.read_text())
    return kernels.KernelSpec(
        name,
        cuda_source=cuda_sources,
        cpp_source=cpp_sources,
        cflags=tuple(extra_cflags),
        cuda_cflags=tuple(extra_cuda_cflags),
        include_dirs=tuple(str(path) for path in extra_include_paths),
        cuda_source_lean='' if lean == cuda_sources else lean,
        fingerprint=tuple(fingerprint),
    )


def load_extension(name, **kwargs):
    # jit.load_extension keys on sys.version and builds one kernel per call
    spec = kernel_spec(name, **kwargs)
    if getattr(_PROBING, 'on', False) and kernels.deferring():
        plan = kernels.plan(spec)
        if not plan.is_built():
            raise kernels.Unbuilt(plan)
    return kernels.load(spec, declare=False)


class _Deferred:
    def __init__(self, resolve):
        self.__dict__.update(_resolve=resolve, _value=None)

    def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        if self._value is None:
            value = self._resolve()
            self.__dict__.update(
                (k, v) for k, v in vars(value).items() if not k.startswith('__')
            )
            self.__dict__['_value'] = value
        return getattr(self._value, name)


def _deferrable(loader):
    # the loaders read the module at once, which a deferred kernel cannot give
    @functools.wraps(loader)
    def load(name_prefix, source, **kwargs):
        if not kernels.deferring():
            return loader(name_prefix, source, **kwargs)
        if 'LUNAEQ_AUXILIARY_STREAMS' in source:
            from LunaEquivariance.utils.streams import get_stream_pool

            kernels.declare(get_stream_pool())
        resolve = functools.partial(loader, name_prefix, source, **kwargs)
        _PROBING.on = True
        try:
            return resolve()
        except kernels.Unbuilt:
            return _Deferred(resolve)
        finally:
            _PROBING.on = False

    return load


def check_version(installed: str) -> None:
    if installed.split('+')[0] not in SUPPORTED_VERSIONS:
        raise UnsupportedLunaEquivariance(
            f'LunaEquivariance {installed} is installed, but SevenNet supports '
            f'only {", ".join(SUPPORTED_VERSIONS)} (see sevenn/nn/_lunaeq_compat.py)'
        )


def install() -> None:
    """Route the kernels of LunaEquivariance through sevenn.nn.kernels."""
    from LunaEquivariance.utils import extension, jit

    original = jit.load_extension
    if original is load_extension:
        return
    check_version(version('LunaEquivariance'))
    replaced = {original: load_extension}
    expected = {original: _LOAD_EXTENSION_PARAMETERS}
    for loader in (extension.load_tp_extension, extension.load_cuda_extension):
        replaced[loader] = _deferrable(loader)
        expected[loader] = ('name_prefix', 'source')
    for function, names in expected.items():
        parameters = tuple(inspect.signature(function).parameters)
        if parameters[:len(names)] != names:
            raise UnsupportedLunaEquivariance(
                f'LunaEquivariance {function.__name__} has an unexpected '
                f'signature {parameters}'
            )
    # LunaEquivariance imports the loaders by name: rebind every reference
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith('LunaEquivariance.'):
            continue
        for attribute, value in list(vars(module).items()):
            if inspect.isfunction(value) and value in replaced:
                setattr(module, attribute, replaced[value])


def make_graph(edge_src, edge_dst, num_nodes, segment_edges=0):
    import LunaEquivariance.lunatp.graph as luna_graph

    with _GRAPH_BUILD_LOCK:
        if not segment_edges:
            return luna_graph.make_graph(edge_src, edge_dst, num_nodes)
        # LunaEquivariance 0.3.0 reads the segment size from the module.
        default = luna_graph._SOURCE_SEGMENT_EDGES
        luna_graph._SOURCE_SEGMENT_EDGES = segment_edges
        try:
            return luna_graph.make_graph(edge_src, edge_dst, num_nodes)
        finally:
            luna_graph._SOURCE_SEGMENT_EDGES = default
