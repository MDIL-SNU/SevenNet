"""The one place where SevenNet patches LunaEquivariance (see install)."""
from __future__ import annotations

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
    return kernels.load(kernel_spec(name, **kwargs))


def install() -> None:
    """Route the kernels of LunaEquivariance through sevenn.nn.kernels."""
    from LunaEquivariance.utils import jit

    original = jit.load_extension
    if original is load_extension:
        return
    installed = version('LunaEquivariance')
    if installed not in SUPPORTED_VERSIONS:
        raise UnsupportedLunaEquivariance(
            f'LunaEquivariance {installed} is installed, but SevenNet supports '
            f'only {", ".join(SUPPORTED_VERSIONS)} (see sevenn/nn/_lunaeq_compat.py)'
        )
    parameters = tuple(inspect.signature(original).parameters)
    if parameters != _LOAD_EXTENSION_PARAMETERS:
        raise UnsupportedLunaEquivariance(
            'LunaEquivariance.utils.jit.load_extension has an unexpected '
            f'signature {parameters}'
        )
    jit.load_extension = load_extension
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith('LunaEquivariance.'):
            continue
        for attribute, value in list(vars(module).items()):
            if value is original:
                setattr(module, attribute, load_extension)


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
