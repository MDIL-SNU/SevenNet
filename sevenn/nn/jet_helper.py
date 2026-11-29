"""jet backend: one fused CUDA kernel per convolution layer (Bessel * cutoff
+ radial MLP + spherical harmonics + uvu tensor product + scatter).

Inference (module in eval mode): `JetEdgeEmbedding` only hands the Bessel
coefficients over via `data[KEY.BESSEL_COEFFS]`; `JetConvolution` calls
`jet_mlip::conv_fused` on `edge_vec` directly (no edge_attr / edge_embedding).
Training (train mode): the original EdgeEmbedding math runs and the conv uses
`jet_mlip::tp3`, differentiable to any order wrt x, sh and the radial weights.
State dict keys are identical to the e3nn model (no checkpoint conversion).
"""

import operator
import warnings
from copy import deepcopy
from typing import Final, List, Optional, Tuple

import e3nn.util.jit
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn.math import normalize2mom
from e3nn.nn import Gate
from e3nn.o3 import Irreps, Linear
from e3nn.util.jit import compile_mode

import sevenn._keys as KEY
from sevenn._const import AtomGraphDataType

from .convolution import IrrepsConvolution
from .edge_embedding import BesselBasis, EdgeEmbedding, XPLORCutoff
from .equivariant_gate import EquivariantGate
from .linear import IrrepsLinear
from .self_connection import SelfConnectionIntro, SelfConnectionLinearIntro

try:
    import jet_mlip
    import jet_mlip.ops as jet_ops

    _JET_AVAILABLE = True
except ImportError:
    _JET_AVAILABLE = False


def table_size(radial_table) -> int:
    """radial_table option -> grid points: True = jet_mlip's default size, False = 0
    (exact radial MLP). An int > 1 is taken as the size (benchmarks)."""
    if radial_table is True:
        return int(jet_ops.DEFAULT_RADIAL_TABLE)
    return int(radial_table) if radial_table else 0


def is_jet_available() -> bool:
    # CUDA is not required: the ops fall back to an exact (slow) torch reference
    return _JET_AVAILABLE


def _op_built(name: str) -> bool:
    """`jet_mlip::<name>` is in the built library. Unlike jet_ops.has_op this does
    not ask for a CUDA device: what gets folded into a deployed model must not
    depend on a GPU being visible where it is deployed."""
    return hasattr(torch.ops.jet_mlip, name)


def jet_needed(func):
    def wrapper(*args, **kwargs):
        if is_jet_available():
            return func(*args, **kwargs)
        raise ImportError('jet is not available')

    return wrapper


@compile_mode('script')
class JetEdgeEmbedding(EdgeEmbedding):
    """EdgeEmbedding that skips Bessel / spherical harmonics in eval mode
    (the fused op computes them) and only exposes the Bessel coefficients."""

    @torch.jit.unused
    def _forward_train(self, data: AtomGraphDataType) -> AtomGraphDataType:
        # one kernel for Bessel * cutoff + spherical harmonics (any-order autograd)
        rvec = data[KEY.EDGE_VEC]
        data[KEY.EDGE_LENGTH] = torch.linalg.norm(rvec, dim=-1)
        cut = self.cutoff_function
        data[KEY.EDGE_EMBEDDING], data[KEY.EDGE_ATTR] = jet_ops.edge_embed(
            rvec,
            self.basis_function.coeffs,
            cut.r_on,
            cut.r_cut,
            self.spherical.lmax,
        )
        return data

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        if self.training:
            data = self._forward_train(data)
        else:
            data[KEY.BESSEL_COEFFS] = self.basis_function.coeffs
        return data


@compile_mode('script')
class JetConvolution(nn.Module):
    """Replaces IrrepsConvolution. Keeps `weight_nn` and `denominator`."""

    def __init__(
        self,
        conv: IrrepsConvolution,
        live_irreps: Irreps,
        r_on: float,
        r_cut: float,
        radial_table: int = 0,
        exact_backward: str = 'split',
        layer_idx: int = -1,
    ) -> None:
        super().__init__()
        assert not conv.layer_instantiated, 'already instantiated; cannot patch'
        self.__dict__.update(deepcopy(conv.__dict__))
        self._modules.pop('convolution', None)  # never built
        # interaction block index t of '{t}_convolution', for jet_layer_nout (-1:
        # never pruned)
        self.layer_idx: int = int(layer_idx)
        hs = self.weight_nn_kwargs['hs']
        if self.weight_nn_kwargs['act'] is not F.silu or hs[:3] != [8, 64, 64]:
            raise ValueError(
                'jet needs act_radial=silu and weight_nn [8, 64, 64, *], '
                f'got act={self.weight_nn_kwargs["act"]}, hs={hs}'
            )
        self.cfg = jet_mlip.config_from_sevenn_conv(conv, live_irreps)
        if jet_ops.has_op('conv_fused'):
            jet_ops.config_id(self.cfg)  # fail early if this config is not compiled
        # Compiled config ids differ between jet builds, so a deployed model
        # carries the key and resolves the id once, in the first scripted forward.
        self.cfg_key: str = self.cfg.key
        self.cfg_id: int = -1
        self.r_on = float(r_on)
        self.r_cut = float(r_cut)
        self.act_cst = float(normalize2mom(F.silu).cst)
        self._out_dim: int = self.cfg.out_dim
        self.register_buffer(
            'live_cols', self.cfg.live_weight_cols(), persistent=False
        )
        # Radial table (inference only): W(r) and dW/dr on a uniform grid, built from
        # the trained weights by build_radial_table() -- lazily in eager mode,
        # explicitly before deployment. Buffers are non-persistent: derived, and
        # absent from any checkpoint.
        self.radial_table: int = int(radial_table)
        self.register_buffer('radial_tab', torch.zeros(0), persistent=False)
        # layer2's live weight columns, gathered once with the table (empty: gathered
        # per call)
        self.register_buffer('jet_w3', torch.zeros(0), persistent=False)
        # exact-MLP backward (radial_table = 0 only), fixed at deploy time: 'split' =
        # two kernels (grad of the hidden layer accumulated per edge in a transient E
        # x 64 fp32 buffer), 'recompute' = one kernel that redoes the MLP backward
        # per path group, no buffer
        if exact_backward not in ('split', 'recompute'):
            raise ValueError(
                "exact_backward must be 'split' or 'recompute', "
                f'got {exact_backward!r}'
            )
        if exact_backward != 'split' and self.radial_table > 0:
            raise ValueError(
                "exact_backward='recompute' needs the exact radial MLP "
                '(radial_table=0)'
            )
        self.split_bwd: bool = exact_backward == 'split'
        # eval: the (frozen) denominator folded into the op as a float, set by
        # train(False); train: 1.0 here and out.div(self.denominator) keeps a
        # trainable denominator in the graph
        self.denom: float = 1.0

    @torch.jit.unused
    def build_radial_table(self, coeffs: torch.Tensor) -> None:
        """Fill the radial table from the current weights and the (trained) Bessel
        coeffs (no-op if disabled or already built). fp32 only; re-run if the weights
        change."""
        if self.radial_table <= 0 or self.radial_tab.numel() > 0:
            return
        w = self.weight_nn
        if w is None or w.layer0.weight.dtype != torch.float32:
            return
        self.jet_w3 = w.layer2.weight[:, self.live_cols].detach()
        self.radial_tab = jet_ops.make_radial_table(
            self.cfg,
            w.layer0.weight,
            w.layer1.weight,
            self.jet_w3,
            coeffs,
            self.r_on,
            self.r_cut,
            self.act_cst,
            self.radial_table,
        )

    def train(self, mode: bool = True):
        # the table is derived from the weights: drop it whenever they may change,
        # it is rebuilt on the next eval-mode forward
        if mode:
            self.radial_tab = self.radial_tab[:0]
            self.jet_w3 = self.jet_w3[:0]
        self.denom = 1.0 if mode else float(self.denominator.item())
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # weights loaded after eval(): refresh the folded denominator and drop the
        # table of the old weights (rebuilt on the next eval-mode forward)
        self.radial_tab = self.radial_tab[:0]
        self.jet_w3 = self.jet_w3[:0]
        if not self.training:
            self.denom = float(self.denominator.item())

    def instantiate(self) -> None:
        if self.weight_nn is not None:
            raise ValueError('Weight_nn layer already exists')
        self.weight_nn = self.weight_nn_cls(**self.weight_nn_kwargs)
        self.layer_instantiated = True

    def _csr(
        self,
        data: AtomGraphDataType,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        n_out: int,
        n_rows: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(rowptr, perm, src) int32 of the dst-grouped edge order: built by the
        first conv layer of a step (or given by the caller) and shared through
        `data`; rebuilt only where n_rows differs. n_rows is the number of
        destination rows the built CSR covers: n_out normally, n_1 = nout[0] with
        jet_layer_nout, so that every later layer reuses the prefix rowptr[:n_out+1]
        (edges are dst-grouped, all of them < n_1)."""
        # shape checks guard against a data dict reused with other edges or another
        # n_out
        if (
            KEY.JET_ROWPTR in data
            and data[KEY.JET_ROWPTR].numel() == n_rows + 1
            and data[KEY.JET_PERM].numel() == edge_dst.numel()
        ):
            return (
                data[KEY.JET_ROWPTR][: n_out + 1],
                data[KEY.JET_PERM],
                data[KEY.JET_SRC],
            )
        rowptr, perm = torch.ops.jet_mlip.build_csr(edge_dst, n_rows)
        src = edge_src.to(torch.int32)
        data[KEY.JET_ROWPTR] = rowptr
        data[KEY.JET_PERM] = perm
        data[KEY.JET_SRC] = src
        return rowptr[: n_out + 1], perm, src

    @torch.jit.unused
    def _conv_fused_eager(
        self,
        data,
        x,
        edge_vec,
        src,
        dst,
        w1,
        w2,
        w3,
        coeffs,
        n_out: int,
        n_rows: int,
    ) -> torch.Tensor:
        self.build_radial_table(coeffs)
        csr = None
        # else: torch reference, no CSR
        if x.is_cuda and jet_ops.has_op('conv_fused'):
            rowptr, perm, src = self._csr(data, src, dst, n_out, n_rows)
            csr = (rowptr, perm)
        return jet_ops.conv_fused(
            self.cfg,
            x,
            edge_vec,
            src,
            dst,
            w1,
            w2,
            w3,
            coeffs,
            self.denom,
            self.r_on,
            self.r_cut,
            self.act_cst,
            n_out,
            csr=csr,
            table=self.radial_tab if self.radial_tab.numel() > 0 else None,
            split_bwd=self.split_bwd,
        )

    @torch.jit.unused
    def _forward_train(
        self,
        data: AtomGraphDataType,
        x: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        n_out: int,
    ) -> torch.Tensor:
        sh = data[self.key_filter]
        # prune the (64, NW_full) last-layer weight, not the (E, NW_full) output:
        # advanced-indexing backward on the per-edge tensor was 40 % of a train step.
        nn = self.weight_nn
        h = data[self.key_weight_input]
        for l in (nn.layer0, nn.layer1):
            # e3nn _Layer with act: normalize2mom(silu)(x @ (w / sqrt(h_in*var_in)))
            # * sqrt(var_out), the silu chain fused (fwd / bwd / bwd-bwd kernels)
            h = jet_ops.silu_norm(
                h @ (l.weight / (l.h_in * l.var_in) ** 0.5),
                self.act_cst * l.var_out**0.5,
            )
        l2 = (
            nn.layer2
        )  # e3nn _Layer without act: x @ (w / sqrt(h_in*var_in/var_out))
        w3 = l2.weight[:, self.live_cols] / (l2.h_in * l2.var_in / l2.var_out) ** 0.5
        weight = h @ w3
        if src.numel() == 0:
            return x.new_zeros(n_out, self._out_dim) + (sh.sum() + weight.sum()) * 0
        return jet_ops.tp3(self.cfg, x, sh, weight, src, dst, n_out)

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        assert self.weight_nn is not None, 'Weight_nn is not instantiated'
        x = data[self.key_x]
        n_out = x.shape[0]  # local atoms; ghosts (if any) are appended below
        n_rows = (
            n_out  # rows the shared CSR covers: n_1 with jet_layer_nout, else n_out
        )
        if self.layer_idx >= 0 and KEY.JET_LAYER_NOUT in data:
            # halo pruning (shared interface): block t fills nodes [0, n_{t+1}) only,
            # the rest of the block input is a ghost that later blocks never look at
            assert not self.training, (
                'jet_layer_nout (halo pruning) is inference only'
            )
            nout = data[KEY.JET_LAYER_NOUT]
            assert nout.numel() > self.layer_idx, (
                'jet_layer_nout is shorter than the model: no n_{t+1} for this block'
            )
            n_out = int(nout[self.layer_idx].item())
            n_rows = int(nout[0].item())
        if self.is_parallel:
            x = torch.cat([x, data[KEY.NODE_FEATURE_GHOST]])
        edge_src = data[self.key_edge_idx][1]
        edge_dst = data[self.key_edge_idx][0]

        if self.training:
            out = self._forward_train(data, x, edge_src, edge_dst, n_out)
            out = out.div(self.denominator)
        else:
            edge_vec = data[KEY.EDGE_VEC]
            coeffs = data[KEY.BESSEL_COEFFS]
            # conv_fused differentiates x and edge_vec only (forces); a backward
            # that needs the weight / coefficient grads raises (use train mode)
            w1 = self.weight_nn.layer0.weight
            w2 = self.weight_nn.layer1.weight
            w3 = self.jet_w3
            if w3.numel() == 0:  # no table (yet)
                w3 = self.weight_nn.layer2.weight[:, self.live_cols]
            if edge_src.numel() == 0:
                out = x.new_zeros(n_out, self._out_dim)
                out = out + (edge_vec.sum() + x.sum()) * 0  # keep in graph
            elif torch.jit.is_scripting():
                # once per process; raises if this build lacks the config
                if self.cfg_id < 0:
                    self.cfg_id = torch.ops.jet_mlip.config_index(self.cfg_key)
                rowptr, perm, src = self._csr(
                    data, edge_src, edge_dst, n_out, n_rows
                )
                tab: Optional[torch.Tensor] = None
                if self.radial_tab.numel() > 0:
                    tab = self.radial_tab
                out = torch.ops.jet_mlip.conv_fused(
                    x,
                    edge_vec,
                    src,
                    rowptr,
                    perm,
                    w1,
                    w2,
                    w3,
                    coeffs,
                    self.denom,
                    self.r_on,
                    self.r_cut,
                    self.act_cst,
                    self.cfg_id,
                    tab,
                    self.split_bwd,
                )
            else:
                out = self._conv_fused_eager(
                    data,
                    x,
                    edge_vec,
                    edge_src,
                    edge_dst,
                    w1,
                    w2,
                    w3,
                    coeffs,
                    n_out,
                    n_rows,
                )

        data[self.key_x] = out
        return data


class _JetFolded:
    """Mixin of the jet glue modules: `jet_w` (and `jet_b`) are inference weights
    folded from the e3nn module's trained ones (non-persistent buffers), built by
    build_jet_weight(): lazily in eager mode, by optimize_for_inference before
    deploy; dropped in train mode (the e3nn module runs there). State dict unchanged.
    Subclasses annotate jet_paths and jet_ready (TorchScript reads the concrete
    class's annotations only). jet_ready (the weights are built) is Final: a constant
    when scripted, so a deployed module compiles one branch only and freezing drops
    the other one's weights (a run-time check on jet_w kept both: 7net-omni deploy
    424 -> 342 MB)."""

    def _jet_init(self, src: nn.Module) -> None:
        nn.Module.__init__(self)
        assert not src.layer_instantiated, 'already instantiated; cannot patch'
        self.__dict__.update(deepcopy(src.__dict__))
        self.jet_paths = []
        self.jet_dim_out: int = 0
        self.jet_ready = False
        self.register_buffer('jet_w', torch.zeros(0), persistent=False)
        self.register_buffer('jet_b', torch.zeros(0), persistent=False)

    # -> (W, paths, bias table or None) or None
    def _jet_fold(self, mod: Optional[nn.Module]):
        raise NotImplementedError

    @torch.jit.unused
    def build_jet_weight(self) -> None:
        """Fill jet_w (jet_b) from the current weights (no-op if built, not fp32, or
        the op is missing)."""
        mod = (
            self.fc_tensor_product
            if isinstance(self, SelfConnectionIntro)
            else self.linear
        )
        if (
            self.jet_w.numel() > 0
            or mod is None
            or mod.weight.dtype != torch.float32
            or not _op_built('species_linear')
        ):
            return
        r = self._jet_fold(mod)
        if r is not None:
            self.jet_w, self.jet_paths = r[0].detach().contiguous(), r[1]
            if len(r) > 2 and r[2] is not None:
                self.jet_b = r[2].detach().contiguous()
            self.jet_dim_out = mod.irreps_out.dim
            self.jet_ready = True

    def _drop_jet_weight(self) -> None:
        # derived from the weights: rebuilt on the next eval-mode forward
        self.jet_ready = False
        self.jet_w = self.jet_w[:0]
        self.jet_b = self.jet_b[:0]

    def train(self, mode: bool = True):
        if mode:
            self._drop_jet_weight()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._drop_jet_weight()


@compile_mode('script')
class JetSelfConnectionIntro(_JetFolded, SelfConnectionIntro):
    """'nequip' self-connection: the e3nn TP of x with the one-hot species is one
    linear map per species and irrep, run as jet_mlip::species_linear in eval mode
    (fp32 CUDA)."""

    jet_paths: List[int]
    jet_ready: Final[bool]

    def __init__(self, sc: SelfConnectionIntro) -> None:
        self._jet_init(sc)

    @torch.jit.unused
    def _jet_fold(self, mod):
        return jet_ops.species_linear_weight(mod)

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        assert self.fc_tensor_product is not None, 'Layer is not instantiated'
        x = data[self.key_x]
        operand = data[self.key_operand]
        if operand.shape[0] != x.shape[0]:
            # halo pruning: node attributes cover all nodes, x only the live rows
            operand = operand[: x.shape[0]]
        if not self.training and not torch.jit.is_scripting() and x.is_cuda:
            self.build_jet_weight()
        # scripted: jet_ready is a constant, the e3nn branch is not compiled
        if self.jet_ready and (
            torch.jit.is_scripting() or (x.is_cuda and x.dtype == torch.float32)
        ):
            if KEY.ATOM_TYPE in data:  # species index, the input of the one-hot
                species = data[KEY.ATOM_TYPE][: x.shape[0]]
            else:
                species = operand.argmax(-1)
            out = torch.ops.jet_mlip.species_linear(
                x, species, self.jet_w, self.jet_paths, self.jet_dim_out
            )
        else:
            out = self.fc_tensor_product(x, operand)
        data[KEY.SELF_CONNECTION_TEMP] = out
        return data


@compile_mode('script')
class JetSelfConnectionLinearIntro(_JetFolded, SelfConnectionLinearIntro):
    """'linear' self-connection (e3nn Linear) as jet_mlip::species_linear (one shared
    weight) in eval mode."""

    jet_paths: List[int]
    jet_ready: Final[bool]

    def __init__(self, sc: SelfConnectionLinearIntro) -> None:
        self._jet_init(sc)

    @torch.jit.unused
    def _jet_fold(self, mod):
        return jet_ops.linear_weight(mod)

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        assert self.linear is not None, 'Layer is not instantiated'
        x = data[self.key_x]
        if not self.training and not torch.jit.is_scripting() and x.is_cuda:
            self.build_jet_weight()
        if self.jet_ready and (
            torch.jit.is_scripting() or (x.is_cuda and x.dtype == torch.float32)
        ):
            out = torch.ops.jet_mlip.species_linear(
                x, None, self.jet_w, self.jet_paths, self.jet_dim_out
            )
        else:
            out = self.linear(x)
        data[KEY.SELF_CONNECTION_TEMP] = out
        return data


@compile_mode('script')
class JetLinear(_JetFolded, IrrepsLinear):
    """IrrepsLinear (e3nn Linear) as jet_mlip::species_linear (one shared weight) in
    eval mode on non-batch data; a modal linear's one-hot input block becomes a bias
    (one_hot(modal) @ jet_b) instead of a cat to x."""

    jet_paths: List[int]
    jet_ready: Final[bool]

    def __init__(self, lin: IrrepsLinear) -> None:
        self._jet_init(lin)

    @torch.jit.unused
    def _jet_fold(self, mod):
        return jet_ops.linear_weight(
            mod, self.num_modalities if self.num_modalities > 1 else 0
        )

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        assert self.linear is not None, 'Layer is not instantiated'
        x = data[self.key_input]
        if not self.training and not torch.jit.is_scripting() and x.is_cuda:
            self.build_jet_weight()
        if (
            self.jet_ready
            and not self._is_batch_data
            and (
                torch.jit.is_scripting() or (x.is_cuda and x.dtype == torch.float32)
            )
        ):
            bias: Optional[torch.Tensor] = None
            if self.num_modalities > 1:
                bias = (
                    data[self.key_modal_attr].reshape(1, -1).to(x.dtype) @ self.jet_b
                ).reshape(-1)
            data[self.key_output] = torch.ops.jet_mlip.species_linear(
                x, None, self.jet_w, self.jet_paths, self.jet_dim_out, bias
            )
        else:
            if self.num_modalities > 1:
                data = self._patch_modal_to_data(data)
            data[self.key_output] = self.linear(data[self.key_input])
        return data


@compile_mode('script')
class JetGate(EquivariantGate):
    """EquivariantGate (e3nn Gate) as jet_mlip::gate in eval mode: one kernel per
    direction instead of the Extract / activation / elementwise-product / cat chain.
    Tables are structural (no weights)."""

    def __init__(self, g: EquivariantGate) -> None:
        nn.Module.__init__(self)
        self.__dict__.update(deepcopy(g.__dict__))
        t = jet_ops.gate_tables(self.gate) if _op_built('gate') else None
        for name, v in zip(
            ('jet_fi', 'jet_ff', 'jet_bi', 'jet_bf'),
            t if t is not None else [torch.zeros(0)] * 4,
        ):
            self.register_buffer(name, v, persistent=False)

    def forward(self, data: AtomGraphDataType) -> AtomGraphDataType:
        x = data[self.key_x]
        if (
            not self.training
            and self.jet_fi.numel() > 0
            and (
                torch.jit.is_scripting() or (x.is_cuda and x.dtype == torch.float32)
            )
        ):
            data[self.key_x] = torch.ops.jet_mlip.gate(
                x, self.jet_fi, self.jet_ff, self.jet_bi, self.jet_bf
            )
        else:
            data[self.key_x] = self.gate(x)
        return data


def patch_glue(module: nn.Module) -> Optional[nn.Module]:
    """jet replacement of an e3nn glue module of the interaction blocks / readout,
    None to keep it."""
    t = type(module)
    if t is SelfConnectionIntro and module.key_operand == KEY.NODE_ATTR:
        return JetSelfConnectionIntro(module)
    if t is SelfConnectionLinearIntro:
        return JetSelfConnectionLinearIntro(module)
    if t is IrrepsLinear:
        return JetLinear(module)
    if t is EquivariantGate:
        return JetGate(module)
    return None


# ---- inference-time rewrites of the e3nn glue (forward bitwise identical)
# ----------------
@compile_mode('script')
class _Split(nn.Module):
    """Gate's _Sortcut (e3nn Extract: zero-fill + copy per output) when the three
    outputs are consecutive input ranges: views instead, so the backward is one
    cat."""

    def __init__(self, sizes: List[int]) -> None:
        super().__init__()
        self.sizes = sizes

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b, c = torch.split(x, self.sizes, -1)
        return a, b, c


def _split_gate(gate: Gate) -> None:
    cut = gate.sc.cut
    want, i = [], 0
    for ins in cut.instructions:
        want.append(tuple(range(i, i + len(ins))))
        i += len(ins)
    if list(cut.instructions) != want or i != len(cut.irreps_in) or len(want) != 3:
        return  # outputs are not consecutive input ranges: keep e3nn's Extract
    gate.sc = _Split([sum(cut.irreps_in[k].dim for k in ins) for ins in want])


def _split_linear(lin: Linear) -> None:
    """Rebuild e3nn's fx graph with the per-irrep `x.narrow`s replaced by one `split`
    + getitems. Same views in the forward; the backward becomes one cat instead of a
    zero-filled full-size copy per irrep summed with adds."""
    from e3nn.o3._linear import _codegen_linear

    if lin.weight.dim() != 1 or len(lin.irreps_in) < 2:
        # f_in/f_out layouts never built by sevenn; single irrep has no narrow
        return
    gm, _, _ = _codegen_linear(
        lin.irreps_in,
        lin.irreps_out,
        lin.instructions,
        None,
        None,
        shared_weights=lin.shared_weights,
        optimize_einsums=lin._optimize_einsums,
    )
    g = gm.graph

    def root(n):
        while n.op != 'placeholder':
            n = n.args[0]
        return n.target

    narrows = [
        n
        for n in g.nodes
        if n.op == 'call_method'
        and n.target == 'narrow'
        and n.args[1] == -1
        and root(n) == 'x'
    ]
    if not narrows:
        return
    base = narrows[0].args[0]
    narrows.sort(key=lambda n: n.args[2])
    if (
        any(n.args[0] is not base for n in narrows)
        or narrows[0].args[2] != 0
        or any(
            a.args[2] + a.args[3] != b.args[2] for a, b in zip(narrows, narrows[1:])
        )
        or narrows[-1].args[2] + narrows[-1].args[3] != lin.irreps_in.dim
    ):
        return  # not a tiling of the input: keep e3nn's graph
    with g.inserting_before(narrows[0]):
        parts = g.call_method('split', (base, [n.args[3] for n in narrows], -1))
    for k, n in enumerate(narrows):
        with g.inserting_before(n):
            item = g.call_function(operator.getitem, (parts, k))
        n.replace_all_uses_with(item)
        g.erase_node(n)
    g.lint()
    gm.recompile()
    # as CodeGenMixin._codegen_register
    if e3nn.get_optimization_defaults()['jit_mode'] == 'script':
        gm = e3nn.util.jit.compile(gm, recurse=False)
    # swaps the submodule; it stays listed in lin.__codegen__
    lin._compiled_main = gm


def optimize_for_inference(model: nn.Module) -> nn.Module:
    """In-place, for jet inference models (before deploy): e3nn
    Linear input narrows -> split, Gate Extract -> split views (forward bitwise
    identical), and the species_linear weights of the jet self-connections / linears
    built (fp32 rounding level). state_dict keys unchanged; a module that cannot be
    rewritten is left as it is."""
    for mod in model.modules():
        try:
            if isinstance(mod, Linear):
                _split_linear(mod)
            elif isinstance(mod, Gate):
                _split_gate(mod)
            elif isinstance(mod, _JetFolded):
                mod.build_jet_weight()
        # defensive, the model still works unrewritten
        except Exception as e:  # pragma: no cover
            warnings.warn(
                f'jet optimize_for_inference: {type(mod).__name__} left as is ({e})'
            )
    return model


@jet_needed
def patch_edge_embedding(edge_embedding: EdgeEmbedding) -> JetEdgeEmbedding:
    if not isinstance(edge_embedding.basis_function, BesselBasis):
        raise ValueError('jet supports only the bessel radial basis')
    if not isinstance(edge_embedding.cutoff_function, XPLORCutoff):
        raise ValueError('jet supports only the XPLOR cutoff function')
    sph = edge_embedding.spherical
    if not (sph.sph.normalize and sph.normalization == 'component'):
        raise ValueError(
            'jet supports only normalize=True, component-normalized '
            'spherical harmonics'
        )
    return JetEdgeEmbedding(
        edge_embedding.basis_function,
        edge_embedding.cutoff_function,
        edge_embedding.spherical,
    )


@jet_needed
def patch_convolution(
    irreps_convolution: IrrepsConvolution,
    live_irreps: Optional[Irreps],
    edge_embedding: EdgeEmbedding,
    radial_table: int = 0,
    exact_backward: str = 'split',
    layer_idx: int = -1,
) -> JetConvolution:
    cut = edge_embedding.cutoff_function
    assert isinstance(cut, XPLORCutoff), 'patch_edge_embedding validates this'
    return JetConvolution(
        irreps_convolution,
        live_irreps,
        cut.r_on,
        cut.r_cut,
        radial_table,
        exact_backward,
        layer_idx,
    )
