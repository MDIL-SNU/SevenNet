/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
http://lammps.sandia.gov, Sandia National Laboratories
Steve Plimpton, sjplimp@sandia.gov

Copyright (2003) Sandia Corporation.  Under the terms of Contract
DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
certain rights in this software.  This software is distributed under
the GNU General Public License.

See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
PairStyle(jet/e3gnn, PairJetE3GNN)

#else

#ifndef LMP_PAIR_JET_E3GNN
#define LMP_PAIR_JET_E3GNN

#include "pair.h"

#include <torch/torch.h>

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <optional>
#include <vector>

namespace at { namespace cuda { struct CUDAGraph; } }

namespace LAMMPS_NS {
class PairJetE3GNN : public Pair {
private:
  double cutoff;
  double cutoff_square;
  torch::jit::Module model;
  torch::Device device = torch::kCPU;
  int nelements;
  bool print_info = false;

  // multi-rank halo mode (see init_style() and compute()): comm->nprocs > 1
  bool halo = false;
  bool jet_model = false;            // model metadata jet_csr: deployed with jet (prunes the halo rows)
  int num_conv = 0;                  // model metadata: number of convolution layers L
  std::vector<int> node_to_i;        // graph row -> LAMMPS atom index (-1: padding row)
  std::vector<long> halo_pad;        // halo: padded row counts P_0 .. P_L (P_k = rows layer k fills)
  std::vector<long> layer_nout;      // halo: real n_1 .. n_L of the current rebuild
  bigint node_ncalls = -1;           // neighbor->ncalls the halo node set was built for
  void build_halo_nodes();           // freeze the node set for the coming rebuild interval
  std::vector<long> graph_npad;      // halo: padded counts of the captured graph
  torch::Tensor in_emask;            // halo: 1 on the local atoms' atomic_energy rows, else 0

  // grow-only scratch reused every step (see compute())
  std::vector<int> tag_to_graph;     // LAMMPS tag -> graph node index
  std::vector<int> graph_index_to_i; // graph node index -> LAMMPS local index
  std::vector<int> edge_offset;      // per-i edge offsets (OpenMP build)
  torch::Tensor host_type;           // pinned (N) int64
  torch::Tensor host_edge_vec;       // pinned (E, 3) float
  torch::Tensor host_edge_src;       // pinned (E) int32
  torch::Tensor host_edge_dst;       // pinned (E) int32
  torch::Tensor host_out;            // pinned (3N + 8) double: force, energy, virial, edge count

  // CUDA graph replay of the model forward + dE/dr + force/virial reduction
  // (see compute()); SEVENN_CUDA_GRAPH=0 forces the eager path
  bool use_graph = false;
  std::optional<c10::cuda::CUDAStream> stream;
  std::unique_ptr<at::cuda::CUDAGraph> graph;
  long graph_nlocal = -1, graph_ecap = -1;
  torch::Tensor in_type, in_edge_vec, in_edge_src, in_edge_dst; // static graph inputs
  torch::Tensor dev_energy, dev_atomic_energy, dev_dEdr, dev_edge_src, dev_edge_dst,
      dev_force, dev_voigt, dev_virial, dev_out; // device results of the last step

  // edge list built on the GPU by jet_mlip::edge_build inside the graph (see compute());
  // models deployed with `jet_csr: yes` only, SEVENN_GPU_EDGES=0 disables
  bool gpu_edges = false;
  std::optional<c10::OperatorHandle> edge_build_op;
  bigint gpu_ncalls = -1; // neighbor->ncalls of the uploaded candidate list
  torch::Tensor host_x, host_cand_ptr, host_cand_j, host_center, host_owner; // pinned
  torch::Tensor in_x, in_cand_ptr, in_cand_j, in_center, in_owner;           // uploaded per rebuild
  torch::Tensor in_rowptr, in_nbr, in_ctr, in_perm, in_total;                // edge_build outputs (+ identity perm)
  // one rank: the candidate list itself built on the GPU by jet_mlip::cand_build at every neighbor rebuild,
  // so no LAMMPS neighbor list is requested (its CPU build was ~1/4 of the step); SEVENN_GPU_NLIST=0 disables
  bool gpu_nlist = false;
  std::optional<c10::OperatorHandle> cand_build_op;
  std::vector<int> ident; // graph row ii -> local atom ii (gpu_nlist: no list->ilist)
  // GPU edges: force + virial from dE/dr by jet_mlip::force_reduce in one kernel straight into dev_out (else
  // zeros + 2 index_add + voigt rows + cats); SEVENN_FUSED_FORCE=0 disables
  std::optional<c10::OperatorHandle> force_reduce_op;

  // pair_style hybrid/overlay e3gnn d3: D3 launch entry point (see init_style())
  Pair *d3_pair = nullptr;
  void (*d3_prelaunch)(Pair *) = nullptr;

  // SEVENN_TIMING=1 (see compute() and finish())
  bool timing = false;
  cudaEvent_t tev[2];
  double tsum[6] = {};
  long tsteps = 0, tcaptures = 0, trebuilds = 0, tregrows = 0;

public:
  PairJetE3GNN(class LAMMPS *);
  ~PairJetE3GNN();
  void compute(int, int);
  void finish();

  void settings(int, char **);
  // read Atom type string from input script & related coeff
  void coeff(int, char **);
  void allocate();

  void init_style();
  double init_one(int, int);
  void *extract(const char *, int &) override;
};
} // namespace LAMMPS_NS

#endif
#endif
