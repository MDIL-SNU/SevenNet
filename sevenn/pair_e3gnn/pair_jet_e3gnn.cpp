/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://lammps.sandia.gov/, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Yutack Park (SNU)
------------------------------------------------------------------------- */

#include <ATen/ops/from_blob.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <c10/core/Scalar.h>
#include <c10/core/TensorOptions.h>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include <torch/script.h>
#include <torch/torch.h>

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include "pair_jet_e3gnn.h"

using namespace LAMMPS_NS;

// Undefined reference; body in pair_e3gnn_oeq_autograd.cpp to be linked
extern void pair_e3gnn_oeq_register_autograd();

#define INTEGER_TYPE torch::TensorOptions().dtype(torch::kInt64)
#define FLOAT_TYPE torch::TensorOptions().dtype(torch::kFloat)

PairJetE3GNN::PairJetE3GNN(LAMMPS *lmp) : Pair(lmp) {
  // constructor
  no_virial_fdotr_compute = 1;
  const char *print_flag = std::getenv("SEVENN_PRINT_INFO");
  if (print_flag)
    print_info = true;

  if (!torch::cuda::is_available()) // compute() uses CUDA streams and events on every path
    error->all(FLERR, "pair_style jet/e3gnn needs a CUDA device (pair_style e3gnn runs on the CPU)");
  std::string device_name;
  if (torch::cuda::is_available()) {
    device = torch::kCUDA;
    device_name = "CUDA";
  } else {
    device = torch::kCPU;
    device_name = "CPU";
  }

  if (lmp->logfile) {
    fprintf(lmp->logfile, "PairJetE3GNN using device : %s\n", device_name.c_str());
  }

  // CUDA graph replay of the device part of compute(); SEVENN_CUDA_GRAPH=0 disables
  const char *graph_flag = std::getenv("SEVENN_CUDA_GRAPH");
  use_graph = device.is_cuda() && !(graph_flag && std::strcmp(graph_flag, "0") == 0);
  if (device.is_cuda())
    stream = c10::cuda::getStreamFromPool();
  // SEVENN_TIMING=1: per-step host / GPU breakdown of compute(), printed at the end of each run
  const char *timing_flag = std::getenv("SEVENN_TIMING");
  timing = device.is_cuda() && timing_flag && std::strcmp(timing_flag, "0") != 0;
  if (timing) {
    cudaEventCreate(&tev[0]);
    cudaEventCreate(&tev[1]);
  }
}

PairJetE3GNN::~PairJetE3GNN() {
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(cutghost);
    memory->destroy(map);
    // memory->destroy(elements);
  }
}

void PairJetE3GNN::compute(int eflag, int vflag) {
  using clk = std::chrono::steady_clock;
  clk::time_point t0;
  double tstep[6] = {}; // prep, edges, launch, wait, post (host ms), gpu (ms between the events)
  bool captured = false;
  auto lap = [&](int k) {
    if (!timing) return;
    const auto t = clk::now();
    tstep[k] = std::chrono::duration<double, std::milli>(t - t0).count();
    t0 = t;
  };
  if (timing) t0 = clk::now();
  // hybrid/overlay with d3 after e3gnn: one rank starts the D3 work now, so its kernels overlap
  // the edge build below; several ranks start it after the GPU work is launched (d3_start), so
  // the D3 host part (gather, pack, CN allreduce) overlaps the GPU instead. Every rank calls it
  // at the same point of compute(), so the D3 collectives stay matched.
  const bool d3_here = d3_prelaunch && d3_pair->compute_flag;
  if (d3_here && comm->nprocs == 1) d3_prelaunch(d3_pair);
  bool d3_started = !d3_here || comm->nprocs == 1;
  auto d3_start = [&] {
    if (d3_started) return;
    d3_prelaunch(d3_pair);
    d3_started = true;
  };
  // compute
  /*
     This compute function is ispired/modified from stress branch of pair-nequip
     https://github.com/mir-group/pair_nequip
  */
  if (eflag || vflag)
    ev_setup(eflag, vflag);
  else
    evflag = vflag_fdotr = 0;
  // graph mode runs everything on one side stream (capture needs one); eager
  // mode stays on the default stream (FlashTP kernels launch on it)
  c10::cuda::OptionalCUDAStreamGuard stream_guard(
      use_graph ? std::optional<c10::Stream>(*stream) : std::nullopt);

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  // gpu_nlist: no LAMMPS list; graph row ii = local atom ii
  if (gpu_nlist && (int)ident.size() < atom->nlocal) {
    const int n0 = ident.size();
    ident.resize(atom->nlocal);
    for (int k = n0; k < atom->nlocal; k++) ident[k] = k;
  }
  int *ilist = gpu_nlist ? ident.data() : list->ilist;
  const int nloc = gpu_nlist ? atom->nlocal : list->inum; // local atoms = rows [0, nloc)
  const int nall = atom->nlocal + atom->nghost;
  // graph rows: one per tag (halo: hop-ordered groups with padding rows between them, see
  // build_halo_nodes()), [0, ncenters) carry the edges (n_1); on one rank both are the local atoms
  int nlocal = nloc;
  int ncenters = nloc;
  // tag_consecutive() is collective (MPI_Allreduce): every rank calls it, also an empty one
  const bool tags_consecutive = atom->tag_consecutive();
  if (halo && !tags_consecutive)
    error->all(FLERR, "Pair style jet/e3gnn on more than one MPI rank requires consecutive atom tags");
  if (nloc == 0) { d3_start(); return; } // an empty rank (MPI): no energy, no forces; a captured graph stays valid

  // tag ignore PBC
  tagint *tag = atom->tag;

  int *numneigh = gpu_nlist ? nullptr : list->numneigh;      // j loop cond
  int **firstneigh = gpu_nlist ? nullptr : list->firstneigh; // j list

  // tag -> graph row. Tags are 1..natoms in typical runs: a plain
  // vector indexed by tag replaces the per-pair unordered_map lookup.
  // Fallback to the map when tags are not consecutive. -1: j is not a node
  // (a ghost beyond the halo, or, on one rank, the old 'not found').
  std::unordered_map<tagint, int> tag_map;
  if (halo) {
    // the row set (order, padding) is fixed until the next neighbor build; rebuilding it only
    // there is what lets a captured graph survive the rebuilds
    if (neighbor->ncalls != node_ncalls) {
      build_halo_nodes();
      node_ncalls = neighbor->ncalls;
    }
    nlocal = (int)halo_pad[0];
    ncenters = (int)halo_pad[1];
    // atomic_energy has the padded n_L rows: 1 on the local atoms' rows, 0 on the padding
    if (!in_emask.defined() || in_emask.numel() != halo_pad.back())
      in_emask = torch::zeros({halo_pad.back()}, FLOAT_TYPE.device(device));
    in_emask.zero_();
    in_emask.narrow(0, 0, nloc).fill_(1);
  } else if (tags_consecutive) {
    tag_to_graph.assign(atom->natoms + 1, -1);
  }

  const int *node_i = halo ? node_to_i.data() : ilist;
  graph_index_to_i.resize(nlocal);

  // grow-only pinned host buffers (H2D copies below are then truly async)
  const auto pin = torch::TensorOptions().pinned_memory(device.is_cuda());
  const auto i32 = torch::TensorOptions().dtype(torch::kInt32);
  if (host_type.numel() < nlocal)
    host_type = torch::empty({nlocal}, INTEGER_TYPE.merge_in(pin));
  long *node_type = host_type.data_ptr<long>();

  for (int ii = 0; ii < nlocal; ii++) {
    // populate tag_map of the nodes
    const int i = node_i[ii];
    if (i < 0) { // halo padding row: valid type index, no edges
      node_type[ii] = 0;
      continue;
    }
    const int itag = tag[i];
    const int itype = type[i];
    if (!halo) { // halo: build_halo_nodes() already mapped the tags
      if (tags_consecutive)
        tag_to_graph[itag] = ii;
      else
        tag_map[itag] = ii;
      graph_index_to_i[ii] = i;
    }
    node_type[ii] = map[itype];
  }
  lap(0);
  auto tag_lookup = [&](tagint jtag) -> int {
    if (tags_consecutive) return tag_to_graph[jtag];
    const auto found = tag_map.find(jtag);
    return found == tag_map.end() ? -1 : found->second;
  };

  // visit neighbors j of node_i[ii] that are nodes and inside the cutoff
  auto for_edges = [&](int ii, auto &&fn) {
    const int i = node_i[ii];
    if (i < 0) return; // halo padding row
    const int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const int j_graph_idx = tag_lookup(tag[j]);
      if (j_graph_idx < 0) continue;

      // we have to calculate Rij to check cutoff in lammps side
      const double delij[3] = {x[j][0] - x[i][0], x[j][1] - x[i][1],
                               x[j][2] - x[i][2]};
      const double Rij =
          delij[0] * delij[0] + delij[1] * delij[1] + delij[2] * delij[2];
      if (Rij < cutoff_square) fn(j_graph_idx, delij);
    }
  };
  // edge buffers: std::vector-like grow-only pinned tensors instead of the old
  // stack VLAs. src/dst are int32 on host, converted to int64 on the device.
  // Capacities are rounded up to a multiple of 8192: the CUDA graph is
  // captured per bucket, and a neighbor rebuild rarely crosses one.
  auto bucket = [](long e) { return (e + 8191) / 8192 * 8192; };
  float *edge_vec = nullptr; // raw pointers: data_ptr<T>() is too slow per edge
  int *edge_idx_src = nullptr;
  int *edge_idx_dst = nullptr;
  auto grow_edges = [&](long cap) {
    if (!host_edge_vec.defined() || host_edge_vec.size(0) < cap) { // cap may be 0
      host_edge_vec = torch::empty({cap, 3}, FLOAT_TYPE.merge_in(pin));
      host_edge_src = torch::empty({cap}, i32.merge_in(pin));
      host_edge_dst = torch::empty({cap}, i32.merge_in(pin));
    }
    edge_vec = host_edge_vec.data_ptr<float>();
    edge_idx_src = host_edge_src.data_ptr<int>();
    edge_idx_dst = host_edge_dst.data_ptr<int>();
  };
  auto write_edge = [&](int e, int src, int dst, const double *d) {
    edge_idx_src[e] = src;
    edge_idx_dst[e] = dst;
    float *v = edge_vec + 3 * e;
    v[0] = d[0];
    v[1] = d[1];
    v[2] = d[2];
  };

  long nedges = 0;
  // GPU edge path (gpu_edges): the host uploads the neighbor list once per rebuild and only
  // x (and the node types) per step; jet_mlip::edge_build inside the graph writes the edge list
  // (same order as the serial host loop, bitwise the same vec) into in_nbr / in_ctr /
  // in_edge_vec of capacity graph_ecap (rounded to 8192, ~1.14x the edge count). Rows past the
  // edge count are never visited by the conv kernels (rowptr stops at the count), so their
  // dE/dr is exactly 0 and stale indices (< nlocal, valid) reduce nothing; if the count grows
  // past the capacity the model ran on a truncated list: regrow, recapture, recompute.
  const bool gpu = gpu_edges;
  bool realloc = false; // a reallocated graph input invalidates the captured graph
  auto grow = [&](torch::Tensor &t, long rows, long cols, torch::TensorOptions opt) {
    if (t.defined() && t.size(0) >= rows) return false;
    const long n = rows + rows / 4 + 1024; // headroom: nall and the candidate count drift per rebuild
    t = cols ? torch::empty({n, cols}, opt) : torch::empty({n}, opt);
    return true;
  };
  if (gpu) {
    if (neighbor->ncalls != gpu_ncalls) {
      // candidates = the full list masked with NEIGHMASK, in center order; center = node_to_i;
      // owner[j] = graph row of the node with tag[j] (-1: not a node)
      long ncand = 0;
      if (!gpu_nlist)
        for (int ii = 0; ii < ncenters; ii++)
          if (node_i[ii] >= 0) ncand += numneigh[node_i[ii]];
      grow(host_x, nall, 3, torch::TensorOptions().dtype(torch::kDouble).merge_in(pin));
      grow(host_owner, nall, 0, i32.merge_in(pin));
      grow(host_center, ncenters, 0, i32.merge_in(pin));
      grow(host_cand_ptr, ncenters + 1, 0, i32.merge_in(pin));
      grow(host_cand_j, ncand, 0, i32.merge_in(pin));
      realloc |= grow(in_x, nall, 3, torch::TensorOptions().dtype(torch::kDouble).device(device));
      realloc |= grow(in_owner, nall, 0, i32.device(device));
      realloc |= grow(in_center, ncenters, 0, i32.device(device));
      realloc |= grow(in_cand_ptr, ncenters + 1, 0, i32.device(device));
      if (!gpu_nlist) realloc |= grow(in_cand_j, ncand, 0, i32.device(device));
      int *owner = host_owner.data_ptr<int>();
      for (int j = 0; j < nall; j++) owner[j] = tag_lookup(tag[j]);
      int *center = host_center.data_ptr<int>();
      int *cptr = host_cand_ptr.data_ptr<int>();
      int *cj = host_cand_j.data_ptr<int>();
      long k = 0;
      cptr[0] = 0;
      for (int ii = 0; ii < ncenters; ii++) {
        const int i = node_i[ii];
        if (i >= 0 && !gpu_nlist) {
          const int *jlist = firstneigh[i];
          for (int jj = 0; jj < numneigh[i]; jj++) cj[k++] = jlist[jj] & NEIGHMASK;
        }
        center[ii] = i < 0 ? 0 : i; // a padding row: valid index, empty candidate range
        cptr[ii + 1] = k;
      }
      in_owner.narrow(0, 0, nall).copy_(host_owner.narrow(0, 0, nall), true);
      in_center.narrow(0, 0, ncenters).copy_(host_center.narrow(0, 0, ncenters), true);
      if (!gpu_nlist) {
        in_cand_ptr.narrow(0, 0, ncenters + 1).copy_(host_cand_ptr.narrow(0, 0, ncenters + 1), true);
        in_cand_j.narrow(0, 0, ncand).copy_(host_cand_j.narrow(0, 0, ncand), true);
      }
    }
    std::memcpy(host_x.data_ptr<double>(), &x[0][0], sizeof(double) * 3 * nall);
    in_x.narrow(0, 0, nall).copy_(host_x.narrow(0, 0, nall), true);
    if (neighbor->ncalls != gpu_ncalls) {
      if (gpu_nlist) {
        // candidates within cutoff + skin (LAMMPS' list range) from the x just uploaded; same stream, so
        // they are in place before the graph's edge_build reads them
        const double rc = cutoff + neighbor->skin;
        torch::jit::Stack args{in_x.narrow(0, 0, nall), (int64_t)ncenters, rc * rc};
        cand_build_op->callBoxed(args);
        const torch::Tensor cptr_d = args[0].toTensor(), cj_d = args[1].toTensor();
        realloc |= grow(in_cand_j, cj_d.numel(), 0, i32.device(device));
        in_cand_ptr.narrow(0, 0, ncenters + 1).copy_(cptr_d);
        in_cand_j.narrow(0, 0, cj_d.numel()).copy_(cj_d);
      }
      gpu_ncalls = neighbor->ncalls;
      trebuilds++;
    }
  } else if (comm->nthreads > 1) {
    // OpenMP graph build: count edges per i, prefix sum, fill in parallel
    const int nthreads = comm->nthreads;
    edge_offset.assign(ncenters + 1, 0);
#pragma omp parallel for num_threads(nthreads)
    for (int ii = 0; ii < ncenters; ii++) {
      int cnt = 0;
      for_edges(ii, [&](int, const double *) { cnt++; });
      edge_offset[ii + 1] = cnt;
    }
    for (int ii = 0; ii < ncenters; ii++) edge_offset[ii + 1] += edge_offset[ii];
    nedges = edge_offset[ncenters];
    grow_edges(bucket(nedges));
#pragma omp parallel for num_threads(nthreads)
    for (int ii = 0; ii < ncenters; ii++) {
      int e = edge_offset[ii];
      for_edges(ii, [&](int jg, const double *d) { write_edge(e++, ii, jg, d); });
    }
  } else {
    // serial graph build, one pass; the centers' numneigh sum is an exact upper bound
    long ncand = 0;
    for (int ii = 0; ii < ncenters; ii++)
      if (node_i[ii] >= 0) ncand += numneigh[node_i[ii]];
    grow_edges(bucket(ncand));
    for (int ii = 0; ii < ncenters; ii++) {
      for_edges(ii, [&](int jg, const double *d) { write_edge(nedges++, ii, jg, d); });
    }
  }

  lap(1);
  // halo: the captured graph is keyed by the padded row counts P_0..P_L and, below, by the edge
  // capacity; on one rank by nlocal alone
  auto graph_key_differs = [&] {
    if (!halo) return nlocal != graph_nlocal;
    if ((int)graph_npad.size() != num_conv + 1) return true;
    for (int k = 0; k <= num_conv; k++)
      if (halo_pad[k] != graph_npad[k]) return true;
    return false;
  };
  // Keep the captured capacity while the edges fit with less than two buckets of
  // padding: nedges hovering at a bucket edge recaptured the graph every few steps.
  const bool keep_ecap = !graph_key_differs() && nedges <= graph_ecap && graph_ecap - nedges < 2 * 8192;
  long ecap = gpu ? (graph_ecap < 0 ? 8192 : graph_ecap) : keep_ecap ? graph_ecap : bucket(nedges);

  // device part: (edge build,) forward, dE/dr, force + virial reduction. Results land in
  // the dev_* members; under CUDA graph capture they are graph-pool tensors that every
  // replay() refreshes in place. dev_out packs what the host needs into one D2H copy.
  const torch::Tensor layer_tensor =
      halo ? torch::tensor(std::vector<long>(halo_pad.begin() + 1, halo_pad.end())) : torch::Tensor();
  auto device_part = [&](torch::Tensor x_dev, torch::Tensor ev, torch::Tensor src32,
                         torch::Tensor dst32) {
    torch::Dict<std::string, torch::Tensor> input_dict;
    if (gpu) {
      // halo: the x / owner rows and the center / cand_ptr rows are the padded (or grown)
      // capacities, so suffix sizes baked into the capture stay valid across rebuilds
      torch::jit::Stack args{halo ? in_x : in_x.narrow(0, 0, nall),
                             in_cand_ptr.narrow(0, 0, ncenters + 1), in_cand_j,
                             in_center.narrow(0, 0, ncenters), halo ? in_owner : in_owner.narrow(0, 0, nall),
                             cutoff_square, in_rowptr, in_nbr, in_ctr, in_edge_vec, in_total};
      edge_build_op->callBoxed(args);
      in_rowptr.clamp_max_((int)ecap); // count > capacity: visit only what was written (then regrow)
      // the model reuses this CSR (dst-grouped already, so perm is the identity) instead of sorting
      input_dict.insert("jet_rowptr", in_rowptr);
      input_dict.insert("jet_perm", in_perm);
      input_dict.insert("jet_src", in_nbr);
    }
    ev = ev.detach().requires_grad_(true);
    auto edge_index = torch::stack({src32, dst32}).to(torch::kInt64); // model expects int64 (2, nedges)
    input_dict.insert("x", x_dev);
    input_dict.insert("edge_index", edge_index);
    input_dict.insert("edge_vec", ev);
    input_dict.insert("num_atoms", torch::full({1}, (long)nlocal, INTEGER_TYPE.device(device)));
    input_dict.insert("nlocal", torch::full({1}, (long)nloc, INTEGER_TYPE));
    if (halo) // per-layer node counts: nodes are (padded) prefixes, n_k_pad <= n_{k-1}_pad
      input_dict.insert("jet_layer_nout", layer_tensor);

    auto output = model.forward({input_dict}).toGenericDict();
    dev_atomic_energy = output.at("atomic_energy").toTensor();
    // halo: this rank owns the energy of its local atoms only (the ghost nodes' rows are the
    // neighbours' rows of the same graph); the pads are masked out
    dev_energy = halo ? (dev_atomic_energy.reshape({-1}) * in_emask).sum()
                      : output.at("inferred_total_energy").toTensor().squeeze();
    dev_dEdr = torch::autograd::grad({dev_energy}, {ev})[0].to(torch::kFloat);

    torch::NoGradGuard no_grad; // force/virial reduction below needs no graph
    dev_edge_src = edge_index[0];
    dev_edge_dst = edge_index[1];
    if (gpu && force_reduce_op) {
      // one kernel: force rows and virial (double) into dev_out; voigt rows only for vflag_atom (below)
      dev_out = torch::empty({3L * nlocal + 8}, torch::TensorOptions().dtype(torch::kDouble).device(device));
      torch::jit::Stack fr{dev_dEdr.contiguous(), ev.detach(), in_rowptr, in_nbr, dev_out};
      force_reduce_op->callBoxed(fr);
      dev_out.narrow(0, 3L * nlocal, 1).copy_(dev_energy.reshape({1}));
      dev_out.narrow(0, 3L * nlocal + 7, 1).copy_(in_total);
      dev_voigt = torch::Tensor();
      return;
    }
    // force reduction on the device, only (nlocal, 3) comes back to the host. Ghost
    // nodes (halo) get a force on their one LAMMPS image, which reverse comm folds
    // onto the owner.
    dev_force = torch::zeros({nlocal, 3}, dev_dEdr.options());
    dev_force.index_add_(0, dev_edge_src, dev_dEdr);
    dev_force.index_add_(0, dev_edge_dst, dev_dEdr, -1.0);
    // virial from edge contributions: (E, 6) voigt rows and their sum
    auto rij = ev.detach();
    dev_voigt = torch::cat({rij * dev_dEdr,
                            (rij.select(1, 0) * dev_dEdr.select(1, 1)).unsqueeze(-1),
                            (rij.select(1, 1) * dev_dEdr.select(1, 2)).unsqueeze(-1),
                            (rij.select(1, 2) * dev_dEdr.select(1, 0)).unsqueeze(-1)}, 1);
    dev_virial = torch::neg(torch::sum(dev_voigt, 0));
    // one D2H per step: force (3N), energy, virial (6), edge count (GPU edges; 0 otherwise)
    dev_out = torch::cat({dev_force.flatten(), dev_energy.reshape({1}), dev_virial}).to(torch::kDouble);
    dev_out = torch::cat({dev_out, gpu ? in_total.to(torch::kDouble) : torch::zeros({1}, dev_out.options())});
  };
  auto capture = [&](auto &&run) { // warm-up (lazy inits: kernel attributes, cublas, ...) then capture
    at::cuda::MempoolId_t pool{0, 0};
    try {
      for (int i = 0; i < 2; i++) run();
      stream->synchronize();
      // return the warm-up runs' cached blocks before the capture fills its own pool: otherwise both
      // coexist for the capture (7net-omni table, 5632 atoms, H200: a 6.1 GB transient over 4.0 GB steady)
      c10::cuda::CUDACachingAllocator::emptyCache();
      graph = std::make_unique<at::cuda::CUDAGraph>();
      pool = at::cuda::graph_pool_handle(); // own id: CUDAGraph::pool() is unavailable after a failed capture
      graph->capture_begin(pool);
      run();
      graph->capture_end();
      captured = true;
      // return the capture run's leftovers in the eager pool; the graph's private pool stays allocated.
      // 7net-omni exact, 5632 atoms, H200: 5.8 -> 3.8 GB resident.
      c10::cuda::CUDACachingAllocator::emptyCache();
      utils::logmesg(lmp, "PairJetE3GNN: CUDA graph captured (rows {}, edge capacity {})\n", nlocal, ecap);
    } catch (const std::exception &e) {
      // e.g. a host->device copy inside the model (not capturable): eager for the rest of the run.
      // An invalidated capture makes capture_end throw at cudaStreamEndCapture, before it ends the
      // allocator's capture into the graph pool; end and release that pool here, or the next
      // emptyCache aborts the process (captures_underway.empty() assert).
      if (graph) try { graph->capture_end(); } catch (...) {
        const auto dev = c10::cuda::current_device();
        c10::cuda::CUDACachingAllocator::endAllocateToPool(dev, pool);
        c10::cuda::CUDACachingAllocator::releasePool(dev, pool);
      }
      graph.reset();
      use_graph = false;
      cudaGetLastError(); // clear the capture error left by the failing call
      const std::string msg = e.what();
      utils::logmesg(lmp, "PairJetE3GNN: CUDA graph capture failed, using the eager path ({})\n",
                     msg.substr(0, msg.find('\n')));
    }
  };
  auto drop_graph = [&] {
    // Free the old graph's private pool: drop the graph and the dev_* outputs that
    // live in it, then return the cached blocks. The allocator frees dead pools only
    // on an OOM retry, and WSL never reports one (cudaMalloc spills to host memory),
    // so every recapture used to keep its pool.
    graph.reset();
    dev_energy = dev_atomic_energy = dev_dEdr = dev_edge_src = dev_edge_dst = dev_force =
        dev_voigt = dev_virial = dev_out = torch::Tensor();
    c10::cuda::CUDACachingAllocator::emptyCache();
  };
  const long nout = 3L * nlocal + 8;
  if (host_out.numel() < nout)
    host_out = torch::empty({nout}, torch::TensorOptions().dtype(torch::kDouble).merge_in(pin));
  auto d2h = [&] { // the one D2H copy and the one sync of the step
    host_out.narrow(0, 0, nout).copy_(dev_out, true);
    c10::cuda::getCurrentCUDAStream().synchronize();
  };

  if (timing) cudaEventRecord(tev[0], c10::cuda::getCurrentCUDAStream());
  if (gpu) {
    for (;;) {
      if (graph_key_differs() || ecap != graph_ecap || realloc) {
        drop_graph();
        in_type = torch::empty({nlocal}, INTEGER_TYPE.device(device));
        in_rowptr = torch::empty({ncenters + 1}, i32.device(device));
        in_total = torch::empty({1}, i32.device(device));
        in_nbr = torch::zeros({ecap}, i32.device(device)); // tail rows: valid index 0, finite vec
        in_ctr = torch::zeros({ecap}, i32.device(device));
        in_edge_vec = torch::zeros({ecap, 3}, FLOAT_TYPE.device(device));
        in_perm = torch::arange(ecap, i32.device(device));
        graph_nlocal = nlocal;
        graph_npad = halo_pad;
        graph_ecap = ecap;
        realloc = false;
      }
      in_type.copy_(host_type.slice(0, 0, nlocal), true);
      auto run = [&] { device_part(in_type, in_edge_vec, in_ctr, in_nbr); };
      if (use_graph && !graph) capture(run);
      if (graph) graph->replay(); else run();
      if (timing) cudaEventRecord(tev[1], c10::cuda::getCurrentCUDAStream());
      lap(2);
      d3_start(); // the D3 host part now overlaps this GPU work, up to the d2h wait
      d2h();
      lap(3);
      nedges = (long)host_out.data_ptr<double>()[nout - 1];
      if (nedges <= ecap) break;
      ecap = bucket(nedges + nedges / 7);
      tregrows++;
      captured = true; // not a steady-state step
    }
  } else {
    if (use_graph && nlocal > 0) {
      // edges padded to ecap with src = dst = e % ncenters and |r| = cutoff: the
      // XPLOR cutoff is 0 there, the bias-free radial MLP gives W = 0, so a
      // padding edge adds nothing to energy and its dE/dr is 0 (double root of
      // the cutoff at r_cut). Spread over the nodes: the node-centric jet
      // kernels serialize the edges of one node (all padding on one node made
      // the graph 3x slower than eager); build_csr sorts by dst anyway.
      // The node rows are padded in halo mode (in_type spans nlocal) and nout prunes the
      // conv, so the padding edges stay inside the CSR's n_1 rows.
      const double pad[3] = {cutoff, 0.0, 0.0};
      for (long e = nedges; e < ecap; e++) write_edge(e, e % ncenters, e % ncenters, pad);
      if (graph_key_differs() || ecap != graph_ecap || !graph) {
        drop_graph();
        in_type = torch::empty({nlocal}, INTEGER_TYPE.device(device));
        in_edge_vec = torch::empty({ecap, 3}, FLOAT_TYPE.device(device));
        in_edge_src = torch::empty({ecap}, i32.device(device));
        in_edge_dst = torch::empty_like(in_edge_src);
      }
      in_type.copy_(host_type.slice(0, 0, nlocal), true);
      in_edge_vec.copy_(host_edge_vec.slice(0, 0, ecap), true);
      in_edge_src.copy_(host_edge_src.slice(0, 0, ecap), true);
      in_edge_dst.copy_(host_edge_dst.slice(0, 0, ecap), true);
      if (!graph) {
        capture([&] { device_part(in_type, in_edge_vec, in_edge_src, in_edge_dst); });
        if (graph) {
          graph_nlocal = nlocal;
          graph_npad = halo_pad;
          graph_ecap = ecap;
        }
      }
    }
    if (graph) {
      graph->replay();
    } else {
      // H2D: non-blocking copies out of the pinned buffers
      device_part(host_type.slice(0, 0, nlocal).to(device, true),
                  host_edge_vec.slice(0, 0, nedges).to(device, true),
                  host_edge_src.slice(0, 0, nedges).to(device, true),
                  host_edge_dst.slice(0, 0, nedges).to(device, true));
    }
    if (timing) cudaEventRecord(tev[1], c10::cuda::getCurrentCUDAStream());
    lap(2);
    d3_start();
    d2h();
    lap(3);
  }
  if (print_info) {
    std::cout << " Nlocal: " << nlocal << std::endl;
    std::cout << " Nedges: " << nedges << "\n" << std::endl;
  }

  const double *out = host_out.data_ptr<double>();
  eng_vdwl += out[3 * nlocal];
  for (int graph_idx = 0; graph_idx < nlocal; graph_idx++) {
    const int i = graph_index_to_i[graph_idx];
    if (i < 0) continue; // halo padding row
    f[i][0] += out[3 * graph_idx];
    f[i][1] += out[3 * graph_idx + 1];
    f[i][2] += out[3 * graph_idx + 2];
  }

  if (vflag) {
    torch::NoGradGuard no_grad;
    const double *virial_stress = out + 3 * nlocal + 1;
    virial[0] += virial_stress[0];
    virial[1] += virial_stress[1];
    virial[2] += virial_stress[2];
    virial[3] += virial_stress[3];
    virial[4] += virial_stress[5];
    virial[5] += virial_stress[4];

    if (vflag_atom) {
      if (gpu && force_reduce_op) { // fused force path: this step's voigt rows on demand (eager, after the replay)
        const auto rij = in_edge_vec;
        dev_voigt = torch::cat({rij * dev_dEdr,
                                (rij.select(1, 0) * dev_dEdr.select(1, 1)).unsqueeze(-1),
                                (rij.select(1, 1) * dev_dEdr.select(1, 2)).unsqueeze(-1),
                                (rij.select(1, 2) * dev_dEdr.select(1, 0)).unsqueeze(-1)}, 1);
      }
      torch::Tensor per_atom_stress_tensor =
          torch::zeros({nlocal, 6}, dev_voigt.options());
      per_atom_stress_tensor.index_add_(0, dev_edge_dst, dev_voigt);
      auto per_atom_stress_cpu = per_atom_stress_tensor.to(torch::kCPU);
      auto per_atom_stress = per_atom_stress_cpu.accessor<float, 2>();

      // halo: the ghost nodes' rows go to the ghost atoms, LAMMPS reverse-communicates them
      for (int gi = 0; gi < nlocal; gi++) {
        const int i = graph_index_to_i[gi];
        if (i < 0) continue; // halo padding row
        vatom[i][0] += -per_atom_stress[gi][0];
        vatom[i][1] += -per_atom_stress[gi][1];
        vatom[i][2] += -per_atom_stress[gi][2];
        vatom[i][3] += -per_atom_stress[gi][3];
        vatom[i][4] += -per_atom_stress[gi][5];
        vatom[i][5] += -per_atom_stress[gi][4];
      }
    }
  }

  if (eflag_atom) {
    torch::Tensor atomic_energy_tensor =
        dev_atomic_energy.detach().to(torch::kCPU).to(torch::kDouble).view(-1); // halo pruning: n_L = nloc rows
    auto atomic_energy = atomic_energy_tensor.accessor<double, 1>();
    for (int gi = 0; gi < (halo ? nloc : nlocal); gi++) { // local atoms only
      const int i = graph_index_to_i[gi];
      eatom[i] += atomic_energy[gi];
    }
  }
  if (timing) {
    lap(4);
    float gpu_ms = 0;
    cudaEventElapsedTime(&gpu_ms, tev[0], tev[1]);
    tstep[5] = gpu_ms;
    if (captured) { // warm-up + capture: not a steady-state step
      tcaptures++;
    } else {
      for (int k = 0; k < 6; k++) tsum[k] += tstep[k];
      tsteps++;
    }
  }
}

// halo mode: freeze the graph rows for the coming neighbor-list interval (until the next
// rebuild). Shells are the BFS hop count from the local atoms over the full neighbor list as
// built (pairs within cutoff+skin): local atoms hop 0, then hop 1..num_conv. One node per tag,
// taken at its min-hop image. Rows are grouped by hop and ordered by tag inside a group, with
// padding rows between the groups, so that layer k (block k-1) fills rows [0, P_k), which hold
// the hop <= L-k nodes (its real n_k rows) plus padding. P_k - P_{k+1} >= #(hop == L-k) keeps
// every source of the rows visited by layer k+1 inside the previous layer's rows: a row of hop h
// only has sources of hop <= h+1. Pads only change with the capture key (see compute()).
// Exact for the whole interval: a pair within the cutoff at any step was within cutoff+skin
// when the list was built.
void PairJetE3GNN::build_halo_nodes() {
  const int nloc = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  const int natoms = (int)atom->natoms;
  tagint *tag = atom->tag;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  std::vector<int> hop(nall, -1); // by atom index: ghost images have their own hop
  std::vector<int> frontier(nloc), next;
  for (int a = 0; a < nloc; a++) {
    hop[a] = 0;
    frontier[a] = a;
  }
  for (int h = 1; h <= num_conv && !frontier.empty(); h++) {
    next.clear();
    for (int a : frontier) {
      const int *jlist = firstneigh[a];
      const int jnum = numneigh[a];
      for (int jj = 0; jj < jnum; jj++) {
        const int j = jlist[jj] & NEIGHMASK;
        if (j < nloc || hop[j] >= 0) continue; // local atoms are hop 0
        hop[j] = h;
        next.push_back(j);
      }
    }
    frontier.swap(next);
  }

  // one node per tag at its min-hop image (an image of a local atom maps to that local atom)
  std::vector<char> local_tag(natoms + 1, 0);
  for (int a = 0; a < nloc; a++) local_tag[tag[a]] = 1;
  std::vector<int> best(natoms + 1, -1);               // tag -> chosen atom image
  std::vector<int> best_hop(natoms + 1, num_conv + 2); // tag -> its hop
  for (int a = nloc; a < nall; a++) {
    const int h = hop[a];
    if (h < 0) continue; // beyond the L-halo
    const tagint t = tag[a];
    if (local_tag[t]) continue; // a ghost image of a local atom: that node is hop 0
    if (h < best_hop[t]) {
      best_hop[t] = h;
      best[t] = a;
    }
  }

  // hop groups, tag order inside a group: group[0] = local atoms
  std::vector<std::vector<int>> group(num_conv + 1);
  group[0].resize(nloc);
  for (int a = 0; a < nloc; a++) group[0][a] = a;
  for (int a = nloc; a < nall; a++) {
    if (best[tag[a]] == a) group[best_hop[tag[a]]].push_back(a);
  }
  for (int h = 0; h <= num_conv; h++)
    std::sort(group[h].begin(), group[h].end(), [&](int a, int b) { return tag[a] < tag[b]; });

  // real counts n_k = #(hop <= L-k)
  std::vector<long> nreal(num_conv + 2, 0);
  nreal[num_conv] = nloc;
  for (int h = 1; h <= num_conv; h++)
    nreal[num_conv - h] = nreal[num_conv - h + 1] + (long)group[h].size();

  // pads: keep the captured ones while every hop group still fits its slot and the padding is
  // not wasteful (hysteresis: the row numbering must not change under a captured graph)
  auto nb = [](long n) { return (n + n / 16 + 255) / 256 * 256; }; // ~6% + 256 headroom
  bool keep = (int)graph_npad.size() == num_conv + 1;
  for (int k = 0; k < num_conv && keep; k++) // slot [P_{k+1}, P_k) holds hop L-k
    keep = (long)group[num_conv - k].size() <= graph_npad[k] - graph_npad[k + 1];
  keep = keep && nloc <= graph_npad[num_conv];
  for (int k = 0; k <= num_conv && keep; k++)
    keep = graph_npad[k] - nreal[k] <= std::max(1024L, graph_npad[k] / 4);
  if (keep) {
    halo_pad = graph_npad;
  } else {
    halo_pad.assign(num_conv + 1, 0);
    halo_pad[num_conv] = nb(nloc);
    for (int k = num_conv - 1; k >= 1; k--)
      halo_pad[k] = std::max(nb(nreal[k]), halo_pad[k + 1] + (long)group[num_conv - k].size());
    halo_pad[0] = halo_pad[1] + nb((long)group[num_conv].size());
  }

  // row assignment: hop 0 at [0, nloc), hop h at [P_{L-h+1}, ...); the gaps are padding rows
  tag_to_graph.assign(natoms + 1, -1);
  node_to_i.assign((size_t)halo_pad[0], -1);
  int row = 0;
  for (int a : group[0]) {
    node_to_i[row] = a;
    tag_to_graph[tag[a]] = row++;
  }
  for (int h = 1; h <= num_conv; h++) {
    row = (int)halo_pad[num_conv - h + 1];
    for (int a : group[h]) {
      node_to_i[row] = a;
      tag_to_graph[tag[a]] = row++;
    }
  }
  layer_nout.assign(nreal.begin() + 1, nreal.begin() + num_conv + 1);
  graph_index_to_i = node_to_i;
  if (node_ncalls < 0) { // first rebuild of the run: the hop shells (n_0 .. n_L) of this rank
    std::string ns;
    for (int k = 0; k <= num_conv; k++) ns += " " + std::to_string(nreal[k]);
    utils::logmesg(lmp, "PairJetE3GNN: rank {} hop shells n_0..n_{}:{}\n", comm->me, num_conv, ns);
  }
}

void PairJetE3GNN::finish() {
  if (!timing || tsteps == 0) return;
  double m[6];
  for (int k = 0; k < 6; k++) m[k] = tsum[k] / tsteps;
  utils::logmesg(lmp,
                 "PairJetE3GNN timing, ms/step over {} steps ({} capture steps left out): prep {:.3f} edges {:.3f} "
                 "launch {:.3f} wait {:.3f} post {:.3f} | host total {:.3f} | gpu {:.3f}\n",
                 tsteps, tcaptures, m[0], m[1], m[2], m[3], m[4], m[0] + m[1] + m[2] + m[3] + m[4], m[5]);
  if (gpu_edges)
    utils::logmesg(lmp, "PairJetE3GNN GPU edges: {} neighbor-list uploads, {} edge-capacity regrows\n", trebuilds, tregrows);
  for (double &t : tsum) t = 0;
  tsteps = tcaptures = trebuilds = tregrows = 0;
}

// allocate arrays (called from coeff)
void PairJetE3GNN::allocate() {
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  memory->create(cutghost, n + 1, n + 1, "pair:cutghost"); // halo mode: ghost list cutoff
  memory->create(map, n + 1, "pair:map");
}

// global settings for pair_style
void PairJetE3GNN::settings(int narg, char **arg) {
  const std::string option = narg == 1 ? arg[0] : "";
  if (narg > 1 || (narg == 1 && option != "cuda_graph" && option != "disable_cuda_graph")) {
    error->all(FLERR, "Illegal pair_style command");
  }
  // CUDA graph replay is the default on CUDA (SEVENN_CUDA_GRAPH=0 also disables it)
  if (option == "disable_cuda_graph") {
    use_graph = false;
    graph.reset(); // the command can come again after a capture: a kept graph would be replayed on stale inputs
  }
}

void PairJetE3GNN::coeff(int narg, char **arg) {

  if (allocated) {
    error->all(FLERR, "pair_jet_e3gnn coeff called twice");
  }
  allocate();

  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0) {
    error->all(FLERR,
               "jet/e3gnn: first and second input of pair_coeff should be '*'");
  }
  // expected input : pair_coeff * * pot.pth type_name1 type_name2 ...

  std::unordered_map<std::string, std::string> meta_dict = {
      {"chemical_symbols_to_index", ""},
      {"cutoff", ""},
      {"num_conv", ""},
      {"num_species", ""},
      {"model_type", ""},
      {"version", ""},
      {"dtype", ""},
      {"flashTP", "version mismatch"},
      {"oeq", "version mismatch"},
      {"jet_csr", "no"},
      {"time", ""}};

  // model loading from input
  try {
    model = torch::jit::load(std::string(arg[2]), device, meta_dict);
  } catch (const c10::Error &e) {
    error->all(FLERR, "error loading the model, check the path of the model");
  }
  // model = torch::jit::freeze(model); model is already freezed

  torch::jit::setGraphExecutorOptimize(false);
  torch::jit::FusionStrategy strategy;
  // thing about dynamic recompile as tensor shape varies, this is default
  // strategy = {{torch::jit::FusionBehavior::DYNAMIC, 3}};
  strategy = {{torch::jit::FusionBehavior::STATIC, 0}};
  torch::jit::setFusionStrategy(strategy);

  cutoff = std::stod(meta_dict["cutoff"]);
  cutoff_square = cutoff * cutoff;
  // number of convolution layers (the halo depth on more than one rank); absent in
  // models deployed before this key existed: init_style() errors only in halo mode
  num_conv = meta_dict["num_conv"].empty() ? 0 : std::stoi(meta_dict["num_conv"]);

  // to make torch::autograd::grad() works
  if (meta_dict["oeq"] == "yes") {
    pair_e3gnn_oeq_register_autograd();
  }
  // FlashTP launches on the legacy default stream (not capturable, and racy
  // against torch's side stream): eager path only
  if (use_graph && meta_dict["flashTP"] == "yes") {
    use_graph = false;
    utils::logmesg(lmp, "PairJetE3GNN: FlashTP model, CUDA graph disabled\n");
  }

  // GPU edge build: the model must reuse the pair's CSR (jet_csr, sevenn deploy) and
  // libjet_mlip must provide the op (looked up, not linked: the pair builds without it)
  jet_model = meta_dict["jet_csr"] == "yes";
  const char *edges_flag = std::getenv("SEVENN_GPU_EDGES");
  if (device.is_cuda() && meta_dict["jet_csr"] == "yes" && !(edges_flag && std::strcmp(edges_flag, "0") == 0)) {
    edge_build_op = c10::Dispatcher::singleton().findOp({"jet_mlip::edge_build", ""});
    gpu_edges = edge_build_op.has_value();
    cand_build_op = c10::Dispatcher::singleton().findOp({"jet_mlip::cand_build", ""});
    const char *ff_flag = std::getenv("SEVENN_FUSED_FORCE");
    if (!(ff_flag && std::strcmp(ff_flag, "0") == 0))
      force_reduce_op = c10::Dispatcher::singleton().findOp({"jet_mlip::force_reduce", ""});
    utils::logmesg(lmp, gpu_edges ? "PairJetE3GNN: edge list built on the GPU (jet_mlip::edge_build)\n"
                                  : "PairJetE3GNN: jet_mlip::edge_build not registered, edge list built on the host\n");
  }

  if (meta_dict["model_type"].compare("E3_equivariant_model") != 0) {
    error->all(FLERR, "given model type is not E3_equivariant_model");
  }

  std::string chem_str = meta_dict["chemical_symbols_to_index"];
  int ntypes = atom->ntypes;

  auto delim = " ";
  char *tok = std::strtok(const_cast<char *>(chem_str.c_str()), delim);
  std::vector<std::string> chem_vec;
  while (tok != nullptr) {
    chem_vec.push_back(std::string(tok));
    tok = std::strtok(nullptr, delim);
  }

  bool found_flag = false;
  for (int i = 3; i < narg; i++) {
    found_flag = false;
    for (int j = 0; j < chem_vec.size(); j++) {
      if (chem_vec[j].compare(arg[i]) == 0) {
        map[i - 2] = j;
        found_flag = true;
        if (lmp->logfile) // NULL on every rank but 0 (and with -log none)
          fprintf(lmp->logfile, "Chemical specie '%s' is assigned to type %d\n",
                  arg[i], i - 2);
        break;
      }
    }
    if (!found_flag) {
      error->all(FLERR, "Unknown chemical specie is given");
    }
  }

  if (ntypes > narg - 3) {
    error->all(FLERR, "Not enough chemical specie is given. Check pair_coeff "
                      "and types in your data/script");
  }

  for (int i = 1; i <= ntypes; i++) {
    for (int j = 1; j <= ntypes; j++) {
      if ((map[i] >= 0) && (map[j] >= 0)) {
        setflag[i][j] = 1;
        cutsq[i][j] = cutoff * cutoff;
      }
    }
  }

  if (lmp->logfile) {
    fprintf(lmp->logfile, "from sevenn version '%s' ",
            meta_dict["version"].c_str());
    fprintf(lmp->logfile, "%s precision model, deployed: %s\n",
            meta_dict["dtype"].c_str(), meta_dict["time"].c_str());
    fprintf(lmp->logfile, "FlashTP: %s\n",
            meta_dict["flashTP"].c_str());
    fprintf(lmp->logfile, "OEQ: %s\n",
            meta_dict["oeq"].c_str());
  }
}

// init specific to this pair
void PairJetE3GNN::init_style() {
  halo = comm->nprocs > 1;
  if (halo) {
    // L-hop halo replication: every rank runs the single-GPU graph on its local atoms
    // plus the ghosts within num_conv*cutoff, sums the local atoms' energy and leaves
    // the ghost forces to LAMMPS' reverse comm
    if (force->newton_pair == 0)
      error->all(FLERR, "Pair style jet/e3gnn on more than one MPI rank requires newton pair on");
    if (domain->triclinic)
      error->all(FLERR, "Pair style jet/e3gnn on more than one MPI rank supports orthogonal boxes only");
    if (!atom->tag_consecutive())
      error->all(FLERR, "Pair style jet/e3gnn on more than one MPI rank requires consecutive atom tags");
    if (!jet_model) // the halo rows are sized for a model that prunes them layer by layer
      error->all(FLERR, "Pair style jet/e3gnn on more than one MPI rank needs a model deployed with jet "
                        "(sevenn get_model --enable_jet); use e3gnn/parallel for other models");
    if (num_conv < 1)
      error->all(FLERR, "Pair style jet/e3gnn on more than one MPI rank needs the num_conv metadata: "
                        "deploy the model with sevenn get_model");
    // a ghost node at hop h is computed through layer num_conv-h+1, so it needs its own
    // neighbors: communicate every atom within num_conv hops (each at most cutoff+skin)
    comm->cutghostuser = MAX(comm->cutghostuser, num_conv * (cutoff + neighbor->skin));
    ghostneigh = 1; // the neighbor list also gives the ghost atoms' neighbors
    if (comm->me == 0)
      utils::logmesg(lmp, "PairJetE3GNN: {} ranks, {}-hop halo ({} edges, CUDA graph {})\n", comm->nprocs,
                     num_conv, gpu_edges ? "GPU" : "host", use_graph ? "on" : "off");
  }

  // full neighbor list (this is many-body potential); one rank with GPU edges builds its own candidate
  // list on the GPU (jet_mlip::cand_build) and requests none, so LAMMPS only reneighbors (ghosts, sort)
  const char *nlist_flag = std::getenv("SEVENN_GPU_NLIST");
  // neigh_modify exclude: only the LAMMPS list knows the exclusions
  const bool exclusions = neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol;
  gpu_nlist = gpu_edges && !halo && !exclusions && cand_build_op.has_value() &&
              !(nlist_flag && std::strcmp(nlist_flag, "0") == 0);
  if (gpu_nlist)
    utils::logmesg(lmp, "PairJetE3GNN: neighbor list built on the GPU (jet_mlip::cand_build)\n");
  else
    neighbor->add_request(this, halo ? (NeighConst::REQ_FULL | NeighConst::REQ_GHOST) : NeighConst::REQ_FULL);

  // Neighbor::init() zeroes neighbor->ncalls at every run / minimize, so a matching count cannot tell this run's
  // list from the last one (stale candidates, centers and owners after setup's remap / sort): upload on the first
  // compute of every run.
  gpu_ncalls = -1;
  node_ncalls = -1;

  // pair_style hybrid/overlay e3gnn d3: compute() launches the D3 evaluation (see
  // PairD3::launch / launch_multi_async) when d3 comes after e3gnn in the hybrid list, so its
  // own compute() of the same force evaluation only collects the result. On more than one rank
  // it runs after the e3gnn GPU work is launched, so the D3 host part overlaps it. Not under
  // r-RESPA, where the sub-styles can run at different levels.
  d3_prelaunch = nullptr;
  if (force->pair != this && !utils::strmatch(update->integrate_style, "^respa")) {
    int dim;
    Pair *d3 = force->pair_match("d3", 1) ? force->pair_match("d3", 1) : force->pair_match("jet/d3", 1);   // d3 or jet/d3
    if (d3 && force->pair->extract("sevenn_pair_first", dim) == this) {
      d3_pair = d3;
      d3_prelaunch = reinterpret_cast<void (*)(Pair *)>(d3->extract("d3_prelaunch", dim));
    }
  }
}

void *PairJetE3GNN::extract(const char *str, int &dim) {
  dim = 0;
  return std::strcmp(str, "sevenn_pair_first") == 0 ? this : nullptr; // hybrid order probe (init_style)
}

double PairJetE3GNN::init_one(int i, int j) {
  cutghost[i][j] = cutghost[j][i] = cutoff; // ghost list search range (halo mode)
  return cutoff;
}
