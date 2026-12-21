/*******************************************************************************
* Copyright 2021 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "oneapi/dal/backend/interop/common.hpp"
#include "oneapi/dal/backend/interop/table_conversion.hpp"
#include "oneapi/dal/algo/dbscan/backend/cpu/compute_kernel.hpp"
#include "oneapi/dal/algo/dbscan/backend/fill_core_flags.hpp"
#include "oneapi/dal/algo/dbscan/backend/neighborhood_metric.hpp"
#include "oneapi/dal/backend/communicator.hpp"
#include "oneapi/dal/detail/error_messages.hpp"
#include "oneapi/dal/detail/threading.hpp"
#include "oneapi/dal/exceptions.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <daal/src/algorithms/dbscan/dbscan_kernel.h>

namespace oneapi::dal::dbscan::backend {

using dal::backend::context_cpu;

using descriptor_t = detail::descriptor_base<task::clustering>;
using result_t = compute_result<task::clustering>;
using input_t = compute_input<task::clustering>;

namespace daal_dbscan = daal::algorithms::dbscan;
namespace interop = dal::backend::interop;
namespace spmd = dal::preview::spmd;
namespace de = dal::detail;

template <typename Float, daal::internal::CpuType Cpu>
using daal_dbscan_default_dense_t =
    daal_dbscan::internal::DBSCANBatchKernel<Float, daal_dbscan::defaultDense, Cpu>;

template <typename Float, daal::internal::CpuType Cpu>
class dbscan_compute_wrapper {
public:
    template <typename... Args>
    auto compute(bool mem_save_mode, Args&&... args) {
        if (mem_save_mode == false) {
            return daal_dbscan::internal::DBSCANBatchKernel<Float, daal_dbscan::defaultDense, Cpu>{}
                .computeNoMemSave(std::forward<Args>(args)...);
        }
        return daal_dbscan::internal::DBSCANBatchKernel<Float, daal_dbscan::defaultDense, Cpu>{}
            .computeMemSave(std::forward<Args>(args)...);
    }
};

static daal::algorithms::internal::PairwiseDistanceType convert_metric(distance_metric metric) {
    using daal::algorithms::internal::PairwiseDistanceType;
    switch (metric) {
        case distance_metric::euclidean: return PairwiseDistanceType::euclidean;
        case distance_metric::manhattan: return PairwiseDistanceType::manhattan;
        case distance_metric::minkowski: return PairwiseDistanceType::minkowski;
        case distance_metric::chebyshev: return PairwiseDistanceType::chebyshev;
        case distance_metric::cosine: return PairwiseDistanceType::cosine;
    }
    throw invalid_argument(dal::detail::error_messages::unknown_distance_type());
}

template <typename Float>
static result_t call_daal_kernel(const context_cpu& ctx,
                                 const descriptor_t& desc,
                                 const table& data,
                                 const table& weights) {
    const std::int64_t row_count = data.get_row_count();
    const std::int64_t column_count = data.get_column_count();

    const double epsilon = desc.get_epsilon();
    const std::int64_t min_observations = desc.get_min_observations();

    daal_dbscan::Parameter par(epsilon, dal::detail::integral_cast<std::size_t>(min_observations));
    par.memorySavingMode = desc.get_mem_save_mode();
    // The core flags are filled from the core indices.
    if (desc.get_result_options().test(result_options::core_observation_indices) ||
        desc.get_result_options().test(result_options::core_flags)) {
        par.resultsToCompute = daal_dbscan::computeCoreIndices;
    }
    if (desc.get_result_options().test(result_options::core_observations)) {
        par.resultsToCompute |= daal_dbscan::computeCoreObservations;
    }

    const auto daal_data = interop::convert_to_daal_table<Float>(data);
    const auto daal_weights = interop::convert_to_daal_table<Float>(weights);

    array<int> arr_responses = array<int>::empty(row_count * 1);
    array<int> arr_cluster_count = array<int>::empty(1);

    const auto daal_responses = interop::convert_to_daal_homogen_table(arr_responses, row_count, 1);
    const auto daal_core_observation_indices = interop::empty_daal_homogen_table<int>(1);
    const auto daal_core_observations = interop::empty_daal_homogen_table<Float>(column_count);
    const auto daal_cluster_count = interop::convert_to_daal_homogen_table(arr_cluster_count, 1, 1);

    interop::status_to_exception(interop::call_daal_kernel<Float, dbscan_compute_wrapper>(
        ctx,
        par.memorySavingMode,
        daal_data.get(),
        daal_weights.get(),
        daal_responses.get(),
        daal_cluster_count.get(),
        daal_core_observation_indices.get(),
        daal_core_observations.get(),
        &par,
        convert_metric(desc.get_metric()),
        desc.get_degree()));

    auto core_observation_indices =
        interop::convert_from_daal_homogen_table<int>(daal_core_observation_indices);
    auto core_observations =
        interop::convert_from_daal_homogen_table<Float>(daal_core_observations);
    auto results = result_t()
                       .set_cluster_count(arr_cluster_count[0])
                       .set_result_options(desc.get_result_options());

    if (desc.get_result_options().test(result_options::responses)) {
        results.set_responses(dal::homogen_table::wrap(arr_responses, row_count, 1));
    }
    if (desc.get_result_options().test(result_options::core_flags)) {
        auto arr_core_flags = fill_core_flags(core_observation_indices, row_count);
        results.set_core_flags(dal::homogen_table::wrap(arr_core_flags, row_count, 1));
    }

    if (desc.get_result_options().test(result_options::core_observation_indices)) {
        results.set_core_observation_indices(core_observation_indices);
    }

    if (desc.get_result_options().test(result_options::core_observations)) {
        results.set_core_observations(core_observations);
    }

    return results;
}

/// The distance of rows `a` and `b` in the accumulated form of `Kind`.
template <distance_kind Kind, typename Float>
inline Float accumulated_distance(const Float* a,
                                  const Float* b,
                                  std::int64_t column_count,
                                  Float degree) {
    Float acc = 0;
    for (std::int64_t k = 0; k < column_count; ++k) {
        const Float diff = std::abs(a[k] - b[k]);
        if constexpr (Kind == distance_kind::squared_l2) {
            acc += diff * diff;
        }
        else if constexpr (Kind == distance_kind::l1) {
            acc += diff;
        }
        else if constexpr (Kind == distance_kind::lp) {
            acc += std::pow(diff, degree);
        }
        else if constexpr (Kind == distance_kind::linf) {
            acc = std::max(acc, diff);
        }
        else {
            acc -= a[k] * b[k];
        }
    }
    return acc;
}

/// Scale every row to unit L2 norm; zero rows stay zero, as on GPU.
template <typename Float>
static void normalize_rows(Float* data, std::int64_t row_count, std::int64_t column_count) {
    de::threader_for(row_count, 1, [&](std::int64_t i) {
        Float* row = data + i * column_count;
        Float norm = 0;
        for (std::int64_t k = 0; k < column_count; ++k) {
            norm += row[k] * row[k];
        }
        norm = std::sqrt(norm);
        for (std::int64_t k = 0; k < column_count; ++k) {
            row[k] = norm > Float(0) ? row[k] / norm : Float(0);
        }
    });
}

/// Distributed DBSCAN over the rows split across ranks. It repeats the GPU SPMD algorithm on
/// host memory, so cluster indices follow the batch order of the lowest global core index.
template <typename Float>
static result_t compute_distributed(const context_cpu& ctx,
                                    const descriptor_t& desc,
                                    const table& local_data,
                                    const table& local_weights) {
    const auto& comm = ctx.get_communicator();
    const std::int64_t rank_count = comm.get_rank_count();
    const std::int64_t current_rank = comm.get_rank();
    const std::int64_t prev_rank = (current_rank - 1 + rank_count) % rank_count;
    const std::int64_t next_rank = (current_rank + 1) % rank_count;

    const std::int64_t local_row_count = local_data.get_row_count();
    const std::int64_t column_count = local_data.get_column_count();

    auto row_counts = array<std::int64_t>::zeros(rank_count);
    row_counts.get_mutable_data()[current_rank] = local_row_count;
    comm.allreduce(row_counts, spmd::reduce_op::sum).wait();
    std::int64_t local_offset = 0;
    std::int64_t global_row_count = 0;
    std::int64_t max_local_row_count = 0;
    for (std::int64_t r = 0; r < rank_count; ++r) {
        if (r < current_rank) {
            local_offset += row_counts[r];
        }
        global_row_count += row_counts[r];
        max_local_row_count = std::max(max_local_row_count, row_counts[r]);
    }

    const auto metric = make_neighborhood_metric<Float>(desc);
    const auto data_arr = row_accessor<const Float>(local_data).pull();
    // Distances are measured on `dist`; `data_arr` keeps the input for the results.
    std::vector<Float> dist(data_arr.get_data(), data_arr.get_data() + data_arr.get_count());
    if (metric.kind == distance_kind::neg_dot) {
        normalize_rows(dist.data(), local_row_count, column_count);
    }

    const bool use_weights = local_weights.has_data() && local_weights.get_row_count() > 0;
    std::vector<Float> weights(local_row_count, Float(1));
    if (use_weights) {
        const auto weights_arr = row_accessor<const Float>(local_weights).pull();
        std::copy_n(weights_arr.get_data(), local_row_count, weights.begin());
    }

    const std::int64_t min_observations = desc.get_min_observations();
    std::vector<Float> neighbours(local_row_count, Float(0));
    std::vector<std::int32_t> cores(local_row_count, 0);
    std::vector<std::int32_t> responses(local_row_count, -1);

    // Count the weighted neighborhoods against every rank's rows, passed around the ring.
    std::vector<Float> block(max_local_row_count * column_count);
    std::vector<Float> block_weights(max_local_row_count);
    std::copy(dist.begin(), dist.end(), block.begin());
    std::copy(weights.begin(), weights.end(), block_weights.begin());
    std::int64_t block_row_count = local_row_count;
    for (std::int64_t step = 0; step < rank_count; ++step) {
        if (step > 0) {
            comm.sendrecv_replace(block.data(), block.size(), prev_rank, next_rank).wait();
            comm.sendrecv_replace(block_weights.data(), block_weights.size(), prev_rank, next_rank)
                .wait();
            comm.sendrecv_replace(&block_row_count, 1, prev_rank, next_rank).wait();
        }
        const bool own_block = step == 0;
        dispatch_distance_kind(metric.kind, [&](auto kind) {
            constexpr distance_kind Kind = decltype(kind)::value;
            de::threader_for(local_row_count, 1, [&](std::int64_t i) {
                const Float* row = dist.data() + i * column_count;
                Float count = 0;
                for (std::int64_t j = 0; j < block_row_count; ++j) {
                    // A row is always in its own neighborhood.
                    if ((own_block && i == j) ||
                        accumulated_distance<Kind>(row,
                                                   block.data() + j * column_count,
                                                   column_count,
                                                   metric.degree) <= metric.threshold) {
                        count += block_weights[j];
                    }
                }
                neighbours[i] += count;
            });
        });
    }
    for (std::int64_t i = 0; i < local_row_count; ++i) {
        cores[i] = neighbours[i] >= Float(min_observations) ? 1 : 0;
    }

    // The global index of the first core that no cluster holds yet.
    const auto next_cluster_start = [&]() {
        std::int64_t start = global_row_count;
        for (std::int64_t i = 0; i < local_row_count; ++i) {
            if (cores[i] == 1 && responses[i] < 0) {
                start = local_offset + i;
                break;
            }
        }
        comm.allreduce(start, spmd::reduce_op::min).wait();
        return start;
    };

    // Grow each cluster breadth-first: every level gathers the cores labeled on the previous one
    // from all ranks and labels the unassigned rows in their neighborhoods.
    std::vector<std::int32_t> frontier;
    std::vector<std::uint8_t> reached(local_row_count, 0);
    auto queue_counts = array<std::int64_t>::zeros(rank_count);
    std::vector<std::int64_t> queue_displs(rank_count);
    std::vector<Float> local_queue;
    std::vector<Float> global_queue;

    std::int32_t cluster_count = 0;
    for (std::int64_t start = next_cluster_start(); start < global_row_count;
         start = next_cluster_start()) {
        const std::int32_t cluster_id = cluster_count++;
        frontier.clear();
        if (start >= local_offset && start < local_offset + local_row_count) {
            const std::int64_t i = start - local_offset;
            responses[i] = cluster_id;
            frontier.push_back(de::integral_cast<std::int32_t>(i));
        }
        while (true) {
            auto* counts = queue_counts.get_mutable_data();
            std::fill_n(counts, rank_count, 0);
            counts[current_rank] = de::integral_cast<std::int64_t>(frontier.size());
            comm.allreduce(queue_counts, spmd::reduce_op::sum).wait();
            std::int64_t queue_size = 0;
            for (std::int64_t r = 0; r < rank_count; ++r) {
                queue_displs[r] = queue_size * column_count;
                queue_size += queue_counts[r];
                counts[r] *= column_count;
            }
            if (queue_size == 0) {
                break;
            }

            local_queue.resize(frontier.size() * column_count);
            for (std::size_t q = 0; q < frontier.size(); ++q) {
                std::copy_n(dist.data() + frontier[q] * column_count,
                            column_count,
                            local_queue.data() + q * column_count);
            }
            global_queue.resize(queue_size * column_count);
            comm.allgatherv(local_queue.data(),
                            de::integral_cast<std::int64_t>(local_queue.size()),
                            global_queue.data(),
                            queue_counts.get_data(),
                            queue_displs.data())
                .wait();

            dispatch_distance_kind(metric.kind, [&](auto kind) {
                constexpr distance_kind Kind = decltype(kind)::value;
                de::threader_for(local_row_count, 1, [&](std::int64_t i) {
                    reached[i] = 0;
                    if (responses[i] >= 0) {
                        return;
                    }
                    const Float* row = dist.data() + i * column_count;
                    for (std::int64_t q = 0; q < queue_size; ++q) {
                        if (accumulated_distance<Kind>(row,
                                                       global_queue.data() + q * column_count,
                                                       column_count,
                                                       metric.degree) <= metric.threshold) {
                            reached[i] = 1;
                            break;
                        }
                    }
                });
            });

            frontier.clear();
            for (std::int64_t i = 0; i < local_row_count; ++i) {
                if (reached[i]) {
                    responses[i] = cluster_id;
                    if (cores[i] == 1) {
                        frontier.push_back(de::integral_cast<std::int32_t>(i));
                    }
                }
            }
        }
    }

    auto results =
        result_t().set_cluster_count(cluster_count).set_result_options(desc.get_result_options());
    const auto& options = desc.get_result_options();
    if (options.test(result_options::responses)) {
        auto arr = array<std::int32_t>::empty(local_row_count);
        std::copy(responses.begin(), responses.end(), arr.get_mutable_data());
        results.set_responses(homogen_table::wrap(arr, local_row_count, 1));
    }
    if (options.test(result_options::core_flags)) {
        auto arr = array<std::int32_t>::empty(local_row_count);
        std::copy(cores.begin(), cores.end(), arr.get_mutable_data());
        results.set_core_flags(homogen_table::wrap(arr, local_row_count, 1));
    }
    const bool return_core_indices = options.test(result_options::core_observation_indices);
    const bool return_core_observations = options.test(result_options::core_observations);
    if (return_core_indices || return_core_observations) {
        // Like on GPU, the indices are local to the rank.
        std::vector<std::int32_t> core_indices;
        for (std::int64_t i = 0; i < local_row_count; ++i) {
            if (cores[i] == 1) {
                core_indices.push_back(de::integral_cast<std::int32_t>(i));
            }
        }
        const std::int64_t core_count = de::integral_cast<std::int64_t>(core_indices.size());
        if (return_core_indices) {
            auto arr = array<std::int32_t>::empty(core_count);
            std::copy(core_indices.begin(), core_indices.end(), arr.get_mutable_data());
            results.set_core_observation_indices(
                core_count > 0 ? homogen_table::wrap(arr, core_count, 1) : homogen_table{});
        }
        if (return_core_observations) {
            auto arr = array<Float>::empty(core_count * column_count);
            for (std::int64_t c = 0; c < core_count; ++c) {
                std::copy_n(data_arr.get_data() + core_indices[c] * column_count,
                            column_count,
                            arr.get_mutable_data() + c * column_count);
            }
            results.set_core_observations(core_count > 0
                                              ? homogen_table::wrap(arr, core_count, column_count)
                                              : homogen_table{});
        }
    }
    return results;
}

template <typename Float>
static result_t compute(const context_cpu& ctx, const descriptor_t& desc, const input_t& input) {
    if (ctx.get_communicator().get_rank_count() > 1) {
        return compute_distributed<Float>(ctx, desc, input.get_data(), input.get_weights());
    }
    return call_daal_kernel<Float>(ctx, desc, input.get_data(), input.get_weights());
}

template <typename Float>
struct compute_kernel_cpu<Float, method::brute_force, task::clustering> {
    result_t operator()(const context_cpu& ctx,
                        const descriptor_t& desc,
                        const input_t& input) const {
        return compute<Float>(ctx, desc, input);
    }
};

template struct compute_kernel_cpu<float, method::brute_force, task::clustering>;
template struct compute_kernel_cpu<double, method::brute_force, task::clustering>;

} // namespace oneapi::dal::dbscan::backend
