/*******************************************************************************
* Copyright contributors to the oneDAL project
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

#pragma once

#ifdef ONEDAL_DATA_PARALLEL

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "oneapi/dal/backend/primitives/ndarray.hpp"

namespace oneapi::dal::decision_forest::backend {

/// Debug level of the GPU decision forest kernels, read once from `ONEDAL_DF_DEBUG`.
///
/// @return 0 - off, 1 - trace only, 2 - trace, forced waits and host-side checks.
///         The level is 2 when the variable is unset or is not a number.
inline int df_debug_level() {
    static const int level = [] {
        const char* const value = std::getenv("ONEDAL_DF_DEBUG");
        if (value == nullptr) {
            return 2;
        }
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value) {
            return 2;
        }
        return static_cast<int>(std::clamp<long>(parsed, 0, 2));
    }();
    return level;
}

/// Tells whether the forced waits and the host-side checks are enabled.
inline bool df_debug_checks() {
    return df_debug_level() >= 2;
}

struct df_debug_state {
    std::int64_t rank = -1;
    std::int64_t rank_count = 0;
    std::int64_t failed_check_count = 0;
    bool quiet_ok = false;
};

/// Debug state of the calling thread: the SPMD rank for the line prefix,
/// the number of failed checks and whether passed checks print a line.
inline df_debug_state& df_debug_thread_state() {
    thread_local df_debug_state state;
    return state;
}

/// Remembers the SPMD rank of the calling thread for the line prefix.
///
/// @param[in] rank        The rank of the calling process or thread
/// @param[in] rank_count  The number of ranks in the communicator
inline void df_debug_set_rank(std::int64_t rank, std::int64_t rank_count) {
    df_debug_thread_state().rank = rank;
    df_debug_thread_state().rank_count = rank_count;
}

/// While an object of this type is alive, passed checks print nothing.
class df_debug_quiet_scope {
public:
    df_debug_quiet_scope() : previous_(df_debug_thread_state().quiet_ok) {
        df_debug_thread_state().quiet_ok = true;
    }
    ~df_debug_quiet_scope() {
        df_debug_thread_state().quiet_ok = previous_;
    }
    df_debug_quiet_scope(const df_debug_quiet_scope&) = delete;
    df_debug_quiet_scope& operator=(const df_debug_quiet_scope&) = delete;

private:
    bool previous_;
};

/// Converts a value to a type that a stream prints as a number.
///
/// @param[in] value  An integral or a floating point value
template <typename T>
inline auto df_debug_value(T value) {
    if constexpr (std::is_integral_v<T>) {
        return static_cast<long long>(value);
    }
    else {
        return value;
    }
}

/// Writes one line to stderr with the `[df-dbg pid=<pid> rank=<rank>/<count>]` prefix
/// and flushes it. Prints at any level: call it through `DF_DEBUG_TRACE` or under a level check.
///
/// @param[in] args  The parts of the line, written one after another
template <typename... Args>
inline void df_debug_print(const Args&... args) {
#ifdef _WIN32
    const long long pid = _getpid();
#else
    const long long pid = getpid();
#endif
    std::ostringstream line;
    line << std::boolalpha << "[df-dbg pid=" << pid;
    const df_debug_state& state = df_debug_thread_state();
    if (state.rank >= 0) {
        line << " rank=" << state.rank << "/" << state.rank_count;
    }
    line << "] ";
    (line << ... << args);
    line << '\n';
    const std::string text = line.str();
    std::fwrite(text.data(), 1, text.size(), stderr);
    std::fflush(stderr);
}

/// Prints one trace line when the debug level is 1 or 2.
#define DF_DEBUG_TRACE(...)                                                       \
    do {                                                                          \
        if (::oneapi::dal::decision_forest::backend::df_debug_level() >= 1) {     \
            ::oneapi::dal::decision_forest::backend::df_debug_print(__VA_ARGS__); \
        }                                                                         \
    } while (false)

/// Prints a `CHECK FAILED` line and counts the failure for the calling thread.
///
/// @param[in] args  The parts of the line after `CHECK FAILED`
template <typename... Args>
inline void df_debug_fail(const Args&... args) {
    ++df_debug_thread_state().failed_check_count;
    df_debug_print("CHECK FAILED ", args...);
}

/// Prints a `check ok` line unless a `df_debug_quiet_scope` is alive.
///
/// @param[in] args  The parts of the line after `check ok`
template <typename... Args>
inline void df_debug_ok(const Args&... args) {
    if (!df_debug_thread_state().quiet_ok) {
        df_debug_print("check ok ", args...);
    }
}

/// Describes the checks that failed on the calling thread since an earlier count.
///
/// @param[in] failed_before  The value of `failed_check_count` at the start of the stage
inline std::string df_debug_check_summary(std::int64_t failed_before) {
    if (!df_debug_checks()) {
        return "checks off";
    }
    const std::int64_t failed = df_debug_thread_state().failed_check_count - failed_before;
    return "failed checks=" + std::to_string(failed);
}

/// Reports the end of a stage that returned an event.
/// Level 2 waits for the event and prints `<stage> done`, level 1 prints `<stage> submitted`.
///
/// @param[in] event  The event returned by the stage
/// @param[in] stage  The parts of the stage name
template <typename... Args>
inline void df_debug_wait(sycl::event event, const Args&... stage) {
    const int level = df_debug_level();
    if (level >= 2) {
        try {
            event.wait_and_throw();
        }
        catch (const std::exception& e) {
            df_debug_print(stage..., " THREW: ", e.what());
            throw;
        }
        df_debug_print(stage..., " done");
    }
    else if (level == 1) {
        df_debug_print(stage..., " submitted");
    }
}

/// Copies a USM range to the host after everything submitted to the queue has finished.
///
/// @param[in] queue  The queue the range belongs to
/// @param[in] src    The first element of the range
/// @param[in] count  The number of elements
template <typename T>
inline std::vector<T> df_debug_to_host(sycl::queue& queue, const T* src, std::int64_t count) {
    std::vector<T> host(count > 0 ? static_cast<std::size_t>(count) : 0);
    if (!host.empty() && src != nullptr) {
        queue.wait_and_throw();
        queue.memcpy(host.data(), src, sizeof(T) * host.size()).wait_and_throw();
    }
    return host;
}

/// Copies a device array to the host after everything submitted to the queue has finished.
///
/// @param[in] queue  The queue the array belongs to
/// @param[in] array  The array to copy
template <typename T, std::int64_t axis_count>
inline std::vector<T> df_debug_to_host(
    sycl::queue& queue,
    const dal::backend::primitives::ndview<T, axis_count>& array) {
    return df_debug_to_host(queue, array.get_data(), array.get_count());
}

/// The number of offending values a failed check prints.
constexpr std::int64_t df_debug_max_reported = 5;

/// Checks that every value is in [lo, hi) and prints the result.
///
/// @param[in] values  The values on the host
/// @param[in] count   The number of values
/// @param[in] lo      The smallest valid value
/// @param[in] hi      The first invalid value above the range
/// @param[in] what    The parts of the description of the checked values
///
/// @return True when all values are in the range
template <typename T, typename Bound, typename... What>
inline bool df_debug_check_range(const T* values,
                                 std::int64_t count,
                                 Bound lo,
                                 Bound hi,
                                 const What&... what) {
    if (count <= 0) {
        df_debug_ok(what..., ": no values");
        return true;
    }
    std::int64_t bad_count = 0;
    std::ostringstream first_bad;
    T min_value = values[0];
    T max_value = values[0];
    for (std::int64_t i = 0; i < count; ++i) {
        const T value = values[i];
        min_value = std::min(min_value, value);
        max_value = std::max(max_value, value);
        if (!(df_debug_value(value) >= df_debug_value(lo) &&
              df_debug_value(value) < df_debug_value(hi))) {
            if (bad_count < df_debug_max_reported) {
                first_bad << " (" << i << ", " << df_debug_value(value) << ")";
            }
            ++bad_count;
        }
    }
    if (bad_count > 0) {
        df_debug_fail(what...,
                      ": ",
                      bad_count,
                      " of ",
                      count,
                      " values outside [",
                      df_debug_value(lo),
                      ", ",
                      df_debug_value(hi),
                      "), min=",
                      df_debug_value(min_value),
                      " max=",
                      df_debug_value(max_value),
                      ", first (index, value):",
                      first_bad.str());
        return false;
    }
    df_debug_ok(what...,
                ": ",
                count,
                " values in [",
                df_debug_value(lo),
                ", ",
                df_debug_value(hi),
                "), min=",
                df_debug_value(min_value),
                " max=",
                df_debug_value(max_value));
    return true;
}

/// Copies a device array to the host and checks that every value is in [lo, hi).
///
/// @param[in] queue  The queue the array belongs to
/// @param[in] array  The device array
/// @param[in] lo     The smallest valid value
/// @param[in] hi     The first invalid value above the range
/// @param[in] what   The parts of the description of the checked values
///
/// @return True when all values are in the range
template <typename T, std::int64_t axis_count, typename Bound, typename... What>
inline bool df_debug_check_device_range(
    sycl::queue& queue,
    const dal::backend::primitives::ndview<T, axis_count>& array,
    Bound lo,
    Bound hi,
    const What&... what) {
    const std::vector<T> host = df_debug_to_host(queue, array);
    return df_debug_check_range(host.data(),
                                static_cast<std::int64_t>(host.size()),
                                lo,
                                hi,
                                what...);
}

/// Checks that the values do not decrease and prints the result. A NaN counts as a descent.
///
/// @param[in] values  The values on the host
/// @param[in] count   The number of values
/// @param[in] what    The parts of the description of the checked values
///
/// @return True when the values are non-decreasing
template <typename T, typename... What>
inline bool df_debug_check_sorted(const T* values, std::int64_t count, const What&... what) {
    if (count <= 0) {
        df_debug_ok(what..., ": no values");
        return true;
    }
    std::int64_t bad_count = 0;
    std::ostringstream first_bad;
    for (std::int64_t i = 1; i < count; ++i) {
        if (!(values[i - 1] <= values[i])) {
            if (bad_count < df_debug_max_reported) {
                first_bad << " (" << i << ", " << df_debug_value(values[i - 1]) << ", "
                          << df_debug_value(values[i]) << ")";
            }
            ++bad_count;
        }
    }
    if (bad_count > 0) {
        df_debug_fail(what...,
                      ": ",
                      bad_count,
                      " descents in ",
                      count,
                      " values, first (index, previous, value):",
                      first_bad.str());
        return false;
    }
    df_debug_ok(what...,
                ": ",
                count,
                " values non-decreasing, first=",
                df_debug_value(values[0]),
                " last=",
                df_debug_value(values[count - 1]));
    return true;
}

/// Checks that the rows of every node are valid row ids and prints the result.
///
/// @tparam ImplConst  The `impl_const` type with the layout of a node record
///
/// @param[in] tree_order  The row ids of all trees of the block, on the host
/// @param[in] node_list   The node records of the level, on the host
/// @param[in] node_count  The number of nodes on the level
/// @param[in] row_count   The number of rows of the local data
/// @param[in] what        The parts of the description of the checked level
///
/// @return True when every row id is in [0, row_count)
template <typename ImplConst, typename Index, typename... What>
inline bool df_debug_check_tree_order(const std::vector<Index>& tree_order,
                                      const std::vector<Index>& node_list,
                                      Index node_count,
                                      Index row_count,
                                      const What&... what) {
    const std::int64_t order_count = static_cast<std::int64_t>(tree_order.size());
    std::int64_t bad_node_count = 0;
    std::int64_t bad_row_count = 0;
    std::int64_t checked_row_count = 0;
    std::ostringstream first_bad_node;
    std::ostringstream first_bad_row;
    Index min_value = 0;
    Index max_value = 0;
    for (Index node = 0; node < node_count; ++node) {
        const Index* const props = node_list.data() + node * ImplConst::node_prop_count_;
        const std::int64_t offset = props[ImplConst::ind_ofs];
        const std::int64_t rows = props[ImplConst::ind_lrc];
        if (offset < 0 || rows < 0 || offset + rows > order_count) {
            if (bad_node_count < df_debug_max_reported) {
                first_bad_node << " (" << node << ", " << offset << ", " << rows << ")";
            }
            ++bad_node_count;
            continue;
        }
        for (std::int64_t i = 0; i < rows; ++i) {
            const Index value = tree_order[offset + i];
            if (checked_row_count == 0) {
                min_value = value;
                max_value = value;
            }
            min_value = std::min(min_value, value);
            max_value = std::max(max_value, value);
            ++checked_row_count;
            if (value < 0 || value >= row_count) {
                if (bad_row_count < df_debug_max_reported) {
                    first_bad_row << " (" << node << ", " << i << ", " << value << ")";
                }
                ++bad_row_count;
            }
        }
    }
    if (bad_node_count > 0 || bad_row_count > 0) {
        df_debug_fail(what...,
                      ": ",
                      bad_row_count,
                      " of ",
                      checked_row_count,
                      " row ids outside [0, ",
                      row_count,
                      "), min=",
                      min_value,
                      " max=",
                      max_value,
                      ", first (node, position, row id):",
                      first_bad_row.str(),
                      "; ",
                      bad_node_count,
                      " of ",
                      node_count,
                      " nodes outside the ",
                      order_count,
                      " row ids of the block, first (node, offset, rows):",
                      first_bad_node.str());
        return false;
    }
    df_debug_ok(what...,
                ": ",
                checked_row_count,
                " row ids of ",
                node_count,
                " nodes in [0, ",
                row_count,
                "), min=",
                min_value,
                " max=",
                max_value);
    return true;
}

/// Checks the split nodes of a level before they are divided and prints the result:
/// the feature id, the left child row count and, when the binned data is given,
/// the left child row count against a recount of the node rows on the host.
///
/// @tparam ImplConst  The `impl_const` type with the layout of a node record
///
/// @param[in] node_list     The node records of the level, on the host
/// @param[in] node_count    The number of nodes on the level
/// @param[in] tree_order    The row ids of all trees of the block, on the host
/// @param[in] data          The binned data on the host, or an empty vector to skip the recount
/// @param[in] row_count     The number of rows of the local data
/// @param[in] column_count  The number of columns of the data
/// @param[in] distr_mode    True when the node holds local and global row counts that differ
/// @param[in] what          The parts of the description of the checked level
///
/// @return True when every split node is consistent
template <typename ImplConst, typename Index, typename Bin, typename... What>
inline bool df_debug_check_split_nodes(const std::vector<Index>& node_list,
                                       Index node_count,
                                       const std::vector<Index>& tree_order,
                                       const std::vector<Bin>& data,
                                       Index row_count,
                                       Index column_count,
                                       bool distr_mode,
                                       const What&... what) {
    const std::int64_t order_count = static_cast<std::int64_t>(tree_order.size());
    std::int64_t split_count = 0;
    std::int64_t bad_layout_count = 0;
    std::int64_t bad_feature_count = 0;
    std::int64_t bad_left_count = 0;
    std::int64_t recount_mismatch_count = 0;
    std::int64_t max_rows = 0;
    std::ostringstream first_bad;
    std::ostringstream first_mismatch;
    for (Index node = 0; node < node_count; ++node) {
        const Index* const props = node_list.data() + node * ImplConst::node_prop_count_;
        const std::int64_t offset = props[ImplConst::ind_ofs];
        const std::int64_t local_rows = props[ImplConst::ind_lrc];
        const std::int64_t global_rows = props[ImplConst::ind_grc];
        const Index feature = props[ImplConst::ind_fid];
        const Index bin = props[ImplConst::ind_bin];
        const std::int64_t left_global = props[ImplConst::ind_lch_grc];
        const std::int64_t left_local = distr_mode ? props[ImplConst::ind_lch_lrc] : left_global;
        max_rows = std::max(max_rows, local_rows);

        bool node_is_bad = false;
        if (offset < 0 || local_rows < 0 || global_rows < 0 || offset + local_rows > order_count ||
            (!distr_mode && local_rows != global_rows)) {
            ++bad_layout_count;
            node_is_bad = true;
        }
        if (feature == ImplConst::bad_val_) {
            if (node_is_bad && bad_layout_count <= df_debug_max_reported) {
                first_bad << " (" << node << ", " << offset << ", " << local_rows << ", "
                          << global_rows << ", leaf)";
            }
            continue;
        }
        ++split_count;
        if (feature < 0 || feature >= column_count) {
            ++bad_feature_count;
            node_is_bad = true;
        }
        if (left_local < 0 || left_local > local_rows || left_global < 0 ||
            left_global > global_rows) {
            ++bad_left_count;
            node_is_bad = true;
        }
        if (node_is_bad) {
            if (bad_layout_count + bad_feature_count + bad_left_count <= df_debug_max_reported) {
                first_bad << " (" << node << ", " << offset << ", " << local_rows << ", "
                          << global_rows << ", " << feature << ", " << bin << ", " << left_local
                          << ", " << left_global << ")";
            }
            continue;
        }
        if (data.empty()) {
            continue;
        }
        std::int64_t recount = 0;
        for (std::int64_t i = 0; i < local_rows; ++i) {
            const std::int64_t row = tree_order[offset + i];
            if (row < 0 || row >= row_count) {
                continue;
            }
            recount += !(static_cast<Index>(data[row * column_count + feature]) > bin);
        }
        if (recount != left_local) {
            if (recount_mismatch_count < df_debug_max_reported) {
                first_mismatch << " (" << node << ", " << local_rows << ", " << left_local << ", "
                               << recount << ")";
            }
            ++recount_mismatch_count;
        }
    }
    if (bad_layout_count + bad_feature_count + bad_left_count + recount_mismatch_count > 0) {
        df_debug_fail(
            what...,
            ": ",
            split_count,
            " of ",
            node_count,
            " nodes split, max node rows=",
            max_rows,
            "; bad offset or row count=",
            bad_layout_count,
            ", feature id outside [0, ",
            column_count,
            ")=",
            bad_feature_count,
            ", left count outside [0, rows]=",
            bad_left_count,
            ", first (node, offset, local rows, global rows, feature, bin, left local, left global):",
            first_bad.str(),
            "; left count != recount of rows with bin <= split bin=",
            recount_mismatch_count,
            ", first (node, rows, stored left, recounted left):",
            first_mismatch.str());
        return false;
    }
    df_debug_ok(what...,
                ": ",
                split_count,
                " of ",
                node_count,
                " nodes split, max node rows=",
                max_rows,
                data.empty() ? ", left counts in range (recount skipped)"
                             : ", left counts match the recount");
    return true;
}

/// Checks the child nodes against their parents and prints the result: the offsets,
/// that the left and the right row counts add up to the parent's and that none is negative.
///
/// @tparam ImplConst  The `impl_const` type with the layout of a node record
///
/// @param[in] parents      The node records of the divided level, on the host
/// @param[in] node_count   The number of nodes on the divided level
/// @param[in] children     The node records of the new level, on the host
/// @param[in] child_count  The number of nodes on the new level
/// @param[in] order_count  The number of row ids of the block
/// @param[in] what         The parts of the description of the checked level
///
/// @return True when every pair of children is consistent with its parent
template <typename ImplConst, typename Index, typename... What>
inline bool df_debug_check_children(const std::vector<Index>& parents,
                                    Index node_count,
                                    const std::vector<Index>& children,
                                    Index child_count,
                                    std::int64_t order_count,
                                    const What&... what) {
    std::int64_t split_count = 0;
    std::int64_t bad_count = 0;
    std::int64_t empty_child_count = 0;
    std::ostringstream first_bad;
    for (Index node = 0; node < node_count; ++node) {
        const Index* const parent = parents.data() + node * ImplConst::node_prop_count_;
        if (parent[ImplConst::ind_fid] == ImplConst::bad_val_) {
            continue;
        }
        const std::int64_t left_pos = 2 * split_count;
        ++split_count;
        if (left_pos + 1 >= child_count) {
            continue;
        }
        const Index* const left = children.data() + left_pos * ImplConst::node_prop_count_;
        const Index* const right = left + ImplConst::node_prop_count_;
        const std::int64_t parent_offset = parent[ImplConst::ind_ofs];
        const std::int64_t parent_local = parent[ImplConst::ind_lrc];
        const std::int64_t parent_global = parent[ImplConst::ind_grc];
        const std::int64_t left_offset = left[ImplConst::ind_ofs];
        const std::int64_t left_local = left[ImplConst::ind_lrc];
        const std::int64_t left_global = left[ImplConst::ind_grc];
        const std::int64_t right_offset = right[ImplConst::ind_ofs];
        const std::int64_t right_local = right[ImplConst::ind_lrc];
        const std::int64_t right_global = right[ImplConst::ind_grc];
        empty_child_count += (left_global == 0) + (right_global == 0);
        const bool is_bad =
            left_local < 0 || right_local < 0 || left_global < 0 || right_global < 0 ||
            left_local + right_local != parent_local ||
            left_global + right_global != parent_global || left_offset != parent_offset ||
            right_offset != parent_offset + left_local || right_offset + right_local > order_count;
        if (is_bad) {
            if (bad_count < df_debug_max_reported) {
                first_bad << " (" << node << ", " << parent_offset << ", " << parent_local << "/"
                          << parent_global << ", " << left_offset << ", " << left_local << "/"
                          << left_global << ", " << right_offset << ", " << right_local << "/"
                          << right_global << ")";
            }
            ++bad_count;
        }
    }
    if (bad_count > 0 || 2 * split_count != child_count) {
        df_debug_fail(what...,
                      ": ",
                      bad_count,
                      " of ",
                      split_count,
                      " split nodes have children that do not add up, child nodes=",
                      child_count,
                      " expected=",
                      2 * split_count,
                      ", first (node, offset, local/global rows, left offset, left local/global, ",
                      "right offset, right local/global):",
                      first_bad.str());
        return false;
    }
    df_debug_ok(what...,
                ": left + right rows equal the parent rows for ",
                split_count,
                " split nodes, children with no rows=",
                empty_child_count);
    return true;
}

/// Checks the row ids of the split nodes after the partition and prints the result:
/// the ids are valid, each node keeps its rows, and the rows with a bin up to the split bin
/// come first.
///
/// @tparam ImplConst  The `impl_const` type with the layout of a node record
///
/// @param[in] parents       The node records of the divided level, on the host
/// @param[in] node_count    The number of nodes on the divided level
/// @param[in] old_order     The row ids before the partition, on the host
/// @param[in] new_order     The row ids after the partition, on the host
/// @param[in] data          The binned data on the host, or an empty vector to skip the bin test
/// @param[in] row_count     The number of rows of the local data
/// @param[in] column_count  The number of columns of the data
/// @param[in] distr_mode    True when the node holds local and global row counts that differ
/// @param[in] what          The parts of the description of the checked level
///
/// @return True when the partition of every split node is consistent
template <typename ImplConst, typename Index, typename Bin, typename... What>
inline bool df_debug_check_partition(const std::vector<Index>& parents,
                                     Index node_count,
                                     const std::vector<Index>& old_order,
                                     const std::vector<Index>& new_order,
                                     const std::vector<Bin>& data,
                                     Index row_count,
                                     Index column_count,
                                     bool distr_mode,
                                     const What&... what) {
    const std::int64_t order_count = static_cast<std::int64_t>(new_order.size());
    std::int64_t split_count = 0;
    std::int64_t checked_row_count = 0;
    std::int64_t bad_row_count = 0;
    std::int64_t changed_node_count = 0;
    std::int64_t misplaced_row_count = 0;
    std::int64_t misplaced_node_count = 0;
    std::ostringstream first_bad_row;
    std::ostringstream first_bad_node;
    std::vector<Index> old_rows;
    std::vector<Index> new_rows;
    for (Index node = 0; node < node_count; ++node) {
        const Index* const props = parents.data() + node * ImplConst::node_prop_count_;
        const Index feature = props[ImplConst::ind_fid];
        if (feature == ImplConst::bad_val_) {
            continue;
        }
        ++split_count;
        const std::int64_t offset = props[ImplConst::ind_ofs];
        const std::int64_t rows =
            distr_mode ? props[ImplConst::ind_lrc] : props[ImplConst::ind_grc];
        const std::int64_t left =
            distr_mode ? props[ImplConst::ind_lch_lrc] : props[ImplConst::ind_lch_grc];
        const Index bin = props[ImplConst::ind_bin];
        if (offset < 0 || rows < 0 || offset + rows > order_count || feature < 0 ||
            feature >= column_count) {
            continue;
        }
        old_rows.assign(old_order.begin() + offset, old_order.begin() + offset + rows);
        new_rows.assign(new_order.begin() + offset, new_order.begin() + offset + rows);
        std::int64_t node_misplaced = 0;
        for (std::int64_t i = 0; i < rows; ++i) {
            const std::int64_t row = new_rows[i];
            ++checked_row_count;
            if (row < 0 || row >= row_count) {
                if (bad_row_count < df_debug_max_reported) {
                    first_bad_row << " (" << node << ", " << i << ", " << row << ")";
                }
                ++bad_row_count;
                continue;
            }
            if (!data.empty()) {
                const bool to_right = static_cast<Index>(data[row * column_count + feature]) > bin;
                node_misplaced += (i < left) == to_right;
            }
        }
        std::sort(old_rows.begin(), old_rows.end());
        std::sort(new_rows.begin(), new_rows.end());
        const bool changed = old_rows != new_rows;
        changed_node_count += changed;
        misplaced_row_count += node_misplaced;
        misplaced_node_count += node_misplaced > 0;
        if ((changed || node_misplaced > 0) &&
            changed_node_count + misplaced_node_count <= df_debug_max_reported) {
            first_bad_node << " (" << node << ", " << rows << ", " << left << ", " << changed
                           << ", " << node_misplaced << ")";
        }
    }
    if (bad_row_count > 0 || changed_node_count > 0 || misplaced_row_count > 0) {
        df_debug_fail(what...,
                      ": ",
                      bad_row_count,
                      " of ",
                      checked_row_count,
                      " row ids outside [0, ",
                      row_count,
                      "), first (node, position, row id):",
                      first_bad_row.str(),
                      "; ",
                      changed_node_count,
                      " of ",
                      split_count,
                      " split nodes lost or duplicated rows, ",
                      misplaced_row_count,
                      " rows of ",
                      misplaced_node_count,
                      " nodes on the wrong side, first (node, rows, left, rows changed, ",
                      "misplaced rows):",
                      first_bad_node.str());
        return false;
    }
    df_debug_ok(
        what...,
        ": ",
        checked_row_count,
        " row ids of ",
        split_count,
        " split nodes in [0, ",
        row_count,
        data.empty() ? "), rows kept (bin test skipped)" : "), rows kept and on the right side");
    return true;
}

/// Walks the trees of a serialized model and prints whether every reachable node is valid:
/// the feature id of a split node, its child positions and the class of a leaf.
///
/// @param[in] feature_list   The feature id of each node, `leaf_mark` for a leaf, on the host
/// @param[in] child_list     The left child position of a split node or the class of a leaf
/// @param[in] tree_count     The number of trees
/// @param[in] max_tree_size  The number of node slots of each tree
/// @param[in] column_count   The number of columns of the data
/// @param[in] class_count    The number of classes, or 0 to skip the class test
/// @param[in] leaf_mark      The feature id that marks a leaf
/// @param[in] what           The parts of the description of the model
///
/// @return True when every reachable node is valid
template <typename Index, typename... What>
inline bool df_debug_check_model(const std::vector<Index>& feature_list,
                                 const std::vector<Index>& child_list,
                                 Index tree_count,
                                 Index max_tree_size,
                                 Index column_count,
                                 Index class_count,
                                 Index leaf_mark,
                                 const What&... what) {
    std::int64_t node_total = 0;
    std::int64_t bad_feature_count = 0;
    std::int64_t bad_child_count = 0;
    std::int64_t bad_class_count = 0;
    std::int64_t cyclic_tree_count = 0;
    std::ostringstream first_bad;
    std::vector<Index> stack;
    for (Index tree = 0; tree < tree_count; ++tree) {
        const Index* const features = feature_list.data() + std::int64_t(tree) * max_tree_size;
        const Index* const children = child_list.data() + std::int64_t(tree) * max_tree_size;
        std::int64_t visited = 0;
        stack.assign(1, Index(0));
        while (!stack.empty()) {
            const Index node = stack.back();
            stack.pop_back();
            if (++visited > max_tree_size) {
                ++cyclic_tree_count;
                break;
            }
            const Index feature = features[node];
            const Index child = children[node];
            bool is_bad = false;
            if (feature == leaf_mark) {
                if (class_count > 0 && (child < 0 || child >= class_count)) {
                    ++bad_class_count;
                    is_bad = true;
                }
            }
            else if (feature < 0 || feature >= column_count) {
                ++bad_feature_count;
                is_bad = true;
            }
            else if (child <= 0 || child + 1 >= max_tree_size) {
                ++bad_child_count;
                is_bad = true;
            }
            else {
                stack.push_back(child);
                stack.push_back(child + 1);
            }
            if (is_bad &&
                bad_feature_count + bad_child_count + bad_class_count <= df_debug_max_reported) {
                first_bad << " (" << tree << ", " << node << ", " << feature << ", " << child
                          << ")";
            }
        }
        node_total += visited;
    }
    if (bad_feature_count + bad_child_count + bad_class_count + cyclic_tree_count > 0) {
        df_debug_fail(what...,
                      ": feature id outside [0, ",
                      column_count,
                      ")=",
                      bad_feature_count,
                      ", child position outside the ",
                      max_tree_size,
                      " node slots=",
                      bad_child_count,
                      ", leaf class outside [0, ",
                      class_count,
                      ")=",
                      bad_class_count,
                      ", trees with a cycle=",
                      cyclic_tree_count,
                      ", first (tree, node, feature, child or class):",
                      first_bad.str());
        return false;
    }
    df_debug_ok(what..., ": ", node_total, " reachable nodes of ", tree_count, " trees are valid");
    return true;
}

} // namespace oneapi::dal::decision_forest::backend

#endif
