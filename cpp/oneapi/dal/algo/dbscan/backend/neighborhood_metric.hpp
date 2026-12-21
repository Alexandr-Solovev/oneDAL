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

#include <cmath>
#include <type_traits>

#include "oneapi/dal/algo/dbscan/common.hpp"
#include "oneapi/dal/detail/error_messages.hpp"
#include "oneapi/dal/exceptions.hpp"

namespace oneapi::dal::dbscan::backend {

/// How the neighborhood kernels accumulate a distance. Each form is monotone in the distance, so
/// `epsilon` is mapped into it once. Cosine runs on unit rows as the negated dot product, so
/// `1 - dot <= epsilon` becomes `-dot <= epsilon - 1`.
enum class distance_kind { squared_l2, l1, lp, linf, neg_dot };

/// The distance of the neighborhood search and `epsilon` in its accumulated form.
template <typename Float>
struct neighborhood_metric {
    distance_kind kind;
    Float degree;
    Float threshold;
};

/// Map the descriptor's metric and `epsilon` to the form the neighborhood kernels compare.
template <typename Float>
inline neighborhood_metric<Float> make_neighborhood_metric(
    const detail::descriptor_base<task::clustering>& desc) {
    const double eps = desc.get_epsilon();
    const double degree = desc.get_degree();
    switch (desc.get_metric()) {
        case distance_metric::euclidean:
            return { distance_kind::squared_l2, Float(2), static_cast<Float>(eps * eps) };
        case distance_metric::manhattan: return { distance_kind::l1, Float(1), Float(eps) };
        case distance_metric::minkowski:
            return { distance_kind::lp, Float(degree), static_cast<Float>(std::pow(eps, degree)) };
        case distance_metric::chebyshev: return { distance_kind::linf, Float(1), Float(eps) };
        case distance_metric::cosine: return { distance_kind::neg_dot, Float(1), Float(eps - 1) };
    }
    throw invalid_argument(dal::detail::error_messages::unknown_distance_type());
}

/// Call `body` with `kind` as an `std::integral_constant`, so the kernels branch on it at
/// compile time.
template <typename Body>
inline auto dispatch_distance_kind(distance_kind kind, Body&& body) {
    using k = distance_kind;
    switch (kind) {
        case k::squared_l2: return body(std::integral_constant<k, k::squared_l2>{});
        case k::l1: return body(std::integral_constant<k, k::l1>{});
        case k::lp: return body(std::integral_constant<k, k::lp>{});
        case k::linf: return body(std::integral_constant<k, k::linf>{});
        default: return body(std::integral_constant<k, k::neg_dot>{});
    }
}

} // namespace oneapi::dal::dbscan::backend
