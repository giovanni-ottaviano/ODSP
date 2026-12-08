#ifndef ODSP_CORRELATIONS_HPP
#define ODSP_CORRELATIONS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "RegularLattice.hpp"

// Spatial and temporal correlations of opinion configurations on lattices.
//
//   spatial_correlation(lattice)      G(r), r = 0..L/2, along the lattice axes
//   coarsening_length(G)              where G first drops to 1/2: the domain size L(t)
//   structure_factor(lattice, labels) S(0) and S(k_min), for the second-moment
//   second_moment_length(S0, Smin, L) correlation length xi at critical points
//   autocorrelation(now, then)        two-time C(t, t_w)
//   overlap(now, then)                fraction of nodes with the same opinion
//
// One definition of G(r) covers all opinion types:
//   * discrete opinions: G(r) = (P_same(r) - sum_k p_k^2) / (1 - sum_k p_k^2),
//     with P_same(r) the probability that two nodes r apart agree and p_k the
//     opinion shares. For +/-1 spins this is exactly the connected correlation
//     (<s_i s_{i+r}> - m^2) / (1 - m^2); it is unchanged by relabelling opinions;
//   * continuous opinions: the Pearson correlation of the deviations from the
//     mean opinion.
// G(0) = 1, and G = 1 at consensus (perfect correlation). Distances run along
// each axis (periodic wrap-around, or only existing pairs for open boundaries)
// and are averaged over the axes, up to half the shortest side. The cost is
// O(N D L/2) per call: fine up to ~512^2 sites.
namespace corr {

namespace detail {

// Row-major strides of a lattice.
inline std::vector<std::size_t> strides(const std::vector<int>& dims) {
    std::vector<std::size_t> s(dims.size(), 1);
    for (std::size_t k = dims.size(); k-- > 1;) s[k - 1] = s[k] * static_cast<std::size_t>(dims[k]);
    return s;
}

// Calls pair(i, j) for every pair of sites at distance r along `axis`.
template <typename F>
void for_pairs(const std::vector<int>& dims, bool periodic, std::size_t axis, int r, F pair) {
    const std::vector<std::size_t> st = strides(dims);
    std::size_t n = 1;
    for (int d : dims) n *= static_cast<std::size_t>(d);
    const int L = dims[axis];
    for (std::size_t i = 0; i < n; ++i) {
        const int c = static_cast<int>((i / st[axis]) % static_cast<std::size_t>(L));
        int c2 = c + r;
        if (c2 >= L) {
            if (!periodic) continue;
            c2 -= L;
        }
        const std::size_t j = i + static_cast<std::size_t>(c2) * st[axis] - static_cast<std::size_t>(c) * st[axis];
        pair(i, j);
    }
}

} // namespace detail

inline int max_distance(const std::vector<int>& dims) {
    return *std::min_element(dims.begin(), dims.end()) / 2;
}

template <typename T>
std::vector<double> spatial_correlation(const RegularLattice<T>& lattice) {
    const std::vector<T>& x = lattice.states();
    const std::vector<int>& dims = lattice.get_dimensions();
    const bool periodic = lattice.get_boundary() == Boundary::Periodic;
    const int r_max = max_distance(dims);
    std::vector<double> G(static_cast<std::size_t>(r_max) + 1, 1.0);
    const double n = static_cast<double>(x.size());

    if constexpr (std::is_integral<T>::value) {
        std::map<T, double> count;
        for (const T& v : x) count[v] += 1.0;
        double p2 = 0.0;
        for (const auto& kv : count) p2 += (kv.second / n) * (kv.second / n);
        if (1.0 - p2 <= 1e-15) return G;   // consensus
        for (int r = 1; r <= r_max; ++r) {
            double same = 0.0, pairs = 0.0;
            for (std::size_t axis = 0; axis < dims.size(); ++axis)
                detail::for_pairs(dims, periodic, axis, r, [&](std::size_t i, std::size_t j) {
                    same += x[i] == x[j];
                    pairs += 1.0;
                });
            G[static_cast<std::size_t>(r)] = (same / pairs - p2) / (1.0 - p2);
        }
    } else {
        double mean = 0.0, var = 0.0;
        for (const T& v : x) mean += static_cast<double>(v);
        mean /= n;
        for (const T& v : x) var += (static_cast<double>(v) - mean) * (static_cast<double>(v) - mean);
        var /= n;
        if (var <= 0.0) return G;   // all opinions equal
        for (int r = 1; r <= r_max; ++r) {
            double cov = 0.0, pairs = 0.0;
            for (std::size_t axis = 0; axis < dims.size(); ++axis)
                detail::for_pairs(dims, periodic, axis, r, [&](std::size_t i, std::size_t j) {
                    cov += (static_cast<double>(x[i]) - mean) * (static_cast<double>(x[j]) - mean);
                    pairs += 1.0;
                });
            G[static_cast<std::size_t>(r)] = cov / pairs / var;
        }
    }
    return G;
}

// The distance at which G first drops to 1/2, interpolated linearly between
// integer distances; proportional to the typical domain size during
// coarsening. If G never drops to 1/2, the largest distance available.
inline double coarsening_length(const std::vector<double>& G) {
    for (std::size_t r = 1; r < G.size(); ++r)
        if (G[r] <= 0.5) {
            const double a = G[r - 1], b = G[r];
            return static_cast<double>(r - 1) + (a - 0.5) / (a - b);
        }
    return G.empty() ? 0.0 : static_cast<double>(G.size() - 1);
}

// ---- ensemble-centred correlation ---------------------------------------
//
// spatial_correlation centres G(r) with the configuration's own opinion
// shares (or mean). When domains are a sizable fraction of the system, each
// configuration's m^2 is far from the ensemble's and the length is biased low.
// The ensemble-centred G(r) averages the sufficient statistics over replicas
// first:
//     G(r) = (<P_same(r)> - sum_k <p_k>^2) / (1 - sum_k <p_k>^2)
// (for +/-1 spins <s_i s_{i+r}> - <m>^2, normalised), and for continuous
// opinions the Pearson correlation about the ensemble mean M = <mean of x>,
//     G(r) = <(x_i - M)(x_j - M)>_{pairs at r, replicas} / <(x - M)^2>_{sites, replicas}.
// G = 1 when the denominator vanishes (the whole ensemble in consensus on one
// label / all opinions equal).
//
// Sufficient statistics of ONE configuration. Discrete: same[r] = P_same(r),
// r = 0..r_max (same[0] = 1), shares[label] = fraction of nodes holding it
// (labels as integral values). Continuous, with m the configuration's mean and
// all sums centred on m (so nothing cancels when the spread is tiny against
// the mean): var = mean (x - m)^2; cov[r] = pair mean of (x_i - m)(x_j - m);
// edge[r] = (pair mean of x_i - m) + (pair mean of x_j - m), which is zero
// except for open boundaries, where it makes the shift to the ensemble mean
// exact: (x_i - M)(x_j - M) = (x_i - m)(x_j - m) + d (...) + d^2, d = m - M.
// `same` and `shares` stay empty for continuous opinions and vice versa.
struct PairStats {
    bool continuous = false;
    std::vector<double> same;
    std::map<long long, double> shares;
    double mean = 0.0, var = 0.0;
    std::vector<double> cov, edge;
};

template <typename T>
PairStats pair_stats(const RegularLattice<T>& lattice) {
    const std::vector<T>& x = lattice.states();
    const std::vector<int>& dims = lattice.get_dimensions();
    const bool periodic = lattice.get_boundary() == Boundary::Periodic;
    const int r_max = max_distance(dims);
    const double n = static_cast<double>(x.size());
    PairStats out;
    if constexpr (std::is_integral<T>::value) {
        out.same.assign(static_cast<std::size_t>(r_max) + 1, 1.0);
        for (const T& v : x) out.shares[static_cast<long long>(v)] += 1.0;
        for (auto& kv : out.shares) kv.second /= n;
        for (int r = 1; r <= r_max; ++r) {
            double same = 0.0, pairs = 0.0;
            for (std::size_t axis = 0; axis < dims.size(); ++axis)
                detail::for_pairs(dims, periodic, axis, r, [&](std::size_t i, std::size_t j) {
                    same += x[i] == x[j];
                    pairs += 1.0;
                });
            out.same[static_cast<std::size_t>(r)] = pairs > 0.0 ? same / pairs : 1.0;
        }
    } else {
        out.continuous = true;
        for (const T& v : x) out.mean += static_cast<double>(v);
        out.mean /= n;
        for (const T& v : x) out.var += (static_cast<double>(v) - out.mean) * (static_cast<double>(v) - out.mean);
        out.var /= n;
        out.cov.assign(static_cast<std::size_t>(r_max) + 1, out.var);
        out.edge.assign(static_cast<std::size_t>(r_max) + 1, 0.0);
        for (int r = 1; r <= r_max; ++r) {
            double prod = 0.0, dev = 0.0, pairs = 0.0;
            for (std::size_t axis = 0; axis < dims.size(); ++axis)
                detail::for_pairs(dims, periodic, axis, r, [&](std::size_t i, std::size_t j) {
                    const double a = static_cast<double>(x[i]) - out.mean, b = static_cast<double>(x[j]) - out.mean;
                    prod += a * b;
                    dev += a + b;
                    pairs += 1.0;
                });
            if (pairs > 0.0) {
                out.cov[static_cast<std::size_t>(r)] = prod / pairs;
                out.edge[static_cast<std::size_t>(r)] = dev / pairs;
            }
        }
    }
    return out;
}

// G(r) of ONE configuration centred on its own shares (or mean), from its
// statistics: exactly the numbers of spatial_correlation (same operations in
// the same order), so a caller that needs both the statistics and the
// per-configuration length makes a single pass over the pairs.
inline std::vector<double> configuration_correlation(const PairStats& s) {
    std::vector<double> G(s.continuous ? s.cov.size() : s.same.size(), 1.0);
    if (s.continuous) {
        if (s.var <= 0.0) return G;   // all opinions equal
        for (std::size_t r = 1; r < G.size(); ++r) G[r] = s.cov[r] / s.var;
    } else {
        double p2 = 0.0;
        for (const auto& kv : s.shares) p2 += kv.second * kv.second;
        if (1.0 - p2 <= 1e-15) return G;   // consensus
        for (std::size_t r = 1; r < G.size(); ++r) G[r] = (s.same[r] - p2) / (1.0 - p2);
    }
    return G;
}

// Replica-summed PairStats. add() accumulates one configuration, += merges
// another accumulator (split runs, groups of replicas). Divide by `count` for
// the ensemble averages. The vectors are sized by the first statistics added.
// Discrete and continuous statistics cannot be mixed (std::logic_error); an
// empty accumulator takes either kind.
//   discrete:   same[r], shares[label]  (sums of the PairStats fields)
//   continuous: var (sum of var_c), cov[r], edge[r] (sums), and the replica
//               means m_c kept about a pivot (the first mean added), so that
//               the between-replica spread does not cancel when the means are
//               all close to a large value: dmean = sum (m_c - pivot),
//               dmean_sq = sum (m_c - pivot)^2, dmean_edge[r] = sum (m_c - pivot) edge_c[r].
// Merging: count, same, shares, var, cov and edge are plain sums. The three
// deviation sums of the other accumulator o (k = o.count replicas, deviations
// d' = m_c - o.pivot) are first re-referenced to this pivot, a shift of the
// origin by delta = o.pivot - pivot (exact algebra; floating-point order aside):
//     sum (d' + delta)        = o.dmean + k delta
//     sum (d' + delta)^2      = o.dmean_sq + 2 delta o.dmean + k delta^2
//     sum (d' + delta) edge_c = o.dmean_edge[r] + delta o.edge[r]
// and then summed. An empty accumulator takes the other's pivot (delta = 0).
struct EnsembleSums {
    long long count = 0;
    bool continuous = false;
    std::vector<double> same;
    std::map<long long, double> shares;
    double pivot = 0.0, dmean = 0.0, dmean_sq = 0.0, var = 0.0;
    std::vector<double> cov, edge, dmean_edge;

    void add(const PairStats& s) {
        check_kind(s.continuous);
        if (count == 0) pivot = s.mean;
        count += 1;
        continuous = s.continuous;
        accumulate(same, s.same);
        accumulate(cov, s.cov);
        accumulate(edge, s.edge);
        if (dmean_edge.size() < s.edge.size()) dmean_edge.resize(s.edge.size(), 0.0);
        const double d = s.mean - pivot;
        for (std::size_t i = 0; i < s.edge.size(); ++i) dmean_edge[i] += d * s.edge[i];
        for (const auto& kv : s.shares) shares[kv.first] += kv.second;
        dmean += d;
        dmean_sq += d * d;
        var += s.var;
    }
    EnsembleSums& operator+=(const EnsembleSums& o) {
        if (o.count == 0) return *this;
        check_kind(o.continuous);
        if (count == 0) pivot = o.pivot;
        const double k = static_cast<double>(o.count), delta = o.pivot - pivot;
        count += o.count;
        continuous = o.continuous;
        accumulate(same, o.same);
        accumulate(cov, o.cov);
        accumulate(edge, o.edge);
        // o's sums about its own pivot, re-expressed about ours
        std::vector<double> de = o.dmean_edge;
        for (std::size_t i = 0; i < de.size(); ++i) de[i] += delta * o.edge[i];
        accumulate(dmean_edge, de);
        for (const auto& kv : o.shares) shares[kv.first] += kv.second;
        dmean_sq += o.dmean_sq + 2.0 * delta * o.dmean + k * delta * delta;
        dmean += o.dmean + k * delta;
        var += o.var;
        return *this;
    }

private:
    void check_kind(bool other_continuous) const {
        if (count > 0 && continuous != other_continuous)
            throw std::logic_error("EnsembleSums: cannot mix discrete and continuous statistics");
    }
    static void accumulate(std::vector<double>& a, const std::vector<double>& b) {
        if (a.size() < b.size()) a.resize(b.size(), 0.0);
        for (std::size_t i = 0; i < b.size(); ++i) a[i] += b[i];
    }
};

// Ensemble-centred G(r), r = 0..r_max; empty for an empty ensemble.
inline std::vector<double> ensemble_correlation(const EnsembleSums& s) {
    const std::size_t size = s.continuous ? s.cov.size() : s.same.size();
    std::vector<double> G(size, 1.0);
    if (s.count == 0) return G;
    const double k = static_cast<double>(s.count);
    if (s.continuous) {
        const double e1 = s.dmean / k;                  // M - pivot
        const double M = s.pivot + e1;
        double spread = s.dmean_sq / k - e1 * e1;       // between-replica variance of the means
        if (spread < 0.0) spread = 0.0;
        const double var = s.var / k + spread;
        if (var <= 1e-30 * M * M || var <= 0.0) return G;   // all opinions equal
        // <(x_i - M)(x_j - M)> = <cov> + <d edge> + <d^2>, d = m_c - M
        for (std::size_t r = 1; r < G.size(); ++r)
            G[r] = (s.cov[r] / k + (s.dmean_edge[r] - e1 * s.edge[r]) / k + spread) / var;
    } else {
        double p2 = 0.0;
        for (const auto& kv : s.shares) p2 += (kv.second / k) * (kv.second / k);
        if (1.0 - p2 <= 1e-15) return G;   // whole ensemble in consensus on one label
        for (std::size_t r = 1; r < G.size(); ++r) G[r] = (s.same[r] / k - p2) / (1.0 - p2);
    }
    return G;
}

// Coarsening length of the ensemble-centred correlation.
inline double ensemble_length(const EnsembleSums& s) {
    return coarsening_length(ensemble_correlation(s));
}

// Structure factor of a discrete configuration at k = 0 and at the smallest
// wavevector k_min = 2 pi / L (averaged over the axes), with the opinion
// fields phi_a(i) = delta(s_i, a) - 1/q over the q labels of the model:
//     S(k) = (1/N) sum_a |sum_i phi_a(i) exp(i k x_i)|^2.
// For +/-1 spins this is half the usual spin structure factor (S(0) = N m^2 / 2),
// a factor that cancels in the correlation length. Periodic hypercubic
// lattices only (k_min must be a lattice wavevector).
struct StructureFactor {
    double s0 = 0.0, s_min = 0.0;
};

template <typename T>
StructureFactor structure_factor(const RegularLattice<T>& lattice, const std::vector<T>& labels) {
    const std::vector<T>& x = lattice.states();
    const std::vector<int>& dims = lattice.get_dimensions();
    const std::vector<std::size_t> st = detail::strides(dims);
    const double n = static_cast<double>(x.size()), q = static_cast<double>(labels.size());
    StructureFactor out;
    for (const T& a : labels) {
        double count = 0.0;
        for (const T& v : x) count += v == a;
        out.s0 += (count - n / q) * (count - n / q) / n;
    }
    const double pi = std::acos(-1.0);
    for (std::size_t axis = 0; axis < dims.size(); ++axis) {
        const double k = 2.0 * pi / dims[axis];
        for (const T& a : labels) {
            double re = 0.0, im = 0.0;   // the -1/q part sums to zero over a full period
            for (std::size_t i = 0; i < x.size(); ++i) {
                if (x[i] != a) continue;
                const double c = static_cast<double>((i / st[axis]) % static_cast<std::size_t>(dims[axis]));
                re += std::cos(k * c);
                im += std::sin(k * c);
            }
            out.s_min += (re * re + im * im) / n / static_cast<double>(dims.size());
        }
    }
    return out;
}

// Second-moment correlation length xi = sqrt(S0/Smin - 1) / (2 sin(pi/L)),
// from AVERAGED structure factors <S(0)>, <S(k_min)> (not from single
// snapshots). NaN when S0 <= Smin.
inline double second_moment_length(double s0, double s_min, int L) {
    if (!(s0 > s_min) || !(s_min > 0.0)) return std::nan("");
    return std::sqrt(s0 / s_min - 1.0) / (2.0 * std::sin(std::acos(-1.0) / L));
}

// Two-time autocorrelation between two snapshots of the same nodes:
//   +/-1 spins: C = (1/N) sum_i s_i(t) s_i(t_w)  (1 = unchanged, 0 = uncorrelated);
//   continuous opinions: the Pearson correlation of the two snapshots.
template <typename T>
double autocorrelation(const std::vector<T>& now, const std::vector<T>& then) {
    const double n = static_cast<double>(now.size());
    if constexpr (std::is_integral<T>::value) {
        double sum = 0.0;
        for (std::size_t i = 0; i < now.size(); ++i) sum += static_cast<double>(now[i]) * static_cast<double>(then[i]);
        return sum / n;
    } else {
        double ma = 0.0, mb = 0.0;
        for (std::size_t i = 0; i < now.size(); ++i) { ma += now[i]; mb += then[i]; }
        ma /= n; mb /= n;
        double cab = 0.0, va = 0.0, vb = 0.0;
        for (std::size_t i = 0; i < now.size(); ++i) {
            cab += (now[i] - ma) * (then[i] - mb);
            va += (now[i] - ma) * (now[i] - ma);
            vb += (then[i] - mb) * (then[i] - mb);
        }
        return (va > 0.0 && vb > 0.0) ? cab / std::sqrt(va * vb) : 1.0;
    }
}

// Fraction of nodes holding the same opinion in both snapshots.
template <typename T>
double overlap(const std::vector<T>& now, const std::vector<T>& then) {
    double same = 0.0;
    for (std::size_t i = 0; i < now.size(); ++i) same += now[i] == then[i];
    return now.empty() ? 1.0 : same / static_cast<double>(now.size());
}

} // namespace corr

#endif // ODSP_CORRELATIONS_HPP
