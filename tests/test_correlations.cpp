#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "TestFramework.hpp"
#include "Correlations.hpp"
#include "RegularLattice.hpp"
#include "Statistics.hpp"
#include "Utils.hpp"

// Spatial correlation, coarsening length, structure factor / second-moment
// correlation length, and two-time autocorrelation (library level).

namespace {

const double kPi = std::acos(-1.0);

std::vector<int> repeat(const std::vector<int>& pattern, std::size_t times) {
    std::vector<int> v;
    for (std::size_t t = 0; t < times; ++t) v.insert(v.end(), pattern.begin(), pattern.end());
    return v;
}

} // namespace

// ------------------------------------------------------- spatial correlation

TEST_CASE(correlation_of_a_period_four_ring) {
    // ++--++--...: G(1) = 0, G(2) = -1, G(4) = 1 exactly (m = 0).
    RegularLattice<int> ring(repeat({1, 1, -1, -1}, 4), {16});
    const std::vector<double> G = corr::spatial_correlation(ring);
    CHECK(G.size() == 9);   // r = 0..L/2
    const double expected[] = {1, 0, -1, 0, 1, 0, -1, 0, 1};
    for (std::size_t r = 0; r < G.size(); ++r) CHECK_NEAR(G[r], expected[r], 1e-12);
}

TEST_CASE(correlation_at_consensus_is_one) {
    RegularLattice<int> lat(std::vector<int>(36, 1), {6, 6});
    for (double g : corr::spatial_correlation(lat)) CHECK(g == 1.0);
}

TEST_CASE(correlation_of_independent_spins_vanishes) {
    std::mt19937 rng(1);
    RegularLattice<int> lat(create_random_lattice(64 * 64, 0.5, rng), {64, 64});
    const std::vector<double> G = corr::spatial_correlation(lat);
    CHECK(G[0] == 1.0);
    for (std::size_t r = 1; r < G.size(); ++r) CHECK_NEAR(G[r], 0.0, 0.05);   // ~1/sqrt(2N) noise
}

TEST_CASE(correlation_is_label_independent_and_handles_q_opinions) {
    std::mt19937 rng(2);
    std::vector<int> spins = create_random_lattice(20 * 20, 0.3, rng);
    std::vector<int> labels(spins.size());
    for (std::size_t i = 0; i < spins.size(); ++i) labels[i] = spins[i] > 0 ? 7 : 3;   // relabel +1 -> 7, -1 -> 3
    const auto a = corr::spatial_correlation(RegularLattice<int>(spins, {20, 20}));
    const auto b = corr::spatial_correlation(RegularLattice<int>(labels, {20, 20}));
    for (std::size_t r = 0; r < a.size(); ++r) CHECK_NEAR(a[r], b[r], 1e-12);

    // Three opinions on a ring, against a brute-force evaluation of
    // (P_same(r) - sum p^2) / (1 - sum p^2).
    const std::vector<int> x = {0, 0, 1, 2, 2, 2, 1, 0, 1, 1, 2, 0};
    const auto G = corr::spatial_correlation(RegularLattice<int>(x, {12}));
    double p2 = 0.0;
    for (int a2 : {0, 1, 2}) {
        const double p = std::count(x.begin(), x.end(), a2) / 12.0;
        p2 += p * p;
    }
    for (std::size_t r = 1; r <= 6; ++r) {
        int same = 0;
        for (std::size_t i = 0; i < 12; ++i) same += x[i] == x[(i + r) % 12];
        CHECK_NEAR(G[r], (same / 12.0 - p2) / (1.0 - p2), 1e-12);
    }
}

TEST_CASE(correlation_of_continuous_opinions_is_pearson) {
    // x_i = cos(2 pi i / L): mean 0, variance 1/2, covariance at r = cos(2 pi r / L) / 2.
    const int L = 24;
    std::vector<double> x(L);
    for (int i = 0; i < L; ++i) x[static_cast<std::size_t>(i)] = std::cos(2.0 * kPi * i / L);
    const auto G = corr::spatial_correlation(RegularLattice<double>(x, {L}));
    for (int r = 0; r <= L / 2; ++r) CHECK_NEAR(G[static_cast<std::size_t>(r)], std::cos(2.0 * kPi * r / L), 1e-12);
}

TEST_CASE(correlation_with_open_boundaries_uses_existing_pairs) {
    // ++++---- on an open chain: at r = 1 there are 7 pairs, 6 agreeing:
    // G(1) = (6/7 - 1/2) / (1/2) = 5/7.
    RegularLattice<int> chain(std::vector<int>{1, 1, 1, 1, -1, -1, -1, -1}, {8}, Boundary::Open);
    CHECK_NEAR(corr::spatial_correlation(chain)[1], 5.0 / 7.0, 1e-12);
}

TEST_CASE(coarsening_length_interpolates_the_half_crossing) {
    CHECK_NEAR(corr::coarsening_length({1.0, 0.8, 0.4, 0.1}), 1.75, 1e-12);
    CHECK_NEAR(corr::coarsening_length({1.0, 0.25, 0.1}), 2.0 / 3.0, 1e-12);
    CHECK(corr::coarsening_length({1.0, 0.9, 0.7}) == 2.0);   // never below 1/2: the largest distance
}

// ------------------------------------------------------- structure factor

TEST_CASE(structure_factor_of_simple_configurations) {
    // All up on a ring of 8, labels {-1, +1}: phi_a = delta - 1/2, so
    // S(0) = ((8 - 4)^2 + (0 - 4)^2) / 8 = 4 = N m^2 / 2; S(k_min) = 0.
    const auto all_up = corr::structure_factor(RegularLattice<int>(std::vector<int>(8, 1), {8}), std::vector<int>{-1, 1});
    CHECK_NEAR(all_up.s0, 4.0, 1e-12);
    CHECK_NEAR(all_up.s_min, 0.0, 1e-12);
    // One cosine wave of spins (++++----): S(0) = 0 and S(k_min) > 0.
    const auto wave = corr::structure_factor(RegularLattice<int>(std::vector<int>{1, 1, 1, 1, -1, -1, -1, -1}, {8}),
                                             std::vector<int>{-1, 1});
    CHECK_NEAR(wave.s0, 0.0, 1e-12);
    CHECK(wave.s_min > 1.0);
}

TEST_CASE(second_moment_length_formula) {
    // xi = sqrt(S0/Smin - 1) / (2 sin(pi/L)).
    CHECK_NEAR(corr::second_moment_length(10.0, 2.0, 32), 2.0 / (2.0 * std::sin(kPi / 32)), 1e-12);
    CHECK(std::isnan(corr::second_moment_length(1.0, 2.0, 32)));   // S0 < Smin: undefined
}

TEST_CASE(jackknife_of_a_function_of_two_means) {
    // Brute-force leave-one-block-out for f(<x>, <y>) = <x>/<y>.
    std::mt19937 rng(3);
    std::normal_distribution<double> g(5.0, 1.0);
    std::vector<double> x(100), y(100);
    for (std::size_t i = 0; i < 100; ++i) { x[i] = g(rng); y[i] = g(rng) + 3.0; }
    auto f = [](double mx, double my) { return mx / my; };
    const int B = 10;
    std::vector<double> theta;
    for (int b = 0; b < B; ++b) {
        double sx = 0, sy = 0;
        for (int i = 0; i < 100; ++i) if (i / 10 != b) { sx += x[static_cast<std::size_t>(i)]; sy += y[static_cast<std::size_t>(i)]; }
        theta.push_back(f(sx / 90, sy / 90));
    }
    double mean = 0, var = 0;
    for (double t : theta) mean += t / B;
    for (double t : theta) var += (t - mean) * (t - mean);
    CHECK_NEAR(stats::jackknife_error2(x, y, B, f), std::sqrt(var * (B - 1) / B), 1e-12);
}

// ---------------------------------------------------- two-time autocorrelation

TEST_CASE(two_time_autocorrelation_and_overlap) {
    const std::vector<int> a = {1, -1, 1, 1, -1, -1};
    std::vector<int> flipped(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) flipped[i] = -a[i];
    CHECK(corr::autocorrelation(a, a) == 1.0);
    CHECK(corr::autocorrelation(a, flipped) == -1.0);
    CHECK_NEAR(corr::autocorrelation(a, std::vector<int>{1, 1, 1, 1, 1, 1}), 0.0, 1e-15);
    CHECK(corr::overlap(a, a) == 1.0);
    CHECK_NEAR(corr::overlap(std::vector<int>{0, 1, 2, 2}, std::vector<int>{0, 2, 2, 1}), 0.5, 1e-15);
    // Continuous: Pearson correlation of the two snapshots.
    const std::vector<double> x = {0.1, 0.5, 0.9, 0.3}, y = {0.3, 1.1, 1.9, 0.7};   // y = 2x + 0.1
    CHECK_NEAR(corr::autocorrelation(x, y), 1.0, 1e-12);
}

// ------------------------------------------- ensemble-centred G(r) and length

namespace {

template <typename T>
corr::EnsembleSums sums_of(const std::vector<RegularLattice<T>>& lattices) {
    corr::EnsembleSums s;
    for (const auto& l : lattices) s.add(corr::pair_stats(l));
    return s;
}

// A ring of L sites made of alternating domains of `domain` sites, the first
// one starting at `phase`, with `up` the value of the even domains.
std::vector<int> ring_domains(int L, int domain, int phase, int up = 1) {
    std::vector<int> v(static_cast<std::size_t>(L));
    for (int i = 0; i < L; ++i) v[static_cast<std::size_t>(i)] = (((i + phase) / domain) % 2 == 0) ? up : -up;
    return v;
}

} // namespace

TEST_CASE(ensemble_of_one_replica_equals_the_per_configuration_correlation) {
    std::mt19937 rng(5);
    // Discrete, three opinions, periodic and open, non-square.
    std::vector<int> q(12 * 8);
    std::uniform_int_distribution<int> pick(0, 2);
    for (int& v : q) v = pick(rng);
    for (Boundary b : {Boundary::Periodic, Boundary::Open}) {
        RegularLattice<int> lat(q, {12, 8}, b);
        const auto ref = corr::spatial_correlation(lat);
        const auto G = corr::ensemble_correlation(sums_of<int>({lat}));
        CHECK(G.size() == ref.size());
        CHECK(G.size() == 5);   // r_max = min side / 2
        for (std::size_t r = 0; r < ref.size(); ++r) CHECK_NEAR(G[r], ref[r], 1e-12);
    }
    std::vector<double> x(10 * 10);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (double& v : x) v = u(rng);
    // Continuous, periodic and open (the pair means of x_i, x_j differ from the mean).
    for (Boundary b : {Boundary::Periodic, Boundary::Open}) {
        RegularLattice<double> lat(x, {10, 10}, b);
        const auto ref = corr::spatial_correlation(lat);
        const auto G = corr::ensemble_correlation(sums_of<double>({lat}));
        CHECK(G.size() == ref.size());
        for (std::size_t r = 0; r < ref.size(); ++r) CHECK_NEAR(G[r], ref[r], 1e-12);
        CHECK_NEAR(corr::ensemble_length(sums_of<double>({lat})), corr::coarsening_length(ref), 1e-12);
    }
}

TEST_CASE(ensemble_centring_recovers_the_domain_scale_that_per_configuration_centring_loses) {
    // Ring of 64 sites, domains of 8. Replica A has phase 0, B phase 8
    // (opposite sign everywhere): each has m = 0. With unequal domains (+ of 12,
    // - of 4) each replica has m = +/-0.5 and its own centring over-subtracts.
    const int L = 64;
    // Exact answer for the ensemble of the two m = +/-0.5 rings: <m> = 0, so
    // G = <s_i s_{i+r}>; with + domains of 12 and - domains of 4 the pair
    // correlation is c(r) = 1 - 2*(fraction of unlike pairs). Build it by brute force.
    std::vector<int> a(L), b(L);
    for (int i = 0; i < L; ++i) { a[static_cast<std::size_t>(i)] = (i % 16) < 12 ? 1 : -1; b[static_cast<std::size_t>(i)] = -a[static_cast<std::size_t>(i)]; }
    RegularLattice<int> ra(a, {L}), rb(b, {L});
    const auto per_config = corr::spatial_correlation(ra);
    const auto G = corr::ensemble_correlation(sums_of<int>({ra, rb}));
    // brute force <s_i s_{i+r}> over the ensemble (<m> = 0 exactly)
    std::vector<double> brute(G.size(), 0.0);
    for (std::size_t r = 0; r < G.size(); ++r) {
        double s = 0.0;
        for (int i = 0; i < L; ++i) s += a[static_cast<std::size_t>(i)] * a[static_cast<std::size_t>((i + static_cast<int>(r)) % L)];
        brute[r] = s / L;
    }
    for (std::size_t r = 0; r < G.size(); ++r) CHECK_NEAR(G[r], brute[r], 1e-12);
    const double Lc = corr::coarsening_length(brute);
    const double Lens = corr::ensemble_length(sums_of<int>({ra, rb}));
    CHECK_NEAR(Lens, Lc, 1e-12);
    CHECK(Lens > corr::coarsening_length(per_config));
    // Constructed value: pairs r <= 4 apart are unlike with probability r/8, so
    // c(r) = 1 - r/4 crosses 1/2 exactly at r = 2.
    CHECK_NEAR(Lens, 2.0, 1e-12);

    // Balanced domains of 8 at opposite phases: m = 0 each, ensemble = per config.
    RegularLattice<int> pa(ring_domains(L, 8, 0), {L}), pb(ring_domains(L, 8, 8), {L});
    CHECK_NEAR(corr::ensemble_length(sums_of<int>({pa, pb})), corr::coarsening_length(corr::spatial_correlation(pa)), 1e-12);
}

TEST_CASE(ensemble_in_consensus_on_one_label_has_unit_correlation) {
    RegularLattice<int> a(std::vector<int>(36, 1), {6, 6}), b(std::vector<int>(36, 1), {6, 6});
    const auto s = sums_of<int>({a, b});
    const auto G = corr::ensemble_correlation(s);
    CHECK(G.size() == 4);
    for (double g : G) CHECK(g == 1.0);
    CHECK(corr::ensemble_length(s) == 3.0);   // r_max, no NaN
    // Continuous: all opinions equal across the whole ensemble.
    RegularLattice<double> c(std::vector<double>(36, 0.25), {6, 6});
    for (double g : corr::ensemble_correlation(sums_of<double>({c, c}))) CHECK(g == 1.0);
}

TEST_CASE(ensemble_in_consensus_on_different_labels_is_finite) {
    RegularLattice<int> up(std::vector<int>(36, 1), {6, 6}), down(std::vector<int>(36, -1), {6, 6});
    const auto s = sums_of<int>({up, down});
    const auto G = corr::ensemble_correlation(s);
    // P_same = 1, shares 1/2 each: G = (1 - 1/2) / (1 - 1/2) = 1 at every r.
    for (double g : G) CHECK_NEAR(g, 1.0, 1e-12);
    const double len = corr::ensemble_length(s);
    CHECK(std::isfinite(len));
    // Three replicas, two labels, unbalanced: still finite.
    RegularLattice<int> up2(std::vector<int>(36, 1), {6, 6});
    // P_same = 1 at every r and p2 = (2/3)^2 + (1/3)^2 = 5/9: G = 1 exactly.
    for (double g : corr::ensemble_correlation(sums_of<int>({up, up2, down}))) CHECK_NEAR(g, 1.0, 1e-12);
}

TEST_CASE(ensemble_sums_merge_by_addition) {
    std::mt19937 rng(9);
    std::vector<RegularLattice<int>> lats;
    for (int k = 0; k < 4; ++k) lats.emplace_back(create_random_lattice(100, 0.5, rng), std::vector<int>{10, 10});
    corr::EnsembleSums all = sums_of<int>(lats), first = sums_of<int>({lats[0], lats[1]}), second = sums_of<int>({lats[2], lats[3]});
    first += second;
    CHECK(first.count == 4);
    const auto a = corr::ensemble_correlation(all), b = corr::ensemble_correlation(first);
    for (std::size_t r = 0; r < a.size(); ++r) CHECK_NEAR(a[r], b[r], 1e-12);
    // Adding to an empty accumulator, and an empty ensemble.
    corr::EnsembleSums empty;
    empty += all;
    CHECK(empty.count == 4);
    CHECK(corr::ensemble_correlation(corr::EnsembleSums{}).empty());
    CHECK(corr::ensemble_length(corr::EnsembleSums{}) == 0.0);
}

TEST_CASE(continuous_ensemble_correlation_is_shift_invariant_and_stable) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (Boundary b : {Boundary::Periodic, Boundary::Open}) {
        std::vector<RegularLattice<double>> plain, shifted;
        for (int k = 0; k < 3; ++k) {
            std::vector<double> x(12 * 12), y;
            // coarse domains plus noise, so G has structure
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.3 + 0.2 * static_cast<double>(((i % 12) / 4 + k) % 3) + 0.02 * u(rng);
            for (double v : x) y.push_back(v + 10.0);
            plain.emplace_back(x, std::vector<int>{12, 12}, b);
            shifted.emplace_back(y, std::vector<int>{12, 12}, b);
        }
        const auto a = corr::ensemble_correlation(sums_of<double>(plain));
        const auto c = corr::ensemble_correlation(sums_of<double>(shifted));
        for (std::size_t r = 0; r < a.size(); ++r) { CHECK_NEAR(a[r], c[r], 1e-12); CHECK(a[r] <= 1.0 + 1e-12); }
    }
    // Many identical copies of a field with a tiny spread around a large mean:
    // the variance must not be lost to cancellation.
    std::vector<double> x(32 * 32);
    for (double& v : x) v = 0.5 + 3e-7 * (u(rng) - 0.5);
    RegularLattice<double> lat(x, {32, 32});
    const auto ref = corr::spatial_correlation(lat);
    corr::EnsembleSums s;
    for (int k = 0; k < 1000; ++k) s.add(corr::pair_stats(lat));
    const auto G = corr::ensemble_correlation(s);
    for (std::size_t r = 0; r < ref.size(); ++r) CHECK_NEAR(G[r], ref[r], 1e-6);
}

TEST_CASE(ensemble_sums_refuse_to_mix_discrete_and_continuous) {
    RegularLattice<int> d(std::vector<int>(16, 1), {4, 4});
    RegularLattice<double> c(std::vector<double>(16, 0.5), {4, 4});
    corr::EnsembleSums s;
    s.add(corr::pair_stats(d));
    CHECK_THROWS_AS(s.add(corr::pair_stats(c)), std::logic_error);
    corr::EnsembleSums t;
    t.add(corr::pair_stats(c));
    CHECK_THROWS_AS(s += t, std::logic_error);
    corr::EnsembleSums empty;
    empty += t;   // an empty accumulator takes either kind
    CHECK(empty.count == 1);
}

TEST_CASE(continuous_ensemble_sums_merge_with_different_pivots) {
    std::mt19937 rng(21);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (Boundary b : {Boundary::Periodic, Boundary::Open}) {
        std::vector<RegularLattice<double>> lats;
        for (int k = 0; k < 5; ++k) {
            std::vector<double> x(10 * 10);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.1 * k + 0.3 * ((i % 10) / 5) + 0.05 * u(rng);
            lats.emplace_back(x, std::vector<int>{10, 10}, b);
        }
        auto all = sums_of<double>(lats);
        auto first = sums_of<double>({lats[0], lats[1]});
        first += sums_of<double>({lats[2], lats[3], lats[4]});
        const auto a = corr::ensemble_correlation(all), c = corr::ensemble_correlation(first);
        for (std::size_t r = 0; r < a.size(); ++r) CHECK_NEAR(a[r], c[r], 1e-12);
    }
}
