// Break-even benchmark of RejectionFreeVoterModel's two regimes against the plain voter.
//
// On a periodic lattice (dim = 1, 2 or 3, side L) coarsening from a random +-1 state, each
// sweep (advance(1)) is timed with steady_clock and binned by the active-link density rho
// after it, for three models with the same seeds: the plain VoterModel ("voter"), the rf-voter
// forced into its direct regime ("rf-direct", set_jump_thresholds(0, 0)) and forced into its
// jump regime ("rf-jump", set_jump_thresholds(2, 2)). Each model runs until consensus or until
// cap_seconds of timed sweeps, one after the other, single-threaded. Where voter / rf-jump
// seconds per sweep crosses 1 is the break-even that RejectionFreeVoterModel's ENTER_JUMP_BELOW
// and LEAVE_JUMP_ABOVE are set from; voter / rf-direct checks that the direct regime is not
// slower than the voter. benchmarks/rfvoter_breakeven.py pools the rows of many runs into that
// table (see validation/README.md, "rf-voter speed-up", for the procedure).
//
// Build with the makefile's release flags (from the repository root):
//     g++ -std=c++17 -Wall -Wextra -pthread -Iinclude -O2 benchmarks/rfvoter_breakeven.cpp -o bin/rfvoter_breakeven
// Run one process at a time on an otherwise idle machine:
//     bin/rfvoter_breakeven dim side seed cap_seconds [reverse]   >> breakeven.csv
// `reverse` runs the models in the opposite order (rf-jump first), to expose warm-up bias.
// Output: CSV rows (no header) system,model,seed,rho_lo,rho_hi,sweeps,seconds with
// system = "<dim>D<side>", one row per model and visited rho bin.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "RegularLattice.hpp"
#include "RejectionFreeVoterModel.hpp"
#include "Utils.hpp"
#include "VoterModel.hpp"

namespace {

// rho bins: those of validation/timing.py's full speed-up plan.
const std::vector<double> EDGES = {0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.035, 0.05, 0.07, 0.1,
                                   0.15, 0.2, 0.25, 0.3, 0.4, 1.0};

// Time every sweep of one model and print its per-bin totals. The initial state comes from
// `seed`, the dynamics from seed + 1000, so all three models start from the same state.
template <typename M>
void run(const char* name, int dim, int side, unsigned seed, double cap, double enter, double leave) {
    std::mt19937 rng_init(seed), rng(seed + 1000);
    std::size_t n = 1;
    for (int d = 0; d < dim; ++d) n *= static_cast<std::size_t>(side);
    M m(std::make_unique<RegularLattice<int>>(create_random_lattice(n, 0.5, rng_init),
                                              std::vector<int>(static_cast<std::size_t>(dim), side)),
        &rng);
    if constexpr (std::is_same_v<M, RejectionFreeVoterModel<int>>) m.set_jump_thresholds(enter, leave);
    (void)enter;
    (void)leave;

    std::vector<long long> sweeps(EDGES.size() - 1, 0);
    std::vector<double> secs(EDGES.size() - 1, 0.0);
    double total = 0.0;
    while (total < cap) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool absorbed = m.advance(1, /*use_mc_steps=*/true, /*stop_when_absorbed=*/true);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        total += dt;
        const double rho = m.get_active_link_density();
        std::size_t b = 0;
        while (b + 2 < EDGES.size() && rho >= EDGES[b + 1]) ++b;
        sweeps[b] += 1;
        secs[b] += dt;
        if (absorbed || rho == 0.0) break;
    }
    for (std::size_t b = 0; b < sweeps.size(); ++b)
        if (sweeps[b] > 0)
            std::printf("%dD%d,%s,%u,%g,%g,%lld,%.9g\n", dim, side, name, seed, EDGES[b], EDGES[b + 1],
                        sweeps[b], secs[b]);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 6 || (argc == 6 && std::string(argv[5]) != "reverse")) {
        std::fprintf(stderr, "usage: %s dim side seed cap_seconds [reverse]\n", argv[0]);
        return 2;
    }
    const int dim = std::atoi(argv[1]), side = std::atoi(argv[2]);
    const unsigned seed = static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10));
    const double cap = std::atof(argv[4]);
    if (dim < 1 || dim > 3 || side < 2 || !(cap > 0.0)) {
        std::fprintf(stderr, "need dim in 1..3, side >= 2 and cap_seconds > 0\n");
        return 2;
    }
    const bool reverse = argc == 6;
    for (int i = 0; i < 3; ++i) {
        switch (reverse ? 2 - i : i) {
            case 0:  run<VoterModel<int>>("voter", dim, side, seed, cap, 0.0, 0.0); break;
            case 1:  run<RejectionFreeVoterModel<int>>("rf-direct", dim, side, seed, cap, 0.0, 0.0); break;
            default: run<RejectionFreeVoterModel<int>>("rf-jump", dim, side, seed, cap, 2.0, 2.0); break;
        }
    }
    return 0;
}
