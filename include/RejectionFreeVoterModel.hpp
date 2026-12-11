#ifndef ODSP_REJECTIONFREEVOTERMODEL_HPP
#define ODSP_REJECTIONFREEVOTERMODEL_HPP

#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "Model.hpp"

// Voter model (node update) that skips updates which would change nothing.
//
// In the plain VoterModel an update is wasted whenever the chosen node copies a
// neighbour that already agrees with it. The fraction of useful ("effective")
// updates is
//     p = W / N,   W = sum_i a_i / k_i,
// where a_i is the number of neighbours disagreeing with node i. p shrinks as
// domains coarsen: in 1D it decays like t^(-1/2), so the plain model ends up
// wasting almost every update.
//
// This class simulates the SAME Markov chain in two regimes (each an exact
// sampler of the chain):
//
//   * direct: plain attempts, exactly as VoterModel with VoterUpdate::Node --
//     the same random draws, so from the same seed the trajectory is the
//     voter's until the first switch to the jump regime. No rates are kept.
//   * jump: the number of attempts up to and including the next effective one
//     is 1 + Geometric(p), so the update/sweep counters advance exactly as if
//     every attempt had been simulated; the event itself picks node i with
//     probability (a_i/k_i) / W from a sum tree (O(log N)) and then one of its
//     a_i disagreeing neighbours uniformly. The counts a_i, the tree and W are
//     rebuilt in O(N k) on entering this regime (about one sweep of the plain
//     model), kept up to date by one scan of the flipping node's neighbours
//     per flip, and dropped on leaving it.
//
// The regime follows the active-link density rho = active / total half-edges,
// with hysteresis so the O(N k) rebuild happens rarely: the jump regime is
// entered when rho < ENTER_JUMP_BELOW (0.03) and left when rho >
// LEAVE_JUMP_ABOVE (0.045); set_jump_thresholds() overrides them. The rule
// depends only on the current state, so switching is exact too. It is tested
// on entry to a batch of updates and after each change of state, as an integer
// comparison with thresholds precomputed as half-edge counts. On regular
// graphs without zealots W = rho N, so rho is p; otherwise rho is a proxy for p
// (W excludes frozen nodes, rho counts them). The trajectory does not depend
// on track_active_links: with tracking off the model keeps its own active
// half-edge count for this test, which costs the direct regime two neighbour
// scans per flip (O(k) per flip, not per attempt).
//
// Trajectories have exactly the statistics of VoterModel with VoterUpdate::Node,
// in the same time units (the tests check consensus times and exit
// probabilities against exact results and against the plain model).
//
// Speed. The thresholds come from a break-even benchmark on periodic lattices
// (1D ring, 2D square, 3D cubic) coarsening from a random +-1 state, seconds
// per sweep binned by rho, against the plain voter (benchmarks/
// rfvoter_breakeven.cpp; run on a laptop, Intel Core Ultra 7 265H, g++ 13.3
// -O2, 2026-12-11). The direct regime draws as the voter does and is never
// slower beyond noise: per sweep it is 0-10% cheaper in 1D/2D and 0-14% in 3D
// (24^3), more as rho -> 0 (~19% in 2D, ~27% in 3D; cause not measured,
// plausibly the voter's virtual per-attempt dispatch against this class's
// inlined loop). The jump regime, forced at every rho, breaks even with the
// voter at rho ~ 0.06 in 1D and 2D and ~0.05 in 3D; below it, it is faster by
// a factor ~1.2-1.6 at rho = 0.03-0.05, ~1.8-3 at 0.02-0.03 (3D lowest),
// ~2.7-4 at 0.015-0.02, ~4-4.7 at 0.01-0.015 and 5-9 at 0.005-0.01; at
// rho < 0.005 by ~20 in 2D and 3D but ~100 in 1D (that bin's gain grows with
// how far below 0.005 the run goes: down to rho = 10^-5, two walls, on the 1D
// ring of 2x10^5 sites). Above it, it is slower: ~1.8-2.6x at rho = 0.1-0.2
// and ~3.5-4.4x at 0.3-0.4. Hence the thresholds, set by the rule "smallest
// measured break-even, never slower": leave above 0.045 (the 3D break-even,
// ~0.049 by linear interpolation between bin centres, rounded down to a
// multiple of 0.005 as benchmarks/rfvoter_breakeven.py does), enter below
// 0.03 (0.7 x leave, rounded to 0.005), so that a rebuild (about one sweep of the
// plain model) pays for itself. They are conservative, calibrated on the
// machine where the jump regime was relatively costliest: on another machine
// the break-even may be higher (on the cluster that produced the published
// timings, a Xeon E5-2643 v4, the old jump regime -- 3-4 neighbour scans per
// flip, against one now -- already beat the voter at rho = 0.05-0.1), so
// there the defaults give away some speed between 0.03 and the local
// break-even. To retune, run the benchmark on the target machine and change
// the two constants below (validation/README.md, "rf-voter speed-up").
//
// When it pays off: wherever rho gets small -- 1D and quasi-1D systems, and the
// late, nearly ordered stage of any run. On 2D/3D lattices rho stays around
// 0.1-0.3 for most of the run (it decays only logarithmically in 2D and
// plateaus in 3D), so this class runs in its direct regime there, at the
// plain model's speed, and gains only at the end. On a complete graph (k = N - 1)
// a jump-regime flip costs O(N log N) (each of the N - 1 neighbours changes its
// a_j and each tree update is O(log N)): use VoterModel, which is O(1) there.
//
// Zealots (Model::set_frozen) are supported: a frozen node has weight 0 in the
// jump regime, so it is never chosen to change, but it still influences its
// neighbours.
template <typename T>
class RejectionFreeVoterModel : public Model<T> {
public:
    // Default regime thresholds on rho (see above).
    static constexpr double ENTER_JUMP_BELOW = 0.03;
    static constexpr double LEAVE_JUMP_ABOVE = 0.045;

    RejectionFreeVoterModel(std::unique_ptr<BaseGraph<T>> graph, std::mt19937* rng,
                            bool track_active_links = true)
        : Model<T>(std::move(graph), rng, track_active_links) {
        if (!this->_tracks_active_links()) {
            const BaseGraph<T>& g = this->graph();
            for (std::size_t i = 0; i < g.size(); ++i)
                _own_active_half_edges += static_cast<long long>(g.degree(i))
                                        - static_cast<long long>(g.count_neighbours_in_state(i, g.get_state(i)));
        }
        set_jump_thresholds(ENTER_JUMP_BELOW, LEAVE_JUMP_ABOVE);
    }

    // Enter the jump regime when rho < enter_below, leave it when
    // rho > leave_above (0 <= enter_below <= leave_above). Takes effect at the
    // next update. Enter 0 keeps the direct regime; enter above 1 forces the
    // jump regime from the next update on.
    void set_jump_thresholds(double enter_below, double leave_above) {
        if (!(0.0 <= enter_below && enter_below <= leave_above))
            throw std::invalid_argument("RejectionFreeVoterModel: jump thresholds need 0 <= enter_below <= "
                                        "leave_above, got " + std::to_string(enter_below) + " and " +
                                        std::to_string(leave_above) + ".");
        // rho(a) = a / total, the same double the accessors give (0 without
        // edges). It is nondecreasing in a, so each threshold becomes the first
        // half-edge count on the other side of it.
        const long long total = 2 * this->get_edge_count();
        auto rho = [total](long long a) {
            return total == 0 ? 0.0 : static_cast<double>(a) / static_cast<double>(total);
        };
        auto first_count = [total](auto above) {   // first a in [0, total] with above(a), else total + 1
            long long lo = 0, hi = total + 1;
            while (lo < hi) {
                const long long mid = lo + (hi - lo) / 2;
                if (above(mid)) hi = mid;
                else            lo = mid + 1;
            }
            return lo;
        };
        _enter_below_half = first_count([&](long long a) { return rho(a) >= enter_below; });
        _leave_from_half  = first_count([&](long long a) { return rho(a) > leave_above; });
    }

    bool in_jump_regime() const { return _jumping; }

    // Probability that an attempted update changes the state: W / N (frozen
    // nodes excluded). Kept in the jump regime; recounted in O(N k) in the
    // direct regime, which keeps no rates (a diagnostic accessor).
    double effective_update_probability() const {
        const std::size_t n = this->size();
        if (n == 0) return 0.0;
        if (_jumping) return _tree[1] / static_cast<double>(n);
        const BaseGraph<T>& g = this->graph();
        double W = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t k = g.degree(i);
            if (k == 0 || this->is_frozen(i)) continue;
            W += static_cast<double>(k - g.count_neighbours_in_state(i, g.get_state(i))) / static_cast<double>(k);
        }
        return W / static_cast<double>(n);
    }

protected:
    void _single_update() override { _advance_updates(1); }

    void _on_frozen_changed() override {
        if (_jumping) _rebuild_tree();   // a_i do not depend on it; the weights do
    }

    void _advance_updates(long long n) override {
        long long remaining = n;
        while (remaining > 0) {
            // Regime test: here only, i.e. on entry and after each change of
            // state (the regime depends on nothing else).
            const long long active = _active_half_edges_now();
            if (_jumping) {
                if (active >= _leave_from_half) _jumping = false;
            } else if (active < _enter_below_half) {
                _enter_jump_regime();
            }

            if (!_jumping) {
                // Plain attempts until one changes the state.
                do {
                    --remaining;
                    if (_direct_attempt()) break;
                } while (remaining > 0);
                continue;
            }

            const double W = _tree[1];
            if (W <= 0.0) return;    // no disagreeing pair left: nothing can ever change
            const double p = W / static_cast<double>(this->size());
            long long wait = 1;      // attempts up to and including the next effective one
            if (p < 1.0) wait += std::geometric_distribution<long long>(p)(this->rng());
            // If the event falls after this window, drop it: attempts are
            // independent given the state, so redrawing later is exact
            // (memorylessness of the geometric distribution).
            if (wait > remaining) return;
            remaining -= wait;
            _jump_to_effective_update();
        }
    }

private:
    long long _active_half_edges_now() const {
        return this->_tracks_active_links() ? this->_tracked_active_half_edges() : _own_active_half_edges;
    }

    void _count_flip(std::size_t c_old, std::size_t c_new) {
        if (!this->_tracks_active_links())
            _own_active_half_edges += 2 * (static_cast<long long>(c_old) - static_cast<long long>(c_new));
    }

    double _weight(std::size_t i) const {
        if (this->is_frozen(i)) return 0.0;
        const std::size_t k = this->graph().degree(i);
        return k == 0 ? 0.0 : static_cast<double>(_active[i]) / static_cast<double>(k);
    }

    // Count a_i from scratch, then build the tree (and W = its root).
    void _enter_jump_regime() {
        const BaseGraph<T>& g = this->graph();
        const std::size_t n = g.size();
        if (_tree.empty()) {   // first entry: allocate (the graph's size is fixed)
            _active.resize(n);
            while (_capacity < n) _capacity *= 2;
            _tree.assign(2 * _capacity, 0.0);
        }
        for (std::size_t i = 0; i < n; ++i)
            _active[i] = g.degree(i) - g.count_neighbours_in_state(i, g.get_state(i));
        _rebuild_tree();
        _jumping = true;
    }

    // Rebuild the sum tree from the counts a_i.
    void _rebuild_tree() {
        const std::size_t n = this->size();
        for (std::size_t i = 0; i < n; ++i) _tree[_capacity + i] = _weight(i);
        for (std::size_t v = _capacity - 1; v >= 1; --v) _tree[v] = _tree[2 * v] + _tree[2 * v + 1];
    }

    void _set_tree_weight(std::size_t i) {
        std::size_t v = _capacity + i;
        _tree[v] = _weight(i);
        // Recompute ancestors from their children (rather than adding a delta)
        // so rounding errors cannot accumulate: the total is exactly 0 when all
        // weights are 0.
        for (v /= 2; v >= 1; v /= 2) _tree[v] = _tree[2 * v] + _tree[2 * v + 1];
    }

    // Node with probability weight / total. Never returns a zero-weight leaf:
    // a child with zero sum is never entered, even at rounding boundaries.
    std::size_t _sample_node() {
        std::uniform_real_distribution<double> d(0.0, _tree[1]);
        double u = d(this->rng());
        std::size_t v = 1;
        while (v < _capacity) {
            const double left = _tree[2 * v];
            if ((u < left && left > 0.0) || _tree[2 * v + 1] <= 0.0) {
                v = 2 * v;
            } else {
                u -= left;
                v = 2 * v + 1;
            }
        }
        return v - _capacity;
    }

    // One attempt of the plain voter rule, with VoterModel's draws in its
    // order: node, then neighbour (also for a frozen node, which then refuses).
    // Returns whether the state changed.
    bool _direct_attempt() {
        const BaseGraph<T>& g = this->graph();
        const std::size_t i = this->random_node();
        if (g.degree(i) == 0) return false;
        const T new_value = g.get_state(this->random_neighbour(i));
        const T old = g.get_state(i);
        if (new_value == old || this->is_frozen(i)) return false;
        const std::size_t c_old = g.count_neighbours_in_state(i, old);
        const std::size_t c_new = g.count_neighbours_in_state(i, new_value);
        this->_apply_counted(i, new_value, c_old, c_new);
        _count_flip(c_old, c_new);
        return true;
    }

    // The next effective update: node with probability (a_i/k_i) / W, then a
    // uniform choice among its disagreeing neighbours.
    void _jump_to_effective_update() {
        const BaseGraph<T>& g = this->graph();
        const std::size_t i = _sample_node();
        const T old = g.get_state(i);

        std::uniform_int_distribution<std::size_t> pick(0, _active[i] - 1);
        std::size_t r = pick(this->rng());
        for (std::size_t j : g.neighbours(i)) {
            const T sj = g.get_state(j);
            if (sj != old && r-- == 0) { _flip_jumping(i, sj); return; }
        }
    }

    // Jump regime: node i adopts new_value != its state. One scan of its
    // neighbours gives the counts Model needs and refreshes their a_j and
    // weights; edges to neighbours holding neither value stay active.
    void _flip_jumping(std::size_t i, T new_value) {
        const BaseGraph<T>& g = this->graph();
        const T old = g.get_state(i);
        std::size_t c_old = 0, c_new = 0;
        for (std::size_t j : g.neighbours(i)) {
            const T sj = g.get_state(j);
            if (sj == old)            { ++c_old; ++_active[j]; }   // edge becomes active
            else if (sj == new_value) { ++c_new; --_active[j]; }   // edge becomes inactive
            else continue;
            _set_tree_weight(j);
        }
        this->_apply_counted(i, new_value, c_old, c_new);
        _count_flip(c_old, c_new);
        _active[i] = g.degree(i) - c_new;
        _set_tree_weight(i);
    }

    bool        _jumping = false;              // current regime
    long long   _enter_below_half = 0;         // enter the jump regime when active half-edges < this
    long long   _leave_from_half = 0;          // leave it when active half-edges >= this
    long long   _own_active_half_edges = 0;    // used only when Model does not track them

    // Jump regime only (stale outside it):
    std::vector<std::size_t> _active;          // a_i: neighbours disagreeing with i
    std::size_t              _capacity = 1;    // leaves in the sum tree (power of two >= N)
    std::vector<double>      _tree;            // sum tree: leaves at [_capacity, 2 _capacity); W = _tree[1]
};

#endif // ODSP_REJECTIONFREEVOTERMODEL_HPP
