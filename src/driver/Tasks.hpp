#ifndef ODSP_DRIVER_TASKS_HPP
#define ODSP_DRIVER_TASKS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "CsvWriter.hpp"
#include "Ensemble.hpp"
#include "Setup.hpp"
#include "Options.hpp"
#include "Parallel.hpp"

// The three tasks of the driver (run, ensemble, stationary) and parameter
// sweeps over the last two. Each task prints a readable summary and, given a
// CSV prefix, writes its data; ensemble and stationary also return a summary
// row (name, value) that a sweep collects into one table.

namespace driver {

// The library's nesting parallel loop (include/Parallel.hpp): a sweep point's
// replicas or chains run on the same pool as the sweep, so threads freed by
// finished points help the ones still running.
using par::parallel_for;

using Row = std::vector<std::pair<std::string, double>>;

struct TaskParams {
    std::string task = "run";
    long long   steps = 1000;
    long long   every = 1;
    bool        stop = true;
    std::vector<std::string> observables;
    int         replicas = 100;
    long long   first_replica = 0;          // ensemble: index of the first replica (--first-replica)
    bool        sweeps_unit = true;
    std::string observable;
    long long   burn_in = 1000;
    int         samples = 1000;
    int         interval = 1;
    int         blocks = 20;
    int         bins = 50;
    int         chains = 1;                 // stationary: independent chains (--replicas)
    double      threshold = std::nan("");   // ensemble: largest-share threshold (NaN = none)
    std::vector<long long> times;           // recording times (run; ensemble time series if non-empty)
    bool        correlation = false;        // write G(r) curves (--correlation)
    bool        save_states = false;        // write the final configuration(s) (--save-states)
    bool        save_trajectories = false;  // ensemble: every replica's time series (--save-trajectories)
    std::string states_prefix;              // ... to <states_prefix>_states.csv (a sweep point's own prefix)
};

// Observables measured against a snapshot at waiting time t_w ("_tw<t>").
inline bool is_two_time(const std::string& name) { return tw_of(name) >= 0; }

// Expands "autocorrelation" / "overlap" into one observable per --tw value and
// adds the waiting times to the recording grid (so the snapshots are taken
// exactly at t_w). Only reads --tw when such an observable was asked for.
inline void expand_two_time(Options& o, TaskParams& t) {
    bool wanted = false;
    for (const auto& n : t.observables) wanted |= n == "autocorrelation" || n == "overlap";
    if (!wanted) return;
    if (!o.has("tw")) throw OptionError("observables autocorrelation/overlap need waiting times: --tw t1,t2,...");
    std::vector<long long> tws;
    for (const std::string& v : o.word_list("tw", "")) {
        try {
            std::size_t used = 0;
            const long long tw = std::stoll(v, &used);
            if (used != v.size() || tw < 0 || tw > t.steps) throw std::out_of_range(v);
            tws.push_back(tw);
        } catch (const std::exception&) {
            throw OptionError("option --tw: expected waiting times in 0.." + std::to_string(t.steps) + ", got '" + v + "'");
        }
    }
    std::vector<std::string> expanded;
    for (const auto& n : t.observables) {
        if (n != "autocorrelation" && n != "overlap") { expanded.push_back(n); continue; }
        for (long long tw : tws) expanded.push_back(n + "_tw" + std::to_string(tw));
    }
    t.observables = expanded;
    if (!t.times.empty()) {
        for (long long tw : tws) t.times.push_back(tw);   // (a range insert trips a GCC 13 false-positive warning)
        std::sort(t.times.begin(), t.times.end());
        t.times.erase(std::unique(t.times.begin(), t.times.end()), t.times.end());
    }
}

// Times at which to record, from 0 to steps (both included), strictly
// increasing: every `every` steps, or -- when per_decade > 0 -- log-spaced with
// that many points per decade (10^(i/per_decade), rounded, duplicates dropped).
inline std::vector<long long> recording_times(long long steps, long long every, int per_decade) {
    std::vector<long long> times = {0};
    if (per_decade > 0) {
        for (int i = 0;; ++i) {
            const long long t = std::llround(std::pow(10.0, static_cast<double>(i) / per_decade));
            if (t >= steps) break;
            if (t > times.back()) times.push_back(t);
        }
    } else {
        const long long e = std::max<long long>(every, 1);
        for (long long t = e; t < steps; t += e) times.push_back(t);
    }
    if (steps > times.back()) times.push_back(steps);
    return times;
}

// --log-times [k]: k points per decade (bare flag = 10); 0 if not given.
inline int read_log_times(Options& o) {
    if (!o.has("log-times")) return 0;
    const std::string v = o.str("log-times");
    if (v == "true") return 10;
    try {
        std::size_t used = 0;
        const int k = std::stoi(v, &used);
        if (used == v.size() && k >= 1) return k;
    } catch (const std::exception&) {}
    throw OptionError("option --log-times: expected a number of points per decade >= 1, got '" + v + "'");
}

inline TaskParams read_task(Options& o, const std::string& task, const ModelSpec& m, const InitSpec& init) {
    TaskParams t;
    t.task = task;
    t.save_states = o.flag("save-states", false);
    t.save_trajectories = o.flag("save-trajectories", false);
    if (t.save_trajectories && task != "ensemble")
        throw OptionError("--save-trajectories is for --task ensemble with a time series (--every or --log-times)");
    if (o.has("first-replica") && task != "ensemble")
        throw OptionError("--first-replica is for --task ensemble (it picks which replicas of the ensemble to run)");
    auto positive = [&o](const std::string& key, long long fallback) {
        const long long v = o.integer(key, fallback);
        if (v < 1) throw OptionError("option --" + key + " must be >= 1");
        return v;
    };
    // Recording grid: --every n or --log-times [k], not both.
    auto read_grid = [&](long long default_every) -> std::vector<long long> {
        if (o.has("every") && o.has("log-times")) throw OptionError("use either --every or --log-times, not both");
        const int per_decade = read_log_times(o);
        if (per_decade > 0) return recording_times(t.steps, 0, per_decade);
        if (default_every == 0 && !o.has("every")) return {};
        t.every = positive("every", default_every > 0 ? default_every : 1);
        return recording_times(t.steps, t.every, 0);
    };
    if (task == "run") {
        t.steps = positive("steps", 1000);
        t.times = read_grid(1);
        t.stop = o.flag("stop", true);
        const auto d = default_observables(m, init, task);
        std::string joined;
        for (const auto& n : d) joined += (joined.empty() ? "" : ",") + n;
        t.observables = o.word_list("observables", joined);
        expand_two_time(o, t);
        t.correlation = o.flag("correlation", false);
    } else if (task == "ensemble") {
        t.replicas = static_cast<int>(positive("replicas", 100));
        t.first_replica = o.integer("first-replica", 0);
        if (t.first_replica < 0) throw OptionError("option --first-replica must be >= 0");
        t.sweeps_unit = o.choice("time-unit", "sweeps", {"sweeps", "updates"}) == "sweeps";
        t.steps = positive("steps", t.sweeps_unit ? 10000 : 100000000LL);
        t.times = read_grid(0);   // empty: no time series
        if (o.has("threshold")) {
            if (is_continuous(m.name)) throw OptionError("option --threshold needs discrete opinions (model " + m.name + ")");
            t.threshold = o.num("threshold");
            if (!(t.threshold > 0.0 && t.threshold <= 1.0)) throw OptionError("option --threshold must be in (0, 1]");
        }
        const auto d = default_observables(m, init, task);
        std::string joined;
        for (const auto& n : d) joined += (joined.empty() ? "" : ",") + n;
        t.observables = o.word_list("observables", joined);
        expand_two_time(o, t);
        t.correlation = o.flag("correlation", false);
        for (const auto& n : t.observables)
            if (is_two_time(n) && t.times.empty())
                throw OptionError("observable " + n + " needs an ensemble time series: add --every or --log-times");
        if (t.save_trajectories && t.times.empty())
            throw OptionError("--save-trajectories is for --task ensemble with a time series (--every or --log-times)");
        if (t.correlation && t.times.empty())
            throw OptionError("--correlation in an ensemble needs a time series: add --every or --log-times");
    } else {   // stationary
        t.observable = o.str("observable", default_observables(m, init, task).front());
        t.burn_in = o.integer("burn-in", 1000);
        if (t.burn_in < 0) throw OptionError("option --burn-in must be >= 0");
        t.samples = static_cast<int>(positive("samples", 1000));
        t.interval = static_cast<int>(positive("interval", 1));
        t.blocks = static_cast<int>(positive("blocks", 20));
        t.bins = static_cast<int>(positive("bins", 50));
        t.chains = static_cast<int>(positive("replicas", 1));
        t.correlation = o.flag("correlation", false);
    }
    return t;
}

inline std::string path_for(const std::string& prefix, const std::string& name) {
    return prefix.empty() ? std::string() : prefix + "_" + name + ".csv";
}

// Final configurations, one column each, in the format --init file reads: a
// commented header ("# node,<names>") and one row per node, named by
// node_name(). Values are written exactly (shortest round-trip form).
template <typename T>
void write_states(const std::string& prefix, const Topology& g, const std::vector<std::string>& names,
                  const std::vector<std::vector<T>>& columns) {
    std::vector<std::string> header = {"# node"};
    header.insert(header.end(), names.begin(), names.end());
    CsvWriter out(path_for(prefix, "states"), header);
    std::vector<double> row(columns.size());
    for (std::size_t i = 0; i < g.nodes; ++i) {
        for (std::size_t k = 0; k < columns.size(); ++k)
            row[k] = static_cast<double>(columns[k][i]);
        out.row_values(node_name(g, i), row);
    }
}

inline std::vector<std::string> numbered(const std::string& name, int count, long long first = 0) {
    std::vector<std::string> v;
    for (int k = 0; k < count; ++k)
        v.push_back(name + std::to_string(first + k));
    return v;
}

inline std::string fmt(double v, int precision = 6) {
    std::ostringstream os;
    os << std::setprecision(precision) << v;
    return os.str();
}

// ----------------------------------------------------------------------- run

template <typename T>
void task_run(const TaskParams& t, const Setup<T>& s, unsigned seed, const std::string& prefix) {
    std::mt19937 rng(seed);
    auto model = s.factory(rng);
    std::vector<Observable<T>> obs;
    for (const auto& name : t.observables)
        obs.push_back(make_observable<T>(name, s.model, /*per_interval=*/true, s.context));

    std::vector<std::string> header = {"sweep"};
    header.insert(header.end(), t.observables.begin(), t.observables.end());
    CsvWriter csv(path_for(prefix, "timeseries"), header);
    // G(r) at every recording time, long format: sweep, r, G.
    CsvWriter curves(t.correlation ? path_for(prefix, "correlation") : std::string(), {"sweep", "r", "G"});

    std::vector<int> widths;   // each column at least as wide as its name
    for (const auto& n : t.observables) widths.push_back(static_cast<int>(std::max<std::size_t>(14, n.size() + 2)));
    std::cout << std::setw(10) << "sweep";
    for (std::size_t k = 0; k < t.observables.size(); ++k) std::cout << std::setw(widths[k]) << t.observables[k];
    std::cout << '\n';
    long long next_print = 1;
    auto record = [&](long long sweep, bool force_print) {
        std::vector<double> values;
        for (const auto& f : obs) values.push_back(f(*model));
        csv.row_values(std::to_string(sweep), values);
        if (t.correlation) {
            const auto G = corr::spatial_correlation(static_cast<const RegularLattice<T>&>(model->get_graph()));
            for (std::size_t r = 0; r < G.size(); ++r) curves.row(sweep, r, G[r]);
        }
        if (sweep == 0 || sweep >= next_print || force_print) {   // print on a log scale
            std::cout << std::setw(10) << sweep;
            for (std::size_t k = 0; k < values.size(); ++k) std::cout << std::setw(widths[k]) << fmt(values[k]);
            std::cout << '\n';
            while (next_print <= sweep) next_print *= 2;
        }
    };

    record(0, false);
    long long sweep = 0;
    std::size_t next = 1;   // index of the next recording time
    bool absorbed = false;
    while (sweep < t.steps) {
        model->advance(1, true, false);
        ++sweep;
        absorbed = model->is_absorbing_state();
        const bool last = sweep == t.steps || (t.stop && absorbed);
        const bool due = next < t.times.size() && t.times[next] == sweep;
        if (due) ++next;
        if (due || last) record(sweep, last);
        if (t.stop && absorbed) break;
    }
    std::cout << "\nStopped after " << sweep << " sweeps"
              << (absorbed ? (model->is_consensus_reached() ? " in consensus" : ", converged (no further change)")
                           : (model->is_consensus_reached() ? " (in consensus at this moment)" : ""))
              << ".\n";
    if (!prefix.empty()) std::cout << "Time series written to " << path_for(prefix, "timeseries") << '\n';
    if (t.save_states) {
        write_states<T>(t.states_prefix, *s.topology, {"opinion"}, {model->get_graph().states()});
        std::cout << "Final state written to " << path_for(t.states_prefix, "states") << '\n';
    }
}

// ------------------------------------------------------------------ ensemble

// Ensemble-centred coarsening length and G(r) (corr::EnsembleSums) in ensemble
// time series. Errors come from a delete-a-group jackknife over replica groups:
// replica i (global index, --first-replica offset included) belongs to group
// i mod kReplicaGroups, so with fewer replicas than that every replica is its
// own group, and the blocks of a split run fill the same groups as the whole
// run. The per-(time, group) sums go to prefix_pairs.csv (write_pair_sums), from
// which odspy merge rebuilds the estimates of a split run.
constexpr long long kReplicaGroups = 20;

struct GroupEstimate {
    std::vector<double> G, G_err;   // r = 0..r_max
    double length = std::nan(""), length_err = std::nan("");
};

// The estimate from the sums of every group (empty groups are ignored): the
// totals are summed over the groups in increasing order (as odspy merge does),
// and the errors are sqrt((g-1)/g sum_j (x_-j - mean_j x_-j)^2) over the g
// non-empty groups, x_-j the estimate without group j (0 for a single group).
inline GroupEstimate group_estimate(const std::vector<corr::EnsembleSums>& groups) {
    GroupEstimate e;
    std::vector<std::size_t> used;
    corr::EnsembleSums all;
    for (std::size_t j = 0; j < groups.size(); ++j)
        if (groups[j].count > 0) {
            all += groups[j];
            used.push_back(j);
        }
    if (used.empty()) return e;
    e.G = corr::ensemble_correlation(all);
    e.length = corr::coarsening_length(e.G);
    e.G_err.assign(e.G.size(), 0.0);
    e.length_err = 0.0;
    if (used.size() < 2) return e;
    // Leave-one-group-out estimates (no subtraction for the sums: O(g^2) additions, g <= 20).
    std::vector<std::vector<double>> G_out;
    std::vector<double> L_out;
    for (std::size_t j : used) {
        corr::EnsembleSums rest;
        for (std::size_t i : used)
            if (i != j) rest += groups[i];
        G_out.push_back(corr::ensemble_correlation(rest));
        L_out.push_back(corr::coarsening_length(G_out.back()));
    }
    const double g = static_cast<double>(used.size());
    auto jackknife = [g](const std::vector<double>& x) {
        double mean = 0.0, ss = 0.0;
        for (double v : x) mean += v;
        mean /= g;
        for (double v : x) ss += (v - mean) * (v - mean);
        return std::sqrt((g - 1.0) / g * ss);
    };
    e.length_err = jackknife(L_out);
    std::vector<double> column(used.size());
    for (std::size_t r = 0; r < e.G.size(); ++r) {
        for (std::size_t j = 0; j < used.size(); ++j) column[j] = G_out[j][r];
        e.G_err[r] = jackknife(column);
    }
    return e;
}

// One time's block of prefix_pairs.csv (columns time,group,stat,index,sum,sum_running):
// for every non-empty group, in increasing group order, the fields of its sums
// over all its replicas (sum) and over those still running (sum_running; 0 for
// a field the running sums lack, pivot included when none is running). Rows,
// with index = r for per-distance fields, the label for shares, 0 otherwise:
//   count 0; then discrete: same r (r = 0..r_max), share label (labels ascending);
//   continuous: pivot 0, dmean 0, dmean_sq 0, var 0, cov r, edge r, dmean_edge r.
// Values are written exactly (shortest round-trip form, see CsvWriter).
inline void write_pair_sums(CsvWriter& out, long long time, const std::vector<corr::EnsembleSums>& all,
                            const std::vector<corr::EnsembleSums>& running) {
    if (!out.enabled()) return;
    auto at = [](const std::vector<double>& v, std::size_t i) { return i < v.size() ? v[i] : 0.0; };
    for (std::size_t j = 0; j < all.size(); ++j) {
        const corr::EnsembleSums &a = all[j], &b = running[j];
        if (a.count == 0) continue;
        const long long group = static_cast<long long>(j);
        out.row(time, group, "count", 0, a.count, b.count);
        if (a.continuous) {
            out.row(time, group, "pivot", 0, a.pivot, b.pivot);
            out.row(time, group, "dmean", 0, a.dmean, b.dmean);
            out.row(time, group, "dmean_sq", 0, a.dmean_sq, b.dmean_sq);
            out.row(time, group, "var", 0, a.var, b.var);
            for (std::size_t r = 0; r < a.cov.size(); ++r) out.row(time, group, "cov", r, a.cov[r], at(b.cov, r));
            for (std::size_t r = 0; r < a.edge.size(); ++r) out.row(time, group, "edge", r, a.edge[r], at(b.edge, r));
            for (std::size_t r = 0; r < a.dmean_edge.size(); ++r)
                out.row(time, group, "dmean_edge", r, a.dmean_edge[r], at(b.dmean_edge, r));
        } else {
            for (std::size_t r = 0; r < a.same.size(); ++r) out.row(time, group, "same", r, a.same[r], at(b.same, r));
            for (const auto& kv : a.shares) {
                const auto it = b.shares.find(kv.first);
                out.row(time, group, "share", kv.first, kv.second, it == b.shares.end() ? 0.0 : it->second);
            }
        }
    }
}

template <typename T>
Row task_ensemble(const TaskParams& t, const Setup<T>& s, unsigned seed, int threads, const std::string& prefix,
                  bool verbose) {
    ObservableContext ctx = s.context;
    ctx.sweeps = t.sweeps_unit;
    // Final values: every observable except the two-time ones, which follow a
    // trajectory (their last value is in the time series).
    std::vector<std::string> final_names;
    for (const auto& name : t.observables)
        if (!is_two_time(name)) final_names.push_back(name);
    std::vector<typename Ensemble<T>::FinalObservable> obs;
    for (const auto& name : final_names) obs.push_back(make_observable<T>(name, s.model, false, ctx));
    // Hidden observables after the requested ones: did the replica end absorbed
    // (consensus, or convergence for continuous models) rather than at the step
    // cap? And, for majority rule, when did it freeze: the time of its last
    // opinion change, in the run's unit (the sweep it happened in, so a
    // consensus run gives its stop time); NaN if it hit the cap.
    obs.push_back([](const Model<T>& m) { return m.is_absorbing_state() ? 1.0 : 0.0; });
    const bool majority = s.model.name == "majority";
    if (majority)
        obs.push_back([sweeps = t.sweeps_unit](const Model<T>& m) {
            if (!m.is_absorbing_state()) return std::nan("");
            const long long u = static_cast<const MajorityModel<T>&>(m).last_change_update();
            const long long n = static_cast<long long>(m.get_graph().size());
            return static_cast<double>(sweeps ? (u + n - 1) / n : u);
        });

    typename Ensemble<T>::Hooks hooks;
    const std::size_t R = static_cast<std::size_t>(t.replicas);
    const bool sweeps = t.sweeps_unit;

    // Time at which the largest opinion share first reaches the threshold (-1: never).
    std::vector<long long> threshold_times(R, -1);
    const bool use_threshold = !std::isnan(t.threshold);
    const double x = t.threshold;

    // Time series: each replica records every observable at the grid times into
    // its own slots; after it stops, its final state fills the remaining times
    // (an absorbed state never changes again). Observables are created per
    // replica, so per-interval ones (activity) keep separate state.
    const std::vector<long long>& grid = t.times;
    const std::size_t K = grid.size(), O = t.observables.size();
    const bool series = K > 0;
    std::vector<double> series_values(series ? R * K * O : 0);
    std::vector<std::size_t> recorded(R, 0);
    std::vector<std::vector<Observable<T>>> replica_obs(R);
    auto slot = [&series_values, K, O](std::size_t r, std::size_t k, std::size_t o) -> double& {
        return series_values[(r * K + k) * O + o];
    };
    // With `length` in the time series or --correlation: every replica's pair
    // statistics at every recording time, summed per (time, group) after the run
    // for the ensemble-centred G(r) (stored rather than summed on the fly, so the
    // sums do not depend on the order in which threads finish). The replica's own
    // per-configuration length (trajectories) comes from the same statistics.
    const std::size_t length_o =
        static_cast<std::size_t>(std::find(t.observables.begin(), t.observables.end(), "length") - t.observables.begin());
    const bool pairs = series && (length_o < O || t.correlation);
    std::vector<corr::PairStats> pair_store(pairs ? R * K : 0);
    auto stats_of = [](const Model<T>& m) {
        return corr::pair_stats(static_cast<const RegularLattice<T>&>(m.get_graph()));
    };
    // Records replica r's observables at grid time k (the statistics at k already stored if `pairs`).
    auto record_at = [&](std::size_t r, std::size_t k, const Model<T>& m) {
        for (std::size_t o = 0; o < O; ++o)
            slot(r, k, o) = pairs && o == length_o
                                ? corr::coarsening_length(corr::configuration_correlation(pair_store[r * K + k]))
                                : replica_obs[r][o](m);
    };

    if (use_threshold || series) {
        hooks.step = [&, x, sweeps, use_threshold, series](int replica) {
            const std::size_t r = static_cast<std::size_t>(replica);
            if (series)
                for (const auto& name : t.observables) replica_obs[r].push_back(make_observable<T>(name, s.model, true, ctx));
            return typename Model<T>::Observer([&, r, x, sweeps, use_threshold, series](const Model<T>& m) {
                const long long now = sweeps ? m.get_mc_steps() : m.get_updates();
                if constexpr (std::is_integral<T>::value)
                    if (use_threshold && threshold_times[r] < 0 && m.largest_opinion_fraction() >= x - 1e-12)
                        threshold_times[r] = now;
                if (series && recorded[r] < K && grid[recorded[r]] == now) {
                    if (pairs) pair_store[r * K + recorded[r]] = stats_of(m);
                    record_at(r, recorded[r], m);
                    ++recorded[r];
                }
            });
        };
    }
    // Continuous opinions: keep each replica's final clusters.
    std::vector<std::vector<OpinionCluster>> clusters(R);
    const bool keep_clusters = is_continuous(s.model.name) && !prefix.empty();
    // Discrete opinions with a domain observable: keep each replica's final domains.
    const bool keep_domains = !is_continuous(s.model.name) && !prefix.empty() &&
                              std::any_of(t.observables.begin(), t.observables.end(), is_domain_observable);
    std::vector<DomainStats> domains(keep_domains ? R : 0);
    std::vector<std::vector<T>> finals(t.save_states ? R : 0);   // --save-states, by replica
    if (series || keep_clusters || keep_domains || t.save_states)
        hooks.finish = [&, series, keep_clusters, keep_domains](int replica, const Model<T>& m) {
            const std::size_t r = static_cast<std::size_t>(replica);
            if (t.save_states)
                finals[r] = m.get_graph().states();
            if (pairs && recorded[r] < K) {   // the final state's statistics, once for all remaining times
                const corr::PairStats final_stats = stats_of(m);
                for (std::size_t k = recorded[r]; k < K; ++k) pair_store[r * K + k] = final_stats;
            }
            for (; series && recorded[r] < K; ++recorded[r]) record_at(r, recorded[r], m);
            if constexpr (std::is_integral<T>::value)
                if (keep_domains) domains[r] = find_domains(m.get_graph());
            if (keep_clusters) {
                const auto& xs = m.get_graph().states();
                clusters[r] = opinion_clusters(std::vector<double>(xs.begin(), xs.end()), 1e-3);
            }
        };

    const long long first = t.first_replica;   // replica labels in the output files: first, first + 1, ...
    Ensemble<T> ens(s.factory, seed, static_cast<unsigned long long>(first));
    const auto r = ens.run(t.replicas, t.steps, t.sweeps_unit, threads, obs, hooks);
    if (t.save_states) {
        write_states<T>(t.states_prefix, *s.topology, numbered("replica", t.replicas, first), finals);
        if (verbose)
            std::cout << "Final states written to " << path_for(t.states_prefix, "states") << " (one column per replica)\n";
    }
    const std::vector<double>& absorbed_flags = r.final_observables[final_names.size()];
    const std::vector<double> freeze_times = majority ? r.final_observables[final_names.size() + 1] : std::vector<double>();
    obs.resize(final_names.size());
    int absorbed = 0;
    for (double a : absorbed_flags) absorbed += a > 0.5 ? 1 : 0;
    const std::string unit = t.sweeps_unit ? "sweeps" : "updates";

    Row row = {{"replicas", r.replicas},
               {"consensus_fraction", static_cast<double>(r.consensus_count) / r.replicas},
               {"absorbed_fraction", static_cast<double>(absorbed) / r.replicas},
               {"mean_consensus_time", r.mean_consensus_time},
               {"sd_consensus_time", r.stddev_consensus_time},
               {"median_consensus_time", r.median_consensus_time},
               {"mean_consensus_time_lower_bound", r.mean_consensus_time_lower_bound}};
    double mean_freeze = std::nan(""), sd_freeze = std::nan("");
    if (majority) {   // over the absorbed replicas
        double sum = 0.0, sum2 = 0.0;
        int count = 0;
        for (double v : freeze_times)
            if (!std::isnan(v)) { sum += v; sum2 += v * v; ++count; }
        if (count > 0) {
            mean_freeze = sum / count;
            sd_freeze = std::sqrt(std::max(0.0, sum2 / count - mean_freeze * mean_freeze));
        }
        row.push_back({"mean_freeze_time", mean_freeze});
        row.push_back({"sd_freeze_time", sd_freeze});
    }
    if (!s.init.multi && !is_continuous(s.model.name) && !r.first_passage) row.push_back({"exit_prob_up", r.exit_prob_up});
    int reached_threshold = 0;
    double sum_threshold = 0.0;
    for (long long v : threshold_times) if (v >= 0) { ++reached_threshold; sum_threshold += static_cast<double>(v); }
    if (use_threshold) {
        row.push_back({"threshold_fraction", static_cast<double>(reached_threshold) / r.replicas});
        row.push_back({"mean_threshold_time", reached_threshold ? sum_threshold / reached_threshold : std::nan("")});
    }

    std::vector<double> means, sds;
    for (std::size_t k = 0; k < obs.size(); ++k) {
        double sum = 0.0, sum2 = 0.0;
        for (double v : r.final_observables[k]) { sum += v; sum2 += v * v; }
        means.push_back(sum / r.replicas);
        sds.push_back(std::sqrt(std::max(0.0, sum2 / r.replicas - means[k] * means[k])));
        row.push_back({"mean_" + final_names[k], means[k]});
        row.push_back({"sd_" + final_names[k], sds[k]});
    }

    if (!prefix.empty()) {
        std::vector<std::string> header = {"replica", "reached_consensus", "absorbed", "stop_time"};
        // A model that can leave consensus runs every replica to the cap, so stop_time is the
        // cap: write when consensus was first reached (NaN if never) next to it.
        if (r.first_passage) header.push_back("consensus_time");
        if (majority) header.push_back("freeze_time");
        if (use_threshold) header.push_back("threshold_time");
        header.insert(header.end(), final_names.begin(), final_names.end());
        CsvWriter rep(path_for(prefix, "replicas"), header);
        for (int i = 0, j = 0; i < r.replicas; ++i) {
            std::vector<double> values = {static_cast<double>(r.reached[i]), absorbed_flags[i], static_cast<double>(r.stop_times[i])};
            if (r.first_passage)
                values.push_back(r.reached[i] ? static_cast<double>(r.consensus_times[static_cast<std::size_t>(j++)])
                                              : std::nan(""));
            if (majority) values.push_back(freeze_times[static_cast<std::size_t>(i)]);
            if (use_threshold) values.push_back(static_cast<double>(threshold_times[static_cast<std::size_t>(i)]));
            for (std::size_t k = 0; k < obs.size(); ++k) values.push_back(r.final_observables[k][i]);
            rep.row_values(std::to_string(first + i), values);
        }
        if (is_continuous(s.model.name)) {
            CsvWriter cl(path_for(prefix, "clusters"), {"replica", "position", "size", "min", "max"});
            for (std::size_t i = 0; i < clusters.size(); ++i)
                for (const OpinionCluster& c : clusters[i]) cl.row(first + static_cast<long long>(i), c.position, c.size, c.min, c.max);
        }
        if (keep_domains) {   // one row per domain of each final state, largest first
            std::vector<std::string> dh = {"replica", "size"};
            if (s.context.periodic) dh.push_back("wraps");
            CsvWriter dw(path_for(prefix, "domains"), dh);
            for (std::size_t i = 0; i < domains.size(); ++i)
                for (const Domain& d : domains[i].domains) {
                    const long long label = first + static_cast<long long>(i);
                    if (s.context.periodic)
                        dw.row(label, d.size, d.wraps);
                    else
                        dw.row(label, d.size);
                }
        }
        if (!r.fixation_counts.empty()) {
            CsvWriter fix(path_for(prefix, "fixation"), {"opinion", "replicas", "probability"});
            for (const auto& e : r.fixation_counts)
                fix.row(e.first, e.second, static_cast<double>(e.second) / r.consensus_count);
        }
    }

    // ---- time series: averages over replicas at each recording time ----
    std::vector<GroupEstimate> ensemble_curves(t.correlation ? K : 0);   // --correlation, per time
    if (series) {
        // Per replica: when consensus was (first) reached, -1 if never.
        std::vector<long long> consensus_at(R, -1);
        for (std::size_t i = 0, j = 0; i < R; ++i)
            if (r.reached[i]) consensus_at[i] = r.consensus_times[j++];
        std::vector<std::string> header = {"time", "running_fraction", "survival"};
        for (const auto& n : t.observables) {
            header.push_back(n + "_mean");
            header.push_back(n + "_err");
            header.push_back(n + "_mean_running");
        }
        CsvWriter csv(path_for(prefix, "timeseries"), header);
        CsvWriter pair_sums(pairs ? path_for(prefix, "pairs") : std::string(),
                            {"time", "group", "stat", "index", "sum", "sum_running"});
        std::vector<std::vector<double>> printed;   // per time: means of the observables
        for (std::size_t k = 0; k < K; ++k) {
            std::size_t running = 0, surviving = 0;
            std::vector<char> is_running(R);
            for (std::size_t i = 0; i < R; ++i) {
                is_running[i] = !(absorbed_flags[i] > 0.5 && r.stop_times[i] <= grid[k]);
                running += is_running[i];
                surviving += !(consensus_at[i] >= 0 && consensus_at[i] <= grid[k]);
            }
            std::vector<double> values = {static_cast<double>(running) / R, static_cast<double>(surviving) / R};
            std::vector<double> means;
            // Ensemble-centred G(r) and length: the replicas' statistics summed per group (in
            // replica order), over all replicas and over those still running.
            GroupEstimate est;
            double length_running = std::nan("");
            if (pairs) {
                std::vector<corr::EnsembleSums> all(static_cast<std::size_t>(kReplicaGroups)), run(all.size());
                for (std::size_t i = 0; i < R; ++i) {
                    const std::size_t g = static_cast<std::size_t>((first + static_cast<long long>(i)) % kReplicaGroups);
                    all[g].add(pair_store[i * K + k]);
                    if (is_running[i]) run[g].add(pair_store[i * K + k]);
                }
                est = group_estimate(all);
                corr::EnsembleSums run_total;
                for (const auto& g : run) run_total += g;
                if (run_total.count > 0) length_running = corr::ensemble_length(run_total);
                write_pair_sums(pair_sums, grid[k], all, run);
                if (t.correlation) ensemble_curves[k] = est;
            }
            for (std::size_t o = 0; o < O; ++o) {
                if (pairs && o == length_o) {
                    values.insert(values.end(), {est.length, est.length_err, length_running});
                    means.push_back(est.length);
                    continue;
                }
                double sum = 0.0, sum2 = 0.0, sum_run = 0.0;
                for (std::size_t i = 0; i < R; ++i) {
                    const double v = slot(i, k, o);
                    sum += v; sum2 += v * v;
                    if (is_running[i]) sum_run += v;
                }
                const double mean = sum / R;
                const double sd = std::sqrt(std::max(0.0, sum2 / R - mean * mean));
                values.push_back(mean);
                values.push_back(sd / std::sqrt(static_cast<double>(R)));
                values.push_back(running ? sum_run / running : std::nan(""));
                means.push_back(mean);
            }
            csv.row_values(std::to_string(grid[k]), values);
            printed.push_back(means);
        }
        if (t.save_trajectories && !prefix.empty()) {
            std::vector<std::string> traj_header = {"replica", "time"};
            traj_header.insert(traj_header.end(), t.observables.begin(), t.observables.end());
            CsvWriter traj(path_for(prefix, "trajectories"), traj_header);
            for (std::size_t i = 0; i < R; ++i)
                for (std::size_t k = 0; k < K; ++k) {
                    std::vector<double> values = {static_cast<double>(grid[k])};
                    for (std::size_t o = 0; o < O; ++o) values.push_back(slot(i, k, o));
                    traj.row_values(std::to_string(first + static_cast<long long>(i)), values);
                }
            if (verbose) std::cout << "Every replica's time series in " << path_for(prefix, "trajectories") << '\n';
        }
        if (verbose) {
            std::cout << "Time series (mean over all " << R << " runs; absorbed runs keep their final value):\n"
                      << std::setw(12) << unit << std::setw(10) << "survival";
            for (const auto& n : t.observables) std::cout << std::setw(static_cast<int>(std::max<std::size_t>(14, n.size() + 2))) << n;
            std::cout << '\n';
            const std::size_t rows = std::min<std::size_t>(K, 25);
            std::size_t last = K;   // print at most 25 rows, evenly spread over the grid
            for (std::size_t q = 0; q < rows; ++q) {
                const std::size_t k = rows == 1 ? 0 : q * (K - 1) / (rows - 1);
                if (k == last) continue;
                last = k;
                std::size_t surviving = 0;
                for (std::size_t i = 0; i < R; ++i) surviving += !(consensus_at[i] >= 0 && consensus_at[i] <= grid[k]);
                std::cout << std::setw(12) << grid[k] << std::setw(10) << fmt(static_cast<double>(surviving) / R, 4);
                for (std::size_t o = 0; o < O; ++o)
                    std::cout << std::setw(static_cast<int>(std::max<std::size_t>(14, t.observables[o].size() + 2)))
                              << fmt(printed[k][o]);
                std::cout << '\n';
            }
            // The table's length (ensemble-centred) and the "Final values" length (mean of the
            // replicas' own lengths) are different estimators and can differ a lot.
            if (pairs && length_o < O)
                std::cout << "length: the time-series length is ensemble-centred (G(r) from the replica-averaged "
                             "pair statistics); the final value is the per-configuration mean (each replica's own "
                             "G(r), biased low once domains are a sizable fraction of the system)\n";
            if (!prefix.empty()) std::cout << "Full time series (with errors and survivor means) in " << path_for(prefix, "timeseries") << '\n';
            if (pairs && !prefix.empty())
                std::cout << "Ensemble G(r) sums per replica group (for odspy merge) in " << path_for(prefix, "pairs") << '\n';
            std::cout << '\n';
        }
    }

    // ---- G(r) curves: ensemble-centred, with group-jackknife errors, at each time ----
    if (t.correlation && !prefix.empty()) {
        CsvWriter out(path_for(prefix, "correlation"), {"time", "r", "G_mean", "G_err"});
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t d = 0; d < ensemble_curves[k].G.size(); ++d)
                out.row(grid[k], d, ensemble_curves[k].G[d], ensemble_curves[k].G_err[d]);
    }

    if (verbose) {
        std::cout << "Replicas: " << r.replicas
                  << (first > 0 ? " (replicas " + std::to_string(first) + ".." + std::to_string(first + r.replicas - 1) +
                                      " of the ensemble)" : std::string())
                  << ", each run for " << (r.first_passage ? "" : "at most ")
                  << t.steps << " " << unit << ".\n";
        if (r.first_passage)
            std::cout << "This model can leave consensus, so consensus times are FIRST-PASSAGE times and there is\n"
                         "no fixation; final values are measured at the cap.\n";
        std::cout << (r.first_passage ? "Consensus reached at least once: " : "Consensus reached: ") << r.consensus_count
                  << " (" << fmt(100.0 * r.consensus_count / r.replicas, 4) << "%)\n";
        if (!r.first_passage && absorbed != r.consensus_count)
            std::cout << "Stopped in an absorbing state (no further change possible): " << absorbed << " ("
                      << fmt(100.0 * absorbed / r.replicas, 4) << "%)"
                      << (is_continuous(s.model.name) ? " -- converged, possibly into several clusters" : "") << '\n';
        if (r.consensus_count > 0) {
            std::cout << (r.first_passage ? "First-passage time (" : "Consensus time (") << unit << "): mean " << fmt(r.mean_consensus_time) << " +- "
                      << fmt(r.stddev_consensus_time / std::sqrt(static_cast<double>(r.consensus_count)), 3)
                      << ", sd " << fmt(r.stddev_consensus_time) << ", median "
                      << (std::isnan(r.median_consensus_time) ? std::string("n/a") : fmt(r.median_consensus_time)) << '\n';
            if (r.consensus_count < r.replicas) {
                // Runs absorbed away from consensus (frozen majority states, converged clusters) never
                // reach it, so counting them at the cap would bound nothing; only capped runs bias the mean.
                int stuck = 0, capped = 0;
                for (int i = 0; i < r.replicas; ++i)
                    if (!r.reached[static_cast<std::size_t>(i)])
                        ++(!r.first_passage && absorbed_flags[static_cast<std::size_t>(i)] > 0.5 ? stuck : capped);
                std::cout << "  (" << r.replicas - r.consensus_count << " runs did not reach consensus";
                if (stuck > 0)
                    std::cout << ": " << stuck << " runs stopped in an absorbing state without consensus"
                              << " (they never reach it), so the mean is over the runs that did";
                if (capped > 0) {
                    std::cout << (stuck > 0 ? "; " : ": ") << capped << " runs hit the cap, so the mean is biased low";
                    if (stuck == 0) std::cout << "; true mean >= " << fmt(r.mean_consensus_time_lower_bound);
                }
                std::cout << ")\n";
            }
            if (!is_continuous(s.model.name) && !r.first_passage) {
                std::vector<std::pair<T, int>> fix = r.fixation_counts;
                std::sort(fix.begin(), fix.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                std::cout << "Winning opinion:";
                for (std::size_t k = 0; k < fix.size() && k < 10; ++k)
                    std::cout << "  " << fix[k].first << ": " << fmt(static_cast<double>(fix[k].second) / r.consensus_count, 4);
                if (fix.size() > 10) std::cout << "  ... (" << fix.size() << " opinions won at least once)";
                std::cout << '\n';
            }
        }
        if (majority && !std::isnan(mean_freeze))
            std::cout << "Freezing time (" << unit << ", last opinion change; over absorbed replicas): mean " << fmt(mean_freeze)
                      << ", sd " << fmt(sd_freeze) << '\n';
        if (use_threshold)
            std::cout << "Largest opinion share reached " << fmt(t.threshold, 4) << ": " << reached_threshold << " replicas ("
                      << fmt(100.0 * reached_threshold / r.replicas, 4) << "%)"
                      << (reached_threshold ? ", mean time " + fmt(sum_threshold / reached_threshold) + " " + unit : std::string())
                      << '\n';
        if (!obs.empty()) {
            std::cout << "Final values (mean +- standard error, sd):\n";
            for (std::size_t k = 0; k < obs.size(); ++k)
                std::cout << "  " << std::left << std::setw(static_cast<int>(std::max<std::size_t>(16, final_names[k].size() + 2)))
                          << final_names[k] << std::right << fmt(means[k]) << " +- "
                          << fmt(sds[k] / std::sqrt(static_cast<double>(r.replicas)), 3) << "   (sd " << fmt(sds[k], 4) << ")\n";
        }
        if (!prefix.empty())
            std::cout << "Per-replica data written to " << path_for(prefix, "replicas")
                      << (is_continuous(s.model.name) ? ", final clusters to " + path_for(prefix, "clusters") : std::string())
                      << (keep_domains ? ", final domains to " + path_for(prefix, "domains") : std::string())
                      << (r.fixation_counts.empty() ? "" : ", fixation counts to " + path_for(prefix, "fixation")) << '\n';
    }
    return row;
}

// ---------------------------------------------------------------- stationary

// Relative uncertainty of an error bar estimated from `groups` independent
// groups (chains, or the jackknife blocks of one chain): about 1/sqrt(2 (k-1)).
// With 10 chains an error bar is itself uncertain by ~24%, so 2-3 sigma
// deviations are less rare than for a known error.
inline double error_bar_uncertainty(int groups) {
    return groups > 1 ? 1.0 / std::sqrt(2.0 * (groups - 1)) : std::nan("");
}

inline std::string error_bar_note(int chains, int blocks) {
    const int k = chains > 1 ? chains : blocks;
    std::ostringstream os;
    os << "error bars from " << k << (chains > 1 ? " chains" : " jackknife blocks")
       << " are themselves uncertain by about +-" << std::lround(100.0 * error_bar_uncertainty(k)) << "%"
       << (chains > 1 ? " (more --replicas narrow them)" : "");
    return os.str();
}

// Sign changes of a sampled series: consecutive NON-ZERO samples of opposite
// sign. Exact zeros are skipped (the last non-zero sign is kept).
inline long long count_sign_changes(const std::vector<double>& x) {
    long long changes = 0;
    int last = 0;
    for (double v : x) {
        const int sign = v > 0.0 ? 1 : v < 0.0 ? -1 : 0;
        if (sign == 0) continue;
        if (last != 0 && sign != last) ++changes;
        last = sign;
    }
    return changes;
}

// Is the sampled x sign-symmetric by the model, so that "x never changes sign
// in a chain" means the chain is stuck on one side? It needs the +-1
// magnetization (m, mean, omega) of a binary rule that treats +1 and -1 alike:
// voter, rf-voter, noisy voter, majority (either tie rule), q-voter
// (independence or anticonformity are both symmetric), nonlinear voter,
// majority-vote, Sznajd, and Ising only without a field. Zealots of any kind
// bias a side, Potts / multi-opinion alphabets and continuous opinions have no
// +-1 magnetization, and an order parameter >= 0, |m| or an energy keeps its
// sign by construction (a "never changed sign" alarm would be false).
template <typename T>
bool x_sign_symmetric(const Setup<T>& s, const TaskParams& t) {
    if constexpr (!std::is_integral<T>::value) {
        (void)s; (void)t;
        return false;
    } else {
        if (t.observable != "m" && t.observable != "mean" && t.observable != "omega") return false;
        if (!s.init.zealots.empty() || !s.context.binary) return false;
        static const char* const symmetric_models[] = {"voter", "rf-voter", "noisy-voter", "majority", "qvoter",
                                                       "nonlinear-voter", "majority-vote", "sznajd", "ising"};
        bool known = false;
        for (const char* name : symmetric_models) known |= s.model.name == name;
        if (!known) return false;
        return s.model.name != "ising" || s.model.h == 0.0;
    }
}

template <typename T>
Row task_stationary(const TaskParams& t, const Setup<T>& s, unsigned seed, const std::string& prefix, bool verbose,
                    int threads = 1) {
    // Independent chains, run in parallel. Chain 0 uses `seed` itself, so a
    // single chain reproduces the plain single-chain run exactly.
    const int R = t.chains;
    std::vector<unsigned> seeds(static_cast<std::size_t>(R), seed);
    std::mt19937 seeder(seed);
    for (int c = 1; c < R; ++c) seeds[static_cast<std::size_t>(c)] = seeder();

    const bool thermal = s.model.name == "ising" || s.model.name == "potts";   // energy -> specific heat
    // Second-moment correlation length: periodic hypercubic lattice, discrete
    // opinions with a fixed set of at least two labels.
    const ObservableContext& ctx = s.context;
    const bool want_xi = std::is_integral<T>::value && ctx.periodic_cubic && ctx.alphabet.size() >= 2;
    struct Chain {
        typename Model<T>::StationarySample st;
        std::vector<double> energy, s0, s_min;    // per sample
        std::vector<std::vector<double>> curves;  // G(r) per sample (--correlation)
        std::vector<T> final_state;               // --save-states
    };
    std::vector<Chain> chains(static_cast<std::size_t>(R));
    double N = 0.0;
    bool absorbing = false;
    parallel_for(R, std::min(std::max(threads, 1), R), [&](int c) {
        Chain& ch = chains[static_cast<std::size_t>(c)];
        std::mt19937 rng(seeds[static_cast<std::size_t>(c)]);
        auto model = s.factory(rng);
        if (c == 0) {
            N = static_cast<double>(model->get_graph().size());
            absorbing = model->consensus_is_absorbing();
        }
        const Observable<T> base = make_observable<T>(t.observable, s.model, /*per_interval=*/true, ctx);
        Observable<T> energy_of;
        if constexpr (std::is_integral<T>::value)
            if (thermal) energy_of = make_observable<T>("energy", s.model);
        const std::vector<T> labels(ctx.alphabet.begin(), ctx.alphabet.end());
        // Side series sampled with the main observable.
        const Observable<T> obs = [&, labels](const Model<T>& m) {
            if (thermal) ch.energy.push_back(energy_of(m));
            if (want_xi || t.correlation) {
                const auto& lattice = static_cast<const RegularLattice<T>&>(m.get_graph());
                if (want_xi) {
                    const corr::StructureFactor sf = corr::structure_factor(lattice, labels);
                    ch.s0.push_back(sf.s0);
                    ch.s_min.push_back(sf.s_min);
                }
                if (t.correlation) ch.curves.push_back(corr::spatial_correlation(lattice));
            }
            return base(m);
        };
        ch.st = model->sample_stationary(obs, t.burn_in, t.samples, t.interval, true, t.blocks);
        if (t.save_states)
            ch.final_state = model->get_graph().states();
    });
    if (t.save_states) {
        std::vector<std::vector<T>> finals;
        for (const Chain& ch : chains)
            finals.push_back(ch.final_state);
        write_states<T>(t.states_prefix, *s.topology, numbered("chain", R), finals);
        if (verbose)
            std::cout << "Final states written to " << path_for(t.states_prefix, "states") << " (one column per chain)\n";
    }

    // Pooled samples, chain after chain (equal lengths), so a jackknife with
    // one block per chain is leave-one-chain-out.
    std::vector<double> pooled, energy, s0, s_min;
    for (const Chain& ch : chains) {
        pooled.insert(pooled.end(), ch.st.m.begin(), ch.st.m.end());
        energy.insert(energy.end(), ch.energy.begin(), ch.energy.end());
        s0.insert(s0.end(), ch.s0.begin(), ch.s0.end());
        s_min.insert(s_min.end(), ch.s_min.begin(), ch.s_min.end());
    }
    using Estimator = std::function<double(const stats::Moments&)>;
    const double T2 = s.model.temperature * s.model.temperature;
    const std::vector<std::pair<std::string, Estimator>> estimators = {
        {"mean", [](const stats::Moments& m) { return m.m1; }},
        {"abs_mean", [](const stats::Moments& m) { return m.abs_m1; }},
        {"susceptibility", [N](const stats::Moments& m) { return N * (m.m2 - m.m1 * m.m1); }},
        {"abs_susceptibility", [N](const stats::Moments& m) { return N * (m.m2 - m.abs_m1 * m.abs_m1); }},
        {"binder", [](const stats::Moments& m) { return m.m2 > 0.0 ? 1.0 - m.m4 / (3.0 * m.m2 * m.m2) : 0.0; }},
    };
    const Estimator e_mean_of = [](const stats::Moments& m) { return m.m1; };
    const Estimator heat_of = [N, T2](const stats::Moments& m) { return N * (m.m2 - m.m1 * m.m1) / T2; };

    // Error of an estimator: one chain -> jackknife within it; several chains
    // -> leave-one-chain-out. "within": the chains' own jackknife errors,
    // combined as for an average of R independent estimates.
    auto between = [&](const std::vector<double>& series, const Estimator& f) {
        return R == 1 ? stats::jackknife_error(series, t.blocks, f) : stats::jackknife_error(series, R, f);
    };
    auto within = [&](bool use_energy, const Estimator& f) {
        double sum2 = 0.0;
        for (const Chain& ch : chains) {
            const double e = stats::jackknife_error(use_energy ? ch.energy : ch.st.m, t.blocks, f);
            sum2 += e * e;
        }
        return std::sqrt(sum2) / R;
    };

    const stats::Moments mo = stats::moments(pooled);
    double tau = 0.0, tau_abs = 0.0;
    for (const Chain& ch : chains) { tau += ch.st.tau_m / R; tau_abs += ch.st.tau_abs_m / R; }

    // Sign changes per chain (only where x is sign-symmetric: see x_sign_symmetric).
    const bool sign_symmetric = x_sign_symmetric<T>(s, t);
    double sign_changes = std::nan(""), sign_changes_min = std::nan("");
    long long chains_few_changes = 0;
    if (sign_symmetric) {
        long long total = 0, fewest = -1;
        for (const Chain& ch : chains) {
            const long long k = count_sign_changes(ch.st.m);
            total += k;
            fewest = fewest < 0 ? k : std::min(fewest, k);
            chains_few_changes += k < 2;
        }
        sign_changes = static_cast<double>(total);
        sign_changes_min = static_cast<double>(std::max(fewest, 0LL));
    }

    Row row;
    std::vector<double> estimate, error, error_within;
    for (const auto& [name, f] : estimators) {
        // With one chain take the model's own numbers: identical to the plain run.
        const auto& st = chains[0].st;
        const double v = R > 1 ? f(mo) : name == "mean" ? st.mean : name == "abs_mean" ? st.abs_mean
                       : name == "susceptibility" ? st.susceptibility : name == "abs_susceptibility" ? st.abs_susceptibility
                       : st.binder;
        const double e = R > 1 ? between(pooled, f) : name == "mean" ? st.mean_err : name == "abs_mean" ? st.abs_mean_err
                       : name == "susceptibility" ? st.susceptibility_err
                       : name == "abs_susceptibility" ? st.abs_susceptibility_err : st.binder_err;
        const double w = R > 1 ? within(false, f) : e;
        estimate.push_back(v); error.push_back(e); error_within.push_back(w);
        row.push_back({name, v});
        row.push_back({name + "_err", e});
        if (name == "abs_mean") { row.push_back({"second_moment", mo.m2}); row.push_back({"fourth_moment", mo.m4}); }
    }
    row.push_back({"tau", tau});
    row.push_back({"tau_abs", tau_abs});
    row.push_back({"chains", static_cast<double>(R)});
    for (std::size_t k = 0; k < estimators.size(); ++k) row.push_back({estimators[k].first + "_err_within", error_within[k]});

    // Specific heat per site C = N var(e) / T^2, e = energy per site.
    double e_mean = 0.0, e_err = 0.0, heat = 0.0, heat_err = 0.0, heat_within = 0.0;
    if (thermal && !energy.empty()) {
        const stats::Moments em = stats::moments(energy);
        e_mean = em.m1;
        e_err = between(energy, e_mean_of);
        heat = heat_of(em);
        heat_err = between(energy, heat_of);
        heat_within = R > 1 ? within(true, heat_of) : heat_err;
        row.insert(row.end(), {{"energy", e_mean}, {"energy_err", e_err}, {"specific_heat", heat},
                               {"specific_heat_err", heat_err}, {"specific_heat_err_within", heat_within}});
    }

    // Second-moment correlation length from the averaged structure factors
    // (a ratio of averages, so its error needs the two-series jackknife).
    double xi = std::nan(""), xi_err = std::nan("");
    if (want_xi && !s0.empty()) {
        const int L = ctx.side;
        auto xi_of = [L](double a, double b) { return corr::second_moment_length(a, b, L); };
        const stats::Moments m0 = stats::moments(s0), m1 = stats::moments(s_min);
        xi = xi_of(m0.m1, m1.m1);
        xi_err = R == 1 ? stats::jackknife_error2(s0, s_min, t.blocks, xi_of) : stats::jackknife_error2(s0, s_min, R, xi_of);
        row.insert(row.end(), {{"xi", xi}, {"xi_err", xi_err}, {"xi_over_L", xi / L}, {"xi_over_L_err", xi_err / L}});
    }
    // Last, so that every other column keeps its place.
    row.push_back({"sign_changes", sign_changes});
    row.push_back({"sign_changes_min", sign_changes_min});

    // G(r) averaged over all samples; error from block means (one block per
    // chain with several chains, else --blocks blocks of the single chain).
    if (t.correlation && !prefix.empty() && !chains.empty() && !chains[0].curves.empty()) {
        const std::size_t len = chains[0].curves[0].size();
        std::vector<std::vector<double>> block_means;
        for (const Chain& ch : chains) {
            const std::size_t nb = R > 1 ? 1 : static_cast<std::size_t>(std::max(1, t.blocks));
            const std::size_t per = std::max<std::size_t>(1, ch.curves.size() / nb);
            for (std::size_t b = 0; b < nb && b * per < ch.curves.size(); ++b) {
                std::vector<double> mean(len, 0.0);
                const std::size_t end = std::min(ch.curves.size(), (b + 1) * per);
                for (std::size_t i = b * per; i < end; ++i)
                    for (std::size_t d = 0; d < len; ++d) mean[d] += ch.curves[i][d];
                for (double& v : mean) v /= static_cast<double>(end - b * per);   // sum first: exact for constant G
                block_means.push_back(mean);
            }
        }
        CsvWriter out(path_for(prefix, "correlation"), {"r", "G_mean", "G_err"});
        const double B = static_cast<double>(block_means.size());
        for (std::size_t d = 0; d < len; ++d) {
            double sum = 0.0, sum2 = 0.0;
            for (const auto& bm : block_means) { sum += bm[d]; sum2 += bm[d] * bm[d]; }
            const double mean = sum / B, sd = std::sqrt(std::max(0.0, sum2 / B - mean * mean));
            out.row(d, mean, B > 1 ? sd / std::sqrt(B - 1.0) : 0.0);
        }
    }

    // Histogram of the pooled samples over their range.
    const auto [lo_it, hi_it] = std::minmax_element(pooled.begin(), pooled.end());
    const double lo = pooled.empty() ? 0.0 : *lo_it, hi = pooled.empty() ? 0.0 : *hi_it;
    const std::vector<std::size_t> hist = stats::histogram(pooled, t.bins, lo, hi);
    const double width = (hi - lo) / static_cast<double>(hist.size());

    if (!prefix.empty()) {
        CsvWriter csv(path_for(prefix, "samples"), {"sample", "chain", "sweep", t.observable.c_str()});
        for (int c = 0; c < R; ++c) {
            const auto& m = chains[static_cast<std::size_t>(c)].st.m;
            for (std::size_t k = 0; k < m.size(); ++k)
                csv.row(k, c, t.burn_in + static_cast<long long>(k + 1) * t.interval, m[k]);
        }
        CsvWriter h(path_for(prefix, "histogram"), {"bin_low", "bin_high", "count", "density"});
        for (std::size_t b = 0; b < hist.size(); ++b)
            h.row(lo + width * b, lo + width * (b + 1), hist[b],
                  width > 0.0 ? static_cast<double>(hist[b]) / (static_cast<double>(pooled.size()) * width) : 0.0);
    }

    const double block = static_cast<double>(t.samples) / t.blocks;
    if (verbose) {
        std::cout << "Observable '" << t.observable << "': " << t.samples << " samples every " << t.interval
                  << " sweeps after " << t.burn_in << " sweeps of burn-in"
                  << (R > 1 ? ", in each of " + std::to_string(R) + " independent chains (errors: spread between chains)" : "")
                  << ".\n"
                  << "  mean                " << fmt(estimate[0]) << " +- " << fmt(error[0], 3) << '\n'
                  << "  |mean|              " << fmt(estimate[1]) << " +- " << fmt(error[1], 3) << '\n'
                  << "  N var(x)            " << fmt(estimate[2]) << " +- " << fmt(error[2], 3) << "   (susceptibility)\n"
                  << "  N (<x^2> - <|x|>^2) " << fmt(estimate[3]) << " +- " << fmt(error[3], 3) << '\n'
                  << "  Binder cumulant     " << fmt(estimate[4]) << " +- " << fmt(error[4], 3) << '\n'
                  << "  autocorrelation     " << fmt(tau, 3) << " samples (of |x|: " << fmt(tau_abs, 3) << ")"
                  << (R > 1 ? ", averaged over chains" : "") << '\n'
                  << "  " << error_bar_note(R, t.blocks) << '\n';
        if (thermal && !energy.empty())
            std::cout << "  energy per site     " << fmt(e_mean) << " +- " << fmt(e_err, 3) << '\n'
                      << "  specific heat       " << fmt(heat) << " +- " << fmt(heat_err, 3) << "   (N var(e) / T^2)\n";
        if (want_xi)
            std::cout << "  correlation length  " << fmt(xi) << " +- " << fmt(xi_err, 3) << "   (second moment; xi/L = "
                      << fmt(xi / ctx.side, 4) << ")\n";
        // A compact text histogram (at most 12 rows) to see one peak or two.
        const std::size_t rows = std::min<std::size_t>(12, hist.size());
        if (rows > 1 && width > 0.0) {
            std::vector<std::size_t> merged(rows, 0);
            for (std::size_t b = 0; b < hist.size(); ++b) merged[b * rows / hist.size()] += hist[b];
            const std::size_t peak = *std::max_element(merged.begin(), merged.end());
            std::cout << "  histogram of " << t.observable << ":\n";
            for (std::size_t r = 0; r < rows; ++r)
                std::cout << "    " << std::setw(10) << fmt(lo + (hi - lo) * (r + 0.5) / rows, 4) << " | "
                          << std::string(peak ? merged[r] * 40 / peak : 0, '#') << '\n';
        }
        // |mean|, abs_susceptibility and the Binder cumulant depend on |x| and
        // x^2 only, so tau(|x|) governs their errors; tau(x) can be much longer
        // when the sign of x flips rarely, and then the plain mean (and N var(x),
        // which contains it) suffers. With one chain both checks concern the
        // jackknife blocks. With several chains the errors are leave-one-chain-out
        // and do not depend on the block length, but chains started alike (e.g.
        // ordered starts) that rarely flip are biased the same way, which the
        // spread between them does not show: so the sign NOTE compares each
        // chain's length with tau(x). tau(x) is estimated within each chain and
        // saturates near (chain length)/15 when the true tau(x) is longer (the
        // window closes on the mean-subtracted autocorrelation; Ising 8x8 below
        // T_c, 36 chain lengths and temperatures: samples / tau(x) never below 15),
        // so "chain shorter than 10 tau(x)" would never fire: 50 tau(x) flags
        // the saturated estimates. It also needs tau(x) > 2 tau(|x|): an x that
        // keeps its sign (an order parameter >= 0, an energy) has tau(x) =
        // tau(|x|) and nothing to flip. Flips that never happen in any chain
        // leave tau(x) ~ tau(|x|) too: where x is sign-symmetric they are caught
        // by the sign-change count (sign_changes_min) and its NOTE below.
        if (R == 1 && block < 10.0 * tau_abs)
            std::cout << "  WARNING: jackknife blocks of " << fmt(block, 3) << " samples are not much longer than the"
                      << " autocorrelation time; errors may be underestimated (use more --samples or a larger --interval).\n";
        else if (R == 1 && block < 10.0 * tau)
            std::cout << "  NOTE: x changes sign only rarely (autocorrelation " << fmt(tau, 3) << " samples), so the"
                      << " error of the plain mean is unreliable; |mean|, abs_susceptibility and Binder are fine.\n";
        else if (R > 1 && static_cast<double>(t.samples) < 50.0 * tau && tau > 2.0 * tau_abs)
            std::cout << "  NOTE: x changes sign only rarely within a chain (autocorrelation " << fmt(tau, 3)
                      << " samples, chains of " << t.samples << ") and the chains may start alike: the plain mean and"
                      << " N var(x), and their errors, may be biased; |mean|, abs_susceptibility and Binder are fine.\n";
        // A chain with fewer than 2 sign changes has not sampled both signs
        // repeatedly (it may never have flipped at all, which tau(x) cannot
        // show): its plain mean and N var(x) are biased. Both NOTEs may print.
        if (sign_symmetric && sign_changes_min < 2.0)
            std::cout << "  NOTE: x changed sign fewer than 2 times in "
                      << (R > 1 ? std::to_string(chains_few_changes) + " of " + std::to_string(R) + " chains" : std::string("the chain"))
                      << " (sign changes: total " << static_cast<long long>(sign_changes) << ", fewest per chain "
                      << static_cast<long long>(sign_changes_min) << "): the plain mean and N var(x), and their errors,"
                      << " are unreliable; |mean|, abs_susceptibility and Binder are fine.\n";
        // Chains that disagree far beyond their own errors have not reached the
        // same stationary state (burn-in too short, or stuck in different
        // states). Checked on sign-independent quantities: the sign of x may
        // legitimately differ between chains in an ordered phase.
        if (R > 1 && (error[1] > 3.0 * error_within[1] || error[4] > 3.0 * error_within[4]))
            std::cout << "  WARNING: the chains disagree far more than their own errors allow (|mean| or Binder); they\n"
                         "  have probably not equilibrated -- use a longer --burn-in or more --samples.\n";
        if (absorbing)
            std::cout << "  NOTE: this model has an absorbing consensus; once reached, the samples stop changing.\n";
        if (!prefix.empty())
            std::cout << "Samples written to " << path_for(prefix, "samples") << ", histogram to "
                      << path_for(prefix, "histogram") << '\n';
    }
    return row;
}

// --------------------------------------------------------------------- sweep

struct SweepSpec {
    std::string key;
    std::vector<std::string> values;
};

// `option` names the option in error messages ("sweep" or "sweep2").
inline SweepSpec parse_sweep(const std::string& text, const std::string& option = "sweep") {
    const std::string opt = "option --" + option;
    SweepSpec s;
    const std::size_t eq = text.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 == text.size())
        throw OptionError(opt + ": expected key=v1,v2,... or key=start:stop:step, got '" + text + "'");
    s.key = text.substr(0, eq);
    const std::string rest = text.substr(eq + 1);
    if (rest.find(':') != std::string::npos) {
        std::vector<double> parts;
        std::stringstream ss(rest);
        std::string item;
        while (std::getline(ss, item, ':')) {
            try { parts.push_back(std::stod(item)); }
            catch (const std::exception&) { throw OptionError(opt + ": bad number '" + item + "'"); }
        }
        if (parts.size() != 3 || !(parts[2] > 0.0) || parts[1] < parts[0])
            throw OptionError(opt + ": a range is start:stop:step with stop >= start and step > 0");
        const long long n = static_cast<long long>(std::floor((parts[1] - parts[0]) / parts[2] + 1e-9));
        if (n > 100000) throw OptionError(opt + ": more than 100000 points");
        for (long long i = 0; i <= n; ++i) {
            std::ostringstream os;
            os << std::setprecision(12) << parts[0] + static_cast<double>(i) * parts[2];
            s.values.push_back(os.str());
        }
    } else {
        std::stringstream ss(rest);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) s.values.push_back(item);
    }
    if (s.values.empty()) throw OptionError(opt + ": no values");
    return s;
}

} // namespace driver

#endif // ODSP_DRIVER_TASKS_HPP
