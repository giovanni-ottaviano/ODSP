#ifndef ODSP_DRIVER_DRIVER_HPP
#define ODSP_DRIVER_DRIVER_HPP

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "CsvWriter.hpp"
#include "Version.hpp"
#include "Catalog.hpp"
#include "Options.hpp"
#include "Parallel.hpp"
#include "Setup.hpp"
#include "Tasks.hpp"

// The odsp driver: options in, simulation out. run_driver() is the whole
// program (main() only forwards argv), so the tests can call it directly.

namespace driver {

// Options given but never read are errors: unknown keys get a suggestion,
// known ones are reported as not applying to this configuration.
inline void check_unused(const Options& o) {
    const std::vector<std::string> unused = o.unused();
    if (unused.empty()) return;
    const std::vector<std::string> known = all_option_names();
    std::string msg;

    for (const std::string& key : unused) {
        msg += "\n  --" + key;
        if (std::find(known.begin(), known.end(), key) != known.end()) {
            msg += " does not apply here (wrong model, graph, init or task?)";
        }
        else {
            const std::string s = suggestion(key, known);
            msg += " is not an option" + (s.empty() ? std::string() : " (did you mean --" + s + "?)");
        }
    }
    throw OptionError("unused options:" + msg + "\nSee --help.");
}

// The provenance written at the top of every output file: version and commit,
// date, the command line, and the complete effective configuration.
inline std::string provenance_text(const std::string& command, const Options& o, const std::string& prefix) {
    std::string text = odsp_version_string() + ", written " + iso_timestamp() + "\n" + "command: " + command + "\n" +
                       "configuration" + (prefix.empty() ? std::string() : " (replay: odsp --config " + prefix + "_config.txt)") + ":";
    std::istringstream config(o.effective_config());
    std::string line;
    while (std::getline(config, line))
        text += "\n  " + line;

    return text;
}

// Restores the previous CSV preamble on scope exit, so a driver run inside a
// longer program (or the tests) leaves no trace.
struct ScopedPreamble {
    std::string saved = CsvWriter::preamble();
    explicit ScopedPreamble(const std::string& text) { CsvWriter::set_preamble(text); }
    ~ScopedPreamble() { CsvWriter::set_preamble(saved); }
};

inline void save_config(const Options& o, const std::string& prefix) {
    if (prefix.empty()) return;
    const std::string path = prefix + "_config.txt";
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);

    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write '" + path + "'");
    out << "# " << odsp_version_string() << ", written " << iso_timestamp() << "\n"
        << "# odsp configuration -- rerun exactly with: odsp --config " << path << "\n" << o.effective_config();
}

// Everything read for one configuration (one point of a sweep).
template <typename T>
struct Plan {
    unsigned    seed = 0;
    int         threads = 0;
    std::string prefix;
    std::string task;
    bool        provenance = true;
    Setup<T>    setup;
    TaskParams  params;
};

template <typename T>
Plan<T> read_plan(Options& o, TopologyCache* cache = nullptr) {
    Plan<T> p;
    const long long seed = o.integer("seed", 0);   // always set by run_driver
    if (seed < 0 || seed > 0xFFFFFFFFLL)
        throw OptionError("option --seed must be in 0..4294967295 (got " + std::to_string(seed) + ")");

    p.seed = static_cast<unsigned>(seed);
    p.threads = static_cast<int>(o.integer("threads", 0));
    p.prefix = o.str("csv", "");
    p.provenance = o.flag("provenance", true);
    p.task = o.choice("task", "run", {"run", "ensemble", "stationary"});
    o.str("sweep", "");    // read (and so recorded) here; interpreted by execute()
    o.str("sweep2", "");
    std::mt19937 seeder(p.seed);
    p.setup = read_setup<T>(o, seeder(), cache);
    p.params = read_task(o, p.task, p.setup.model, p.setup.init);
    p.params.states_prefix = p.prefix;
    if (p.params.save_states && p.prefix.empty())
        throw OptionError("--save-states writes <prefix>_states.csv: add --csv <prefix>");
    if (p.params.save_trajectories && p.prefix.empty())
        throw OptionError("--save-trajectories writes <prefix>_trajectories.csv: add --csv <prefix>");

    // Fail now rather than after a long run: observables must exist for this
    // model and graph, and the model must accept its parameters. In `run` and
    // in ensemble time series, observables may follow the trajectory.
    ObservableContext& ctx = p.setup.context;
    ctx.sweeps = p.task != "ensemble" || p.params.sweeps_unit;
    const bool series = p.task == "run" || (p.task == "ensemble" && !p.params.times.empty());
    for (const auto& name : p.params.observables) make_observable<T>(name, p.setup.model, series, ctx);
    if (p.task == "stationary") {
        if (is_two_time(p.params.observable))
            throw OptionError("the stationary task samples one observable at a time; two-time observables are for run/ensemble");
        make_observable<T>(p.params.observable, p.setup.model, true, ctx);
    }
    if (p.params.correlation && !ctx.lattice) throw OptionError("--correlation needs a lattice (--graph lattice)");
    std::mt19937 scratch(0);
    try {
        p.setup.factory(scratch);
    }
    catch (const std::invalid_argument& e) {
        throw OptionError(e.what());
    }
    return p;
}

// The columns a sweep prints (all columns go to the CSV).
inline bool printed_in_sweep(const std::string& task, const std::string& column) {
    if (task == "ensemble")
        return column == "consensus_fraction" || column == "mean_consensus_time" || column == "median_consensus_time" ||
               column == "absorbed_fraction" || column == "exit_prob_up" ||
               (column.rfind("mean_", 0) == 0 && column != "mean_consensus_time_lower_bound");

    return column == "abs_mean" || column == "abs_mean_err" || column == "abs_susceptibility" || column == "binder" ||
           column == "binder_err" || column == "tau_abs";
}

template <typename T>
void execute(const Options& raw, const std::string& command) {
    Options o = raw;
    const std::string sweep_text = o.str("sweep", "");
    const std::string sweep2_text = o.str("sweep2", "");
    if (sweep_text.empty() && !sweep2_text.empty())
        throw OptionError("--sweep2 needs --sweep: it adds a second parameter to a sweep");
    if (sweep_text.empty()) {
        if (o.has("sweep-point"))
            throw OptionError("--sweep-point needs --sweep: it picks one point of a sweep");
        Plan<T> p = read_plan<T>(o);
        check_unused(o);
        const ScopedPreamble preamble(p.provenance ? provenance_text(command, o, p.prefix) : std::string());
        std::cout << "odsp: " << p.setup.description << "\n"
                  << "task: " << p.task << ", seed " << p.seed << "\n\n";
        save_config(o, p.prefix);
        std::mt19937 seeder(p.seed);
        seeder();   // the graph seed, used in read_plan
        const unsigned task_seed = seeder();
        if (p.task == "run")
            task_run<T>(p.params, p.setup, task_seed, p.prefix);
        else if (p.task == "ensemble")
            task_ensemble<T>(p.params, p.setup, task_seed, p.threads, p.prefix, true);
        else
            task_stationary<T>(p.params, p.setup, task_seed, p.prefix, true, resolve_threads(p.threads));
        if (!p.prefix.empty())
            std::cout << "Configuration saved to " << p.prefix << "_config.txt\n";

        return;
    }

    // ---- sweep: the same task for each value of one option, or for every
    // combination of two (--sweep2, the inner loop) ----
    std::vector<SweepSpec> sweeps = {parse_sweep(sweep_text, "sweep")};
    if (!sweep2_text.empty())
        sweeps.push_back(parse_sweep(sweep2_text, "sweep2"));
    for (std::size_t d = 0; d < sweeps.size(); ++d) {
        const std::string option = d == 0 ? "--sweep" : "--sweep2";
        for (const char* reserved : {"seed", "task", "sweep", "sweep2", "sweep-point", "csv", "threads", "config"})
            if (sweeps[d].key == reserved)
                throw OptionError("option " + option + ": cannot sweep --" + sweeps[d].key);
        if (d == 1 && sweeps[1].key == sweeps[0].key)
            throw OptionError("option --sweep2: --" + sweeps[1].key + " is already swept by --sweep");
    }
    if (sweeps.size() == 2 && sweeps[0].values.size() * sweeps[1].values.size() > 100000)
        throw OptionError("option --sweep2: the grid has more than 100000 points");

    // The grid in point order: --sweep outer, --sweep2 inner.
    std::vector<std::vector<std::string>> grid;
    for (const std::string& v0 : sweeps[0].values) {
        if (sweeps.size() == 1)
            grid.push_back({v0});
        else
            for (const std::string& v1 : sweeps[1].values)
                grid.push_back({v0, v1});
    }
    // "dims=64x64 temperature=2.27", for messages.
    auto point_name = [&sweeps](const std::vector<std::string>& values) {
        std::string name;
        for (std::size_t d = 0; d < values.size(); ++d)
            name += (d ? " " : "") + (sweeps.size() > 1 ? sweeps[d].key + "=" : std::string()) + values[d];
        return name;
    };

    // --sweep-point i: run only point i (a sweep split across jobs). All points
    // are still validated and all seeds drawn, so point i is what the full run gives.
    long long only = -1;
    if (raw.has("sweep-point")) {
        only = o.integer("sweep-point");
        if (only < 0)
            throw OptionError("option --sweep-point must be >= 0");
        if (static_cast<std::size_t>(only) >= grid.size())
            throw OptionError("option --sweep-point " + std::to_string(only) + ": the sweep has only " +
                              std::to_string(grid.size()) + " points (0.." + std::to_string(grid.size() - 1) + ")");
    }

    // Validate every point before running
    // Plans share built networks through the cache, so keeping them all costs one network, not one per point.
    std::vector<Plan<T>> plans;
    TopologyCache cache;
    Options first;
    for (const std::vector<std::string>& values : grid) {
        Options point = raw;
        for (std::size_t d = 0; d < sweeps.size(); ++d)
            point.set(sweeps[d].key, values[d]);
        plans.push_back(read_plan<T>(point, &cache));

        if (plans.size() == 1) {
            for (std::size_t d = 0; d < sweeps.size(); ++d)
                if (!point.was_read(sweeps[d].key))
                    throw OptionError(std::string("option ") + (d == 0 ? "--sweep" : "--sweep2") + ": --" + sweeps[d].key +
                                      " does not apply to this configuration");
            if (only >= 0) point.integer("sweep-point");   // read (and so recorded) above from `o`
            check_unused(point);
            first = point;
        }
    }
    const Plan<T>& p0 = plans.front();
    if (p0.task == "run")
        throw OptionError("--sweep needs --task ensemble or --task stationary");
    const ScopedPreamble preamble(p0.provenance ? provenance_text(command, first, p0.prefix) : std::string());

    std::cout << "odsp: " << p0.setup.description << "\n"
              << "task: " << p0.task << " for "
              << (sweeps.size() == 1 ? std::to_string(sweeps[0].values.size()) + " values of --" + sweeps[0].key
                                     : std::to_string(sweeps[0].values.size()) + " x " +
                                           std::to_string(sweeps[1].values.size()) + " values of --" + sweeps[0].key +
                                           ", --" + sweeps[1].key)
              << ", seed " << p0.seed << "\n";
    if (only >= 0)
        std::cout << "running only point " << only << " of " << grid.size() << " (" << point_name(grid[only]) << ")\n";
    std::cout << "\n";

    save_config(first, p0.prefix);

    // Points run in parallel. Seeds are drawn up front in point order, so the
    // results do not depend on the thread count. The points, and their
    // replicas or chains, share one pool of --threads workers: threads freed by
    // finished points help the ones still running (see Parallel.hpp).
    std::mt19937 seeder(p0.seed);
    seeder();   // the graph seed
    const std::size_t n = plans.size();
    const std::size_t lo = only >= 0 ? static_cast<std::size_t>(only) : 0;   // the points that run: [lo, hi)
    const std::size_t hi = only >= 0 ? lo + 1 : n;
    std::vector<unsigned> point_seeds(n);
    for (unsigned& sd : point_seeds) sd = seeder();
    const int budget = resolve_threads(p0.threads);
    for (std::size_t i = 0; i < n; ++i)   // each point's final states in its own file
        if (!plans[i].prefix.empty())
            plans[i].params.states_prefix = plans[i].prefix + "_point" + std::to_string(i);

    // Rows are printed and written in point order as soon as all earlier  points are done.
    std::unique_ptr<CsvWriter> csv;
    std::vector<std::size_t> widths;   // printed width of each column
    std::vector<std::string> poorly_sampled, few_sign_changes;
    std::vector<Row> rows(n);
    std::vector<char> finished(n, 0);
    std::size_t next_to_print = lo;
    std::mutex print_mutex;
    auto print_ready_rows = [&]() {   // called with print_mutex held
        for (; next_to_print < hi && finished[next_to_print]; ++next_to_print) {
            const std::size_t i = next_to_print;
            const Plan<T>& p = plans[i];
            const Row& row = rows[i];
            if (i == lo) {
                std::vector<std::string> header;
                for (const SweepSpec& sw : sweeps)
                    header.push_back(sw.key);
                for (const auto& c : row)
                    header.push_back(c.first);

                csv = std::make_unique<CsvWriter>(p.prefix.empty() ? std::string() : p.prefix + "_sweep.csv", header);
                for (const SweepSpec& sw : sweeps)
                    std::cout << std::setw(12) << sw.key;
                for (const auto& c : row) {
                    widths.push_back(std::max<std::size_t>(14, c.first.size() + 2));
                    if (printed_in_sweep(p.task, c.first))
                        std::cout << std::setw(static_cast<int>(widths.back())) << c.first;
                }
                std::cout << '\n';
            }
            std::vector<double> values;
            for (const auto& c : row)
                values.push_back(c.second);

            std::string keys;   // the point's values, one CSV column each (values contain no commas)
            for (const std::string& v : grid[i]) {
                keys += (keys.empty() ? "" : ",") + v;
                std::cout << std::setw(12) << v;
            }
            csv->row_values(keys, values);
            for (std::size_t k = 0; k < row.size(); ++k)
                if (printed_in_sweep(p.task, row[k].first))
                    std::cout << std::setw(static_cast<int>(widths[k])) << fmt(row[k].second);

            std::cout << std::endl;
            if (p.task == "stationary") {   // same check as a single stationary run
                double tau = 0.0;   // tau(|x|) governs the printed columns (see task_stationary)
                double chains = 1.0;   // several: leave-one-chain-out errors, no block-length issue
                for (const auto& c : row) {
                    if (c.first == "tau_abs")
                        tau = c.second;
                    else if (c.first == "chains")
                        chains = c.second;
                }
                for (const auto& c : row)   // NaN (x not sign-symmetric) never qualifies
                    if (c.first == "sign_changes_min" && c.second < 2.0)
                        few_sign_changes.push_back(point_name(grid[i]));
                if (chains <= 1.0 && static_cast<double>(p.params.samples) / p.params.blocks < 10.0 * tau)
                    poorly_sampled.push_back(point_name(grid[i]));
            }
        }
    };
    parallel_for(static_cast<int>(hi - lo), budget, [&](int idx) {
        const std::size_t i = lo + static_cast<std::size_t>(idx);
        const Plan<T>& p = plans[i];
        const std::string point_prefix = p.prefix.empty() ? std::string() : p.prefix + "_point" + std::to_string(i);
        Row row = p.task == "ensemble" ? task_ensemble<T>(p.params, p.setup, point_seeds[i], budget, point_prefix, false)
                                       : task_stationary<T>(p.params, p.setup, point_seeds[i], "", false, budget);
        std::lock_guard<std::mutex> lock(print_mutex);
        rows[i] = std::move(row);
        finished[i] = 1;
        print_ready_rows();
    });
    if (p0.task == "stationary")
        std::cout << "\nThe " << error_bar_note(p0.params.chains, p0.params.blocks) << ".\n";
    if (!few_sign_changes.empty()) {   // sweep points print no per-point NOTE: one line for all
        std::cout << "\nNOTE: at";
        if (sweeps.size() == 1) {
            std::cout << " --" << sweeps[0].key << " =";
            for (const auto& v : few_sign_changes)
                std::cout << " " << v;
        } else {
            for (std::size_t k = 0; k < few_sign_changes.size(); ++k)
                std::cout << (k ? "," : "") << " " << few_sign_changes[k];
        }
        std::cout << ", x changed sign fewer than 2 times in some chain: the plain mean and N var(x), and their errors,"
                     " are unreliable there; |mean|, abs_susceptibility and Binder are fine.\n";
    }
    if (!poorly_sampled.empty()) {
        if (sweeps.size() == 1) {
            std::cout << "\nWARNING: at --" << sweeps[0].key << " =";
            for (const auto& v : poorly_sampled)
                std::cout << " " << v;
        } else {
            std::cout << "\nWARNING: at";
            for (std::size_t k = 0; k < poorly_sampled.size(); ++k)
                std::cout << (k ? "," : "") << " " << poorly_sampled[k];
        }
        std::cout << " the jackknife blocks are not much longer than the autocorrelation time (tau);\n"
                     "the error bars there may be underestimated (use more --samples or a larger --interval).\n";
    }
    if (!p0.prefix.empty())
        std::cout << "\nSweep table written to " << p0.prefix << "_sweep.csv"
                  << (p0.task == "ensemble" ? " (per-point replica data in " + p0.prefix + "_point<i>_*.csv)" : "")
                  << "; configuration saved to " << p0.prefix << "_config.txt\n";
}

// The whole program. Returns the exit status: 0 ok, 1 runtime failure, 2 bad options
inline int run_driver(int argc, char** argv) {
    try {
        Options raw = Options::from_args(argc, argv);
        if (raw.has("version")) {
            std::cout << odsp_version_string() << '\n';
            return 0;
        }
        if (argc <= 1 || raw.has("help")) {
            std::string topic = raw.has("help") ? raw.str("help") : "";
            print_help(topic == "true" ? "" : topic);
            return 0;
        }
        if (!raw.has("model"))
            throw OptionError("missing required option --model (see --help models)");
        if (!raw.has("seed"))
            raw.set("seed", std::to_string(std::random_device{}()));
        Options probe = raw;
        const std::string model = probe.str("model");
        check_name("model", model, model_catalog());
        // The command line, shell-quoted where needed, for the provenance.
        std::string command = "odsp";
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const bool plain = !a.empty() && a.find_first_of(" \t'\"\\$*?;&|<>()") == std::string::npos;
            command += " " + (plain ? a : "'" + a + "'");
        }
        if (is_continuous(model)) execute<double>(raw, command);
        else                      execute<int>(raw, command);
        return 0;
    } catch (const OptionError& e) {
        std::cerr << "odsp: error: " << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "odsp: error: " << e.what() << '\n';
        return 1;
    }
}

} // namespace driver

#endif // ODSP_DRIVER_DRIVER_HPP
