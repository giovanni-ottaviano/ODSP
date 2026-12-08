#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "TestFramework.hpp"
#include "TestHelpers.hpp"
#include "DriverTestHelpers.hpp"
#include "driver/Driver.hpp"
#include "Correlations.hpp"

// Ensemble time series measure the coarsening length and the --correlation
// curves with the ensemble-centred G(r) (statistics averaged over replicas
// before centring), with delete-a-group jackknife errors over 20 replica
// groups, and write the per-(time, group) sums to prefix_pairs.csv so that
// split runs merge exactly. Everything else is unchanged: the outputs below
// marked "pre-change" were written by the driver before this change.

using namespace driver_test;
namespace fs = std::filesystem;

namespace {

// ---- prefix_pairs.csv ------------------------------------------------------

struct PairsRow {
    long long time = 0, group = 0, index = 0;
    std::string stat;
    double sum = 0.0, running = 0.0;
};

std::vector<PairsRow> read_pairs(const std::string& path) {
    std::istringstream in(read_without_comments(path));
    std::string line;
    std::getline(in, line);
    CHECK(line == "time,group,stat,index,sum,sum_running");
    std::vector<PairsRow> rows;
    while (std::getline(in, line)) {
        std::stringstream ls(line);
        std::string cell[6];
        for (auto& c : cell) std::getline(ls, c, ',');
        PairsRow p;
        p.time = std::stoll(cell[0]);
        p.group = std::stoll(cell[1]);
        p.stat = cell[2];
        p.index = std::stoll(cell[3]);
        p.sum = std::stod(cell[4]);
        p.running = std::stod(cell[5]);
        rows.push_back(p);
    }
    return rows;
}

void put(std::vector<double>& v, long long i, double x) {
    if (v.size() <= static_cast<std::size_t>(i)) v.resize(static_cast<std::size_t>(i) + 1, 0.0);
    v[static_cast<std::size_t>(i)] = x;
}

// The accumulators of the file: time -> group -> (all replicas, running replicas).
using GroupSums = std::map<long long, std::pair<corr::EnsembleSums, corr::EnsembleSums>>;

std::map<long long, GroupSums> rebuild(const std::vector<PairsRow>& rows) {
    std::map<long long, GroupSums> out;
    for (const PairsRow& p : rows) {
        auto& both = out[p.time][p.group];
        for (int which = 0; which < 2; ++which) {
            corr::EnsembleSums& s = which == 0 ? both.first : both.second;
            const double v = which == 0 ? p.sum : p.running;
            if (p.stat == "count") s.count = static_cast<long long>(v);
            else if (p.stat == "same") put(s.same, p.index, v);
            else if (p.stat == "share") s.shares[p.index] = v;
            else {
                s.continuous = true;
                if (p.stat == "pivot") s.pivot = v;
                else if (p.stat == "dmean") s.dmean = v;
                else if (p.stat == "dmean_sq") s.dmean_sq = v;
                else if (p.stat == "var") s.var = v;
                else if (p.stat == "cov") put(s.cov, p.index, v);
                else if (p.stat == "edge") put(s.edge, p.index, v);
                else if (p.stat == "dmean_edge") put(s.dmean_edge, p.index, v);
                else odsp_test::fail(__FILE__, __LINE__, "unknown stat '" + p.stat + "'");
            }
        }
    }
    return out;
}

corr::EnsembleSums total(const GroupSums& groups, bool running, long long skip = -1) {
    corr::EnsembleSums t;
    for (const auto& g : groups)
        if (g.first != skip) t += running ? g.second.second : g.second.first;
    return t;
}

// Delete-a-group jackknife written out by hand: sqrt((g-1)/g sum (x_-j - mean x_-j)^2).
double jackknife(const std::vector<double>& leave_one_out) {
    const double g = static_cast<double>(leave_one_out.size());
    double mean = 0.0, ss = 0.0;
    for (double x : leave_one_out) mean += x / g;
    for (double x : leave_one_out) ss += (x - mean) * (x - mean);
    return std::sqrt((g - 1.0) / g * ss);
}

double length_jackknife(const GroupSums& groups) {
    std::vector<double> l;
    for (const auto& g : groups) l.push_back(corr::ensemble_length(total(groups, false, g.first)));
    return jackknife(l);
}

double g_jackknife(const GroupSums& groups, std::size_t r) {
    std::vector<double> l;
    for (const auto& g : groups) l.push_back(corr::ensemble_correlation(total(groups, false, g.first))[r]);
    return jackknife(l);
}

// G(r) of discrete sums by the formula, independently of corr::ensemble_correlation.
std::vector<double> discrete_g(const corr::EnsembleSums& s) {
    const double k = static_cast<double>(s.count);
    double p2 = 0.0;
    for (const auto& kv : s.shares) p2 += (kv.second / k) * (kv.second / k);
    std::vector<double> G(s.same.size(), 1.0);
    if (1.0 - p2 > 1e-15)
        for (std::size_t r = 1; r < G.size(); ++r) G[r] = (s.same[r] / k - p2) / (1.0 - p2);
    return G;
}

std::vector<std::string> lines_of(const std::string& path) {
    std::istringstream in(read_without_comments(path));
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    return lines;
}

std::vector<std::string> cells(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ls(line);
    for (std::string c; std::getline(ls, c, ',');) out.push_back(c);
    return out;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size()))
        s.replace(at, from.size(), to);
    return s;
}

std::vector<std::string> with(std::vector<std::string> a, const std::vector<std::string>& extra) {
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}

} // namespace

// ---------------------------------------------------- majority coarsening

TEST_CASE(ensemble_length_majority_coarsening) {
    TempFiles tmp;
    CHECK(run_quiet({"--model", "majority", "--dims", "64x64", "--init", "bernoulli", "--up", "0.5", "--task",
                     "ensemble", "--replicas", "40", "--steps", "300", "--log-times", "--observables", "length",
                     "--save-trajectories", "true", "--seed", "21", "--threads", "4", "--csv", tmp.stem}) == 0);
    const auto ts = read_csv(tmp.stem + "_timeseries.csv");
    const auto traj = read_csv(tmp.stem + "_trajectories.csv");
    const auto& time = ts.at("time");
    const std::size_t K = time.size();
    CHECK(traj.at("time").size() == 40 * K);
    std::vector<double> per_config(K, 0.0);   // mean of the per-configuration lengths
    for (std::size_t i = 0; i < traj.at("time").size(); ++i) per_config[i % K] += traj.at("length")[i] / 40.0;

    const auto& L = ts.at("length_mean");
    CHECK(std::fabs(L[0] - per_config[0]) <= 0.02 * per_config[0]);   // random start: m ~ 0, same estimate
    int late = 0;
    for (std::size_t k = 0; k < K; ++k)
        if (per_config[k] > 3.0) {   // domains a few sites across: per-configuration centring bites
            ++late;
            CHECK(L[k] >= per_config[k]);
        }
    CHECK(late >= 3);

    // The length columns are the estimator of the pairs file's sums, with the hand jackknife.
    const auto sums = rebuild(read_pairs(tmp.stem + "_pairs.csv"));
    CHECK(sums.size() == K);
    for (std::size_t k = 0; k < K; ++k) {
        const GroupSums& groups = sums.at(static_cast<long long>(time[k]));
        CHECK(groups.size() == 20);   // 40 replicas: global index mod 20
        for (const auto& g : groups) CHECK(g.second.first.count == 2);
        const corr::EnsembleSums all = total(groups, false);
        CHECK(all.count == 40);
        CHECK_NEAR(L[k], corr::coarsening_length(discrete_g(all)), 1e-12);
        CHECK_NEAR(ts.at("length_err")[k], length_jackknife(groups), 1e-12);
        const corr::EnsembleSums run = total(groups, true);
        CHECK(static_cast<double>(run.count) == ts.at("running_fraction")[k] * 40.0);
        if (run.count == 0) CHECK(std::isnan(ts.at("length_mean_running")[k]));
        else CHECK_NEAR(ts.at("length_mean_running")[k], corr::ensemble_length(run), 1e-12);
    }
}

// ---------------------------------------------------- the pairs file

TEST_CASE(ensemble_pairs_file_only_with_length_or_correlation) {
    const std::vector<std::string> base = {"--model", "voter", "--dims", "8x8", "--task", "ensemble", "--replicas",
                                           "4", "--steps", "20", "--seed", "3"};
    TempFiles a, b, c, d;
    CHECK(run_quiet(with(base, {"--log-times", "--observables", "rho", "--csv", a.stem})) == 0);
    CHECK(!fs::exists(a.stem + "_pairs.csv"));
    CHECK(run_quiet(with(base, {"--log-times", "--observables", "rho,length", "--csv", b.stem})) == 0);
    CHECK(fs::exists(b.stem + "_pairs.csv"));
    CHECK(run_quiet(with(base, {"--log-times", "--observables", "rho", "--correlation", "--csv", c.stem})) == 0);
    CHECK(fs::exists(c.stem + "_pairs.csv"));
    CHECK(run_quiet(with(base, {"--observables", "rho,length", "--csv", d.stem})) == 0);   // final values only
    CHECK(!fs::exists(d.stem + "_pairs.csv"));
}

TEST_CASE(ensemble_without_length_is_unchanged) {
    // Pre-change outputs of this command (stdout with the prefix written as "a").
    const std::string timeseries =
        "time,running_fraction,survival,rho_mean,rho_err,rho_mean_running,m_mean,m_err,m_mean_running\n"
        "0,1,1,0.5026041666666666,0.017043536385479077,0.5026041666666666,0,0,0\n"
        "1,1,1,0.4036458333333333,0.011301403269350339,0.4036458333333333,-0.005208333333333333,0.038567465089449755,-0.005208333333333333\n"
        "2,1,1,0.375,0.018042195912175808,0.375,0.16666666666666666,0.07166585916857741,0.16666666666666666\n"
        "5,1,1,0.2838541666666667,0.01536973195280006,0.2838541666666667,0.026041666666666668,0.15545224589022447,0.026041666666666668\n"
        "10,1,1,0.2682291666666667,0.016640876313090972,0.2682291666666667,0.036458333333333336,0.16689708464627515,0.036458333333333336\n"
        "22,0.6666666666666666,0.6666666666666666,0.15104166666666666,0.04639024033294233,0.2265625,0.07291666666666667,0.2778211771652433,0.109375\n"
        "46,0.5,0.5,0.13802083333333334,0.05650701634675147,0.2760416666666667,0.16666666666666666,0.2986212046097742,0\n"
        "50,0.5,0.5,0.12760416666666666,0.05757701979880547,0.2552083333333333,0.078125,0.32255944623304195,-0.17708333333333334\n";
    const std::string replicas =
        "replica,reached_consensus,absorbed,stop_time,rho,m\n"
        "0,1,1,14,0,-1\n"
        "1,1,1,20,0,1\n"
        "2,0,0,50,0.34375,0.34375\n"
        "3,1,1,44,0,1\n"
        "4,0,0,50,0.140625,-0.8125\n"
        "5,0,0,50,0.28125,-0.0625\n";
    const std::string stdout_text =
        "odsp: voter (node update) on lattice 8x8 periodic, N = 64; start: random +/-1, up fraction 0.5\n"
        "task: ensemble, seed 11\n"
        "\n"
        "Time series (mean over all 6 runs; absorbed runs keep their final value):\n"
        "      sweeps  survival           rho             m\n"
        "           0         1      0.502604             0\n"
        "           1         1      0.403646   -0.00520833\n"
        "           2         1         0.375      0.166667\n"
        "           5         1      0.283854     0.0260417\n"
        "          10         1      0.268229     0.0364583\n"
        "          22    0.6667      0.151042     0.0729167\n"
        "          46       0.5      0.138021      0.166667\n"
        "          50       0.5      0.127604      0.078125\n"
        "Full time series (with errors and survivor means) in a_timeseries.csv\n"
        "\n"
        "Replicas: 6, each run for at most 50 sweeps.\n"
        "Consensus reached: 3 (50%)\n"
        "Consensus time (sweeps): mean 26 +- 7.48, sd 12.9615, median 44\n"
        "  (3 runs did not reach consensus: 3 runs hit the cap, so the mean is biased low; true mean >= 38)\n"
        "Winning opinion:  1: 0.6667  -1: 0.3333\n"
        "Final values (mean +- standard error, sd):\n"
        "  rho             0.127604 +- 0.0576   (sd 0.141)\n"
        "  m               0.078125 +- 0.323   (sd 0.7901)\n"
        "Per-replica data written to a_replicas.csv, fixation counts to a_fixation.csv\n"
        "Configuration saved to a_config.txt\n";
    TempFiles tmp;
    std::string out;
    CHECK(run({"--model", "voter", "--dims", "8x8", "--task", "ensemble", "--replicas", "6", "--steps", "50",
               "--log-times", "3", "--observables", "rho,m", "--seed", "11", "--threads", "2", "--csv", tmp.stem},
              &out) == 0);
    CHECK(read_without_comments(tmp.stem + "_timeseries.csv") == timeseries);
    CHECK(read_without_comments(tmp.stem + "_replicas.csv") == replicas);
    CHECK(replace_all(out, tmp.stem, "a") == stdout_text);
    CHECK(!fs::exists(tmp.stem + "_pairs.csv"));
}

TEST_CASE(ensemble_length_leaves_other_columns_and_per_replica_values_unchanged) {
    // Pre-change outputs: per-replica (per-configuration) lengths in the trajectories and replicas
    // files, and the time-series columns that do not involve length.
    const std::vector<std::string> old_series = {
        "time,running_fraction,survival,rho_mean,rho_err,rho_mean_running,length_mean,length_err,length_mean_running",
        "0,1,1,0.521875,0.016298006013006704,0.521875",
        "1,1,1,0.4,0.012183492931010904,0.4",
        "2,1,1,0.3125,0.03852758751855609,0.3125",
        "5,1,1,0.3125,0.015934435979977433,0.3125",
        "10,1,1,0.196875,0.034403397361307216,0.196875",
        "22,0.8,0.8,0.1375,0.039379960005058404,0.171875",
        "30,0.6,0.6,0.159375,0.05869678440936948,0.265625"};
    const std::string replicas =
        "replica,reached_consensus,absorbed,stop_time,rho,length\n"
        "0,0,0,30,0.25,0.8085937499999999\n"
        "1,1,1,12,0,4\n"
        "2,1,1,24,0,4\n"
        "3,0,0,30,0.25,0.8818359375\n"
        "4,0,0,30,0.296875,0.841282894736842\n";
    const std::string trajectories =
        "replica,time,rho,length\n"
        "0,0,0.5,0.5\n0,1,0.359375,0.6847826086956521\n0,2,0.34375,0.7159090909090909\n"
        "0,5,0.359375,0.6847826086956521\n0,10,0.28125,0.8880208333333334\n0,22,0.1875,0.7591145833333334\n"
        "0,30,0.25,0.8085937499999999\n"
        "1,0,0.5,0.5\n1,1,0.421875,0.578125\n1,2,0.265625,0.7610294117647058\n1,5,0.3125,0.6875\n"
        "1,10,0.078125,0.7499999999999999\n1,22,0,4\n1,30,0,4\n"
        "2,0,0.5,0.5\n2,1,0.421875,0.5833333333333333\n2,2,0.421875,0.5873842592592593\n"
        "2,5,0.34375,0.7095170454545454\n2,10,0.140625,0.9375\n2,22,0.078125,0.571875\n2,30,0,4\n"
        "3,0,0.59375,0.42105263157894735\n3,1,0.421875,0.564236111111111\n3,2,0.359375,0.640625\n"
        "3,5,0.28125,0.6666666666666666\n3,10,0.21875,0.9821428571428572\n3,22,0.171875,1.19375\n"
        "3,30,0.25,0.8818359375\n"
        "4,0,0.515625,0.48484848484848486\n4,1,0.375,0.6139322916666666\n4,2,0.171875,1.1428571428571428\n"
        "4,5,0.265625,0.785845588235294\n4,10,0.265625,0.9402573529411765\n4,22,0.25,0.9208984375000001\n"
        "4,30,0.296875,0.841282894736842\n";
    // The pre-change length_mean averaged the per-configuration lengths: at time 30, 2.1063425164473686.
    TempFiles tmp;
    CHECK(run_quiet({"--model", "voter", "--dims", "8x8", "--task", "ensemble", "--replicas", "5", "--steps", "30",
                     "--log-times", "3", "--observables", "rho,length", "--save-trajectories", "true", "--seed", "12",
                     "--threads", "2", "--csv", tmp.stem}) == 0);
    CHECK(read_without_comments(tmp.stem + "_replicas.csv") == replicas);
    CHECK(read_without_comments(tmp.stem + "_trajectories.csv") == trajectories);
    const auto lines = lines_of(tmp.stem + "_timeseries.csv");
    CHECK(lines.size() == old_series.size());
    CHECK(lines[0] == old_series[0]);
    for (std::size_t k = 1; k < lines.size(); ++k) {
        const auto c = cells(lines[k]);
        CHECK(c.size() == 9);
        CHECK(c[0] + "," + c[1] + "," + c[2] + "," + c[3] + "," + c[4] + "," + c[5] == old_series[k]);
    }
    // Ensemble-centred now: two replicas in consensus (P_same = 1 at every r) among three that are
    // not, so the ensemble value is not the mean of the per-configuration ones.
    const auto ts = read_csv(tmp.stem + "_timeseries.csv");
    CHECK(std::fabs(ts.at("length_mean").back() - 2.1063425164473686) > 1e-6);
}

TEST_CASE(run_task_length_unchanged) {
    // Pre-change time series of the run task (per-configuration length).
    const std::string expected =
        "sweep,m,length\n"
        "0,0,0.49612403100775193\n"
        "1,-0.125,0.6116504854368933\n"
        "2,-0.09375,0.7208806818181819\n"
        "5,-0.1484375,0.8573951198630136\n"
        "10,-0.140625,1.1098345588235292\n"
        "22,-0.140625,1.5587797619047619\n"
        "40,-0.046875,2.2699652777777777\n";
    TempFiles tmp;
    CHECK(run_quiet({"--model", "voter", "--dims", "16x16", "--steps", "40", "--log-times", "3", "--observables",
                     "m,length", "--seed", "13", "--csv", tmp.stem}) == 0);
    CHECK(read_without_comments(tmp.stem + "_timeseries.csv") == expected);
    CHECK(!fs::exists(tmp.stem + "_pairs.csv"));
}

// ---------------------------------------------------- correlation curves

TEST_CASE(ensemble_correlation_curves_are_ensemble_centred) {
    TempFiles tmp;
    CHECK(run_quiet({"--model", "voter", "--dims", "16x16", "--task", "ensemble", "--replicas", "26", "--steps",
                     "60", "--log-times", "--correlation", "--seed", "8", "--threads", "4", "--csv", tmp.stem}) == 0);
    const auto cv = read_csv(tmp.stem + "_correlation.csv");
    const auto sums = rebuild(read_pairs(tmp.stem + "_pairs.csv"));
    const std::size_t len = 9;   // r = 0..8
    CHECK(cv.at("time").size() == sums.size() * len);
    for (std::size_t row = 0; row < cv.at("time").size(); ++row) {
        const std::size_t r = static_cast<std::size_t>(cv.at("r")[row]);
        CHECK(r == row % len);
        const GroupSums& groups = sums.at(static_cast<long long>(cv.at("time")[row]));
        CHECK(groups.size() == 20);   // 26 replicas: groups 0..5 hold two, 6..19 one
        const corr::EnsembleSums all = total(groups, false);
        CHECK(all.count == 26);
        const auto G = corr::ensemble_correlation(all);
        CHECK(G.size() == len);
        if (r == 0) CHECK(cv.at("G_mean")[row] == 1.0);
        CHECK_NEAR(cv.at("G_mean")[row], G[r], 1e-12);
        CHECK_NEAR(cv.at("G_mean")[row], discrete_g(all)[r], 1e-12);
        CHECK_NEAR(cv.at("G_err")[row], g_jackknife(groups, r), 1e-12);
    }
}

// ---------------------------------------------------- degenerate ensembles

TEST_CASE(ensemble_length_after_consensus_is_finite) {
    // Every replica absorbed (some at +1, some at -1): P_same = 1 everywhere, so G = 1 and the
    // length is the largest distance; no replica is running any more.
    TempFiles tmp;
    CHECK(run_quiet({"--model", "voter", "--dims", "8x8", "--task", "ensemble", "--replicas", "12", "--steps",
                     "100000", "--log-times", "2", "--observables", "length", "--correlation", "--seed", "4",
                     "--threads", "4", "--csv", tmp.stem}) == 0);
    const auto ts = read_csv(tmp.stem + "_timeseries.csv");
    CHECK(ts.at("running_fraction").back() == 0.0);
    for (double v : ts.at("length_mean")) CHECK(std::isfinite(v));
    for (double v : ts.at("length_err")) CHECK(std::isfinite(v));
    CHECK(ts.at("length_mean").back() == 4.0);
    CHECK(ts.at("length_err").back() == 0.0);
    CHECK(std::isnan(ts.at("length_mean_running").back()));
    const auto cv = read_csv(tmp.stem + "_correlation.csv");
    for (double v : cv.at("G_mean")) CHECK(std::isfinite(v));
    for (std::size_t i = cv.at("G_mean").size() - 5; i < cv.at("G_mean").size(); ++i) CHECK(cv.at("G_mean")[i] == 1.0);
    const auto rep = read_csv(tmp.stem + "_replicas.csv");
    std::set<double> winners;
    for (double m : rep.at("length")) CHECK(m == 4.0);   // per-configuration: consensus
    const auto sums = rebuild(read_pairs(tmp.stem + "_pairs.csv"));
    const corr::EnsembleSums last = total(sums.rbegin()->second, false);
    for (const auto& kv : last.shares) if (kv.second > 0.0) winners.insert(static_cast<double>(kv.first));
    CHECK(total(sums.rbegin()->second, true).count == 0);
    CHECK(winners.size() == 2);   // absorbed at both labels: the ensemble shares stay mixed
}

TEST_CASE(ensemble_summary_says_which_length_estimator_it_prints) {
    // The time-series table prints the ensemble-centred length, "Final values" the mean of the
    // replicas' own (per-configuration) lengths: stdout says so, only when length is in the series.
    const std::vector<std::string> base = {"--model", "voter", "--dims", "8x8", "--task", "ensemble", "--replicas",
                                           "6", "--steps", "20", "--seed", "3"};
    const std::string note = "the time-series length is ensemble-centred";
    TempFiles a, b, c;
    std::string out;
    CHECK(run(with(base, {"--log-times", "--observables", "rho,length", "--csv", a.stem}), &out) == 0);
    CHECK(out.find(note) != std::string::npos);
    CHECK(out.find("the final value is the per-configuration mean") != std::string::npos);
    CHECK(out.find(note) < out.find("Final values"));
    out.clear();
    CHECK(run(with(base, {"--log-times", "--observables", "rho", "--correlation", "--csv", b.stem}), &out) == 0);
    CHECK(out.find(note) == std::string::npos);
    out.clear();
    CHECK(run(with(base, {"--observables", "rho,length", "--csv", c.stem}), &out) == 0);   // final values only
    CHECK(out.find(note) == std::string::npos);
}

// ---------------------------------------------------- split runs

TEST_CASE(ensemble_pairs_of_split_runs_sum_to_the_unsplit_run) {
    const std::vector<std::string> base = {"--model", "voter", "--dims", "8x8", "--task", "ensemble", "--steps", "80",
                                           "--log-times", "4", "--observables", "rho,length", "--correlation",
                                           "--seed", "17", "--threads", "3"};
    TempFiles whole, a, b;
    CHECK(run_quiet(with(base, {"--replicas", "25", "--csv", whole.stem})) == 0);
    CHECK(run_quiet(with(base, {"--replicas", "7", "--first-replica", "0", "--csv", a.stem})) == 0);
    CHECK(run_quiet(with(base, {"--replicas", "18", "--first-replica", "7", "--csv", b.stem})) == 0);
    const auto rows_a = read_pairs(a.stem + "_pairs.csv"), rows_b = read_pairs(b.stem + "_pairs.csv");
    // A block of 7 replicas from 0 has groups 0..6; one of 18 from 7 has groups 7..19 and 0..4.
    std::set<long long> ga, gb;
    for (const auto& p : rows_a) ga.insert(p.group);
    for (const auto& p : rows_b) gb.insert(p.group);
    CHECK(ga == (std::set<long long>{0, 1, 2, 3, 4, 5, 6}));
    CHECK(gb.size() == 18 && gb.count(0) && gb.count(4) && !gb.count(5) && !gb.count(6) && gb.count(19));

    std::map<std::tuple<long long, long long, std::string, long long>, std::pair<double, double>> summed, unsplit;
    for (const auto* rows : {&rows_a, &rows_b})
        for (const auto& p : *rows) {
            auto& s = summed[{p.time, p.group, p.stat, p.index}];
            s.first += p.sum;
            s.second += p.running;
        }
    for (const auto& p : read_pairs(whole.stem + "_pairs.csv")) unsplit[{p.time, p.group, p.stat, p.index}] = {p.sum, p.running};
    CHECK(summed.size() == unsplit.size());
    for (const auto& kv : unsplit) {
        CHECK(summed.count(kv.first) == 1);
        CHECK_NEAR(summed[kv.first].first, kv.second.first, 1e-12);
        CHECK_NEAR(summed[kv.first].second, kv.second.second, 1e-12);
    }
    // ... and the unsplit run's columns are the estimator of those sums.
    const auto ts = read_csv(whole.stem + "_timeseries.csv");
    const auto sa = rebuild(rows_a), sb = rebuild(rows_b);
    for (std::size_t k = 0; k < ts.at("time").size(); ++k) {
        const long long t = static_cast<long long>(ts.at("time")[k]);
        GroupSums merged = sa.at(t);
        for (const auto& g : sb.at(t)) {
            merged[g.first].first += g.second.first;
            merged[g.first].second += g.second.second;
        }
        CHECK(merged.size() == 20);
        CHECK_NEAR(ts.at("length_mean")[k], corr::ensemble_length(total(merged, false)), 1e-12);
        CHECK_NEAR(ts.at("length_err")[k], length_jackknife(merged), 1e-12);
    }
}

TEST_CASE(ensemble_length_continuous_opinions_split_and_merged) {
    // Deffuant on a lattice: ensemble mean and variance; the continuous sums re-reference their pivots.
    const std::vector<std::string> base = {"--model", "deffuant", "--epsilon", "0.4", "--dims", "12x12", "--task",
                                           "ensemble", "--steps", "40", "--log-times", "4", "--observables",
                                           "length", "--correlation", "--seed", "5", "--threads", "3"};
    TempFiles whole, a, b;
    CHECK(run_quiet(with(base, {"--replicas", "23", "--csv", whole.stem})) == 0);
    CHECK(run_quiet(with(base, {"--replicas", "9", "--first-replica", "0", "--csv", a.stem})) == 0);
    CHECK(run_quiet(with(base, {"--replicas", "14", "--first-replica", "9", "--csv", b.stem})) == 0);
    const auto rows = read_pairs(whole.stem + "_pairs.csv");
    std::set<std::string> stats;
    for (const auto& p : rows) stats.insert(p.stat);
    CHECK(stats == (std::set<std::string>{"count", "pivot", "dmean", "dmean_sq", "var", "cov", "edge", "dmean_edge"}));
    const auto ts = read_csv(whole.stem + "_timeseries.csv");
    const auto cv = read_csv(whole.stem + "_correlation.csv");
    const auto sw = rebuild(rows), sa = rebuild(read_pairs(a.stem + "_pairs.csv")), sb = rebuild(read_pairs(b.stem + "_pairs.csv"));
    for (std::size_t k = 0; k < ts.at("time").size(); ++k) {
        const long long t = static_cast<long long>(ts.at("time")[k]);
        CHECK(std::isfinite(ts.at("length_mean")[k]));
        CHECK_NEAR(ts.at("length_mean")[k], corr::ensemble_length(total(sw.at(t), false)), 1e-12);
        CHECK_NEAR(ts.at("length_err")[k], length_jackknife(sw.at(t)), 1e-12);
        GroupSums merged = sa.at(t);
        for (const auto& g : sb.at(t)) {
            merged[g.first].first += g.second.first;
            merged[g.first].second += g.second.second;
        }
        const auto Gw = corr::ensemble_correlation(total(sw.at(t), false));
        const auto Gm = corr::ensemble_correlation(total(merged, false));
        CHECK(Gw.size() == 7 && Gm.size() == 7);
        for (std::size_t r = 0; r < Gw.size(); ++r) {
            CHECK_NEAR(Gm[r], Gw[r], 1e-10);
            CHECK_NEAR(cv.at("G_mean")[k * 7 + r], Gw[r], 1e-12);
        }
        CHECK_NEAR(corr::ensemble_length(total(merged, false)), ts.at("length_mean")[k], 1e-9);
    }
}

TEST_CASE(ensemble_correlation_open_non_square_lattice) {
    // r_max = min side / 2 = 4 on 12x8; open boundaries count only existing pairs.
    TempFiles tmp;
    CHECK(run_quiet({"--model", "voter", "--dims", "12x8", "--boundary", "open", "--task", "ensemble", "--replicas",
                     "6", "--steps", "30", "--log-times", "3", "--observables", "length", "--correlation", "--seed",
                     "6", "--threads", "2", "--csv", tmp.stem}) == 0);
    const auto cv = read_csv(tmp.stem + "_correlation.csv");
    const auto ts = read_csv(tmp.stem + "_timeseries.csv");
    CHECK(cv.at("time").size() == ts.at("time").size() * 5);
    const auto sums = rebuild(read_pairs(tmp.stem + "_pairs.csv"));
    for (std::size_t k = 0; k < ts.at("time").size(); ++k) {
        const GroupSums& groups = sums.at(static_cast<long long>(ts.at("time")[k]));
        CHECK(groups.size() == 6);   // fewer than 20 replicas: one group per replica
        const auto all = total(groups, false);
        CHECK(all.same.size() == 5);
        for (std::size_t r = 0; r < 5; ++r) CHECK_NEAR(cv.at("G_mean")[k * 5 + r], corr::ensemble_correlation(all)[r], 1e-12);
        CHECK_NEAR(ts.at("length_mean")[k], corr::ensemble_length(all), 1e-12);
    }
}

// ---------------------------------------------------- per-configuration G from the statistics

TEST_CASE(configuration_correlation_reproduces_spatial_correlation_exactly) {
    // The ensemble task takes each replica's own (per-configuration) length from the pair
    // statistics it already computed, so it must give exactly spatial_correlation's numbers.
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> spin(0, 1), potts(0, 3);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (Boundary b : {Boundary::Periodic, Boundary::Open})
        for (const std::vector<int>& dims : {std::vector<int>{16, 16}, std::vector<int>{12, 8}, std::vector<int>{30}}) {
            std::size_t n = 1;
            for (int d : dims) n *= static_cast<std::size_t>(d);
            std::vector<int> s(n), q(n), uniform(n, 1);
            std::vector<double> x(n), flat(n, 0.25);
            for (std::size_t i = 0; i < n; ++i) {
                s[i] = 2 * spin(rng) - 1;
                q[i] = potts(rng);
                x[i] = 0.3 + 1e-3 * unit(rng);
            }
            for (const auto& states : {s, q, uniform}) {
                RegularLattice<int> lat(states, dims, b);
                CHECK(corr::configuration_correlation(corr::pair_stats(lat)) == corr::spatial_correlation(lat));
            }
            for (const auto& states : {x, flat}) {
                RegularLattice<double> lat(states, dims, b);
                CHECK(corr::configuration_correlation(corr::pair_stats(lat)) == corr::spatial_correlation(lat));
            }
        }
}
