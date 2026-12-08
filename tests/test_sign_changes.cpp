#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "TestFramework.hpp"
#include "TestHelpers.hpp"
#include "DriverTestHelpers.hpp"
#include "driver/Driver.hpp"

// Sign changes per stationary chain: the counter, the symmetry predicate that
// decides where it applies, the two columns (sign_changes, sign_changes_min)
// and the NOTE for chains that have not sampled both signs repeatedly.

using namespace driver;
using namespace driver_test;

namespace {

double row_value(const Row& row, const std::string& name) {
    for (const auto& c : row) if (c.first == name) return c.second;
    odsp_test::fail(__FILE__, __LINE__, "column '" + name + "' missing");
}

bool has_column(const Row& row, const std::string& name) {
    for (const auto& c : row) if (c.first == name) return true;
    return false;
}

std::size_t count(const std::string& text, const std::string& part) {
    std::size_t n = 0;
    for (std::size_t p = text.find(part); p != std::string::npos; p = text.find(part, p + 1)) ++n;
    return n;
}

Options options_of(std::vector<std::string> args) {
    args.insert(args.begin(), "odsp");
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    return Options::from_args(static_cast<int>(argv.size()), argv.data());
}

Plan<int> plan_of(const std::vector<std::string>& args) {
    Options o = options_of(args);
    return read_plan<int>(o);
}

// Is x sign-symmetric for this command line (stationary task, discrete model)?
bool symmetric(std::vector<std::string> args) {
    args.insert(args.end(), {"--task", "stationary"});
    const Plan<int> p = plan_of(args);
    return x_sign_symmetric<int>(p.setup, p.params);
}

const std::string kNote = "x changed sign fewer than 2 times in";

} // namespace

TEST_CASE(count_sign_changes_on_hand_made_series) {
    CHECK(count_sign_changes({1, -1, 1, -1}) == 3);
    CHECK(count_sign_changes({1, 1, 1}) == 0);
    CHECK(count_sign_changes({1, 0, 0, -1}) == 1);   // zeros skipped
    CHECK(count_sign_changes({0, 0}) == 0);
    CHECK(count_sign_changes({}) == 0);
    CHECK(count_sign_changes({-0.5, 0.2, 0.0, 0.3, -0.1}) == 2);   // the last non-zero sign is kept across a zero
    CHECK(count_sign_changes({0, 0, 0, 1, 1, -1}) == 1);           // leading zeros
}

TEST_CASE(sign_symmetry_predicate_per_model) {
    const std::vector<std::string> L = {"--dims", "6x6"};
    auto with = [&](std::vector<std::string> a, std::vector<std::string> extra = {}) {
        a.insert(a.end(), L.begin(), L.end());
        a.insert(a.end(), extra.begin(), extra.end());
        return a;
    };
    // up-down symmetric binary rules, sampled through m
    CHECK(symmetric(with({"--model", "ising", "--temperature", "2"})));
    CHECK(symmetric(with({"--model", "ising", "--temperature", "2", "--h", "0"})));
    CHECK(symmetric(with({"--model", "majority-vote", "--noise", "0.05"})));
    CHECK(symmetric(with({"--model", "noisy-voter", "--noise", "0.1"})));
    CHECK(symmetric(with({"--model", "qvoter", "--q", "3", "--p", "0.2"})));
    CHECK(symmetric(with({"--model", "qvoter", "--q", "3", "--p", "0.2", "--nonconformity", "anticonformity"})));
    CHECK(symmetric(with({"--model", "nonlinear-voter", "--alpha", "2"})));
    CHECK(symmetric(with({"--model", "majority"})));
    CHECK(symmetric(with({"--model", "majority", "--tie", "keep"})));
    CHECK(symmetric(with({"--model", "voter"})));
    CHECK(symmetric(with({"--model", "rf-voter"})));
    CHECK(symmetric(with({"--model", "sznajd"})));
    CHECK(symmetric(with({"--model", "ising", "--temperature", "2", "--observable", "mean"})));
    // not symmetric
    CHECK(!symmetric(with({"--model", "ising", "--temperature", "2", "--h", "0.1"})));
    CHECK(!symmetric(with({"--model", "ising", "--temperature", "2", "--observable", "abs_m"})));
    CHECK(!symmetric(with({"--model", "ising", "--temperature", "2", "--observable", "energy"})));
    CHECK(!symmetric(with({"--model", "potts", "--q", "3", "--temperature", "1", "--observable", "order"})));
    CHECK(!symmetric(with({"--model", "potts", "--q", "2", "--temperature", "1"})));
    CHECK(!symmetric(with({"--model", "noisy-voter", "--noise", "0.1", "--opinions", "3"})));
    CHECK(!symmetric(with({"--model", "voter", "--init", "balanced", "--opinions", "3"})));
    CHECK(!symmetric(with({"--model", "ising", "--temperature", "2"}, {"--zealots", "2:1"})));
    CHECK(!symmetric(with({"--model", "majority-vote", "--noise", "0.05"}, {"--zealots", "2:1,2:-1"})));
    CHECK(!symmetric(with({"--model", "qvoter", "--q", "3"}, {"--zealots", "1:-1"})));
    // continuous models
    Options o = options_of({"--model", "deffuant", "--epsilon", "0.3", "--dims", "6x6", "--task", "stationary"});
    const Plan<double> pd = read_plan<double>(o);
    CHECK(!x_sign_symmetric<double>(pd.setup, pd.params));
}

TEST_CASE(sign_change_columns_and_note_in_a_single_run) {
    const std::vector<std::string> base = {"--model", "ising", "--dims", "8x8", "--init", "up", "--task", "stationary",
                                           "--burn-in", "50", "--samples", "400", "--seed", "3"};
    auto with = [&](double T, std::vector<std::string> extra) {
        std::vector<std::string> a = base;
        a.insert(a.end(), {"--temperature", std::to_string(T)});
        a.insert(a.end(), extra.begin(), extra.end());
        return a;
    };
    // Ordered, from all-up: three chains that never flip.
    std::string out;
    CHECK(run(with(1.5, {"--replicas", "3"}), &out) == 0);
    CHECK(count(out, kNote + " 3 of 3 chains (sign changes: total 0, fewest per chain 0)") == 1);
    CHECK(count(out, "the plain mean and N var(x), and their errors, are unreliable; |mean|, abs_susceptibility and Binder are fine.") == 1);
    Plan<int> p = plan_of(with(1.5, {"--replicas", "3"}));
    Row row = task_stationary<int>(p.params, p.setup, 1, "", false, 1);
    CHECK(row_value(row, "sign_changes_min") < 2.0);
    CHECK(row_value(row, "sign_changes") >= row_value(row, "sign_changes_min"));

    // One chain: "the chain", and min == total.
    CHECK(run(with(1.5, {}), &out) == 0);
    CHECK(count(out, kNote + " the chain (sign changes: total 0, fewest per chain 0)") == 1);
    CHECK(count(out, "chains (sign changes") == 0);
    p = plan_of(with(1.5, {}));
    row = task_stationary<int>(p.params, p.setup, 1, "", false, 1);
    CHECK(row_value(row, "sign_changes") == row_value(row, "sign_changes_min"));

    // Disordered: m changes sign all the time, no note.
    CHECK(run(with(5.0, {"--replicas", "3"}), &out) == 0);
    CHECK(count(out, "x changed sign fewer than") == 0);
    p = plan_of(with(5.0, {"--replicas", "3"}));
    row = task_stationary<int>(p.params, p.setup, 1, "", false, 1);
    CHECK(row_value(row, "sign_changes_min") >= 2.0);
}

TEST_CASE(sign_change_columns_are_nan_when_x_is_not_symmetric) {
    const std::vector<std::vector<std::string>> cases = {
        {"--model", "potts", "--q", "3", "--temperature", "0.9", "--observable", "order"},
        {"--model", "ising", "--temperature", "1.5", "--h", "0.1"},
        {"--model", "ising", "--temperature", "1.5", "--zealots", "2:1"},
    };
    for (const auto& c : cases) {
        std::vector<std::string> a = c;
        a.insert(a.end(), {"--dims", "8x8", "--task", "stationary", "--burn-in", "50", "--samples", "400",
                           "--replicas", "3", "--seed", "3"});
        std::string out;
        CHECK(run(a, &out) == 0);
        CHECK(count(out, "x changed sign fewer than") == 0);
        const Plan<int> p = plan_of(a);
        const Row row = task_stationary<int>(p.params, p.setup, 1, "", false, 1);
        CHECK(has_column(row, "sign_changes"));
        CHECK(has_column(row, "sign_changes_min"));
        CHECK(std::isnan(row_value(row, "sign_changes")));
        CHECK(std::isnan(row_value(row, "sign_changes_min")));
    }
}

TEST_CASE(sign_change_columns_are_last_and_deterministic) {
    const std::vector<std::string> a = {"--model", "ising", "--dims", "8x8", "--init", "up", "--task", "stationary",
                                        "--temperature", "1.5", "--burn-in", "50", "--samples", "400", "--replicas", "3",
                                        "--seed", "3"};
    const Plan<int> p = plan_of(a);
    const Row row = task_stationary<int>(p.params, p.setup, 1, "", false, 1);
    // The existing columns keep their names, order and place (new ones go at the end).
    const std::vector<std::string> first = {"mean", "mean_err", "abs_mean", "abs_mean_err", "second_moment", "fourth_moment",
                                            "susceptibility", "susceptibility_err", "abs_susceptibility",
                                            "abs_susceptibility_err", "binder", "binder_err", "tau", "tau_abs", "chains"};
    CHECK(row.size() > first.size() + 2);
    for (std::size_t k = 0; k < first.size(); ++k) CHECK(row[k].first == first[k]);
    CHECK(row[row.size() - 2].first == "sign_changes");
    CHECK(row[row.size() - 1].first == "sign_changes_min");
    // Determinism only: two runs of the same command agree on every column (not a comparison with the old code).
    const Row again = task_stationary<int>(p.params, p.setup, 1, "", false, 1);
    CHECK(again.size() == row.size());
    for (std::size_t k = 0; k < row.size(); ++k)
        CHECK(row[k].second == again[k].second || (std::isnan(row[k].second) && std::isnan(again[k].second)));
}

TEST_CASE(sign_change_columns_reach_the_sweep_table) {
    TempFiles tmp;
    std::string out;
    CHECK(run({"--model", "ising", "--dims", "8x8", "--init", "up", "--task", "stationary", "--burn-in", "50",
               "--samples", "400", "--replicas", "2", "--seed", "3", "--sweep", "temperature=1.5,5", "--csv", tmp.stem},
              &out) == 0);
    const auto cols = read_csv(tmp.stem + "_sweep.csv");
    CHECK(cols.count("sign_changes") == 1);
    CHECK(cols.count("sign_changes_min") == 1);
    CHECK(cols.at("sign_changes_min").size() == 2);
    CHECK(cols.at("sign_changes_min")[0] < 2.0);
    CHECK(cols.at("sign_changes_min")[1] >= 2.0);

    TempFiles tmp2;
    CHECK(run({"--model", "potts", "--q", "3", "--dims", "8x8", "--task", "stationary", "--observable", "order",
               "--burn-in", "50", "--samples", "400", "--replicas", "2", "--seed", "3", "--sweep", "temperature=0.9,1.2",
               "--csv", tmp2.stem},
              &out) == 0);
    const auto potts = read_csv(tmp2.stem + "_sweep.csv");
    CHECK(potts.at("sign_changes").size() == 2);
    CHECK(std::isnan(potts.at("sign_changes")[0]) && std::isnan(potts.at("sign_changes_min")[1]));
}

// A sweep ends with one NOTE naming the points where some chain changed sign
// fewer than 2 times (sweep points print no per-point NOTE).
TEST_CASE(sweep_note_names_the_low_temperature_points) {
    std::string out;
    CHECK(run({"--model", "ising", "--dims", "8x8", "--init", "up", "--task", "stationary", "--burn-in", "50",
               "--samples", "400", "--replicas", "3", "--seed", "3", "--sweep", "temperature=1.5,2,5,6"}, &out) == 0);
    CHECK(count(out, "NOTE: at --temperature = 1.5 2, x changed sign fewer than 2 times in some chain") == 1);
    CHECK(count(out, "x changed sign fewer than 2 times") == 1);
    CHECK(count(out, "the plain mean and N var(x), and their errors, are unreliable there; |mean|, abs_susceptibility and Binder are fine.") == 1);

    CHECK(run({"--model", "potts", "--q", "3", "--dims", "8x8", "--task", "stationary", "--observable", "order",
               "--burn-in", "50", "--samples", "400", "--replicas", "3", "--seed", "3", "--sweep", "temperature=0.9,1.2"},
              &out) == 0);
    CHECK(count(out, "x changed sign fewer than") == 0);
}
