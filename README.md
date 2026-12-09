# ODSP — Opinion Dynamics Simulation Package

A header-only C++17 library for Monte Carlo simulations of opinion-dynamics
and spin models (voter and its variants, q-voter, majority rule, majority vote
with noise, Sznajd, Ising, Potts) with two or many opinions, and
continuous-opinion bounded-confidence models (Deffuant-Weisbuch,
Hegselmann-Krause), on lattices, complete graphs and complex networks
(generated or read from file), with zealots, demo programs and a test suite.

## Layout

```
include/                    the library (header-only)
  BaseGraph.hpp               abstract graph: node-indexed topology + per-node state; NeighbourView
  RegularLattice.hpp          D-dimensional lattice (any D >= 1), periodic or open boundaries
  CompleteGraph.hpp           fully connected graph (mean field), O(N) memory, O(1) neighbourhood queries
  AdjacencyGraph.hpp          any simple undirected graph, built from an edge list
  EdgeList.hpp                edge lists: simplify, validate, degrees, connected components
  Generators.hpp              Erdos-Renyi, random-regular, Watts-Strogatz, Barabasi-Albert, star, complete
  EdgeListIO.hpp              read/write edge-list files (SNAP, KONECT, CSV-like formats)
  Model.hpp                   base class: Monte Carlo driver, observables, stationary sampling
  VoterModel.hpp              copy one neighbour; node / link / reverse update schemes
  RejectionFreeVoterModel.hpp same dynamics as node-update voter, skipping wasted updates
  NoisyVoterModel.hpp         voter + spontaneous random opinion with probability `noise`
  MajorityModel.hpp           adopt the majority opinion of all neighbours; configurable tie rule
  QVoterModel.hpp             q-voter with independence or anticonformity
  NonlinearVoterModel.hpp     flip with probability (fraction disagreeing)^alpha
  MajorityVoteModel.hpp       majority-vote model with noise (Oliveira)
  IsingModel.hpp              Ising model, Metropolis or Glauber dynamics
  PottsModel.hpp              q-state Potts model, heat bath or Metropolis dynamics
  OpinionCounts.hpp           per-opinion node counts (used by Model)
  BoundedConfidenceModel.hpp  base of the continuous-opinion models: consensus/convergence tests
  DeffuantModel.hpp           Deffuant-Weisbuch: random pairs within epsilon move toward each other
  HegselmannKrauseModel.hpp   Hegselmann-Krause: move to the mean of the opinions within epsilon
  OpinionClusters.hpp         clusters of continuous opinions (number, sizes, positions)
  SznajdModel.hpp             Sznajd outflow dynamics
  Ensemble.hpp                many independent replicas (multi-threaded) -> ensemble statistics
  Parallel.hpp                parallel loops on a shared thread pool; nested loops borrow idle threads
  Statistics.hpp              jackknife errors, integrated autocorrelation time
  Utils.hpp                   initial conditions: random +/-1 (exact or Bernoulli), q opinions in given shares, distinct
                              opinions, uniform continuous opinions
  Cli.hpp, CsvWriter.hpp      command line and CSV output for the demos
src/odsp.cpp, src/driver/    the command-line driver (bin/odsp)
src/*_demo.cpp              demo programs
tests/                      test suite (self-contained, no external dependency)
benchmarks/                 reproduction of published results at research scale (see Benchmarks)
```

## Header-only design

The library in `include/` is **header-only**: every `.hpp` contains both the
declarations and the definitions, and there are no library `.cpp` files to
compile or link. To use it in your own program, include the headers and add
the include path:

```sh
g++ -std=c++17 -O2 -pthread -Iinclude my_study.cpp -o my_study
```

Why:

- Almost everything is a template on the opinion type `T` (`Model<T>`,
  `VoterModel<T>`, `Ensemble<T>`, ...). The compiler generates the code for
  each `T` where it is used, so it needs the full definitions there; template
  definitions in a separate `.cpp` would not link from other files.
- Non-template functions defined in headers are marked `inline` (and member
  functions defined inside a class are implicitly inline). Without it, every
  file including the header would define the function again, and linking
  would fail.

The cost is compile time: every program recompiles all the library code it
uses, and changing a header rebuilds everything that includes it. That is why
the test files compile to separate objects in parallel (`make -j8 test`). If
build times become a problem, the non-template code (edge lists, generators,
file I/O, statistics, driver options) can move to `.cpp` files built into a
static library, without changing any code that uses it.

## Build and run

Requires `g++` with C++17 support and GNU make.

```sh
make                     # build the driver and the demos into bin/
make test                # build and run the test suite
make test FILTER=voter   # run only test cases whose name contains "voter"
make debug               # build everything with AddressSanitizer + UBSan into bin/debug/, run the tests
make clean
```

## The `odsp` driver

`bin/odsp` runs any model on any topology without writing C++:

```sh
odsp --model voter --graph lattice --dims 64x64 --steps 2000 --csv out/voter
odsp --model qvoter --q 3 --p 0.2 --graph ba --n 2000 --m 3 --task stationary --samples 2000 --interval 10
odsp --model ising --temperature 2.3 --init up --task stationary --samples 2000 --interval 50
odsp --model majority-vote --init up --dims 16x16 --task stationary --samples 4000 --interval 10 --sweep noise=0.06:0.09:0.005 --csv mv
odsp --model deffuant --epsilon 0.2 --graph complete --n 1000 --task ensemble --observables clusters
```

- **Tasks**: `run` (one trajectory, time series of `--observables`),
  `ensemble` (`--replicas` runs: consensus times, fixation probabilities,
  final observables, per-replica table) and `stationary` (mean, susceptibility,
  Binder cumulant with jackknife errors, autocorrelation time, a histogram of
  the samples -- printed and in `prefix_histogram.csv` -- and, for Ising and
  Potts, energy and specific heat N·var(e)/T²). `ensemble --threshold x` also
  records when the largest opinion share first reaches x; continuous-opinion
  ensembles write every replica's final clusters to `prefix_clusters.csv`.
  Their observables `clusters` (clusters holding at least 1% of the nodes) and
  `largest_cluster` (the share of the nodes in the largest cluster: 1 at
  complete consensus) use the same clusters: sorted opinions split wherever
  two consecutive values differ by more than 1e-3.
- **Time series**: `--log-times [k]` (k points per decade, default 10) or
  `--every n` sets when `run` records. Given to `ensemble`, it also writes
  `prefix_timeseries.csv`: at each time, every observable's mean over all
  replicas with its standard error (absorbed runs keep their final value, which
  is exact since an absorbed state never changes), its mean over the runs still
  active, the fraction of runs still active, and the survival probability S(t)
  (fraction not yet in consensus; first passage for models that can leave it).
  The coarsening length is the exception: `length_mean` is the length of the
  ensemble-centred G(r) (below), not a mean of per-replica lengths,
  `length_err` its delete-a-group jackknife error over the replica groups,
  and `length_mean_running` the same estimator over the runs still active
  (NaN when none); the sums behind them go to `prefix_pairs.csv`.
  `--sweep key=v1,v2,...` or `key=start:stop:step` repeats `ensemble` or
  `stationary` for each value of any option and writes one table.
  `--sweep2 key2=...` adds a second option and runs every combination
  (`--sweep` outer), with both keys as the first columns of the table, e.g.
  `--sweep dims=16x16,32x32,64x64 --sweep2 temperature=2.24:2.30:0.01` for a
  finite-size scan in one run.
  `stationary --replicas R` runs R independent chains in parallel, pooling
  their samples (errors from the spread between chains, with a warning when
  chains disagree beyond their own errors). The output states how uncertain
  the error bars themselves are: about 1/sqrt(2(R−1)), ±24% for 10 chains, so
  use more chains when the error bars must be tight. Sweep points and their replicas or
  chains share one pool of `--threads` threads, so threads freed by finished
  points help the ones still running. Results never depend on the number of
  threads.
- **Everything is an option**: model and its parameters, graph (`lattice`,
  `complete`, `gnp`, `gnm`, `regular`, `ws`, `ba`, `star`, `file`), initial
  condition, zealots, observables. `odsp --help models | graphs | tasks | init |
  observables` lists them all with defaults.
- **Random ±1 starts**: `--init random --up f` places exactly floor(f N)
  nodes at +1 at random (fixed magnetisation); `--init bernoulli --up p` makes
  every node +1 independently with probability p (the infinite-temperature
  start of a quench, binomial magnetisation). Both work for every ±1 model and
  graph and are reproducible from the seed.
- **Empirical starts**: `--init file --init-path opinions.txt` reads one
  `node opinion` pair per line (separators and `#` comments as in edge-list
  files). With `--graph file` the node is its label in the edge list, so the
  two files match even after the largest component is kept. On other graphs
  the node is its index 0..N-1. Nodes missing from the file are an error,
  unless `--init-fill random` (drawn from the file's opinions, anew in every
  replica) or `--init-fill <opinion>` fills them; entries for nodes not in the
  graph are counted and skipped. Every replica starts from the file, and
  `--zealots` still applies on top.
- **Splitting an ensemble across jobs**: `--first-replica k` (ensemble) runs
  replicas k..k+R−1 of the ensemble with that seed, labelled k, k+1, ... in
  every per-replica file (replicas, trajectories, states, domains, clusters).
  Jobs with the same seed and `--first-replica 0`, `R1`, `R1+R2`, ... write,
  concatenated, exactly the per-replica rows of one run with all the
  replicas; in a sweep the offset applies at every point. Aggregated files
  (`_timeseries.csv`, `_sweep.csv`, `_fixation.csv`, `_correlation.csv`,
  `_pairs.csv`) cover each job's own replicas only; `_pairs.csv` keeps the
  replica groups of the whole run (global index mod 20) for merging. A replica
  that starts in consensus stops at time 0.
- **Splitting a sweep across jobs**: `--sweep-point i` (with `--sweep`, and
  `--sweep2` if given) validates the whole grid but runs only point i (0-based,
  `--sweep` outer, `--sweep2` inner), with the seed it gets in the full run.
  It writes `prefix_sweep.csv` with the full run's header and that one row,
  the point's own files as `prefix_point<i>_*.csv`, and `sweep-point = i` in
  the config. It combines with `--first-replica`. `odspy merge` joins the
  parts of a split sweep.
- **Saving trajectories**: `--save-trajectories true` (ensemble with
  `--every` or `--log-times`, and `--csv prefix`) writes every replica's time
  series to `prefix_trajectories.csv` (`prefix_point<i>_trajectories.csv` in
  sweeps): columns `replica,time,<observables>`, replicas outer, times inner.
- **Saving states**: `--save-states true` (with `--csv prefix`) writes the
  final opinion of every node to `prefix_states.csv`, exactly, named as
  above (edge-list label or index): one column for `run`, one per replica
  for `ensemble`, one per chain for `stationary`, and one file per point
  (`prefix_point<i>_states.csv`) in sweeps. The header is a `#` comment, so
  the file loads back with `--init file --init-path prefix_states.csv`, which
  reads the first column: to continue a run, or to start a new model from
  where another stopped. Zealots are not marked in the file.
- **Mistakes are caught**: an option that is misspelled or does not apply to
  the chosen model is an error ("--temprature ... a typo?", "--q does not
  apply here"), not silently ignored.
- **Reproducible**: the seed is printed, and with `--csv prefix` the complete
  effective configuration (defaults included) is saved to
  `prefix_config.txt`; `odsp --config prefix_config.txt` reruns it exactly.
  Options can also come from any `key = value` file via `--config`, with the
  command line overriding it.
- **Provenance**: every CSV starts with `#` comment lines recording the ODSP
  version and git commit (`-dirty` = built from uncommitted changes), the date,
  the command line and the full configuration; `odsp --version` prints the
  version. Read the files with `pandas.read_csv(f, comment="#")` or
  `numpy.genfromtxt(f, delimiter=",", comments="#", names=True)`;
  `--provenance false` writes plain CSV for tools that cannot skip comments.
- Random networks are generated once from the seed and shared by all replicas
  and sweep points (`--regenerate-graph` draws a new one per replica).

## Demo programs

| Program        | What it shows |
|----------------|---------------|
| `bin/basics`   | voter and majority models on a 24x24 lattice and a complete graph; coarsening curve rho(t); plain vs rejection-free voter timing on a 1D ring |
| `bin/ensemble` | consensus-time distribution, exit probability P(+1) = f0, freezing of the majority model |
| `bin/noisy`    | noisy voter order/disorder crossover: <\|m\|>, susceptibility, Binder cumulant vs noise, with error bars |
| `bin/models`   | Ising vs Onsager, majority-vote Binder crossing, q-voter phase diagram vs mean field, zealots vs the exact Beta-Binomial law, nonlinear voter, Sznajd vs voter exit probability |
| `bin/opinions` | voter model with q opinions vs exact fixation and consensus-time results; decay of the number of opinions on a lattice vs a complete graph; Potts transitions for q = 3 (continuous) and q = 8 (first order) |
| `bin/continuous` | Deffuant-Weisbuch and Hegselmann-Krause: number of opinion clusters vs the confidence bound (the 1/(2ε) rule), a fragmented final state, and the effect of the network |
| `bin/networks` | voter model on random-regular, Erdos-Renyi, Barabasi-Albert and Watts-Strogatz networks: active-link plateau vs the pair approximation, consensus times, exit probability for each update scheme; `--edges <file>` adds a network from file |

Every demo accepts:

```
--seed <n>       seed the RNG (default: random; `ensemble` defaults to 2024)
--csv <prefix>   also write results to <prefix>_*.csv (directories are created)
--threads <n>    threads for ensemble runs (default 0 = all cores); results do not depend on it
--help
```

The seed in use is always printed first, so any run can be repeated exactly.
"All cores" (`--threads 0`, or `threads = 0` in `Ensemble::run`) is capped by
the environment variable `ODSP_MAX_THREADS` when set -- e.g.
`export ODSP_MAX_THREADS=10` keeps two cores free on a 12-core machine. The
test suite caps itself at 8.
`bin/networks` also takes `--edges <file>`.
Via make: `make run ARGS="--model voter --steps 100"` runs the driver; `make run-basics ARGS="--seed 42"`
(likewise `run-ensemble`, `run-noisy`, `run-networks`, `run-models`, `run-opinions`, `run-continuous`) runs a demo.

## Topologies

| Graph | Construction | Notes |
|---|---|---|
| `RegularLattice<T>(states, dims, boundary)` | hypercubic, nearest neighbours | `Boundary::Periodic` (default, sides >= 3) or `Boundary::Open` (boundary sites have fewer neighbours) |
| `CompleteGraph<T>(states)` | all pairs | stores no edges; O(1) neighbourhood queries |
| `AdjacencyGraph<T>(states, edges)` | any simple undirected graph | compressed storage; rejects self-loops and repeated edges |

Networks are built from an edge list, from a generator or a file:

```cpp
std::mt19937 rng(42);
const std::size_t N = 1000;
EdgeList edges = barabasi_albert_edges(N, 3, rng);   // or gnp_edges, gnm_edges, random_regular_edges,
                                                     //    watts_strogatz_edges, star_edges, complete_edges
auto graph = std::make_unique<AdjacencyGraph<int>>(create_random_lattice(N, 0.5, rng), edges);
VoterModel<int> model(std::move(graph), &rng);

EdgeListFile file = read_edge_list("network.txt");   // labels -> 0..n-1, drops self-loops and repeats
Subgraph lcc = largest_connected_component(file.nodes, file.edges);
```

Voter-like dynamics only reach consensus on a connected graph: sparse
Erdos-Renyi graphs and empirical networks often are not, so take the largest
connected component. Generators are reproducible from the RNG seed;
`write_edge_list` saves a network for reuse.

## Models

| Model | Rule | Notes |
|---|---|---|
| `VoterModel` | copy the opinion across one random edge | `VoterUpdate::Node` (default), `Link`, `Reverse`; they differ on graphs with heterogeneous degrees (see below) |
| `RejectionFreeVoterModel` | node-update voter | exact same statistics; ~10x faster in 1D, about plain speed in 2D/3D; not for complete graphs |
| `NoisyVoterModel` | voter, or with probability `noise` a random opinion | no absorbing state: use `sample_stationary` |
| `MajorityModel` | adopt the neighbourhood majority (plurality for >2 opinions) | `TieRule::Random` (default) or `KeepCurrent` (= zero-temperature Glauber for ±1) |
| `QVoterModel` | adopt the opinion of q neighbours if they are unanimous; with probability p act as a nonconformist | `Nonconformity::Independence` or `Anticonformity`; panel with or without repetition; mean-field p_c = (q−1)/(q−1+2^(q−1)) and (q−1)/(2q) |
| `NonlinearVoterModel` | flip with probability f^α, f = fraction of disagreeing neighbours | α = 1 is the voter model; α > 1 ordering, α < 1 disordering |
| `MajorityVoteModel` | adopt the neighbourhood majority with probability 1 − noise, the minority otherwise | order-disorder transition at noise_c = 0.075 on the square lattice; \|m\| = 1 − 2·noise on a complete graph |
| `IsingModel` | single spin flips at temperature T, H = −J Σ sᵢsⱼ − h Σ sᵢ | `IsingDynamics::Metropolis` or `Glauber`; `energy()`; J = 1/(N−1) on a complete graph gives Curie–Weiss |
| `SznajdModel` | an agreeing pair of neighbours converts all of its neighbours | exit probability much steeper than the voter model's |
| `PottsModel` | q-state Potts model at temperature T, H = −J Σ δ(sᵢ,sⱼ), states 0..q−1 | `PottsDynamics::HeatBath` or `Metropolis`; exact T_c = 1/ln(1+√q) on the square lattice, continuous for q ≤ 4, first order above; `order_parameter()`, `energy()` |

**Continuous opinions** (`T = double`): `DeffuantModel<>(graph, &rng, epsilon, mu = 0.5)` and
`HegselmannKrauseModel<>(graph, &rng, epsilon, update)` with `update` one of
`HKUpdate::Synchronous` (the default, also `synchronous = true`), `HKUpdate::Random`
(one random agent at a time, `synchronous = false`), `HKUpdate::Sweep` (every agent
once per sweep, in a new random order each sweep) or `HKUpdate::Ordered` (every agent once
per sweep, in index order: a fixed order; driver: `--update
synchronous|random|sweep|ordered`, with `--synchronous true|false` kept as the older
spelling of the first two). The scheme matters: on the complete graph the probability of
consensus differs between them. Agents only
interact with opinions within ε of their own. Such dynamics never reach exact
consensus, so with a `tolerance`: consensus = all opinions within it;
converged = every pair of neighbours that can still interact agrees within it
(consensus, or a frozen set of separated clusters) -- `advance()` stops there.
Analyse final states with `model.clusters()` / `count_clusters(states, gap,
min_fraction)`. On complete graphs Hegselmann-Krause rounds and the
convergence test cost O(N log N) (sorted opinions), not O(N²); its sequential
modes (random, sweep, ordered) cost O(N) per update, O(N²) per sweep.

**Number of opinions.** Opinions are values of the template type `T`. The
voter models (`VoterModel`, `RejectionFreeVoterModel`), `MajorityModel`
(plurality), `NoisyVoterModel` (pass the opinion set, e.g. `{0, 1, 2, 3}`) and
`PottsModel` work with any number of opinions; the other models assume ±1.
Initial conditions: `create_opinions_with_fractions(N, {0.2, 0.3, 0.5}, rng)`,
`create_balanced_opinions(N, q, rng)`, `create_distinct_opinions(N)`.

**Zealots.** Any node of any model can be frozen with `model.set_frozen(node)`
or `set_frozen(list)`: it never changes but still influences its neighbours.
Zealots of a single opinion make that consensus inevitable; zealots of both
opinions prevent consensus, and the stationary state can be measured with
`sample_stationary` (on a complete graph its distribution is exactly
Beta-Binomial).

**Voter update schemes.** Each conserves, on average, a different weighted
magnetization M, and the probability of ending at +1 consensus is (1 + M₀)/2:
node update conserves Σkᵢsᵢ / Σkᵢ (`get_degree_weighted_magnetization()`), link
update conserves the plain m, and reverse update (invasion) conserves
Σ(sᵢ/kᵢ) / Σ(1/kᵢ). On lattices and complete graphs all degrees are equal and
the three coincide.

**Time units.** One update is one attempted application of the rule; one
sweep (Monte Carlo step) is N updates.

## Observables

- **Opinion counts** (integer opinion types): `number_of_opinions()`,
  `count_of(op)`, `opinion_counts()`, `largest_opinion_fraction()`, all
  maintained incrementally. Consensus means one opinion left, for any number
  of opinions.
- **Magnetization** `m = sum of spins` (and `m / N`), and the
  **degree-weighted magnetization**: the order parameters of ±1 models
  (meaningless for other labelings).
- **Persistence** (fraction of nodes that never changed opinion; coarsening
  exponent θ) and **activity** (`get_changes() / get_updates()`: fraction of
  attempted updates that changed something).
- **Diversity and mixing** (integer opinions): `opinion_entropy()`,
  `effective_number_of_opinions()` = exp(entropy), and `segregation()` =
  1 − ρ / ρ_random (0 for random mixing, exactly 0 on a complete graph; → 1 for
  segregated opinions; 1 at consensus). Continuous opinions:
  `opinion_variance()` and `bimodality_coefficient()` (Sarle; > 5/9 suggests
  two peaks).
- **Spatial and temporal correlations** (`Correlations.hpp`, lattices):
  G(r) along the lattice axes, one definition for all opinion types --
  (P_same(r) − Σ p²)/(1 − Σ p²) for discrete opinions (the connected
  correlation for ±1 spins), the Pearson correlation for continuous ones; the
  coarsening length L(t) where G drops to ½ (observable `length`); the
  second-moment correlation length ξ from the structure factor, reported with
  ξ/L by `stationary` on periodic hypercubic lattices (from averaged S(0) and
  S(k_min), with jackknife errors); and the two-time autocorrelation C(t, t_w)
  and overlap (observables `autocorrelation`, `overlap` with `--tw t1,t2,...`).
  `--correlation` writes the G(r) curves: per recording time (`run`),
  ensemble-centred (`ensemble` time series, below) or averaged over samples
  (`stationary`).
- **Ensemble-centred G(r) and length** (`ensemble` time series: the `length`
  columns and the `--correlation` curves). Centring each configuration on its
  own shares subtracts its own m² (±1 spins), which is far from 0 once domains
  are a sizable fraction of the system, so a per-configuration G(r) and its
  length are biased low. Ensemble time series instead average the pair
  agreement P_same(r) and the shares p_k over the replicas first,
  G(r) = (⟨P_same(r)⟩ − Σ_k ⟨p_k⟩²) / (1 − Σ_k ⟨p_k⟩²) (for ±1 spins
  ⟨s_i s_{i+r}⟩ − ⟨m⟩², normalised), with G = 1 when the whole ensemble is in
  consensus on one label; continuous opinions use the Pearson correlation about
  the ensemble mean M: its denominator, the variance about M, includes the
  between-replica spread of the replicas' mean opinions m_c, and so does its
  numerator (through d = m_c − M), so G(r) tends to spread / variance, not 0, at
  large r when the replicas' means differ. The length is where this G first
  drops to ½. Caveats: (i) an absorbed replica enters with P_same(r) = 1 at
  every r; once a sizeable fraction of the ensemble is absorbed (e.g. at
  different labels), G develops a plateau and `length_mean` heads to r_max, so
  for coarsening use `length_mean_running`, centred on the running replicas'
  own shares; (ii)
  Σ_k ⟨p_k⟩² from R replicas is biased up by about Σ_k Var(p_k)/R (for ±1
  spins G is low by about Var(m)/R): negligible for R ~ 200, not for R ~ 5.
  Errors (`length_err`, `G_err`) are a delete-a-group jackknife over replica
  groups: replica i (its global index, `--first-replica` included) is in group
  i mod 20, so an ensemble of fewer than 20 replicas has one group per
  replica, and the blocks of a split run fill the same groups as the whole run.
  The delete-a-group formula assumes equal groups: use R a multiple of 20, or
  R ≫ 20 (otherwise some groups hold one replica more than others and the error
  is approximate).
  Where there is a single configuration -- the `run` task and the final
  per-replica values (`prefix_replicas.csv`, the end-of-run summary,
  `prefix_trajectories.csv`) -- `length` stays per-configuration, with that
  bias.
- **Pair sums** (`prefix_pairs.csv`, `prefix_point<i>_pairs.csv` in sweeps):
  written by an `ensemble` time series with `length` among the observables or
  with `--correlation`, so that `odspy merge` can rebuild the ensemble-centred
  estimates of a split run: the blocks' rows with the same time, group, stat
  and index add up, except the continuous `pivot`, `dmean`, `dmean_sq` and
  `dmean_edge`, which are first re-referenced to a common pivot
  (`EnsembleSums::operator+=` in `Correlations.hpp`). An accumulator with
  count 0 (a `sum_running` column with no running replica) contributes
  nothing: its 0 fields, `pivot` included, are placeholders, not a reference
  to re-reference from. The merged estimates equal those of the unsplit run up
  to floating-point summation order (bit for bit only in special cases, e.g.
  discrete groups whose replicas all come from one block). Columns
  `time,group,stat,index,sum,sum_running`: for every recording time
  (ascending), every non-empty replica group (ascending, 0..19), the fields of
  the group's sums over all its replicas (`sum`) and over those still running
  at that time (`sum_running`; 0 for a field the running sums lack). Rows of a
  group, in this order (`index` = r for per-distance fields, r = 0..r_max with
  r_max = half the shortest side; the opinion label for shares; 0 otherwise):
  `count` (the number of replicas; of running replicas); discrete opinions: `same` r (sum of
  P_same(r)), `share` label (sum of the shares; labels ascending, those held in
  some replica of the group); continuous opinions, with m_c a configuration's
  mean opinion and sums over the group's replicas: `pivot` (the reference of
  the deviation sums: the mean opinion of the group's first replica, or first
  running replica for `sum_running`, which is 0 when none is running),
  `dmean` (Σ (m_c − pivot)), `dmean_sq` (Σ (m_c − pivot)²), `var` (Σ of the
  configurations' variances about m_c), `cov` r (Σ of the pair mean of
  (x_i − m_c)(x_j − m_c) at distance r; r = 0 is `var`), `edge` r (Σ of the
  pair mean of (x_i − m_c) + (x_j − m_c); 0 except with open boundaries),
  `dmean_edge` r (Σ (m_c − pivot) edge_c(r)). Values are written exactly
  (shortest round-trip form). Memory: the driver keeps every replica's pair
  statistics for every recording time until the run ends, R × K × (r_max + 1)
  doubles for R replicas and K times (×2 for continuous opinions), e.g.
  ~16 MB for 200 replicas × 40 times on a 512² lattice.
- **Domains and freezing** (`Domains.hpp`, discrete opinions, any graph): a
  domain is a maximal group of same-opinion nodes connected through
  same-opinion edges, found by union-find in O(N·degree) at each reading.
  Observables `domains` (number of domains / N), `largest_domain` (its share
  of the nodes), `mean_domain` (N / domains) and `weighted_domain` (Σ s² / N,
  both in nodes). On a periodic lattice each domain also gets a wrap count, the
  number of independent directions it winds around the torus (droplet 0,
  stripe 1, the sea around droplets or consensus D); `stripes` is 1 when some
  domain wraps in some but not all directions (diagonal stripes included,
  droplets in a sea excluded). An `ensemble` with a CSV prefix and a domain
  observable writes `prefix_domains.csv`: one row per domain of each final
  state (`replica,size`, plus `wraps` on periodic lattices), largest first.

  Majority rule recognises **frozen** states exactly: no unfrozen node can
  change (random ties: every node's opinion is the unique plurality of its
  neighbours; `--tie keep`: it is among the tied leaders). The check runs only
  after a sweep without changes, so a frozen run stops exactly one sweep (or N
  updates with `--time-unit updates`) after its last flip and counts as
  absorbed. Its `freeze_time` (in `prefix_replicas.csv`, with
  `mean_freeze_time`/`sd_freeze_time` in the summary; majority only) is the
  time of the last flip, while `stop_time` is when the run stopped. The
  frozen-stripe probability is the fraction of replicas with `absorbed = 1`
  **and** `stripes = 1`: with random ties, diagonal stripes have `stripes = 1`
  but never freeze, so the mean of `stripes` alone can be slightly higher.

  ```
  odsp --model majority --dims 64x64 --task ensemble --replicas 500 --steps 200000 --observables stripes,domains,largest_domain --csv mr
  ```
- **Active-link density** `rho`: fraction of edges joining disagreeing nodes.
  It tracks coarsening (for the voter model `m` is conserved on average while
  `rho` decays) and `rho = 0` exactly at consensus.
- **Stationary statistics** (`Model::sample_stationary`): time averages of
  `m`, `|m|`, `m^2`, `m^4`, the susceptibilities N(⟨m²⟩−⟨m⟩²) and
  N(⟨m²⟩−⟨|m|⟩²), and the Binder cumulant, each with a block-jackknife error,
  plus the integrated autocorrelation times of `m` and `|m|`. The errors are
  reliable when the autocorrelation time is much shorter than a jackknife
  block (n_samples / 20 samples by default). An overload takes any observable,
  e.g. `model.sample_stationary([](const Model<int>& m) { return m.largest_opinion_fraction(); }, burn_in, n)`.
- **Ensemble statistics** (`Ensemble::run`; an optional last argument
  measures any quantity on each replica's final state, e.g. the number of
  opinion clusters): consensus-time distribution,
  fixation probability of each opinion (`fixation_probability(op)`;
  `exit_prob_up` is that of +1), mean number of surviving opinions, moments of
  the final `m`, and censoring-aware summaries. For models that can leave
  consensus (noisy voter, Ising/Potts at T > 0, q-voter with p > 0, majority
  vote with noise), consensus times are *first-passage* times, every replica
  runs to the cap, and no fixation is reported (`Result::first_passage`); the
  driver's `prefix_replicas.csv` then has a `consensus_time` column (the first
  passage, `nan` if never reached) next to `stop_time` (the cap).
  Summaries:
  survival curve `survival(t)`, median consensus time, and a lower bound on the
  mean. The plain mean consensus time only covers runs that finished within the
  cap, so it is biased low whenever `survival_fraction > 0`.

All observables are updated incrementally on every state change, so reading
them is O(1). `Model::advance` takes an optional observer callback for
recording time series.

## Extending

**A new model** derives from `Model<T>` and implements one method,
`_single_update()`, which picks a node (`random_node()`, `random_neighbour(i)`),
reads the graph through `graph()` and changes a state **only** through
`_apply(node, value)`, which keeps the observables consistent. See
`VoterModel.hpp`. Override `consensus_is_absorbing()` if the model can leave
consensus. Zealots work automatically through `_apply`; a model that caches
per-node data must also override `_on_frozen_changed()` (see
`RejectionFreeVoterModel.hpp`). Other helpers: `random_directed_edge()` for a
uniform random edge, `neighbour_spin_sum(i)` for the local field of ±1 spins.
Models whose consensus or end state needs a different definition (e.g.
continuous opinions) override `is_consensus_reached()` and
`is_absorbing_state()`; see `BoundedConfidenceModel.hpp`.

**A new topology** derives from `BaseGraph<T>` and implements `size()`,
`neighbours(node)` (return `NeighbourView(list)` over stored ids),
`get_state`, `set_state` and `states()`. If the graph can count neighbour
states faster than by scanning, override `count_neighbours_in_state` and
`neighbour_state_counts` as well (see `CompleteGraph.hpp`). The active-link
bookkeeping assumes an undirected graph without self-loops or repeated
neighbours.

## Analysis and figures (odspy)

`python/odspy` turns the CSV files of `odsp --csv PREFIX` into figures and
evaluations (fits, Binder crossings, data collapse). It needs Python 3.10+ with
numpy, scipy and matplotlib (no pandas):

    python3 -m venv python/.venv && python/.venv/bin/pip install -e 'python[dev]'
    python/.venv/bin/pytest python/tests -q     # tests (they run bin/odsp: `make` first)

Every command prints a text report (files read, figures written, the numbers,
every warning under `Warnings:`), saves it into `--out DIR` (default: the
prefix's folder) under a name of its own, so the commands do not overwrite each
other's reports: `<prefix>_report.txt` (plot), `<prefix>_fit_<y>_report.txt`,
`<prefix>_crossings_<column>_report.txt`, `<prefix>_collapse_<column>_report.txt`;
figures go to the same folder as PDF and PNG. Malformed input gives
`odspy: error: <message>` on stderr and exit status 2; an evaluation flagged poor
is reported, not an error (exit 0); a figure that cannot be drawn is skipped and
named under `Warnings:`; any other failure is a bug, reported as
`odspy: internal error: ...` with exit status 3. A prefix with no outputs gets
the closest prefixes in its folder as suggestions; a prefix named like a command
(`fit`, `plot`, ...) is written `./fit`. Files from `--first-replica` runs
(replica labels starting at k) are read as they are.

    # every standard figure that applies ("plot" is implied); a single ensemble
    # or stationary run also gets the driver's summary recomputed from its files
    odsp --model voter --dims 16x16 --task ensemble --log-times 5 --replicas 24 \
         --observables rho,length --save-trajectories true --csv out/ens
    python/.venv/bin/odspy out/ens

    # Binder crossings between consecutive system sizes
    odsp --model ising --task stationary --sweep dims=8x8,12x12,16x16 \
         --sweep2 temperature=2.1:2.4:0.05 --replicas 4 --samples 200 --csv out/st
    python/.venv/bin/odspy crossings out/st --column binder --boot 2000

    # fits: a time series against time (bootstrap over replicas; for `length`, the
    # jackknife over the replica groups of out/ens_pairs.csv) ...
    python/.venv/bin/odspy fit out/ens --x time --y length --range 2:40 --model power
    # ... or the mean consensus time against system size (several runs or one dims sweep)
    odsp --model voter --task ensemble --sweep dims=6x6,8x8,12x12,16x16 --replicas 50 --csv out/es
    python/.venv/bin/odspy fit out/es --y mean_consensus_time --censored median

    # data collapse, with the given parameters or searching from them
    python/.venv/bin/odspy collapse out/st --column binder --xc 2.269 --nu 1 --a 0
    python/.venv/bin/odspy collapse out/st --column binder --xc 2.269 --nu 1 --search --fix-a

Merging (`odspy merge OUT IN [IN ...]`): a large ensemble can be split across
cluster jobs, each running one replica block (`--first-replica k --replicas R`)
and/or one sweep point (`--sweep-point i`). `odspy merge` joins their outputs
into the prefix `OUT`, which every other command then reads as if it came from
one run: per-replica files are concatenated in replica order, ensemble time
series and fixation counts recombined exactly from the blocks, sweep rows
recomputed from the merged replicas files (the point files are kept as
`OUT_point<i>_*`, the sweep table in point order). The ensemble-centred
`length_mean`, `length_err`, `length_mean_running` and G(r) curves cannot be
averaged from the blocks: the blocks' pair sums (`_pairs.csv`, see "Pair
sums") are added per time and replica group and written as `OUT_pairs.csv`,
and those columns and curves are recomputed from them with the driver's
estimator and group jackknife (`odspy.pairs`); the result equals the unsplit
run up to floating-point summation order. It refuses, naming the
inputs, configurations that differ (apart from `csv`, `threads`,
`first-replica`, `sweep-point`, `replicas`), different ODSP versions or
commits, replica ranges with a gap or an overlap, a sweep with a missing or
duplicated point, and replica blocks of an ensemble time series with `length`
columns (or G(r) curves) when a block lacks its pairs file (outputs of an older
driver: rerun those blocks with the current driver). A single block without a
pairs file (an older whole run, or a sweep point run whole) has nothing to add
up: its time series and G(r) rows are kept as written. Files of an earlier
merge into the same `OUT` that the new one does not write are removed. The report is saved as `OUT_merge_report.txt`.

    python/.venv/bin/odspy merge out/all out/job0 out/job1 out/job2

Options: `plot [--per-point]`; `crossings --column --size auto|L|N --boot`;
`fit --x --y --range lo:hi --model power|power+c|log|line --unweighted --censored
exclude|median --size --boot --curve`; `collapse --column --xc --nu --a --search
--fix-a --starts --size --boot`. Size is the lattice side `L` (square or cubic
dims) or the node count `N`, as the files say (`--size` overrides).

The suite never looks more certain than the data is:

- error bars say what they are (caption and legend: standard error, jackknife
  over blocks or chains, binomial); a fraction at 0 or 1, where the binomial
  error √(p(1−p)/R) is 0, is printed without ± and drawn with its 95% Wilson
  interval; where the driver's files cannot give a number the report says "not
  recoverable from the files: ...";
- runs that froze without consensus never reach it: the survival curve of the
  replicas figure levels off at their fraction (only runs that hit the cap are
  censored), and the lower bound on the mean consensus time counts every
  unfinished run at the cap, as the driver does;
- for a model that can leave consensus (noisy voter, Ising/Potts at T > 0,
  q-voter with p > 0, majority vote with noise: replicas reached consensus and
  none was ever absorbed; a bounded-confidence run that reached consensus in its
  last sweep, before being marked absorbed, does not count) stop_time is the
  cap and the first-passage time is in the `consensus_time` column: the summary,
  the histogram, the survival curve and `fit --censored median` use it, and
  everything is labelled first-passage time (consensus_fraction means reached
  at least once). Files from drivers without that column get "first-passage
  times: not recoverable from the files", the histogram and survival curve are
  skipped with a warning and `--censored median` is refused; `fit --censored
  exclude` always uses the driver's sweep means;
- a mean consensus time with `consensus_fraction < 1` is a censored mean, biased
  low: `fit` excludes the point and names it (`--censored median` uses the
  driver's median instead, which needs the per-point replicas files);
- a fit to an ensemble time series has correlated points, so a plain chi^2 means
  nothing. With `--save-trajectories true` the errors come from a bootstrap over
  whole replicas and the goodness of fit from the replica covariance (Hotelling's
  T², whose expectation E[T²] is shown; when T² exceeds it the errors are scaled
  by sqrt(T²/E[T²])); without `prefix_trajectories.csv` the fit is labelled
  "errors not trustworthy" and no p-value is given. The trajectories are used only
  when their means reproduce the time series' `<obs>_mean` (to rounding); otherwise
  `fit` warns and falls back to the plain fit. The ensemble-centred `length` is not
  the mean of the replicas' own lengths (those are in the trajectories file): its fit
  takes the `length_mean` points, and the errors of the parameters (and of the points)
  come from a delete-a-group jackknife over the replica groups of `prefix_pairs.csv`
  (each leave-one-group-out curve rebuilt from the pair sums and refitted; goodness of
  fit with the jackknife covariance when the groups with finite values number at least
  2K; its p is approximate, the length being a nonlinear estimator). An older output
  without a pairs file keeps the bootstrap, labelled as the per-configuration estimator
  (biased low); with neither a pairs file nor trajectories the label says that an older
  and a current output cannot be told apart. Fits to G(r) and to a single
  run's time series are labelled the same way (their points share configurations).
  A correlation file with one G(r) curve per time (or sweep) is never fitted as
  one pooled set: `fit` takes the last curve and says so, `--curve VALUE` picks
  another;
- a fit with p below 0.01 is marked "poor fit"; a collapse with S above 3, too
  little overlap between sizes, a search that stopped at its overlap limit, or a
  searched x_c outside the measured x range (an extrapolation), or a searched
  optimum held by the grid (x_c on a measured x value, within 1e-4 of the x span,
  with more than 2 pairs of scaled points of different sizes coinciding, |ΔX| < 1e-6
  of the X span: L^(1/nu) commensurate, S jumps there and describes the grid; try
  another start) is
  marked "POOR COLLAPSE" and its parameter errors are withheld (also when the
  bootstrap spread is degenerate, or when more than 20% of the bootstrap
  re-minimisations fail, ending pinned on the grid counting as a failure);
  `--search` minimises from a grid of up to 15 starts around `--xc`/`--nu` (x_c
  moved by up to ±5% of the x range, nu scaled by 0.8 to 1.25; `--starts 1` is
  the given values alone) and keeps the best result that passes these checks;
  the overlap-limit check looks within the optimum's own basin (1% of the x
  range in x_c and in nu), and a collapse whose S rests on fewer than 60% of the
  points is poor (barely overlapping curves can be made to agree in many ways;
  the search itself needs 50%); a result next to a flagged optimum counts as
  flagged; when the lowest S found is a flagged optimum the collapse is marked
  poor and its errors are withheld (the reported minimum is only the best of
  the rest); flagged optima with a comparable S are named ("set aside"), how
  many starts ended flagged is reported, and a comparable minimum elsewhere (S
  within 20%, farther than 2 errors) is named in a "start-dependent" warning;
- a fit refused for too few points names the points it excluded and why;
- a crossing outside the sampled range is "no crossing in range", never
  extrapolated; curves that cross several times are reported as one pair with
  several crossings, not as independent measurements, and crossings of adjacent
  pairs are noted as correlated (they share a curve);
- stationary sweeps carry the driver's checks, one line per kind naming the
  points: jackknife blocks not much longer than the autocorrelation time of |x|
  (every error may be underestimated; one-chain points only, since with several
  chains the errors are leave-one-chain-out and do not depend on the block
  length), x changing sign only rarely (with one chain, blocks shorter than 10
  tau(x): only the plain mean's error is unreliable; with several, chains
  shorter than 50 tau(x) where tau(x) > 2 tau(|x|): chains started alike are
  biased the same way, so the plain mean and N var(x) and their errors may be
  biased; |mean|, abs_susceptibility and Binder are fine either way; tau(x) is
  estimated within each chain, so chains that never flip at all show tau(x) ~
  tau(|x|) and escape that rule), a chain with fewer than 2 sign changes (the
  driver's `sign_changes` column, the total over the chains, and
  `sign_changes_min`, the fewest in any one chain, both NaN when x is not
  sign-symmetric by the model; the plain mean and N var(x), and their
  errors, are unreliable; |mean|, abs_susceptibility and Binder are fine; no
  note where the columns are NaN or absent, e.g. older files)
  and chains that disagree far beyond their own errors (not equilibrated).

Library entry points (`import odspy`): `find_outputs`, `read_table`, `families`,
`fit`, `fit_timeseries`, `find_crossings`, `collapse`, `search_collapse`,
`figures_for` (or `iter_figures`, which yields the figures one at a time so they
can be saved and closed as they come), `save`, `plot_fit`, `plot_crossings`, `plot_collapse`,
`summarise_replicas`, `summarise_samples`, `consensus_time_vs_size`, `is_first_passage`,
`peak_vs_size`, `slope_at_crossing_vs_size`, `log_growth_vs_size`,
`coarsening_fit`. Each returns plain dataclasses (`FitResult`, `Crossing`,
`CollapseResult`, ...) whose `warnings` you should read.

## Tests

`make test` runs the driver's tests (option parsing, every model and graph
built from options, error reporting, end-to-end runs, exact config replay) and
unit tests (lattice geometry, neighbourhood queries, input
validation, CSV output, incremental bookkeeping against full recounts,
statistics helpers) and statistical tests against exact results:

- voter model on a complete graph: exit probability equals the initial
  up-fraction; mean consensus time matches the exact birth-death-chain value
  (for both the plain and the rejection-free algorithm);
- voter update schemes on a star graph: exit probabilities 1/2, 1/(n+1) and
  1/(1+n²) for node, link and reverse update; on a Barabasi-Albert network
  with the hubs up, P(+1) = (1 + ω₀)/2 for node update and (1 + m₀)/2 for link
  update;
- network generators: edge counts, degree sequences (exact for random-regular,
  the k⁻³ tail for Barabasi-Albert), the ring limit of Watts-Strogatz,
  reproducibility; edge-list parsing of messy input and round trips;
- voter active-link plateau on a random-regular graph against the pair
  approximation (an approximation, accurate to < 1% there);
- rejection-free vs plain voter on a lattice; noisy voter at full noise
  (independent spins); jackknife and autocorrelation estimates on series with
  known answers;
- zealots: frozen nodes never change in any model, and the voter model with
  zealots on a complete graph has the exact Beta-Binomial stationary mean and
  variance (plain and rejection-free algorithms);
- q-voter (q = 1) and nonlinear voter (α = 1) reproduce the voter model's exact
  consensus time; q-voter stationary magnetization against mean field for
  independence and anticonformity; majority vote against |m| = 1 − 2·noise;
- Ising: exact enumeration of the 3×3 lattice (energy and |m|, both
  dynamics), Onsager's magnetization at T = 2, Curie–Weiss self-consistency;
- many opinions: opinion counts against recounts in every model; voter
  fixation probability = initial share with 3 opinions; mean consensus time
  (N−1)² from N distinct opinions on a complete graph (coalescing random walk
  duality), for both voter algorithms; multinomial stationary state of the
  noisy voter at full noise; Potts exact enumeration on 3×3 (q = 3, both
  dynamics), q = 2 Potts = Ising at half coupling (Onsager), q = 3 transition;
- continuous opinions: Deffuant conserves the mean opinion and never leaves
  the initial range; ε above the range gives consensus at the initial mean;
  strict (Deffuant) and inclusive (Hegselmann-Krause) confidence bounds;
  Hegselmann-Krause reaches the mean in one round when everyone is in range and
  preserves the order of opinions on a complete graph; the O(N log N) complete-
  graph paths give the same results as the general code; converged states are
  frozen on sparse graphs; ~1/(2ε) clusters.

Statistical tests use fixed seeds and tolerances of about 4 standard errors.

## Validation campaign

`validation/` runs every model against published theory, at production scale on
a SLURM cluster or at small scale on one machine, and writes one table row and
one figure per check (`validation/README.md` has the details).

What it checks (44 rows):

- **Voter**: exact consensus time and exit probability on the complete graph;
  consensus-time scaling on 1D, 2D and 3D tori (with the exact torus meeting
  time) and Barabási–Albert networks; the active-link density ρ(t) in 2D.
  The rejection-free voter against the plain one (same statistics, independent seeds).
- **Noisy, nonlinear and q-voter** on the complete graph against their exact
  birth–death chains; the q-voter p_c from Binder crossings against mean field.
- **2D Ising, 3-state Potts and the majority-vote model**: finite-size scaling
  from Binder crossings, slopes, susceptibilities and order parameters (T_c,
  U*, 1/ν, γ/ν, β/ν, a data collapse for Ising); Onsager's energy and
  magnetization; the majority vote's q_c (Yu 2017) and Ising-class exponents.
- **Majority rule at T = 0**: the frozen-stripe probability (Barros, Krapivsky
  & Redner) and coarsening ℓ ∼ t^½. **Sznajd**: the exact exit probability on
  the complete graph and the sharpening of the step on the square lattice.
- **Deffuant and Hegselmann–Krause** on the complete graph: consensus
  thresholds and cluster counts (Ben-Naim, Krapivsky & Redner; Fortunato;
  Blondel, Hendrickx & Tsitsiklis).

Each row gives the measured value with its error, the prediction with its
source (`validation/theory.py`, `CITATIONS`), σ, the degrees of freedom of the
error and the Student-t p-value; rows with p < 0.0027 (the Gaussian 3σ level)
are flagged. A row built on a χ² fit is tested twice (ruling R16b): its
parameter with the unscaled fit error, and its goodness of fit (fit p, from
F(ν, d)); either failing flags it. Inequalities with no predicted value are
listed apart; a fit behind one of them takes the stricter misfit-scaled error
and its fit p is shown without flagging the row (ruling R16c).

```
make -j10 bin/odsp
python/.venv/bin/python -m validation.campaign run --scale small --threads 10   # ~45 min at 10 threads
```

On the cluster (`validation/README.md`, "On a SLURM cluster", has every step):

1. commit, make a clean checkout of that commit on the cluster and build there; check that
   `bin/odsp --version` shows no `-dirty`, and never rebuild until `campaign merge` is done
   (merge refuses outputs of mixed versions or commits, so a rebuild leaves partly finished
   split runs unmergeable; `campaign slurm` warns about a dirty or broken driver);
2. write the arrays and test them: `bash -n` every `array_*.sbatch`, submit one with
   `--array=1-2` and check its two jobs' `.done` markers, then submit every script (they
   reach ~2 MB: check the site's SLURM `max_script_size`);
3. merge and analyse.

```
cp validation/slurm.conf.example validation/slurm.conf                         # edit for the cluster
python/.venv/bin/python -m validation.campaign slurm --scale full               # then test, sbatch each array
python/.venv/bin/python -m validation.campaign merge --scale full
python/.venv/bin/python -m validation.campaign analyse --scale full
```

The full scale is about 3850 CPU-h by the models' estimates;
`campaign list --scale full` prints them per run. Results go to
`validation/results/<scale>/` (not tracked by git): `summary.md` and
`summary.csv`, one figure per check in `figures/`, and `log.txt`.
`campaign timing` measures single-thread throughput on an idle machine;
`campaign table --scale full` writes the paper's LaTeX tables to `validation/results/full/paper/`.
`pytest validation/tests -q` runs the whole pipeline at smoke scale in about
two minutes (about 1 min 45 s measured on a 12-core VM, in two pieces of 85 s and 19 s).

## Benchmarks

`benchmarks/` reproduces published results at research-scale sizes, beyond
what the test suite can afford. It takes about an hour at 10 threads.

```
benchmarks/run_benchmarks.sh               # all jobs, at most 10 threads (THREADS=n to change)
benchmarks/run_benchmarks.sh 'ising|potts' # only the jobs whose name matches
python/.venv/bin/python benchmarks/analyse.py   # compare with the known values: PASS/FAIL per check
```

Jobs run one at a time with fixed seeds. Results, the driver's output and wall
times go to `benchmarks/results/` (not tracked by git). `analyse.py` needs
the `odspy` package (install it as the "Analysis and figures (odspy)" section
describes, then run it with `python/.venv/bin/python`), skips benchmarks that
have no results, and exits with status 1 if a check fails. It also prints
`info:` lines with the suite's statistics (bootstrap errors of the crossings,
time-series exponents with their trust label); they never change a verdict. Exact results must agree within 3
standard errors; asymptotic ones also allow for the finite-size corrections
expected at these sizes.

What is checked:

- **Voter consensus time.**
  - Complete graph: the mean and sd against the exact birth–death chain.
  - Random 4-regular graph: T/N → ln2·(k−1)/(k−2).
  - 2D torus: T/(N ln N) → ln2/π.
  - 3D torus: T/N → ln2/(1 − P_return).
  - Plain and rejection-free voter agree.
- **2D Ising.**
  - Binder and ξ/L crossings at T_c.
  - U* = 0.6107 and ξ/L* = 0.9050 at L = 16…128.
  - The exact ln L growth of the specific heat.
  - e(T_c) → −√2 as 1/L.
- **3-state Potts.** Crossings at T_c = 1/ln(1+√3); e(T_c) → −(1 + 1/√3) as
  L^−4/5.
- **Majority-vote model.** q_c = 0.075, with Ising-class U at q_c.
- **q-voter with independence, complete graph.**
  - p_c = (q−1)/(q−1+2^(q−1)) for q = 3, 4.
  - The mean-field Binder value 0.2705 at p_c.
  - The mean-field |m| in the ordered phase.
- **Majority rule freezing.** On a periodic 32² lattice with random ties
  (zero-temperature Glauber), the fraction of runs frozen in stripes. Its
  L → ∞ limit is the exact 0.3388 (Barros, Krapivsky & Redner, PRE 80,
  040101, 2009), approached slowly from above; the check uses ≈ 0.37 at
  L = 32, read off Fig. 3 of Olejarz, Krapivsky & Redner (PRL 109, 195702,
  2012).
- **Deffuant.** ⌊1/(2ε)⌋ major clusters; complete consensus above ε = ½.
- **Hegselmann–Krause.** The consensus threshold ε ≈ 0.2 on the complete graph.
- **Coarsening.**
  - Ising quench: L ∼ t^½, excess broken bonds ∼ t^−½, and the ageing
    collapse of C(t, t_w).
  - 2D voter: interface density ρ(t) ≈ π/(2 ln t + ln 256).
- **Single-thread speed** of the lattice models at 64² and 1000² (information
  only).

## License

GPL-3.0 — see `LICENSE`.
