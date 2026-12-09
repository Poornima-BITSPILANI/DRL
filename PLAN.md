# DRL Lab Assignment 1 — Team Execution Plan

Multi-Armed Bandit (Fraud Investigation) + Dynamic Programming (Inventory MDP) · Prayogshala · 12 marks

## 1. Goal and deliverables

Complete both parts with equal contribution from all five members, so the team submits two PDFs that are correct, reproducible, original and well explained.

| Deliverable | Content | Marks |
|---|---|---|
| `Team # – MAB.pdf` | Formulation, commented code, implementation details, sample iteration outputs, convergence plots, results table, comparative analysis, Prayogshala screenshots | 6 |
| `Team # – DP.pdf` | MDP formulation, environment + 3 hand-worked checks, VI and PI results, heatmaps, 100-trajectory simulation, comparison table, discussion answers, screenshots | 6 |
| Two `.ipynb` notebooks | One per part, run end-to-end in one Prayogshala VM; first cell prints execution timestamp and VM ID | — |

Grading criteria: **correctness, originality, modularity, reproducibility, visualization and interpretation**. Plagiarised submissions are not evaluated at all.

## 2. Team ownership (≈2.4 marks each)

| Member | Owns (tasks) | Marks | Shared duty |
|---|---|---|---|
| Divya H A | MAB Task 1 (dataset prep, arms, `CardFraud` env) + MAB Task 2 (Random, Greedy) | 2 | Builds the shared MAB experiment runner (multi-seed loop, reward/regret arrays) used by all MAB policies |
| Gujar Harshada | MAB Task 3 (ε-Greedy, ε = 0.01/0.05/0.10) + MAB Task 4 (UCB, c = 2 and one other c) | 3 | Policies share one base class, so effort ≈ 2.5 marks |
| Poornima T | MAB Task 5 (plots, table, discussion) + DP Task 4 (comparison table, 6 discussion questions, 5× penalty rerun) | 2 | Integrator: config cell, final notebook runs, PDF assembly, submission checklist |
| Prabhu S | DP Task 1 (data aggregation, missing values, product selection, Δ/C/Xmax config, env, `model()`, 3 hand-worked examples) + DP Task 2A (Value Iteration) | 2.5 | Publishes DP env stub on Day 1 |
| Pushpender | DP Task 2B (Policy Iteration) + DP Task 3 (heatmaps, 100-trajectory simulation with common demand) | 2.5 | Owns the shared demand-trajectory generator |

**Rule:** every owner writes the formulation, code comments and interpretation text for their own tasks. The integrator formats and checks; she does not rewrite other sections. Swaps are fine if agreed on Day 1.

## 3. Day 1 agreements (30-minute kickoff)

These decisions let everyone work individually without merge problems.

### 3.1 Shared configuration cell (top of both notebooks)

```python
import random, numpy as np, datetime, socket, platform, uuid
G = ...                                   # our group number (fill on Day 1)
random.seed(G); np.random.seed(G)
SEEDS = [G + k for k in range(5)]         # >= 5 independent runs (MAB)
T_ROUNDS = 50_000                         # MAB rounds incl. initialisation
L = (G % 3) + 3                           # MAB amount clusters
N_PRODUCTS = (G % 3) + 2                  # DP products
THETA = 1e-3; GAMMA = 1.0; DELTA = 10     # DP
print("Execution timestamp:", datetime.datetime.now().isoformat())
print("VM ID:", socket.gethostname())     # replace with the Prayogshala VM ID shown in the lab
```

### 3.2 MAB interfaces (Divya publishes, Harshada and Poornima code against them)

```python
class CardFraud:
    def __init__(self, df, valid_arms, seed): ...
    def reset(self): ...                  # fresh RNG for this run
    def step(self, arm) -> int: ...       # 1 = fraud, 0 = legit (sample with replacement)
    mu: dict                              # hidden true mu_k, used only by evaluation

class Policy:                             # base class, Q and N start at 0 every run
    def select(self, t) -> int: ...       # random tie-breaking
    def update(self, arm, r): ...         # Q += (r - Q) / N, N includes current pull

def run(policy_factory, env, seeds, T) -> dict:
    # returns rewards[seed][T], arms[seed][T], cum_reward, cum_pseudo_regret
```

### 3.3 DP interfaces (Prabhu publishes, Pushpender and Poornima code against them)

```python
class InventoryEnv:                       # one instance per product
    def __init__(self, cfg): ...          # C, Xmax, a0, DELTA, d[1..12], c[1..12]
    def reset(self) -> tuple: ...         # (1, a0)
    def step(self, x) -> (state, reward, done, info)
    def get_valid_actions(self, state) -> list   # 0..min(Xmax, C-a) step DELTA
    def model(self, state, x) -> list[(prob, next_state, reward)]

def value_iteration(env) -> (V, pi, stats)   # stats: sweeps, final_delta, runtime
def policy_iteration(env) -> (V, pi, stats)  # stats: improvements, eval_sweeps, runtime
def simulate(env, pi, demand_paths) -> dict  # same demand_paths for VI and PI
```

### 3.4 Working rules

- One shared notebook per part in this Git repo. Each member edits only their own clearly headed section.
- Variable and function names exactly as in the interfaces above; arrays shaped `[seed, round]`.
- Every function has a docstring and inline comments; every plot has a title, axis labels and legend.
- Do not share code with other groups; write explanations in your own words.

## 4. Timeline (10 working days — shift dates to match the deadline)

| Day | Divya | Harshada | Poornima | Prabhu | Pushpender |
|---|---|---|---|---|---|
| 1 | Kickoff. Load data, drop PII, publish env stub | Kickoff. Policy base class on toy env | Kickoff. Config cell, notebook skeletons, report templates | Kickoff. Load data, publish DP env stub | Kickoff. PI skeleton on toy env |
| 2–3 | Clusters, arms, µk table, full env, runner | ε-Greedy (3 values) | MAB T5 plotting / table code on dummy runner output | Aggregation, missing-value fill, product selection, config, `model()` | PI evaluation + improvement; demand-path generator |
| 4 | Random + Greedy, 5 seeds | UCB c = 2 and second c | Review MAB env (with Prabhu) | 3 hand-worked checks; start VI | Heatmap code |
| 4 | **Check-in: all algorithms running on the real environments — 20-minute call** |||||
| 5–6 | Write T1/T2 text: bandit vs MDP, Random vs Greedy | Write T3/T4 analysis: effect of ε, effect of c | Final MAB plots + results table + T5 discussion | VI complete; report sweeps, Δ, runtime, V\*, π\* | 100-trajectory simulation for VI and PI |
| 7–8 | Cross-review DP env | Cross-review PI + simulation | DP T4 table, 5× penalty rerun, 6 questions | Write DP T1/T2A text | Write DP T2B/T3 text, ordering patterns |
| 9 | **Integration day: final end-to-end run of both notebooks in one Prayogshala VM; everyone screenshots their section** |||||
| 10 | **Assemble PDFs, final proof-read by all, submit (Poornima)** |||||

## 5. Part 1 — Multi-Armed Bandit: task checklists

### MAB Task 1 · Dataset and environment (1 mark) — Divya
- [x] Keep only `amt`, `category`, `is_fraud`; drop names, card numbers, addresses, DOB etc. and state this in the report.
- [x] Discretise `amt` into L clusters (quantile-based recommended — no empty clusters); report the cluster ranges.
- [x] Encode clusters and categories from 0; `arm_index = cluster × M + category`; drop empty arms; report valid arm count (≤ L × M).
- [x] Build processed table with columns `transaction_amount`, `amount_cluster`, `merchant_category`, `fraud_label`, `arm_index`.
- [x] Display G, L, M, valid arm count, first 10 rows, per-arm transaction counts and µk.
- [x] Implement `CardFraud.reset()` / `step()`: uniform sampling with replacement from the chosen arm, reward = fraud label.
- [x] Explain why it is a bandit, not an MDP: no state, actions do not change future situations, rewards are i.i.d. per arm.

### MAB Task 2 · Random and Greedy (1 mark) — Divya
- [x] Random: uniform over valid arms.
- [x] Greedy: pull every valid arm once, then argmax Q with random tie-breaking.
- [x] 50,000 rounds including initialisation, 5 seeds; report cumulative reward and pseudo-regret.
- [x] Explain why Greedy locks on to an early lucky arm when fraud is rare (most first pulls return 0).

### MAB Task 3 · ε-Greedy (1.5 marks) — Harshada
- [x] Initial pull of each arm, then with prob. ε a random valid arm, else argmax Q (random ties).
- [x] ε ∈ {0.01, 0.05, 0.10}; 50,000 rounds, 5 seeds each.
- [x] Analyse ε: small ε → slow discovery but little waste; large ε → finds best arm fast but keeps paying ε × (µ\* − mean µ).

### MAB Task 4 · UCB (1.5 marks) — Harshada
- [x] `A_t = argmax [Q_t(k) + c·√(ln t / N_t(k))]` using counts/estimates before selection; initial pull of every arm.
- [x] c = 2 and one other value (suggest c = 0.5, since rewards are in [0, 1] and µ values are small).
- [x] Analyse c: larger c → more exploration and higher early regret; smaller c → behaves closer to Greedy.

### MAB Task 5 · Comparative analysis (1 mark) — Poornima
- [x] 7 configurations × ≥ 5 seeds (Random, Greedy, ε×3, UCB×2); record the seeds.
- [x] Pseudo-regret = Σ (µ\* − µ_{A_t}), where µ\* = max empirical fraud probability.
- [x] Plot mean cumulative reward vs rounds and mean cumulative regret vs rounds (all configs, one figure each; optional ± std shading).
- [x] Table: final mean reward, final mean regret, % pulls to optimal arm(s) — include all ties for µ\*.
- [x] Discuss: best strategy at finding high-risk segments, highest reward / lowest regret, role of exploration, why Greedy fails with rare rewards.
- [x] Conceptual non-stationarity: sample averages adapt slowly; constant step-size α, sliding-window or discounted UCB, and keeping ε > 0 help.

### MAB PDF structure
Cover (team #, members, G) → execution timestamp + VM ID screenshot → 1. Formulation → 2. Dataset prep (ranges, arm table) → 3. Environment → 4. Policies (code + parameters) → 5. Sample iteration outputs (e.g. first 20 rounds, every 10,000th) → 6. Plots → 7. Results table → 8. Discussion → 9. Reproducibility (seeds, parameters, library versions) → Appendix: full code.

## 6. Part 2 — Dynamic Programming: task checklists

### DP Task 1 · Inventory environment (1 mark) — Prabhu
- [x] Use Product, Quantity Ordered, Cost per Unit; aggregate demand by product × month; monthly average unit cost.
- [x] State the missing-value policy, e.g. missing demand = 0 (no orders that month); missing cost = product's mean cost across months (or nearest month).
- [x] Select n = (G mod 3) + 2 products with the group seed (`np.random.choice` on the sorted product list, without replacement).
- [x] Per product: C = 2 × max monthly demand; a0 = 50% of mean demand; Xmax = ceil(75% of mean); round C and Xmax down, a0 and d_i to nearest multiple of Δ; reduce Δ if a bound becomes 0. Report everything in a table.
- [x] Demand scenarios 0.8d / d / 1.2d with probs 0.2 / 0.6 / 0.2, rounded to Δ, merging identical outcomes.
- [x] Cost = c_i·x + 0.05c_i·I + 2c_i·U; R = −Cost; terminal V(13, a) = 0; γ = 1.
- [x] Implement `reset`, `step`, `get_valid_actions`, `model`. Verify ≥ 3 hand-worked examples, including the worked example from the brief (expected reward −8460).

### DP Task 2A · Value Iteration (1.5 marks) — Prabhu
- [x] V = 0; synchronous Bellman optimality sweeps over all non-terminal (i, a); feasible actions only.
- [x] Stop when max |ΔV| < θ = 10⁻³ (with finite horizon this happens after about 13 sweeps — explain why).
- [x] Extract greedy policy with a fixed tie-break (e.g. smallest order).
- [x] Report sweeps, final change, runtime, V\* and π\* tables per product.

### DP Task 2B · Policy Iteration (1.5 marks) — Pushpender
- [x] Initial feasible policy (e.g. order 0, or order up to nominal demand).
- [x] Iterative evaluation to θ = 10⁻³; greedy improvement with the same tie-break as VI; repeat until stable.
- [x] Report improvement iterations, total evaluation sweeps, runtime, V\* and π\*. Check that V\* equals the VI result.

### DP Task 3 · Visualisation and simulation (1 mark) — Pushpender
- [x] Heatmaps per product: optimal order (month × inventory) and optimal value (month × inventory).
- [x] Generate ≥ 100 twelve-month demand paths once (seeded) and reuse them for both VI and PI policies.
- [x] Report mean purchasing, holding, shortage, total cost, unmet demand, fulfilment % (N/A if demand = 0).
- [x] Explain patterns: order-up-to behaviour, less ordering at high inventory, no stocking up in month 12 (no salvage value), Xmax-forced shortages.

### DP Task 4 · Comparative analysis (1 mark) — Poornima
- [x] Fill the VI vs PI table: sweeps, time, V\*(1, a0), mean total cost, mean unmet demand, fulfilment %.
- [x] Same optimal values? Yes, within θ. Can different policies tie on value? Yes, when actions have equal Q values.
- [x] Which is faster: compare sweeps and backups (deterministic); measured runtime is only a few ms and varies between runs, so it is not used to rank the algorithms.
- [x] Smaller Δ: |S| = 12 × (C/Δ + 1), actions grow too, so cost per sweep is about O(|S|·|A|·|W|).
- [x] Rerun one product with p = 5c: expect larger orders and higher stock levels, fewer shortages, higher holding cost. Show before/after heatmaps.
- [x] Shared capacity/budget: joint state = product of inventories, so it grows exponentially with n (curse of dimensionality).
- [x] Why DP needs a model: the Bellman expectation uses P(w | i) and r explicitly; without them, use sampling methods such as MC or TD.

### DP PDF structure
Cover → timestamp + VM ID screenshot → 1. Data prep and missing values → 2. Configuration table per product → 3. MDP formulation (S, A, P, R, γ, horizon) → 4. Environment code + hand-worked checks → 5. VI → 6. PI → 7. Heatmaps → 8. Simulation results → 9. Comparison table + discussion → 10. Reproducibility → Appendix: full code.

## 7. Cross-review pairs (Days 4–8)

Each member reviews a section from the other part, so everyone understands the whole assignment (useful for any viva or quiz). Reviews happen on the pull request.

| Reviewer | Reviews | What to check |
|---|---|---|
| Prabhu | Divya's MAB env + Random/Greedy | Arm indexing, empty arms removed, sampling with replacement, regret formula |
| Divya | Prabhu's DP env + VI | Rounding rules, feasible actions, merged demand outcomes, hand-worked examples |
| Pushpender | Harshada's ε-Greedy + UCB | Counts used before selection, random tie-breaking, fresh Q/N per run |
| Harshada | Pushpender's PI + simulation | Same tie-break as VI, same demand paths for both policies, cost breakdown |
| Poornima | Everything (final pass) | Seeds printed, every plot labelled, every task's required output present |

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Env owners (Divya, Prabhu) late → others blocked | Stubs on Day 1; others test on toy envs (5 fake arms / 1 product with fixed demand) |
| Pieces don't fit at merge | Fixed interfaces (Section 3); one shared notebook with sections; PR per member |
| 50,000 × 5 seeds × 7 configs is slow in pure Python | Vectorise; precompute per-arm label arrays; run long jobs early; save results to `results/*.npy` |
| Dataset access (BITS email only) | Each member downloads on Day 1 and confirms; keep a copy in the Prayogshala VM; never commit it |
| Single VM ID requirement | Final runs of both notebooks in one VM on Day 9; leave buffer for re-runs |
| Notebook merge conflicts | Clear outputs before committing; edit only your own section |
| Someone unavailable | Cross-reviewer is the backup owner for that section |

## 9. Final submission checklist

- [x] Both notebooks run top-to-bottom without errors in Prayogshala on **2026-12-09**, both on the same VM `ip-10-3-19-163` (DP 09:58:08 → 09:58:27, MAB 10:00:52 → 10:02:34).
- [x] First cell prints execution timestamp and VM ID; timestamped start/finish screenshots (lab user ID and clock visible, session token cropped out) are the first two pages of both PDFs.
- [x] G, seeds, L, M, valid arms, ε and c values, Δ, C, Xmax, a0, θ, γ reported.
- [x] All required tables and plots present (MAB: reward/regret plots + results table; DP: heatmaps + simulation + VI/PI table + VI/PI convergence plots).
- [x] Every MAB and DP discussion question answered in the team's own words.
- [x] Every number in both discussions matches the printed outputs of the lab run (checked automatically against the lab notebooks).
- [x] Code commented and modular; no personal data in outputs.
- [x] Final PDFs in `reports/` and pushed to GitHub: `Team 89 - MAB.pdf` (36 pages), `Team 89 - DP.pdf` (75 pages).
- [x] Files named **Team 89 - MAB.pdf** and **Team 89 - DP.pdf** — team number 89 confirmed.
- [ ] All five members have reviewed the final PDFs — **Divya H A** reviewed and contributed the review fixes (2026-12-09); **Gujar Harshada, Poornima T, Prabhu S and Pushpender** still to check and confirm.

## 9a. Review fixes applied before the final run (2026-12-09)

A review of the first submission draft raised three gaps; all were fixed, validated and re-run in the lab.

| Gap raised | Fix |
|---|---|
| DP discussion numbers did not match the printed tables | Every number re-checked against the outputs; timing statements reworded so they hold for any run (no hard-coded milliseconds) |
| VI-vs-PI effort claim incorrect (PI did unnecessary work in policy evaluation) | `policy_evaluation` now computes only the policy's action (Divya); results unchanged, PI runtime reduced; Q2 now compares sweeps and backups and states that neither algorithm is consistently cheaper |
| MAB generalisations too strong | Main vs rare-reward regimes discussed separately, seed spread reported (ε = 0.01: 484.8 ± 358.0 vs UCB c = 0.5: 834.3 ± 11.1), reason for c = 0.5 corrected (it wins in both regimes) |

Validation: both notebooks executed twice locally with an automated check of ~50 claims each, then once in the lab; the lab notebooks passed the same checks (code identical, no errors, all non-timing outputs unchanged).

## 10. Contribution log

Each member fills in this table as they go; it records equal effort if the team is asked.

| Member | Tasks delivered | Hours | Reviewed by | Sign-off |
|---|---|---|---|---|
| Divya H A | | | | |
| Gujar Harshada | | | | |
| Poornima T | | | | |
| Prabhu S | | | | |
| Pushpender | | | | |
