# DRL Lab Assignment 1 — Team Repository

Deep Reinforcement Learning, BITS Pilani WILP · Prayogshala virtual lab · **12 marks**

| Part | Problem | Marks | Notebook | Report |
|---|---|---|---|---|
| 1 — Multi-Armed Bandit | Adaptive credit-card fraud investigation | 6 | [`mab/MAB_Fraud_Bandit.ipynb`](mab/MAB_Fraud_Bandit.ipynb) | [`reports/Team 89 - MAB.pdf`](<reports/Team 89 - MAB.pdf>) |
| 2 — Dynamic Programming | 12-month inventory MDP (Value Iteration + Policy Iteration) | 6 | [`dp/DP_Inventory.ipynb`](dp/DP_Inventory.ipynb) | [`reports/Team 89 - DP.pdf`](<reports/Team 89 - DP.pdf>) |

The full team execution plan (ownership, timeline, task checklists, review pairs, risks, submission checklist) is in **[PLAN.md](PLAN.md)**.

## Status: final run done — awaiting team sign-off before submission

Both parts are implemented and were executed top-to-bottom (Restart Kernel and Run All) in the Prayogshala virtual lab on **2026-12-09**, both on the same VM. Every requirement of the assignment brief is covered (checked item by item; see [PLAN.md §5–6, §9](PLAN.md)).

| Part | Lab run (start → finish) | Lab VM | Submission PDF |
|---|---|---|---|
| MAB | 10:00:52 → 10:02:34 | `ip-10-3-19-163.ap-south-1.compute.internal` | 36 pages: 2 evidence pages + notebook |
| DP | 09:58:08 → 09:58:27 | `ip-10-3-19-163.ap-south-1.compute.internal` | 75 pages: 2 evidence pages + notebook |

### Final submission

Submit **only these two files** (per the brief):

| File | Location |
|---|---|
| `Team 89 - MAB.pdf` | [`reports/Team 89 - MAB.pdf`](<reports/Team 89 - MAB.pdf>) |
| `Team 89 - DP.pdf` | [`reports/Team 89 - DP.pdf`](<reports/Team 89 - DP.pdf>) |

Each PDF starts with two **lab execution evidence** pages (start and finish screenshots showing the lab user ID, the lab clock, the execution timestamp and the VM ID), followed by the notebook printed in the lab run: formulation, commented code, iteration outputs, plots, results, analysis, seeds and parameters. Team number 89 is confirmed. **Before submitting:** Divya H A has reviewed and contributed the review fixes; Gujar Harshada, Poornima T, Prabhu S and Pushpender still need to check both PDFs and confirm.

**Key results (G = 89):**
- **MAB:** L = 5, M = 14, 69 valid arms, 7 configurations × 5 seeds × 50,000 rounds. In the main setting the best arm (µ\* = 1.0, only 20 transactions) is unusually easy to find: Greedy has the lowest regret (68.6), then UCB c = 0.5 (207.4). In the supplementary "rare reward" run (µ\* = 0.2009), ε-Greedy (ε = 0.01) has the lowest mean regret, UCB c = 0.5 is the most consistent, and Greedy finds the best arm in only 1 of 5 seeds — no single strategy wins in both regimes.
- **DP:** 4 products. VI converges in 13 sweeps (finite-horizon backward induction); PI needs 3–4 improvement iterations (18–38 evaluation sweeps) and reaches the same V\* and policy. Neither is consistently cheaper: VI needs fewer sweeps, PI needs fewer backups for two products, and measured run times are only a few milliseconds.

### Review fixes before the final run (2026-12-09)
- **DP:** policy evaluation now computes only the policy's action (previously all actions were computed and discarded, inflating PI's runtime). Results are unchanged; only timings changed.
- **DP discussion:** every number matches the printed tables; timing statements are written so they hold for any run (no hard-coded milliseconds); VI-vs-PI effort claim corrected; formulas written as plain text.
- **MAB discussion:** generalisations softened — main vs rare-reward regimes discussed separately, seed spread reported, reason for c = 0.5 corrected.
- Both notebooks were executed twice locally before the lab run and every discussion claim was checked against the outputs; the lab run was checked the same way.

## Team and ownership

| Member | Owns | Shared duty |
|---|---|---|
| Divya H A | MAB Task 1 (dataset, arms, `CardFraud` env) + Task 2 (Random, Greedy) | Shared MAB experiment runner `run()` |
| Gujar Harshada | MAB Task 3 (ε-Greedy) + Task 4 (UCB) | `Policy` base class |
| Poornima T | MAB Task 5 (plots, table, discussion) + DP Task 4 (comparison, 5× penalty, discussion) | Integrator: config cell, final runs, PDF assembly, submission |
| Prabhu S | DP Task 1 (data, config, `InventoryEnv`, `model()`, hand-worked checks) + Task 2A (Value Iteration) | Publishes DP env stub on Day 1 |
| Pushpender | DP Task 2B (Policy Iteration) + Task 3 (heatmaps, 100-trajectory simulation) | Shared demand-trajectory generator |

## Repository layout

```
DRL/
├── README.md              ← this file
├── PLAN.md                ← team execution plan and checklists
├── mab/
│   └── MAB_Fraud_Bandit.ipynb   ← Part 1 notebook (one section per owner)
├── dp/
│   └── DP_Inventory.ipynb       ← Part 2 notebook (one section per owner)
├── data/                  ← put datasets here locally; NOT committed (BITS-only access)
├── results/               ← saved .npy / .csv experiment outputs (optional to commit)
└── reports/
    ├── Team 89 - MAB.pdf        ← submission PDF, Part 1
    ├── Team 89 - DP.pdf         ← submission PDF, Part 2
    ├── MAB_Fraud_Bandit.html    ← HTML exports of the 2026-12-09 lab runs
    ├── DP_Inventory.html
    └── screenshots/             ← start/finish screenshots of each lab run (session token cropped out)
```

The assignment brief (`DRL_Lab_Assignment_1_Prayogshala.pdf`) is course material and is kept out of the repo via `.gitignore`.

## How we worked

1. **`G = 89` is set once** in the config cell at the top of both notebooks. Every seed, `L`, and the number of DP products derive from it.
2. **Each member owned a section** of each notebook; function and class names follow the interface stubs in [PLAN.md §3](PLAN.md).
3. **Cross-review pairs** are listed in [PLAN.md §7](PLAN.md#7-cross-review-pairs-days-48); the final review fixes were contributed by Divya H A.
4. **The committed notebooks hold the final lab outputs** (2026-12-09 run). Do not re-run and commit them unless the PDFs are rebuilt from the same run.
5. **Never commit the datasets** or any personal data (names, card numbers, addresses, DOB). `data/` is git-ignored.
6. Do not share code with other groups; all explanations are in our own words.

## Running

```bash
pip install numpy pandas matplotlib
jupyter notebook
```

Download the two datasets with your BITS email ID (links in the assignment brief) into `data/` as `fraudDataset.csv` and `InventoryDataset.csv`, then open each notebook from its own folder and run it top to bottom (the notebooks read `../data/...`). The first cell prints the execution timestamp and the Prayogshala VM ID, as the brief requires. A full run takes about 20 s (DP) and 2 min (MAB) in the lab.
