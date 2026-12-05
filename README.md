# DRL Lab Assignment 1 — Team Repository

Deep Reinforcement Learning, BITS Pilani WILP · Prayogshala virtual lab · **12 marks**

| Part | Problem | Marks | Notebook | Report |
|---|---|---|---|---|
| 1 — Multi-Armed Bandit | Adaptive credit-card fraud investigation | 6 | [`mab/MAB_Fraud_Bandit.ipynb`](mab/MAB_Fraud_Bandit.ipynb) | [`reports/Team 89 - MAB.pdf`](<reports/Team 89 - MAB.pdf>) |
| 2 — Dynamic Programming | 12-month inventory MDP (Value Iteration + Policy Iteration) | 6 | [`dp/DP_Inventory.ipynb`](dp/DP_Inventory.ipynb) | [`reports/Team 89 - DP.pdf`](<reports/Team 89 - DP.pdf>) |

The full team execution plan (ownership, timeline, task checklists, review pairs, risks, submission checklist) is in **[PLAN.md](PLAN.md)**.

## Status: complete, ready to submit

Both parts are implemented and were executed top-to-bottom in the Prayogshala virtual lab on 2026-12-05. Every requirement of the assignment brief is covered (checked item by item; see [PLAN.md §5–6, §9](PLAN.md)).

| Part | Lab run (start → finish) | Lab VM | Report |
|---|---|---|---|
| MAB | 18:00:16 → 18:01:53 | `ip-10-3-24-236.ap-south-1.compute.internal` | 36 pages: 2 evidence pages + notebook |
| DP | 18:47:19 → 18:47:40 | `ip-10-3-17-75.ap-south-1.compute.internal` | 46 pages: 2 evidence pages + notebook (incl. VI/PI convergence plots) |

**What to submit (per the brief):** only the two PDFs, `Team # – MAB` and `Team # – DP`. They contain the formulation, commented code, iteration outputs, plots, results, analysis, seeds/parameters and the timestamped lab screenshots. The files are named with G = 89 — rename if the team number differs.

**Key results (G = 89):**
- **MAB:** L = 5, M = 14, 69 valid arms, 5 seeds × 50,000 rounds. Greedy and UCB (c = 0.5) achieve the highest reward and lowest regret in the main setting; the supplementary "rare reward" experiment shows Greedy locking on to sub-optimal arms in 4 of 5 seeds.
- **DP:** 4 products. VI converges in 13 sweeps (finite-horizon backward induction); PI needs 3–4 improvement iterations and reaches the same V\* and policy as VI.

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
    ├── MAB_Fraud_Bandit.html    ← HTML exports of the lab runs (source of the PDFs)
    ├── DP_Inventory.html
    └── screenshots/             ← start/finish screenshots of each lab run
```

The assignment brief (`DRL_Lab_Assignment_1_Prayogshala.pdf`) is course material and is kept out of the repo via `.gitignore`.

## How we work

1. **Fill `G` (group number) once** in the config cell at the top of both notebooks. Every seed, `L`, and the number of DP products derive from it.
2. **Edit only your own section** of each notebook (sections are headed with the owner's name). Keep the function and class names exactly as defined in the interface stubs.
3. **Branch per member**, e.g. `divya/mab-env`, `prabhu/dp-env`; open a pull request into `main` and ask your cross-reviewer (see [PLAN.md §7](PLAN.md#7-cross-review-pairs-days-48)) to review it.
4. **Clear notebook outputs before committing** (Kernel → Restart & Clear Output) to avoid merge conflicts. Only the final Day 9 run, done in one Prayogshala VM, keeps outputs.
5. **Never commit the datasets** or any personal data (names, card numbers, addresses, DOB). `data/` is git-ignored.
6. Do not share code with other groups; write all explanations in your own words.

## Running

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
jupyter notebook
```

Download the two datasets with your BITS email ID (links in the assignment brief) into `data/`, then run each notebook top to bottom. The first cell prints the execution timestamp and the Prayogshala VM ID, as the brief requires.
