# DRL Lab Assignment 1 — Team Repository

Deep Reinforcement Learning, BITS Pilani WILP · Prayogshala virtual lab · **12 marks**

| Part | Problem | Marks | Notebook | Report |
|---|---|---|---|---|
| 1 — Multi-Armed Bandit | Adaptive credit-card fraud investigation | 6 | [`mab/MAB_Fraud_Bandit.ipynb`](mab/MAB_Fraud_Bandit.ipynb) | `Team # – MAB.pdf` |
| 2 — Dynamic Programming | 12-month inventory MDP (Value Iteration + Policy Iteration) | 6 | [`dp/DP_Inventory.ipynb`](dp/DP_Inventory.ipynb) | `Team # – DP.pdf` |

The full team execution plan (ownership, timeline, task checklists, review pairs, risks, submission checklist) is in **[PLAN.md](PLAN.md)**.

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
└── reports/               ← final PDFs and Prayogshala screenshots
```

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
