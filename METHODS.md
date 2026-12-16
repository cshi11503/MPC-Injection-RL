# MPC-Injection for Robotic Navigation: Methods Summary

Antony Goldenberg, Casey Shi · EN.520.637 Foundations of Reinforcement Learning

**Question.** Does adding MPC-generated transitions to SAC's training batches (MPC-Injection, Xing et al.) improve sample efficiency and navigation success, and how does the injection ratio ρ matter?

## Task

A point robot must reach a goal in a 10 × 10 arena without touching obstacles or walls.

- **Dynamics:** double integrator, dt = 0.1 s, with per-axis limits of 2 on acceleration and 3 on velocity.
- **Observation (18-D):** position, velocity, vector to goal, and the relative position and radius of 4 circular obstacles, sorted nearest first.
- **Action:** 2-D acceleration, normalized to [-1, 1].
- **Reward:** r = (d_t − d_{t+1}) + 10·[goal] − 10·[collision or out of bounds] − 0.01, where d is the distance to the goal.
- **Episode end:** goal, collision, leaving the arena, or 300 steps.
- **Layouts:** obstacles are random each episode, and at least one blocks the straight line to the goal. We study two settings: **fixed endpoints** (start (1,1), goal (9,9)) and **random endpoints**.

## Methods

**SAC (baseline, ρ = 0).** Twin critics with target networks, a tanh-Gaussian policy, and automatic entropy tuning. All networks are 256 × 256 MLPs.

**MPC (data source and reference).** Each episode, a visibility graph with Dijkstra search plans a path around the obstacles. A 10-step MPC then tracks points along that path, solving a quadratic program at every step with our primal-dual interior-point solver. The program enforces the dynamics and the state and input limits. Obstacles are handled only by the path planner, not as MPC constraints.

**MPC-Injection (ρ > 0).** We ran the MPC on 2,500 random layouts per setting and stored every executed transition (171,347 for fixed endpoints, 124,713 for random). During training, each 256-sample batch draws a fraction ρ from this fixed dataset and the rest from the agent's own replay buffer. The SAC losses are unchanged, and the MPC is not used when the policy is deployed.

## Experiments

We trained ρ ∈ {0, 0.25, 0.5, 0.75} in both settings, with one seed each.

| Setting | Value |
|---|---|
| Environment steps | 5M (first 5,000 use random actions) |
| Updates per step / batch size | 1 / 256 |
| Replay buffer | 1M transitions |
| Learning rate, γ, τ | 3e-4, 0.99, 0.005 |

- **Sample efficiency:** environment steps until the stochastic policy first reaches 80% success, over 10 evaluation episodes run every 5,000 steps. MPC data-collection steps are not counted.
- **Checkpoint selection:** the top 5 checkpoints on 500 validation layouts are re-ranked on 2,000 held-out layouts. We report both this "best" checkpoint and the final one.
- **Final comparison:** deterministic policies on 10,000 new layouts, with the MPC on the first 2,000. We measure success, collision and timeout rates, return, and steps to goal, using 95% Wilson intervals and paired exact McNemar tests.

## Limitations

- With one training seed per configuration, the intervals and tests reflect variation across layouts, not across training runs.
- The ρ = 0 fixed-endpoint run predates the checkpoint selection above. Its "best" checkpoint was chosen from 11 evaluation episodes, so final checkpoints are the fairer comparison in that setting.
