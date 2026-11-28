"""Tabular PPO and exact dynamic-programming baselines for finite MDPs.

The BRG-PPO options are explicitly model-based research variants. `brg_critic`
adds residual-stopped exact policy evaluation; `brg_ppo` also uses exact
old-policy advantages for the actor update. Both require P and R.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class FiniteMDP:
    P: np.ndarray  # [state, action, next_state]
    R: np.ndarray  # [state, action], expected immediate reward
    start: np.ndarray
    gamma: float = 0.99
    horizon: int = 100
    terminal: np.ndarray | None = None
    reward_by_next_state: np.ndarray | None = None  # optional [S, A, S] transition reward

    def __post_init__(self) -> None:
        self.P = np.asarray(self.P, dtype=np.float64)
        self.R = np.asarray(self.R, dtype=np.float64)
        self.start = np.asarray(self.start, dtype=np.float64)
        if self.terminal is None:
            self.terminal = np.zeros(self.P.shape[0], dtype=bool)
        else:
            self.terminal = np.asarray(self.terminal, dtype=bool)
        if self.reward_by_next_state is not None:
            self.reward_by_next_state = np.asarray(self.reward_by_next_state, dtype=np.float64)
        if self.P.ndim != 3 or self.P.shape[0] != self.P.shape[2]:
            raise ValueError("P must have shape [S, A, S].")
        if self.P.shape[0] < 1 or self.P.shape[1] < 1:
            raise ValueError("MDP must have at least one state and one action.")
        if (self.R.shape != self.P.shape[:2] or self.start.shape != (self.P.shape[0],)
                or self.terminal.shape != (self.P.shape[0],)):
            raise ValueError("R or start shape does not match P.")
        if not (np.isfinite(self.P).all() and np.isfinite(self.R).all() and np.isfinite(self.start).all()):
            raise ValueError("MDP arrays must contain only finite values.")
        if self.reward_by_next_state is not None:
            if self.reward_by_next_state.shape != self.P.shape or not np.isfinite(self.reward_by_next_state).all():
                raise ValueError("reward_by_next_state must be finite and have shape [S, A, S].")
            implied_reward = np.sum(self.P * self.reward_by_next_state, axis=2)
            if not np.allclose(implied_reward, self.R, atol=1e-8):
                raise ValueError("R must equal the transition-probability-weighted transition reward.")
        if np.any(self.P < 0) or np.any(self.start < 0):
            raise ValueError("Transition and start probabilities must be nonnegative.")
        if not np.allclose(self.P.sum(axis=2), 1.0, atol=1e-8):
            raise ValueError("Every transition row must sum to one.")
        if not np.isclose(self.start.sum(), 1.0):
            raise ValueError("start must be a probability distribution.")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1).")
        if self.horizon < 1:
            raise ValueError("horizon must be positive.")
        if np.any(self.start[self.terminal] > 0):
            raise ValueError("Initial distribution must place zero mass on terminal states.")
        for s in np.flatnonzero(self.terminal):
            expected = np.zeros(self.n_states)
            expected[s] = 1.0
            if not np.allclose(self.P[s], expected[None, :]) or not np.allclose(self.R[s], 0.0):
                raise ValueError("Terminal states must be zero-reward absorbing states.")

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    @property
    def n_actions(self) -> int:
        return self.P.shape[1]

    def sample_step(self, state: int, action: int, rng: np.random.Generator) -> tuple[int, float]:
        nxt = int(rng.choice(self.n_states, p=self.P[state, action]))
        reward = (self.R[state, action] if self.reward_by_next_state is None
                  else self.reward_by_next_state[state, action, nxt])
        return nxt, float(reward)


def make_gridworld(size: int = 4, gamma: float = 0.99, horizon: int = 80) -> FiniteMDP:
    """Deterministic gridworld; state 0 is start, last state is terminal/goal."""
    if size < 2:
        raise ValueError("size must be >= 2")
    n, na = size * size, 4
    P = np.zeros((n, na, n), dtype=np.float64)
    R = np.full((n, na), -0.01, dtype=np.float64)
    goal = n - 1
    # up, right, down, left
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    for s in range(n):
        row, col = divmod(s, size)
        for a, (dr, dc) in enumerate(moves):
            if s == goal:
                nxt = goal
                R[s, a] = 0.0
            else:
                nr, nc = min(size - 1, max(0, row + dr)), min(size - 1, max(0, col + dc))
                nxt = nr * size + nc
                if nxt == goal:
                    R[s, a] = 1.0
            P[s, a, nxt] = 1.0
    start = np.zeros(n, dtype=np.float64)
    start[0] = 1.0
    terminal = np.zeros(n, dtype=bool)
    terminal[goal] = True
    return FiniteMDP(P, R, start, gamma, horizon, terminal)


def make_stochastic_gridworld(size: int = 6, gamma: float = 0.99, horizon: int = 120,
                              slip_prob: float = 0.2) -> FiniteMDP:
    """Gridworld with sparse goal reward and stochastic left/right action slips."""
    if size < 2 or not 0.0 <= slip_prob < 1.0:
        raise ValueError("size must be >= 2 and slip_prob in [0, 1).")
    n, na = size * size, 4
    P = np.zeros((n, na, n), dtype=np.float64)
    reward_next = np.zeros_like(P)
    goal = n - 1
    # up, right, down, left; an action can slip to either neighboring direction.
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    outcomes = ((0, 1.0 - slip_prob), (-1, slip_prob / 2), (1, slip_prob / 2))
    for s in range(n):
        row, col = divmod(s, size)
        if s == goal:
            P[s, :, goal] = 1.0
            continue
        for action in range(na):
            for turn, probability in outcomes:
                direction = (action + turn) % na
                dr, dc = moves[direction]
                nr = min(size - 1, max(0, row + dr))
                nc = min(size - 1, max(0, col + dc))
                nxt = nr * size + nc
                P[s, action, nxt] += probability
            for nxt in np.flatnonzero(P[s, action]):
                reward_next[s, action, nxt] = -0.01 + (1.0 if nxt == goal else 0.0)
    R = np.sum(P * reward_next, axis=2)
    start = np.zeros(n, dtype=np.float64)
    start[0] = 1.0
    terminal = np.zeros(n, dtype=bool)
    terminal[goal] = True
    return FiniteMDP(P, R, start, gamma, horizon, terminal, reward_next)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def policy_value(mdp: FiniteMDP, pi: np.ndarray) -> np.ndarray:
    p_pi = np.einsum("sa,san->sn", pi, mdp.P)
    r_pi = np.sum(pi * mdp.R, axis=1)
    return np.linalg.solve(np.eye(mdp.n_states) - mdp.gamma * p_pi, r_pi)


def bellman_residual(mdp: FiniteMDP, pi: np.ndarray, value: np.ndarray) -> float:
    p_pi = np.einsum("sa,san->sn", pi, mdp.P)
    r_pi = np.sum(pi * mdp.R, axis=1)
    return float(np.max(np.abs(r_pi + mdp.gamma * p_pi @ value - value)))


def value_iteration(mdp: FiniteMDP, tol: float = 1e-10, max_iter: int = 100_000) -> tuple[np.ndarray, np.ndarray, int, float]:
    v = np.zeros(mdp.n_states)
    for iteration in range(1, max_iter + 1):
        q = mdp.R + mdp.gamma * np.einsum("san,n->sa", mdp.P, v)
        nv = q.max(axis=1)
        delta = float(np.max(np.abs(nv - v)))
        v = nv
        if delta <= tol:
            break
    q = mdp.R + mdp.gamma * np.einsum("san,n->sa", mdp.P, v)
    pi = np.eye(mdp.n_actions)[q.argmax(axis=1)]
    optimality_residual = float(np.max(np.abs(q.max(axis=1) - v)))
    return pi, v, iteration, optimality_residual


def policy_iteration(mdp: FiniteMDP, tol: float = 1e-10, max_iter: int = 10_000) -> tuple[np.ndarray, np.ndarray, int, float]:
    actions = np.zeros(mdp.n_states, dtype=int)
    for iteration in range(1, max_iter + 1):
        pi = np.eye(mdp.n_actions)[actions]
        v = policy_value(mdp, pi)
        q = mdp.R + mdp.gamma * np.einsum("san,n->sa", mdp.P, v)
        greedy_actions = q.argmax(axis=1)
        current_q = q[np.arange(mdp.n_states), actions]
        improve = q[np.arange(mdp.n_states), greedy_actions] > current_q + tol
        new_actions = np.where(improve, greedy_actions, actions)
        if np.array_equal(new_actions, actions):
            return pi, v, iteration, bellman_residual(mdp, pi, v)
        actions = new_actions
    pi = np.eye(mdp.n_actions)[actions]
    v = policy_value(mdp, pi)
    return pi, v, iteration, bellman_residual(mdp, pi, v)


class Adam:
    def __init__(self, shape: tuple[int, ...], lr: float):
        self.lr, self.t = lr, 0
        self.m, self.v = np.zeros(shape), np.zeros(shape)

    def step(self, param: np.ndarray, grad: np.ndarray) -> None:
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        mh = self.m / (1 - 0.9**self.t)
        vh = self.v / (1 - 0.999**self.t)
        param += self.lr * mh / (np.sqrt(vh) + 1e-8)


def rollout(mdp: FiniteMDP, pi: np.ndarray, rng: np.random.Generator) -> list[tuple[int, int, float, int, bool]]:
    s = int(rng.choice(mdp.n_states, p=mdp.start))
    path = []
    for t in range(mdp.horizon):
        a = int(rng.choice(mdp.n_actions, p=pi[s]))
        ns, r = mdp.sample_step(s, a, rng)
        done = bool(mdp.terminal[ns])
        path.append((s, a, r, ns, done))
        s = ns
        if done:
            break
    return path


def evaluate(mdp: FiniteMDP, pi: np.ndarray, episodes: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    returns = []
    for _ in range(episodes):
        g, disc = 0.0, 1.0
        for s, a, r, ns, done in rollout(mdp, pi, rng):
            g += disc * r
            disc *= mdp.gamma
            if done:
                break
        returns.append(g)
    return float(np.mean(returns))


def train(mdp: FiniteMDP, seed: int = 0, updates: int = 300, episodes_per_update: int = 16,
          ppo_epochs: int = 8, critic_epochs: int = 20, lr: float = 0.03,
          clip_eps: float = 0.2, entropy_coef: float = 0.01, gae_lambda: float = 0.95,
          variant: str = "ppo", residual_tol: float = 1e-3, max_eval_sweeps: int = 100,
          eval_episodes: int = 100, target_kl: float = 0.03,
          final_eval_episodes: int = 2000) -> list[dict[str, float]]:
    """Train tabular PPO or BRG-PPO. BRG-PPO assumes exact P,R are available."""
    if variant not in {"ppo", "brg_critic", "brg_ppo"}:
        raise ValueError("variant must be 'ppo', 'brg_critic', or 'brg_ppo'")
    rng = np.random.default_rng(seed)
    logits = np.zeros((mdp.n_states, mdp.n_actions))
    value = np.zeros(mdp.n_states)
    opt_pi, opt_v, _, _ = value_iteration(mdp)
    del opt_pi
    actor_opt, critic_opt = Adam(logits.shape, lr), Adam(value.shape, lr)
    rows: list[dict[str, float]] = []
    total_env_steps = 0
    total_model_transition_evaluations = 0
    total_train_time = 0.0

    for update in range(1, updates + 1):
        update_start = time.perf_counter()
        old_pi = softmax(logits)
        records = [rollout(mdp, old_pi, rng) for _ in range(episodes_per_update)]
        update_env_steps = sum(len(path) for path in records)
        total_env_steps += update_env_steps
        states, actions, advs, targets = [], [], [], []
        for path in records:
            gae = 0.0
            local = []
            for s, a, r, ns, done in reversed(path):
                bootstrap = 0.0 if done else value[ns]
                delta = r + mdp.gamma * bootstrap - value[s]
                gae = delta + mdp.gamma * gae_lambda * (0.0 if done else gae)
                local.append((s, a, gae, gae + value[s]))
            states.extend(x[0] for x in reversed(local))
            actions.extend(x[1] for x in reversed(local))
            advs.extend(x[2] for x in reversed(local))
            targets.extend(x[3] for x in reversed(local))
        s_arr, a_arr = np.asarray(states, int), np.asarray(actions, int)
        adv = np.asarray(advs, float)
        target = np.asarray(targets, float)
        state_counts = np.bincount(s_arr, minlength=mdp.n_states).astype(float)
        state_weights = state_counts / state_counts.sum()
        if variant == "brg_ppo":
            # Exact old-policy advantages reduce actor-gradient noise in a known MDP.
            v_old = policy_value(mdp, old_pi)
            q_old = mdp.R + mdp.gamma * np.einsum("san,n->sa", mdp.P, v_old)
            adv = q_old[s_arr, a_arr] - v_old[s_arr]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        old_logp = np.log(old_pi[s_arr, a_arr] + 1e-12)

        actor_epochs_used = 0
        for _ in range(ppo_epochs):
            pi = softmax(logits)
            logp = np.log(pi[s_arr, a_arr] + 1e-12)
            ratio = np.exp(np.clip(logp - old_logp, -20, 20))
            active = ((adv >= 0) & (ratio < 1 + clip_eps)) | ((adv < 0) & (ratio > 1 - clip_eps))
            grad = np.zeros_like(logits)
            coeff = ratio * adv * active / len(s_arr)
            for i, (s, a) in enumerate(zip(s_arr, a_arr)):
                grad[s] += coeff[i] * (-pi[s])
                grad[s, a] += coeff[i]
            # Entropy gradient for the categorical policy.
            ent = -np.sum(pi * np.log(pi + 1e-12), axis=1)
            grad += entropy_coef * (-pi * (np.log(pi + 1e-12) + ent[:, None])) * state_weights[:, None]
            actor_opt.step(logits, grad)
            actor_epochs_used += 1
            pi_after = softmax(logits)
            per_state_kl = np.sum(old_pi * (np.log(old_pi + 1e-12) -
                                            np.log(pi_after + 1e-12)), axis=1)
            sampled_kl = float(state_weights @ per_state_kl)
            if target_kl > 0 and sampled_kl > target_kl:
                break

        # Fit value to GAE lambda-returns from the rollout.
        for _ in range(critic_epochs):
            err = value[s_arr] - target
            grad_v = np.zeros_like(value)
            np.add.at(grad_v, s_arr, 2.0 * err / len(s_arr))
            critic_opt.step(value, -grad_v)

        # Exact model-based residual-gated policy evaluation refinement.
        sweeps = 0
        if variant in {"brg_critic", "brg_ppo"}:
            pi = softmax(logits)
            p_pi = np.einsum("sa,san->sn", pi, mdp.P)
            r_pi = np.sum(pi * mdp.R, axis=1)
            while sweeps < max_eval_sweeps:
                residual = r_pi + mdp.gamma * p_pi @ value - value
                if np.max(np.abs(residual)) <= residual_tol:
                    break
                value += residual
                sweeps += 1
        model_passes = sweeps + int(variant == "brg_ppo")
        total_model_transition_evaluations += model_passes * mdp.n_states * mdp.n_actions * mdp.n_states
        update_seconds = time.perf_counter() - update_start
        total_train_time += update_seconds

        pi = softmax(logits)
        exact_v = policy_value(mdp, pi)
        state_kl = np.sum(old_pi * (np.log(old_pi + 1e-12) - np.log(pi + 1e-12)), axis=1)
        kl = float(state_weights @ state_kl)
        final_ratio = np.exp(np.clip(np.log(pi[s_arr, a_arr] + 1e-12) - old_logp, -20, 20))
        clip_fraction = float(np.mean(np.abs(final_ratio - 1.0) > clip_eps))
        n_eval = final_eval_episodes if update == updates else eval_episodes
        eval_seed = seed + 900_000 if update == updates else seed + 10_000 + update
        rows.append({
            "update": float(update),
            "mean_discounted_return": evaluate(mdp, pi, n_eval, eval_seed),
            "n_eval_episodes": float(n_eval),
            "value_rmse_vs_current_policy": float(np.sqrt(np.mean((value - exact_v) ** 2))),
            "value_rmse_vs_optimal": float(np.sqrt(np.mean((value - opt_v) ** 2))),
            "policy_kl_old_to_new": kl,
            "policy_value": float(mdp.start @ exact_v),
            "bellman_residual": bellman_residual(mdp, pi, value),
            "critic_refinement_sweeps": float(sweeps),
            "actor_epochs_used": float(actor_epochs_used),
            "clip_fraction": clip_fraction,
            "env_steps_update": float(update_env_steps),
            "env_steps_total": float(total_env_steps),
            "model_transition_evaluations_total": float(total_model_transition_evaluations),
            "train_time_update_sec": update_seconds,
            "train_time_total_sec": total_train_time,
        })
    return rows


def mean_ci(values: list[float]) -> tuple[float, float, float, float]:
    """Mean, sample SD, and two-sided 95% Student-t interval."""
    x = np.asarray(values, dtype=float)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    t95 = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
        18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
        23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
        28: 2.048, 29: 2.045, 30: 2.042,
    }
    if len(x) <= 1:
        return mean, sd, float("nan"), float("nan")
    half = t95.get(len(x) - 1, 1.96) * sd / np.sqrt(len(x))
    return mean, sd, mean - half, mean + half


def write_experiment_summaries(all_rows: list[dict], output: Path) -> None:
    """Write per-method final metrics and paired BRG-PPO vs PPO differences."""
    metric_names = (
        "mean_discounted_return", "policy_value", "value_rmse_vs_current_policy",
        "value_rmse_vs_optimal", "policy_kl_old_to_new", "bellman_residual",
        "critic_refinement_sweeps", "actor_epochs_used", "clip_fraction",
        "env_steps_total", "model_transition_evaluations_total", "train_time_total_sec",
    )
    by_method_seed: dict[str, dict[int, dict]] = {}
    for row in all_rows:
        by_method_seed.setdefault(row["variant"], {})[int(row["seed"])] = row

    aggregate = []
    for method, seed_rows in sorted(by_method_seed.items()):
        for metric in metric_names:
            mean, sd, low, high = mean_ci([float(row[metric]) for row in seed_rows.values()])
            aggregate.append({"variant": method, "metric": metric, "n_seeds": len(seed_rows),
                              "mean": mean, "sd": sd, "ci95_low": low, "ci95_high": high})
    if aggregate:
        with (output / "aggregate.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregate[0]))
            writer.writeheader()
            writer.writerows(aggregate)

    if "ppo" not in by_method_seed:
        return
    paired = []
    for candidate in sorted(set(by_method_seed) - {"ppo"}):
        common = sorted(set(by_method_seed["ppo"]) & set(by_method_seed[candidate]))
        for metric in metric_names:
            deltas = [float(by_method_seed[candidate][seed][metric]) -
                      float(by_method_seed["ppo"][seed][metric]) for seed in common]
            mean, sd, low, high = mean_ci(deltas)
            is_error = metric in {
                "value_rmse_vs_current_policy", "value_rmse_vs_optimal", "bellman_residual",
                "train_time_total_sec", "model_transition_evaluations_total", "env_steps_total",
            }
            base = [float(by_method_seed["ppo"][seed][metric]) for seed in common]
            candidate_values = [float(by_method_seed[candidate][seed][metric]) for seed in common]
            base_mean = float(np.mean(base)) if base else float("nan")
            meaningful_pct = is_error or metric in {"mean_discounted_return", "policy_value"}
            denominator_ok = base_mean > 1e-12 if meaningful_pct else False
            improvement_pct = (((-mean if is_error else mean) / base_mean * 100.0)
                               if denominator_ok else float("nan"))
            paired_relative = []
            if meaningful_pct:
                for base_value, candidate_value in zip(base, candidate_values):
                    if base_value > 1e-12:
                        paired_relative.append(((base_value - candidate_value) if is_error
                                                else (candidate_value - base_value)) / base_value * 100.0)
            rel_mean, _, rel_low, rel_high = mean_ci(paired_relative) if paired_relative else (
                float("nan"), float("nan"), float("nan"), float("nan"))
            paired.append({"comparison": f"{candidate}_vs_ppo", "metric": metric,
                           "n_paired_seeds": len(common), "mean_candidate_minus_ppo": mean,
                           "sd_paired_delta": sd, "ci95_low": low, "ci95_high": high,
                           "relative_improvement_pct": improvement_pct,
                           "paired_relative_improvement_pct": rel_mean,
                           "relative_ci95_low_pct": rel_low, "relative_ci95_high_pct": rel_high,
                           "interpretation": "higher_is_better" if metric in {"mean_discounted_return", "policy_value"}
                           else ("lower_is_better" if is_error else "diagnostic_only")})
    with (output / "paired_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)


def run(args: argparse.Namespace) -> None:
    if (args.seeds < 1 or args.updates < 1 or args.episodes_per_update < 1
            or args.eval_episodes < 1 or args.final_eval_episodes < 1):
        raise ValueError("seeds, updates, and evaluation episode counts must be positive.")
    if args.ppo_epochs < 1 or args.critic_epochs < 1 or args.max_eval_sweeps < 0:
        raise ValueError("epoch counts must be positive and max-eval-sweeps nonnegative.")
    if args.lr <= 0 or not 0 < args.clip_eps < 1 or args.residual_tol < 0 or args.target_kl < 0:
        raise ValueError("lr must be positive, clip-eps in (0,1), and tolerances nonnegative.")
    if args.entropy_coef < 0 or not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("entropy-coef must be nonnegative and gae-lambda in [0,1].")
    if args.env == "gridworld":
        mdp = make_gridworld(args.size, args.gamma, args.horizon)
    else:
        mdp = make_stochastic_gridworld(args.size, args.gamma, args.horizon, args.slip_prob)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["mdp"] = {"n_states": mdp.n_states, "n_actions": mdp.n_actions,
                     "gamma": mdp.gamma, "horizon": mdp.horizon}
    config["training_seeds"] = list(range(args.seeds))
    with (output / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    all_rows = []
    for variant in args.variants:
        for seed in range(args.seeds):
            rows = train(mdp, seed=seed, updates=args.updates, variant=variant,
                         residual_tol=args.residual_tol, max_eval_sweeps=args.max_eval_sweeps,
                         episodes_per_update=args.episodes_per_update, ppo_epochs=args.ppo_epochs,
                         critic_epochs=args.critic_epochs, lr=args.lr, clip_eps=args.clip_eps,
                         entropy_coef=args.entropy_coef, gae_lambda=args.gae_lambda,
                         eval_episodes=args.eval_episodes, target_kl=args.target_kl,
                         final_eval_episodes=args.final_eval_episodes)
            for row in rows:
                row.update(variant=variant, seed=seed)
                all_rows.append(row)
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    write_experiment_summaries(all_rows, output)

    pi_opt, piv, pi_iter, pi_res = policy_iteration(mdp)
    vi_opt, viv, vi_iter, vi_res = value_iteration(mdp)
    summary = [
        {"algorithm": "policy_iteration", "start_value": float(mdp.start @ piv), "iterations": pi_iter, "bellman_residual": pi_res},
        {"algorithm": "value_iteration", "start_value": float(mdp.start @ viv), "iterations": vi_iter, "bellman_residual": vi_res},
        {"algorithm": "policy_iteration_greedy_policy", "start_value": float(mdp.start @ policy_value(mdp, pi_opt)), "iterations": pi_iter, "bellman_residual": bellman_residual(mdp, pi_opt, policy_value(mdp, pi_opt))},
        {"algorithm": "value_iteration_greedy_policy", "start_value": float(mdp.start @ policy_value(mdp, vi_opt)), "iterations": vi_iter, "bellman_residual": bellman_residual(mdp, vi_opt, policy_value(mdp, vi_opt))},
    ]
    with (output / "dp_baselines.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote experiment outputs under {output.resolve()}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", choices=("gridworld", "stochastic_gridworld"), default="gridworld")
    p.add_argument("--size", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--horizon", type=int, default=80)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--episodes-per-update", type=int, default=16)
    p.add_argument("--ppo-epochs", type=int, default=8)
    p.add_argument("--critic-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--final-eval-episodes", type=int, default=2000)
    p.add_argument("--target-kl", type=float, default=0.03,
                   help="Stop PPO actor epochs when empirical KL exceeds this; 0 disables stopping.")
    p.add_argument("--slip-prob", type=float, default=0.2)
    p.add_argument("--variants", nargs="+", choices=("ppo", "brg_critic", "brg_ppo"),
                   default=("ppo", "brg_critic", "brg_ppo"))
    p.add_argument("--residual-tol", type=float, default=1e-3)
    p.add_argument("--max-eval-sweeps", type=int, default=100)
    p.add_argument("--output", default="results")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
