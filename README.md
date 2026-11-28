# Residual-Gated PPO for finite MDPs (research prototype)

This repository implements tabular PPO, two explicitly model-based PPO variants, and exact policy-iteration/value-iteration baselines for finite MDPs. It includes deterministic and stochastic gridworlds with sparse goal rewards. MDP terminal states are explicit and validated as zero-reward absorbing states. PPO is the selected policy optimizer. The project is a reproducible starting point for the proposed experiments; it is **not** evidence that the method is novel, conference-ready, or 10% better.

## Method

Let a finite discounted MDP be \((\mathcal S,\mathcal A,P,R,\gamma,\rho_0)\). The actor is a tabular categorical policy \(\pi_\theta(a\mid s)=\operatorname{softmax}(\theta_s)_a\); the critic is a tabular state-value function \(V_\phi(s)\).

### PPO actor update

For rollout samples from the old policy \(\pi_{\theta_{old}}\), define

\[
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)},\qquad
L^{clip}(\theta)=\mathbb E_t\left[\min\left(r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right].
\]

The implementation maximizes \(L^{clip}+c_H\mathbb E_s[H(\pi_\theta(\cdot\mid s))]\) with minibatch-style repeated full-rollout updates and an Adam optimizer.

After each full-rollout actor epoch, PPO computes the categorical KL exactly over actions and averages it with the empirical rollout state weights \(\hat d(s)\):

\[
\widehat D_{KL}=\sum_s\hat d(s)\sum_a\pi_{\theta_{old}}(a\mid s)\log\frac{\pi_{\theta_{old}}(a\mid s)}{\pi_\theta(a\mid s)}.
\]

and stops further actor epochs when it exceeds the configurable `target_kl` (default 0.03). Set `--target-kl 0` to disable this early stop. `clip_fraction` and the number of actor epochs actually used are logged as diagnostics.

### Advantage and critic

The generalized advantage estimate is computed backward along each episode:

\[
\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t),\qquad
\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1},\qquad
\hat R_t=\hat A_t+V_\phi(s_t).
\]

The PPO critic minimizes

\[
L_V(\phi)=\frac1N\sum_t\left(V_\phi(s_t)-\hat R_t\right)^2.
\]

### BRG-PPO refinements

Here `BRG-PPO` is a local shorthand for **Bellman-Residual-Gated PPO**, not an established canonical method name. The `brg_ppo` variant combines exact old-policy advantages for the actor with residual-gated critic evaluation. The name makes no novelty claim.

`brg_critic` isolates the critic-only variant. It adds a full-model policy-evaluation step after the sampled PPO update. For a fixed current policy, let

\[
P^\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a),\qquad
r^\pi(s)=\sum_a\pi(a\mid s)R(s,a),
\]

and define its Bellman residual

\[
e^\pi(V)=r^\pi+\gamma P^\pi V-V.
\]

While \(\lVert e^\pi(V)\rVert_\infty>\tau\) and the sweep cap is not reached, the implementation applies

\[
V\leftarrow V+e^\pi(V)=r^\pi+\gamma P^\pi V.
\]

This is residual-stopped iterative policy evaluation. It requires access to the complete transition and reward model \((P,R)\); it is **not** a model-free PPO improvement. For fixed \(\pi\), the Bellman evaluation operator is a \(\gamma\)-contraction, but that fact alone does not guarantee better control return after finite training. The residual tolerance and sweep cap are configurable.

`brg_ppo` adds an actor-side change: it replaces sampled GAE advantages in the PPO surrogate with exact old-policy advantages for rollout actions:

\[
V^{\pi_{old}}=(I-\gamma P^{\pi_{old}})^{-1}r^{\pi_{old}},\qquad
A^{\pi_{old}}(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^{\pi_{old}}(s')-V^{\pi_{old}}(s).
\]

The critic's GAE return targets remain unchanged, followed by the same residual-gated evaluation. This tests whether lower-variance, model-computed actor advantages improve control while preserving critic accuracy. It adds full-model computation and is not a model-free method. Comparing `ppo`, `brg_critic`, and `brg_ppo` separates the critic-only effect from the exact-advantage effect.

### Policy iteration and value iteration references

The exact dynamic-programming baselines use

\[
V_{k+1}(s)=\max_a\left[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V_k(s')\right]
\]

for value iteration, and alternate exact policy evaluation \(V^{\pi_k}=r^{\pi_k}+\gamma P^{\pi_k}V^{\pi_k}\) with greedy policy improvement for policy iteration. Their iteration counts are reported as **baseline algorithm diagnostics**, not as PPO performance indicators. PPO update count, policy KL, value error, Bellman residual, and cumulative reward are measured separately.

## Metrics and interpretation

- **Cumulative reward:** average discounted episodic return over evaluation episodes, plus the per-update curve in `training.csv`.
- **Policy behavior/change:** exact value under the learned policy (`policy_value`) and mean statewise KL from the rollout policy to the updated policy (`policy_kl_old_to_new`). The KL is not itself proof of policy quality.
- **Value function:** RMSE against the exact value of the current learned policy, RMSE against the optimal value, and max-norm Bellman residual.
- **Policy/value iteration:** convergence sweep counts and residuals from the exact DP baselines in `dp_baselines.csv`.
- **Compute/sample budget:** cumulative environment steps, model transition-evaluation proxy, actor epochs used, and training time (collection/update/refinement time; evaluation excluded).

The gridworld has a known model and a deterministic goal reward. This is suitable for validating calculations, not sufficient for a strong conference claim. A credible paper should add materially different finite MDPs and established benchmark tasks, stronger PPO/TRPO and planning baselines, equal environment-step and wall-clock comparisons, ablations, multiple seeds with confidence intervals, hyperparameter sensitivity, and a clear analysis of where the model-access assumption is available. “At least 10% improvement on every metric” should be a pre-registered acceptance criterion with metric directions and denominators specified; the code does not assert that it is achieved.

The comparison report aggregates the last update for each seed, computes paired BRG-PPO minus PPO differences on shared seeds, and reports Student-t 95% intervals. Relative percentages are left blank when the PPO baseline is nonpositive or the metric is a diagnostic without a clear better direction. With one seed, intervals are blank. Use substantially more seeds and report evaluation uncertainty for publication-quality claims.

## Run

Requires Python 3.10+ and NumPy:

```powershell
python -m pip install -r requirements.txt
python finite_mdp_ppo.py --env stochastic_gridworld --size 6 --seeds 10 --updates 300 --episodes-per-update 16 --variants ppo brg_critic brg_ppo --output results
```

The run summarized in [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) can be reproduced with:

```powershell
python finite_mdp_ppo.py --env stochastic_gridworld --size 8 --slip-prob 0.3 --seeds 5 --updates 250 --episodes-per-update 8 --eval-episodes 50 --final-eval-episodes 2000 --variants ppo brg_critic brg_ppo --output results_stochastic8
```

Outputs:

- `results/training.csv`: one row per seed, method, and PPO update.
- `results/run_config.json`: complete CLI configuration, MDP dimensions, and training seed list.
- `results/dp_baselines.csv`: exact policy-iteration and value-iteration diagnostics.
- `results/aggregate.csv`: final per-seed metrics with means, standard deviations, and 95% t intervals.
- `results/paired_comparison.csv`: paired-seed differences for each model-based variant versus PPO, with absolute and per-seed relative confidence intervals where meaningful.

Useful options include `--env`, `--size`, `--slip-prob`, `--gamma`, `--horizon`, `--episodes-per-update`, `--ppo-epochs`, `--critic-epochs`, `--lr`, `--clip-eps`, `--entropy-coef`, `--gae-lambda`, `--target-kl`, `--eval-episodes`, `--residual-tol`, and `--max-eval-sweeps`. The model-based variants access the exact transition and reward model; disclose this in comparisons. Entropy bonus and KL diagnostics use states weighted by their empirical rollout frequencies. Compute-time rows exclude evaluation so measured training costs remain comparable; report hardware and repeat timing for publication.

## Literature status

The following primary-source scan identifies substantial overlap in the ingredients and neighboring ideas; it is not an exhaustive systematic review and cannot prove that nobody has used the exact combination.

| Work | Relevance to this prototype |
|---|---|
| Schulman et al., *Proximal Policy Optimization Algorithms* (2017), [arXiv](https://arxiv.org/abs/1707.06347) | Defines PPO's clipped surrogate used here. |
| Schulman et al., *Trust Region Policy Optimization* (2015), [arXiv](https://arxiv.org/abs/1502.05477) | Alternative trust-region policy optimizer; not implemented in this prototype. |
| *Value Improved Actor Critic Algorithms* (NeurIPS 2025), [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4a2228d3db1135f13705b0b5844c6708-Abstract-Conference.html) | Directly studies value-improvement operators in actor-critic methods and generalized policy iteration; close conceptual overlap. |
| Xie & Song, *The Actor-Critic Update Order Matters for PPO in Federated Reinforcement Learning* (2025), [arXiv](https://arxiv.org/abs/2506.01261) | Studies actor/critic update order in a PPO setting; neighboring optimization concern. |
| *An approximate policy iteration viewpoint of actor-critic algorithms* (2025), [Automatica](https://www.sciencedirect.com/science/article/pii/S0005109825002894) | Analyzes actor-critic methods as approximate policy iteration, including critic evaluation and policy update rules. |
| Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (2016), [arXiv](https://arxiv.org/abs/1506.02438) | Source for the GAE estimator used in the sampled PPO critic/actor updates. |

The prototype's narrowly stated candidate contribution is the **evaluation of a residual-stopped, exact-model policy-evaluation budget after a sampled PPO actor update**, with exact finite-MDP value errors and policy/value iteration baselines. The ingredients (PPO, Bellman backups, residual stopping, and approximate policy iteration) are established. The novelty claim must therefore be narrowed to a specific setting or theoretical/empirical result and checked against a broader search before submission. Do not claim “first,” “unused,” or international-conference acceptance from this code alone.

The current follow-up experiment adds exact old-policy advantages to the actor and reaches a 2.19% final-return gain over PPO on one generated stochastic 8×8 gridworld while keeping the Bellman residual below 0.001 across five seeds. See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for the paired confidence interval, RMSE results, ablation, and limits. This is a task-specific result, not a general guarantee.

## Files

- `finite_mdp_ppo.py` — MDP, PPO/BRG-PPO training, exact DP baselines, CSV output.
- `requirements.txt` — runtime dependency.
