# Stochastic 8×8 gridworld experiment

## Run definition

**Name note:** `BRG-PPO` is this codebase's shorthand for Bellman-Residual-Gated PPO, specifically the `brg_ppo` variant that combines exact old-policy advantages with residual-gated critic evaluation. It is a local implementation label, not an established canonical algorithm name or a novelty claim.

- Generated stochastic 8×8 gridworld, action slip probability 0.30, sparse goal reward, \(\gamma=0.99\), horizon 120.
- Compared standard PPO, critic-only `brg_critic`, and `brg_ppo` with exact old-policy advantages plus residual-gated critic refinement.
- Five paired seeds; 250 PPO updates per seed; 8 episodes per update; 50 evaluation episodes per learning-curve point and 2,000 independent-seed episodes for the final result.
- Paired Student-t 95% intervals are across the five training seeds.

## Final metrics: BRG-PPO vs PPO

| Metric | PPO | BRG-PPO | Change |
|---|---:|---:|---:|
| Final discounted return | 0.640748 | 0.654781 | +2.19%; paired relative 95% CI [1.58%, 2.80%] |
| Exact start-state policy value | 0.641917 | 0.655902 | +2.18%; paired relative 95% CI [1.68%, 2.68%] |
| Value RMSE vs current policy | 0.069465 | 0.000787 | 98.87% lower |
| Value RMSE vs optimal value | 0.079972 | 0.001219 | 98.48% lower |
| Bellman residual | 0.225047 | 0.000828 | 99.63% lower; max across five seeds 0.000896 |
| Environment steps at fixed updates | 46,861 | 40,996 | 12.50% fewer; paired relative 95% CI [10.59%, 14.41%] |
| Training time | 2.346 s | 2.244 s | Difference not conclusive; paired interval includes zero |

The paired absolute final-return difference is +0.014033 (95% CI [+0.010226, +0.017841]). Per-seed relative gains were 1.82%, 2.03%, 1.72%, 2.88%, and 2.51%, averaging 2.192% (paired 95% CI [1.584%, 2.799%]). 

The value-iteration optimum is 0.656491; BRG-PPO's exact start-state value reaches 0.655902. The critic remains much more accurate than PPO. Mean current-policy RMSE is 0.000787; the largest seed RMSE is 0.001564, so a strict per-seed RMSE bound of 0.001 is not met. Every final-seed Bellman residual is below 0.001.

## Ablation and learning curve

The critic-only variant did not establish a final reward gain over PPO: +0.001987 with paired 95% CI [-0.001711, +0.005685]. Adding exact actor advantages is associated with the improvement. Across the full learning curve, mean return improved by 0.018288 over PPO (paired 95% CI [0.014976, 0.021601]).

Exact policy iteration converged in 11 iterations; value iteration in 78. Their optimal start values agree to numerical precision at 0.656491.

## Cost and limits

BRG-PPO adds about 82.0 million model-transition work-proxy counts in this run. This counter is an approximate model-work indicator, not measured FLOPs. The method uses the known transition model and is not model-free PPO. Timing is hardware-dependent and this run did not establish a reliable wall-clock improvement. Results cover one generated task and five seeds; they do not guarantee the same gain on other environments.

## Saved outputs

- [Training rows and per-update evaluations](results_stochastic8/training.csv)
- [Paired comparisons and relative confidence intervals](results_stochastic8/paired_comparison.csv)
- [Aggregate metrics](results_stochastic8/aggregate.csv)
- [Exact policy/value iteration baselines](results_stochastic8/dp_baselines.csv)
- [Run configuration](results_stochastic8/run_config.json)
