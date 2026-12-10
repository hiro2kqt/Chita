# Training methods: what we use and what else exists

Notes from 2026-12-10. Survey is from general knowledge up to mid-2026, not a
fresh literature check: verify before citing.

## What this package uses

**PPO** (Proximal Policy Optimization) via `rsl_rl`, as integrated in mjlab.
Each iteration: run thousands of simulated robots for 24 steps (~0.5 s) with
the current policy plus exploration noise, score each action against the
critic's expectation (advantage), nudge the network toward better actions with
a clipped update so it never moves too far, repeat a few thousand times.

It is trial and error, but massively parallel and gradient-guided. Around it:

| technique | idea | status here |
|---|---|---|
| GPU-parallel simulation | thousands of robots at once (mjlab / MuJoCo Warp) | used |
| Domain randomization | train on many slightly different robots (friction, CoM, latency, encoder bias, pushes) so the policy survives the real one | used |
| Asymmetric actor-critic | the critic sees privileged state (foot contacts, forces, heights) the real robot lacks; the actor sees sensors only | used |
| Curriculum | widen command ranges once the basics are learned | used (command speed stages) |

## Other techniques, when to reach for them

| technique | idea | when for this robot |
|---|---|---|
| Teacher-student distillation | train a privileged "teacher", distill into a sensor-only "student" | when moving to the real robot / rough terrain with perception |
| Motion imitation (DeepMimic-style tracking, AMP adversarial motion priors) | give reference motions (animation, mocap, scripted gait); RL learns to track them and balance | if the crawl gets stuck standing still or looks un-spider-like |
| Gait clock / phase reference | reward stepping in a given leg sequence and timing | cheapest fix for a standing-still or shuffling policy |
| Fast off-policy RL (SAC/TD3 variants, e.g. FastTD3, 2025) | reuse past data, fewer simulation steps than PPO | if PPO is too slow on the laptop RTX 3050 |
| Model-based RL (Dreamer, TD-MPC) | learn a world model, plan or train in imagination | only when data is expensive (learning on hardware) |
| Classical MPC / trajectory optimization | optimize motion online with a physics model, no learning; often combined with RL | references for imitation; the scripted crawl in robots/tripod/crawl.py is a crude version |

## Rules for the morphology study

- Keep plain PPO with the same rewards for every morphology (no tail, fixed
  tail, active tail, convertible leg): extra helpers on only some variants
  would confound the comparison.
- Several seeds per variant; compare tracking error, fall rate, energy, foot
  slip, terrain success.
- Signs of a stand-still local optimum: `track_linear_velocity` flat while
  `upright` and `pose` stay high. Fixes in order: delay/lower `action_rate_l2`,
  loosen `pose` while moving, enable `air_time`, add a gait clock.
