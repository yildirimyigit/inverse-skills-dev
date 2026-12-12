| Run | Selected at | Test: target | Test: contract | Fence not held at stop | Complete goal (Stage 4) | 95% interval | Relearned | Positive-only plan: G+ / G |
|---|---|---|---|---|---|---|---|---|
| with fences, SAC seed 0 | 5k | 0/50 | 0/50 | 50 | 0/50 (0) | [0, 7]% | no plan | 0 / 0 |
| with fences, SAC seed 1 | 50k | 50/50 | 50/50 | 0 | 50/50 (50) | [93, 100]% | 50/50 | 50 / 0 |
| with fences, SAC seed 2 | 30k | 50/50 | 50/50 | 0 | 49/50 (49) | [90, 100]% | 49/50 | 49 / 0 |
| with fences, SAC seed 3 | 45k | 50/50 | 50/50 | 0 | 50/50 (50) | [93, 100]% | 50/50 | 50 / 0 |
| target only, SAC seed 0 | 5k | 50/50 | 50/50 | 0 | 50/50 (50) | [93, 100]% | — | — |
| target only, SAC seed 1 | 5k | 0/50 | 0/50 | 50 | 0/50 (0) | [0, 7]% | — | — |
| target only, SAC seed 2 | 5k | 0/50 | 0/50 | 50 | 0/50 (0) | [0, 7]% | — | — |
| target only, SAC seed 3 | 5k | 0/50 | 0/50 | 50 | 0/50 (0) | [0, 7]% | — | — |
| scripted securing grasp | — | — | — | — | 50/50 (50) | [93, 100]% | — | — |
| scripted, positive-only plan | — | — | — | — | 0/50 (0) | [0, 7]% | — | 50 / 0 |
| library only | — | — | — | — | 0/50 (0) | [0, 7]% | — | — |

Each run at its validation-selected checkpoint (budget 60k unless the pre-registered rule extended it), on 50 final test configurations (4000-4049) that no earlier SocketPeg run used. Target and contract are judged where the executive stops the skill; the complete signed restoration goal is judged robustly after the planned inverse (Boolean in brackets). Training used a start-state curriculum; validation, test and execution start at the 60 mm handoff. Wilson intervals per run; four runs per condition do not support strong statistical claims.
