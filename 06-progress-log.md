---
title: Progress log
course: Foundations of Efficient AI
note: The single source of truth for where the course stands. Updated at the end of every session (by the tutor if it can write to the project; otherwise the student pastes in the tutor's log block).
---

# Progress log

## Current position
- **Week:** 0
- **Part / unit:** Module 0 — Orientation
- **Next step:** Week 1 (Mon 21 Dec): MML Ch. 2–3. Carry-over: one sentence on what the covariance diagonal holds (recitation is otherwise written, from the student's own words).
- **Status:** PS0 done (self-marked 2026-12-17). MML skim done. Lab 0 tests 4/4 pass; timing done (0.4 s loop vs 0.01 s vectorized, ≈40×; predicted 30–40×); MML section numbers verified. Recitation written (`foundations-lab/labs/recitation-week0.md`), missing the diagonal point.
- **Gates passed:** —
- **Last updated:** 2026-12-19

## Plan adjustments from PS0
- PS0 result: **2 ✓ / 4 ~ / 8 ✗ of 14.** Every area has 0–1 ✓, the syllabus's "extra time, take Week 5b without guilt" band. Module 0 is relearning, not review.
- Give **extra time in every one of Weeks 1, 3 and 4** (linear algebra, calculus, probability). Week 2 was barely tested by PS0 (only Q4), so its need is unmeasured.
- Week 5b is **not pre-booked**. The Qualifier decides it; expect it to be a real possibility.
- Week 1 (21 Dec) is a holiday week and the first of the weak areas. A minimum week counts as kept, but the problem set is the part not to drop.
- Reading alone will not be enough: the Qualifier is closed-book derivation. Do each problem set **blind first**, and write the definitions each week needs (norm, inner product, projection, condition number, Lagrangian, variance rules, Bayes) from memory on one page before the problem set.
- Calibration check: Q12 was self-rated ✓ but the stated failure condition was wrong. Treat "confident" ratings as unverified until a quiz confirms them.

## Session log
| Date | Week | Session | Done | Next first action | Time |
|---|---|---|---|---|---|
| 2026-12-14 | 0 | office hours | Course overview; PS0 and Module 0 plan discussed; created `foundations-lab/` skeleton with Lab 0 tests (4 erroring, as expected) | Sit PS0 closed-book | — |
| 2026-12-17 | 0 | review | PS0 self-rated and marked; log and profile updated | Skim MML Ch. 1–7 contents, then Lab 0 | — |
| 2026-12-19 | 0 | lab | MML skim done and section numbers verified against PDF; timing done; `lab0.py` written, reviewed, 4/4 tests pass | Timing script with written prediction, then recitation | — |

## Scores
| Week | Item | Conceptual /7 | Formulation /9 | Critical /4 | Total | Notes |
|---|---|---|---|---|---|---|
| — | Baseline (JEPA quiz, Dec 2026) | 5 | 3 | 3 | 11/20 | Formulation gap identified |

| Week | Problem set (✓ / ~ / ✗) | Lab (tests passed, prediction made?) |
|---|---|---|
| 0 | PS0: ✓2 ~4 ✗8 (diagnostic, ungraded) | Lab 0: tests 4/4; prediction 30–40× made before running, measured ≈40× (loop was row-wise, half-vectorized); stated reason "parallel execution" was wrong: it is per-iteration Python interpreter overhead vs one compiled loop |

## Error log
| Date | Week | Item | Category (concept / formulation / algebra / code) | What went wrong | Fixed on (date) |
|---|---|---|---|---|---|
| 2026-12-17 | 0 | PS0 Q2: ‖Qx‖ = ‖x‖ | formulation | Could not start; definitions of norm and orthonormal columns not recalled, so nothing to derive from | |
| 2026-12-17 | 0 | PS0 Q3: projection onto a line, residual ⟂ a | concept | Theory not recalled at all | |
| 2026-12-17 | 0 | PS0 Q4: condition number, level sets of xᵀAx = 1 | concept | Both definitions not recalled | |
| 2026-12-17 | 0 | PS0 Q5, Q6: gradients of xᵀAx and ‖Xw − y‖² | formulation | Rules and shape bookkeeping not recalled | |
| 2026-12-17 | 0 | PS0 Q8: Lagrange multiplier | concept | Did not recall what a Lagrange multiplier is (reappears in Week 3 PS3 and Unit 6) | |
| 2026-12-17 | 0 | PS0 Q9: Var(2X − Y + 3) | concept | Variance rules for linear combinations of independent variables not recalled | |
| 2026-12-17 | 0 | PS0 Q10, Q11: Bayes; Bernoulli log-likelihood and MLE | formulation | Shaky; formula half-recalled, not derived | |
| 2026-12-17 | 0 | PS0 Q12: CLT failure condition | concept | Said "n < 30". That is a rule of thumb for when the approximation is good, not a condition under which the theorem fails. Also self-rated ✓ while wrong (calibration) | |
| 2026-12-17 | 0 | PS0 Q13: pairwise squared distances without loops | formulation | Reached for row echelon form: answered a different problem than the one asked | |
| 2026-12-17 | 0 | PS0 Q14: softmax with `np.exp(1000)` | concept | Right instinct (overflow, stability) but no mechanism and no one-line fix stated | |

## Toolkit status (`foundations-lab/`)
| Function | Built in | Tested | Notes |
|---|---|---|---|
| mean, variance, covariance, batched_matmul | Lab 0 | 2026-12-19, 4/4 | No loops, no np.mean/var/cov. `covariance` reuses `mean`; module docstring rewritten 2026-12-19 |
| project, gram_schmidt | Lab 1 | | |
| power_iteration, is_psd | Lab 2 | | |
| grad_check | Lab 3 | | |
| sample_mvn, bootstrap_ci | Lab 4 | | |

## Exams and gates
| Exam | Date | LA I | LA II | Calculus | Probability | Total | Gate |
|---|---|---|---|---|---|---|---|
| PS0 (diagnostic) | 2026-12-17 | Q1–4 (LA I+II together): ✓1 ~0 ✗3 | — | Q5–8: ✓1 ~0 ✗3 | Q9–12: ✓0 ~3 ✗1 | ✓2 ~4 ✗8 of 14 (Computation Q13–14: ✓0 ~1 ✗1) | — |
| Qualifier | | /25 | /25 | /25 | /25 | /100 | ≥17.5 each |

| Exam | Date | Score | Formulation % | Notes |
|---|---|---|---|---|
| Midterm | | /100 | | |
| Final | | /100 | | |

## Parked ideas (filed, not pursued)
| Date | Idea | Atlas node | Tag | Revisit at |
|---|---|---|---|---|
| | | | | |
