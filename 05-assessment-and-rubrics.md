---
title: Assessment and rubrics
course: Foundations of Efficient AI
---

# Assessment and rubrics

## 1. The quiz rubric (every weekly quiz)

Five questions, closed-book, ~30 minutes, answered in writing:
1 conceptual · 2 formulation · 1 critical reasoning · 1 deployment/bridge.

| Dimension | Points | Covers | Full marks means |
|---|---|---|---|
| **Conceptual** | /7 | Conceptual question (4) + deployment question (3) | Correct mechanism, precise terms, no hand-waving, right distinctions (e.g. acoustic vs semantic, physical vs perceived) |
| **Formulation** | /9 | Two formulation questions (4.5 each) | Objects defined, assumptions stated, equation correct, every symbol and shape defined, steps justified |
| **Critical reasoning** | /4 | "What breaks if…" question | Identifies the failure, explains the mechanism, quantifies it where possible |
| **Total** | /20 | | |

**Formulation scoring guide (per 4.5-point question)**
- 4.5 — correct, complete, every symbol defined, assumptions explicit.
- 3 — correct structure, one missing definition or unjustified step.
- 1.5 — right idea, wrong or incomplete maths.
- 0 — no operational formulation (words or intuition only), or a different problem solved.

**Automatic deductions the examiner always names**
- Reaching for an abstraction (manifold, topology, "shape", "global context") without defining it operationally.
- Answering a different question from the one asked.
- Using complexity, difficulty or model size as evidence that something works.
- Missing shapes on any matrix expression.

## 2. Problem-set marking

- Each prompt is marked against the scheme in file 04: **✓** complete and justified, **~** right result with a gap, **✗** wrong or not attempted.
- Problem-set score = (✓ + 0.5·~) / number of core prompts.
- Every ~ and ✗ goes into the error log with a category:
  - **concept**: misunderstood what the object is;
  - **formulation**: couldn't write it as maths;
  - **algebra**: maths slip;
  - **code**: correct maths, broken implementation.

## 3. Lab marking

- Core tests passing = 70%. Break experiment with a written prediction made *before* running = 30% (prediction graded on reasoning, not on being right).
- Code review checks: no forbidden imports in implementation files, vectorized where reasonable, functions match the spec signatures.
- The tutor never writes implementation code. It may write or fix test harnesses.

## 4. Exams

All exams: closed-book, timed, one sitting, handwritten (photographed) or typed. The examiner generates fresh questions from the blueprint below; solutions are released only after submission.

### Qualifier (Week 5) — 2 h, 100 points
| Section | Points | Content |
|---|---|---|
| Linear algebra I | 25 | 1 computation (rank/null space/projection) · 1 proof · 1 concept |
| Linear algebra II | 25 | 1 eigen/PSD computation · 1 proof · 1 concept (conditioning or SVD intuition) |
| Calculus & optimization | 25 | 1 matrix gradient with shapes · 1 Lagrange problem · 1 Taylor/convexity question |
| Probability & statistics | 25 | 1 Bayes computation · 1 MLE derivation · 1 expectation/variance proof |

**Gate:** ≥ 70% (17.5/25) in *every* section. Any section below → Week 5b on that area only, then a re-test of that section with new questions.

### Midterm (Week 11) — 2 h, 100 points
- Units 1–4, 25 points each: one derivation (15) + one "what breaks if…" (10).
- At least half the derivation points are formulation points under the rubric above.

### Final (Week 16) — 2.5 h, 100 points
- Units 1–4: 30 points (one short derivation each, 7.5).
- Units 5–8: 60 points (one derivation 10 + one critical question 5, per unit).
- One synthesis question: 10 points (e.g. combine low rank + quantization + calibration for a stated deployment budget).

## 5. Capstone (Weeks 16–17)

| Criterion | Weight |
|---|---|
| Objective stated as a measurable quantity before any experiment | 20% |
| Method correct and justified with course maths | 25% |
| Results: accuracy, size, MACs, ECE, before vs after, in one table | 25% |
| "What broke and why": at least two honest failure analyses | 20% |
| Writing: 3–4 pages, a reader could reproduce it | 10% |

## 6. Course weights (tracking only)

Problem sets 30% · Labs 25% · Quizzes 10% · Exams 25% · Capstone 10%.

**Headline metric:** formulation score, as % of available formulation points, per week. Baseline 33% (3/9). Target ≥ 78% (7/9) by the final.
