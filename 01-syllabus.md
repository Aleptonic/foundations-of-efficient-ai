---
title: "Home Course: Foundations of Efficient AI — Syllabus"
date: 2026-12-10
term: Dec 2026 – Apr 2027 (17 weeks)
supersedes: earlier Week 1 plan (Drill 1 now starts in Week 6)
status: v1 syllabus. Module 0 readings at section level, verify in Week 0.
tags: [course, syllabus, upskilling, foundations]
---

# Foundations of Efficient AI
### A self-run university course · 17 weeks · ≤7 h/week

*The spine of the AI Field Atlas, taught the way top programmes teach it: a foundations module first, then the core units, with problem sets, labs, quizzes and exams.*

---

## 1. How this course is modelled

Three real course designs, combined:

| Borrowed from | What it does | How it shows up here |
|---|---|---|
| **CMU 10-606 / 10-607** (Mathematical and Computational Foundations for ML) | A short pre-course where students practise the maths ML needs, plus a separate computational mini on turning maths into programs | **Module 0** (Weeks 0–5): maths foundations + NumPy labs, before any ML unit |
| **Stanford CS229** | An ungraded Problem Set 0 in week 1; TA review lectures on linear algebra and probability in the first two weeks; take-home midterm | **PS0 diagnostic** (Week 0), review weeks, take-home exams |
| **MIT 6.390** | Each week: read notes → easy exercises on the reading → recitation → lab → homework | The **weekly loop** in Section 3 |
| **MIT 18.06 / 18.06SC** | Self-study format: problem sets and exams *with solutions* to check yourself | Self-grading against solutions; exams closed-book |

## 2. Course structure

| Part | Weeks | Content | Gate |
|---|---|---|---|
| **Module 0: Foundations** | 0–5 | Orientation + PS0, linear algebra I & II, vector/matrix calculus + optimization basics, probability & statistics | **Qualifier** (Week 5): ≥70% in each area to proceed |
| **Part 1: Core units** | 6–10 | Unit 1 Likelihood → loss · Unit 2 Optimization · Unit 3 Softmax & information · Unit 4 Backprop (2 weeks) | **Midterm** (Week 11) |
| **Part 2: Efficient AI units** | 12–15 | Unit 5 Priors & generalization · Unit 6 Low rank · Unit 7 Attention · Unit 8 Numerics & quantization | **Final** (Week 16) |
| **Capstone** | 16–17 | End-to-end compression study (Section 8) | Written report |
| **Path checkpoint** | end of 17 | Choose Path A / B / C (see Atlas) using the evidence from this course | — |

Units 1–8 are detailed in **03-units-1-8.md** (core/stretch split, verified readings). Module 0 is detailed below.

## 3. The weekly loop (every week, same shape)

| Component | Slot (Weekly Rhythm) | Time | What you do |
|---|---|---|---|
| **Lecture = reading** | Mon 10:00 | ~1.5 h | Read the assigned sections with a pen. Optional video. Write a ½-page "lecture notes" summary in your own words. |
| **Exercises** | Mon, after reading | ~0.5–1 h | Short checks on the reading (book end-of-section exercises). Easy on purpose: they prove you did the reading. |
| **Problem set (pen)** | Wed 10:00 | ~2.5 h | Derivations and proofs, **blind first** (no notes), then check against the checklist/solutions. Log misses. |
| **Lab (code)** | Thu 10:00 | ~2 h | NumPy implementation + verification tests. Builds the course toolkit you reuse later. |
| **Recitation** | end of Thu | ~15 min | Explain the week's hardest idea in one written paragraph, as if teaching it. |
| **Quiz** | Fri review slot | ~30 min | Closed-book, AI as examiner on the JEPA rubric (conceptual /7, formulation /9, critical /4). Log scores. |

**Time budget:** ~7 h/week. During this course, Thursday's exploration slot becomes the lab slot; exploration triage moves to **once every two weeks**, in Thu's last 30 min. PhonoFix keeps Tue (3 h) + Fri (1 h). Total stays ≤12 h.

**Minimum week (if life eats it):** reading + problem set only (~4 h). The lab rolls into the next week. Never restart the course; continue.

## 4. Course policies

- **AI policy (the honour code).** AI is a TA, never an author. Allowed: hints after a 25-minute honest attempt, explaining a concept *after* you've tried, writing verification harnesses, examining you. Not allowed: writing your derivations, writing lab code you then read, or showing solutions before your attempt.
- **Stuck rule.** 25 minutes stuck → write down exactly where and why → ask for a *hint*, not the answer → try again.
- **Solutions.** Check only after a complete attempt. Every miss goes in the error log with its category: *concept*, *formulation*, *algebra*, *code*.
- **Exams.** Closed-book, timed, done in one sitting. Scored against solutions, honestly.
- **Notebook.** Handwritten problem sets photographed into Obsidian; labs in one Git repo (`foundations-lab/`) with tests. Keep it private for now; decide at the end whether it becomes a public artifact.

## 5. Assessment (for tracking, not for pride)

| Component | Weight | Why |
|---|---|---|
| Problem sets | 30% | The formulation muscle |
| Labs | 25% | The implementation muscle |
| Quizzes | 10% | Retention |
| Qualifier + midterm + final | 25% | Can you do it cold, without notes? |
| Capstone | 10% | Can you put it together on something real? |

**The number that matters most:** formulation score (/9) on quizzes and exams. Baseline 3/9 (JEPA quiz, Dec 2026). Target ≥7/9 by the final.

---

## 6. Module 0: Foundations (Weeks 0–5)

**Primary text:** Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* (free PDF: mml-book.github.io). One book for all of Module 0, the same book Unit 6 uses.
**Review notes:** Stanford CS229 *Linear Algebra Review and Reference* and *Probability Theory Review* (cs229.stanford.edu, section notes).
**Problem bank with solutions:** MIT 18.06SC problem sets and exams (ocw.mit.edu), for linear algebra self-checking.
**Optional videos:** Strang's 18.06 lectures (OCW); 3Blue1Brown *Essence of Linear Algebra* for geometric intuition.
**Reference while working:** Murphy, *Probabilistic ML: An Introduction*, Ch. 2–4 (probability, multivariate models, statistics).

*Section numbers below follow the MML book's chapter structure. Confirm them against the PDF in Week 0.*

### Week 0 — Orientation, PS0 diagnostic, computational warm-up
- **Lecture:** read this syllabus; skim MML Ch. 1 and the contents of Ch. 2–7.
- **PS0 (ungraded diagnostic, Appendix A):** 2 h, closed-book. Its job is to tell you which Module 0 weeks need the most attention.
- **Lab 0 — NumPy fluency:** shapes and broadcasting; vectorize mean, variance and covariance with no Python loops; `einsum` for batched products; time a loop vs vectorized version; set up `foundations-lab/` with `pytest`.
- **Deliverable:** PS0 score per area + repo skeleton.

### Week 1 — Linear algebra I: spaces, maps, projections
- **Lecture:** MML Ch. 2 (systems of equations, matrices, vector spaces, linear independence, basis and rank, linear maps) and Ch. 3 (norms, inner products, angles and orthogonality, orthonormal bases, orthogonal projections).
- **Exercises:** MML end-of-chapter exercises for Ch. 2 and 3 (pick ~6).
- **Problem set 1 (pen):** rank–nullity on a concrete matrix; prove a projection matrix is idempotent and symmetric; derive the projection of **b** onto the column space of A and show it gives the normal equations; prove orthogonal matrices preserve norms.
- **Lab 1:** Gram–Schmidt; projection onto a column space; least squares via your projection vs `np.linalg.lstsq`; plot what a 2×2 matrix does to the unit square.
- **Toolkit gained:** `project()`, `gram_schmidt()`.

### Week 2 — Linear algebra II: eigen, PSD, decompositions
- **Lecture:** MML Ch. 4 (determinant and trace, eigenvalues and eigenvectors, Cholesky, eigendecomposition and diagonalization, SVD *intuition only*; the proofs come in Unit 6).
- **Exercises:** MML Ch. 4 exercises (~6); one 18.06SC problem set on eigenvalues, checked against its solutions.
- **Problem set 2:** prove symmetric matrices have real eigenvalues and orthogonal eigenvectors; show AᵀA is PSD; relate trace and determinant to eigenvalues; show how the condition number controls error amplification in solving Ax = b.
- **Lab 2:** power iteration for the top eigenvector (compare to `np.linalg.eigh`); PSD test via attempted Cholesky; condition-number experiment (perturb b, measure the change in x); SVD of a greyscale image at ranks 5, 20, 50 (a preview of Unit 6).
- **Toolkit gained:** `power_iteration()`, `is_psd()`.

### Week 3 — Vector and matrix calculus, optimization basics
- **Lecture:** MML Ch. 5 (partial derivatives and gradients, gradients of vector-valued functions, gradients of matrices, useful identities, multivariate Taylor) and Ch. 7 (gradient descent, constrained optimization and Lagrange multipliers, convexity).
- **Exercises:** MML Ch. 5 exercises (~6). Keep the *Matrix Cookbook* (Petersen & Pedersen) open as a reference, not a crutch.
- **Problem set 3:** gradients of aᵀx, xᵀAx, ‖Ax − b‖², log-sum-exp, and softplus, with every shape written out; Jacobian of an elementwise function; chain rule for f(g(x)) with matrices; second-order Taylor of a quadratic; Lagrange multipliers to maximize vᵀSv subject to ‖v‖ = 1 (you'll meet this again in Unit 6).
- **Lab 3:** **the course's finite-difference gradient checker** (central differences, relative error, reused in every later unit); GD on a 2-D quadratic with contour plot; compare well- and ill-conditioned cases.
- **Toolkit gained:** `grad_check()`. The most-used function in the course.

### Week 4 — Probability and statistics
- **Lecture:** MML Ch. 6 (probability spaces, discrete and continuous distributions, sum rule, product rule and Bayes, summary statistics and independence, the Gaussian, change of variables). CS229 *Probability Theory Review* and the multivariate Gaussian notes as review.
- **Exercises:** MML Ch. 6 exercises (~6).
- **Problem set 4:** expectation and variance of a sum; Var(XY) for independent zero-mean variables (you'll need this in Unit 7); Bayes on a sensor false-alarm problem; marginal and conditional of a 2-D Gaussian; MLE of a Gaussian's mean and variance, and of a Bernoulli p; why the MLE of the variance is biased.
- **Lab 4:** law of large numbers and central limit theorem by simulation; sample a multivariate Gaussian via your Cholesky; fit Gaussian and Bernoulli MLEs to data; a bootstrap confidence interval.
- **Toolkit gained:** `sample_mvn()`, `bootstrap_ci()`.

### Week 5 — Consolidation and the Qualifier
- **Mon–Wed:** redo every problem-set item in your error log, blind.
- **Thu: Qualifier exam** (2 h, closed-book, take-home, one sitting): four sections (linear algebra, decompositions, calculus, probability), 25% each. Questions generated by AI examiner from Module 0 topics, solutions revealed only after submission.
- **Gate:** ≥70% in every section. Any section below → one extra week on that area only (counts as Week 5b), then retest that section.

---

## 7. Parts 1 and 2: Core units (Weeks 6–15)

Each unit follows the weekly loop. Full detail (readings, blind problem sets, lab specs, tests, break experiments, quiz banks) is in **03-units-1-8.md**; marking schemes are in **04-EXAMINER-ONLY-answer-keys.md**. **Do core in the week; stretch only if finished early.** The derivation checklist is now the *problem-set marking scheme*: derive blind first, then mark yourself against it.

| Week | Unit | Primary reading | Core lab | Uses toolkit from |
|---|---|---|---|---|
| 6 | 1 Likelihood → loss | Murphy 4.2.7, 10.2, 11.2, 11.6.1 | OLS, logistic GD, Laplace subgradient; outlier experiment | grad_check, sample_mvn |
| 7 | 2 Optimization | Goh, *Why Momentum Really Works*; Kingma & Ba §2–3 | GD + Adam; stability threshold; ill-conditioned comparison | power_iteration |
| 8 | 3 Softmax & information | Murphy 2.5.3–2.5.4, 6.1–6.2, 10.3 | Stable softmax/log-softmax, CE gradient; float16 break | grad_check |
| 9–10 | 4 Backprop (two weeks) | Baydin et al. §3; Murphy 13.3 | Scalar autograd + hand-written MLP backward; linear-collapse experiment | grad_check |
| **11** | **Midterm** (Units 1–4) + catch-up | — | — | — |
| 12 | 5 Priors & generalization | Murphy 4.7.6, 11.3.1, 11.4.1; Guo et al. §2–3 | Ridge, lasso CD, ECE; sparse ridge vs lasso | bootstrap_ci |
| 13 | 6 Low rank | MML 4.5–4.6, 10.2 | Factorized layer; Eckart–Young check; rank sweep | gram_schmidt, Lab 2 SVD |
| 14 | 7 Attention | Vaswani §3.2.1, Table 1; Murphy 15.4–15.5.1 | Attention + causal mask; d_k sweep | Unit 3 softmax |
| 15 | 8 Numerics & quantization | Nagel et al. §2.1–2.2; Goldberg §1–2 | Affine quantizer, int32 matmul; INT8 vs INT4 | Unit 4/6 MLP |

**Midterm (Week 11):** 2 h closed-book. One derivation per unit, one "what breaks if…" question per unit.
**Final (Week 16):** 2.5 h closed-book, all units, weighted towards Units 5–8 and formulation questions.

## 8. Capstone (Weeks 16–17)

**Compress a real small model and write it up like a paper.** Suggested: take a small trained model (your Unit 4/6 MLP as the fallback; a small ASR model such as Whisper-tiny if you want it to feed PhonoFix) and apply what Units 5–8 built:
1. Low-rank factorization of the largest layers (Unit 6).
2. INT8 and mixed INT8/INT4 post-training quantization (Unit 8).
3. Measure accuracy, size, MACs and ECE before and after (Unit 5).
4. A 3–4 page write-up: objective, method, results table, what broke and why.

This is the first piece of public evidence in the Path A direction, if you choose to publish it.

---

## Appendix A — PS0: Diagnostic (ungraded, 2 h, closed-book)

*Do it cold. Mark each answer ✓ (confident), ~ (shaky), ✗ (couldn't). The ✗s decide where Module 0 time goes. Solutions: in 04-EXAMINER-ONLY-answer-keys.md, for the examiner after you finish.*

**Linear algebra**
1. For A = [[1, 2], [2, 4], [3, 6]], give the rank, a basis for the column space, and a basis for the null space.
2. Show that if Q has orthonormal columns, then ‖Qx‖₂ = ‖x‖₂.
3. Write the projection of b onto the line spanned by a, and prove the residual is orthogonal to a.
4. A symmetric 2×2 matrix has eigenvalues 1 and 9. What is its condition number, and what do its level sets xᵀAx = 1 look like?

**Calculus**
5. Compute ∇ₓ of f(x) = xᵀAx for a non-symmetric A. What simplifies when A is symmetric?
6. Compute ∇_w of ‖Xw − y‖₂², stating the shape of every term.
7. Write the derivative of σ(z) = 1/(1 + e⁻ᶻ) in terms of σ(z).
8. Using a Lagrange multiplier, find the maximum of x + y subject to x² + y² = 1.

**Probability & statistics**
9. X and Y independent, Var(X) = 4, Var(Y) = 9. Find Var(2X − Y + 3).
10. A sensor fault occurs in 1% of machines. A test detects it 95% of the time and false-alarms 5% of the time. Given a positive test, what is the probability of a fault?
11. Write the log-likelihood of N i.i.d. Bernoulli(p) observations and find the MLE of p.
12. State the central limit theorem in one sentence, and one condition under which it fails.

**Computation**
13. Without loops, compute the N×N matrix of pairwise squared Euclidean distances between rows of X (N×d) in NumPy. Write the identity you used.
14. Why can `np.exp(1000)` break a softmax, and what one-line change avoids it?

**Scoring:** 3–4 ✓ per area = refresher pace. 0–1 ✓ in an area = spend the extra time there and take the Week 5b option without guilt.

## Appendix B — Calendar

| Week | Dates (Mon) | Content |
|---|---|---|
| 0 | 14 Dec 2026 | Orientation, PS0, Lab 0 |
| 1 | 21 Dec | Linear algebra I *(holiday week: a minimum week is fine)* |
| 2 | 28 Dec | Linear algebra II |
| 3 | 4 Jan 2027 | Calculus + optimization basics |
| 4 | 11 Jan | Probability & statistics |
| 5 | 18 Jan | Consolidation + **Qualifier** |
| 6 | 25 Jan | Unit 1 |
| 7 | 1 Feb | Unit 2 |
| 8 | 8 Feb | Unit 3 |
| 9–10 | 15 Feb | Unit 4 |
| 11 | 1 Mar | **Midterm** + catch-up |
| 12 | 8 Mar | Unit 5 |
| 13 | 15 Mar | Unit 6 |
| 14 | 22 Mar | Unit 7 |
| 15 | 29 Mar | Unit 8 |
| 16 | 5 Apr | **Final** + capstone start |
| 17 | 12 Apr | Capstone write-up · Path checkpoint |

Dates slide if a gate is repeated. The order never changes.

## Sources for the course design

- CMU 10-606/607 course pages (cs.cmu.edu/~10606, ~10607): purpose and split of the maths and computational foundations minis.
- Stanford CS229 syllabi (cs229.stanford.edu): Problem Set 0, linear algebra and probability review sections, take-home midterm.
- MIT 6.390 course info (introml.mit.edu): weekly pedagogy of notes, exercises, recitation, lab, homework.
- MIT OCW 18.06 / 18.06SC (ocw.mit.edu): problem sets and exams with solutions for self-study.
