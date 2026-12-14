---
title: Units 1–8 — Core and Stretch
course: Foundations of Efficient AI
weeks: 6–15 (Unit 4 spans two weeks; midterm in Week 11)
status: v1. Readings verified 9 Dec 2026 (Murphy TOC, Nagel et al.). Marking schemes and answers live in 04-EXAMINER-ONLY-answer-keys.md.
---

# Units 1–8

## How to use this file

- **Core** fits the ~7 h week. **Stretch** only if core is finished early, or after Week 17.
- **Problem sets are blind prompts.** They state the setup and what to produce, never the result. Derive on paper first; the examiner marks you against the scheme in file 04.
- **Labs:** NumPy only for your implementations. Install PyTorch, scikit-learn and SciPy in a *separate* `verify` environment used only by tests, so your code can't import them by accident.
- **Break experiments:** write your prediction *before* running anything. The prediction is graded, not just the result.
- **Toolkit from Module 0** (`grad_check`, `power_iteration`, `sample_mvn`, `bootstrap_ci`, `project`, `gram_schmidt`) is reused throughout.
- **Fallback model for Units 6 and 8:** if your Unit 4 engine isn't trained well enough, use a plain-NumPy or PyTorch-trained 64→128→10 MLP on `sklearn.datasets.load_digits`. Those units are about compression, not training.

### Sources used (10, all free)

| Short name | Full reference |
|---|---|
| Murphy | K. P. Murphy, *Probabilistic Machine Learning: An Introduction*, free draft PDF, probml.github.io/pml-book/book1.html |
| DL book | Goodfellow, Bengio & Courville, *Deep Learning*, deeplearningbook.org |
| MML | Deisenroth, Faisal & Ong, *Mathematics for Machine Learning*, mml-book.github.io |
| Goh | G. Goh, "Why Momentum Really Works", Distill 2017, distill.pub/2017/momentum |
| Adam | Kingma & Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, arxiv.org/abs/1412.6980 |
| Baydin | Baydin et al., "Automatic Differentiation in Machine Learning: a Survey", JMLR 18(153), 2018 |
| Guo | Guo et al., "On Calibration of Modern Neural Networks", ICML 2017, arxiv.org/abs/1706.04599 |
| Vaswani | Vaswani et al., "Attention Is All You Need", NeurIPS 2017, arxiv.org/abs/1706.03762 |
| Nagel | Nagel et al., "A White Paper on Neural Network Quantization", 2021, arxiv.org/abs/2106.08295 |
| Goldberg | D. Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", ACM Computing Surveys 1991 |

Murphy section numbers and starting pages were checked against the official TOC. If you use the printed MIT Press edition, navigate by section number.

---

## Unit 1 — Likelihood → Loss (Week 6)

**Why:** every loss is a noise model in disguise. This unit makes that concrete.

**Readings**
- Primary: Murphy §4.2.7 (p. 110) MLE for linear regression; §10.2.1–10.2.3 (pp. 333–336) binary logistic regression and its MLE; §11.2 (p. 365) least squares; §11.6.1 (p. 396) Laplace likelihood.
- Support: DL book §5.5 (pp. 129–132) maximum likelihood estimation.

**Learning objectives**
1. Derive a loss function from a stated noise model.
2. Derive gradients of regression and classification losses in matrix form.
3. Predict how a change of likelihood changes robustness.

**Exercises (Monday, ~10 min each)**
- Differentiate $f(w)=\|Xw-y\|_2^2$ and state the shape of every intermediate term.
- Write the Gaussian pdf and Bernoulli pmf; take the log of a product of N i.i.d. terms.
- Show $\sigma'(z)=\sigma(z)(1-\sigma(z))$ and $1-\sigma(z)=\sigma(-z)$.
- State the second-order condition for convexity and check it on a 1-D quadratic.

**Problem set 1 (pen, blind)**

*Core*
- **P1.** Assume $y_i = w^\top x_i + \epsilon_i$ with $\epsilon_i \sim \mathcal N(0,\sigma^2)$ i.i.d. Write the negative log-likelihood and the objective you minimize over $w$. Does $\sigma$ change the minimizer?
- **P2.** Find the closed-form minimizer of P1's objective. State exactly when it exists and is unique.
- **P3.** Assume $y_i \mid x_i \sim \text{Bern}(\sigma(w^\top x_i))$, $y_i\in\{0,1\}$. Write the average NLL.
- **P4.** Derive the gradient of P3's loss in matrix form using $X$, $y$ and the vector of predicted probabilities.
- **P5.** Replace the Gaussian noise in P1 with $\text{Laplace}(0,b)$. Derive the resulting loss and give a valid subgradient where a residual is exactly zero.

*Stretch*
- **S1.** Compute the Hessian of P3's loss and prove it is positive semi-definite everywhere.
- **S2.** Heteroscedastic noise: $y_i \mid x_i \sim \mathcal N(w^\top x_i, \sigma_i^2)$ with known $\sigma_i$. Derive the loss.

**Lab 1**

*Core functions*
- `fit_ols_closed_form(X, y) -> w`: X (N,d) with bias column, y (N,). Use `np.linalg.solve`, never an explicit inverse.
- `logistic_loss_and_grad(w, X, y) -> (loss, grad)`: mean BCE and gradient (d,). Use a stable log-sigmoid so log(0) never occurs.
- `fit_logistic_gd(X, y, lr, n_steps) -> (w, loss_history)`.
- `fit_laplace_subgrad(X, y, lr0, n_steps) -> (w, loss_history)`: mean absolute error by subgradient descent with step $\eta_t=\eta_0/\sqrt t$.

*Core tests*
- Gradient check of `logistic_loss_and_grad` with your `grad_check` (central differences, ε = 1e-6) on 5 random w; max abs error < 1e-7.
- Synthetic recovery: N = 2000, d = 5, σ = 0.2, known $w_{true}$; OLS within 0.03 per coordinate and within 1e-10 of `np.linalg.lstsq`.

*Stretch tests*
- Parity with `sklearn.linear_model.LogisticRegression(penalty=None, fit_intercept=False, tol=1e-9)` on a non-separable 2-D set; run your GD to gradient norm < 1e-5 (or compare against a Newton solve); `atol=1e-4`.

**Break experiment (core)**
Inject outliers (magnitude 20× the clean noise std) into synthetic regression targets at fractions {0, 2, 5, 10}%. Compare OLS vs Laplace MLE.
- *Predict first:* how parameter error $\|\hat w - w_{true}\|_2$ moves for each method as the outlier fraction rises, and as outlier size doubles to 40×; why fixed-step subgradient descent oscillates near the optimum and what $\eta_0/\sqrt t$ does to the loss curve.
- *Measure:* parameter error, clean-test MSE and MAE, final oscillation amplitude.

**Common misconceptions**
1. "OLS needs Gaussian inputs." It needs Gaussian *residuals* $y\mid x$, not Gaussian $x$.
2. "Logistic MLE always has a finite solution." On separable data $\|w\|\to\infty$.
3. "MAE has a unique minimizer." It is convex but not strictly convex: with an even number of points, a whole interval of medians minimizes it.

**Quiz bank**
1. *(Conceptual)* Why do squared-error gradients grow with residual size while Laplace-loss gradients saturate? Answer geometrically and probabilistically.
2. *(Formulation)* Write the loss for heteroscedastic Gaussian regression with known per-sample variances.
3. *(Formulation)* Write the Hessian of binary logistic NLL using $X$ and a diagonal matrix $S$; define every entry of $S$.
4. *(Critical)* What happens to $\|w\|$, the logits and float BCE if `fit_logistic_gd` runs 100,000 steps on linearly separable data with no regularization?
5. *(Deployment)* An edge vibration-monitoring model sees sensor spikes in 3% of telemetry. Would a model trained with Gaussian NLL misbehave, under what conditions, and does switching the likelihood change inference latency?

**Bridge:** the loss you train with encodes a noise model; heavy-tailed industrial data changes robustness at zero inference cost. The logistic Hessian $X^\top S X$ previews the curvature that later decides which weights tolerate low-bit quantization.

---

## Unit 2 — Optimization (Week 7)

**Why:** step-size limits, conditioning and Adam's internals, derived exactly on a quadratic.

**Readings**
- Primary: Goh, "Why Momentum Really Works": sections *First Steps: Gradient Descent*, *The Dynamics of Momentum*, *The Critical Damping Coefficient*.
- Support: Adam paper, §2 (Algorithm 1) and §3 (bias correction). DL book §4.2 (conditioning), §8.3.2 (momentum), §8.5.3 (Adam).

**Learning objectives**
1. Decompose gradient descent on a quadratic into independent eigenmodes.
2. Derive the stability bound on the learning rate.
3. Derive why Adam needs bias correction.

**Exercises**
- Diagonalize a symmetric PD matrix $A=Q\Lambda Q^\top$ and show $A^k=Q\Lambda^kQ^\top$.
- Gradient and Hessian of $f(w)=\tfrac12 w^\top Aw-b^\top w$.
- Closed form of $\sum_{i=1}^t\beta^{t-i}$.
- Interpret the condition number as the aspect ratio of elliptical level sets.

**Problem set 2 (pen, blind)**

*Core*
- **P1.** For $f(w)=\tfrac12 w^\top Aw-b^\top w$ with $A\succ0$, rewrite gradient descent in the eigenbasis of $A$ around the optimum. What does each coordinate do per step?
- **P2.** From P1, derive the range of learning rates for which GD converges along every direction.
- **P3.** Unroll Adam's second-moment EMA $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ from $v_0=0$. Take expectations assuming stationary $\mathbb E[g^2]$ and derive the correction that makes it unbiased.
- **P4.** With $\epsilon=0$, how does Adam's step change if every gradient is multiplied by a positive constant $c$?

*Stretch*
- **S1.** Find the fixed learning rate minimizing the worst-case contraction factor, and that factor as a function of $\kappa$.
- **S2.** Write heavy-ball momentum as a 2×2 linear recurrence per eigenmode and find how its stability ceiling on $\eta$ depends on $\beta$.

**Lab 2**

*Core functions*
- `quadratic_obj_grad(w, A, b) -> (f, grad)`.
- `run_gd(grad_fn, w0, lr, n_steps) -> trajectory (n_steps+1, d)`.
- `run_adam(grad_fn, w0, lr, beta1=0.9, beta2=0.999, eps=1e-8, n_steps=500, bias_correction=True) -> trajectory`.

*Stretch functions:* `run_momentum(grad_fn, w0, lr, beta, n_steps)`.

*Core tests*
- Threshold test: $A=\text{diag}(1,100)$, $b=0$, $w_0=[1,1]$. At $\eta = 1.99/100$ GD converges; at $2.0/100$ it oscillates at constant norm; at $2.01/100$ it diverges.
- Closed-form check: GD iterates match the analytical per-eigenmode formula over 50 steps to < 1e-12.

*Stretch tests:* parity with `torch.optim.Adam` over 20 steps, `atol=1e-6`.

**Break experiment (core)**
20-D quadratic, eigenvalues log-spaced from 1 to $10^4$. Run GD at its best fixed rate, and Adam with and without bias correction at $\beta_2\in\{0.999, 0.9999\}$.
- *Predict first:* roughly how many iterations GD needs to cut error 1000×; the size of Adam's very first step without bias correction at each $\beta_2$, relative to with it.
- *Measure:* steps to $f(w)-f(w^*)<10^{-6}$; error decay along the smallest vs largest eigen-directions; the step-1 size ratio.
- *Stretch:* add momentum at β = 0.9 and at the optimal Polyak β.

**Common misconceptions**
1. "Momentum only damps oscillation." It speeds convergence (κ → √κ dependence) and widens the stable step range, while adding its own ripples.
2. "Bias correction only matters when $m_t$ is small." Without it, step 1 is inflated by $(1-\beta_1)/\sqrt{1-\beta_2}$.
3. "Adam fixes any ill-conditioning." It preconditions per coordinate only; a rotated Hessian defeats it.

**Quiz bank**
1. *(Conceptual)* Why does GD shrink high-curvature error quickly but stall on low-curvature error, and why can't you just raise η?
2. *(Formulation)* Write the optimal GD contraction factor in terms of κ and the resulting iteration count to reach relative error ε.
3. *(Formulation)* Unroll $v_t$ and show why $v_t/(1-\beta_2^t)$ is unbiased under stationarity.
4. *(Critical)* Sparse gradients, $\beta_2=0.9999$, bias correction accidentally off. What happens at step 1? Give the multiplier.
5. *(Deployment)* In quantization-aware training on a memory-limited device, how do Adam's states change peak memory versus momentum SGD, and why does a large $\lambda_{max}$ predict poor post-training quantization robustness?

**Bridge:** quantization perturbs weights by Δw at a loss cost ≈ ½ΔwᵀHΔw. The Hessian spectrum you studied here is what Hessian-aware mixed-precision quantization uses.

---

## Unit 3 — Information Theory and Softmax (Week 8)

**Why:** cross-entropy, KL and numerically safe softmax underpin every classifier, distillation and quantization calibration.

**Readings**
- Primary: Murphy §2.5.3–2.5.4 (pp. 53–54) multiclass logistic regression and the log-sum-exp trick; §6.1.1–6.1.2 (pp. 199–201) entropy and cross-entropy; §6.2.1–6.2.6 (pp. 205–208) KL divergence, non-negativity, KL and MLE, forward vs reverse KL; §10.3 (p. 344) multinomial logistic regression.
- Support: DL book §3.13 (information theory), §4.1 (overflow and underflow).

**Learning objectives**
1. Prove the core identities linking entropy, cross-entropy and KL.
2. Derive the softmax Jacobian and the cross-entropy gradient.
3. Implement softmax that survives extreme logits and low precision.

**Exercises**
- State Jensen's inequality for a concave function and when equality holds.
- Compute $\partial/\partial z_k$ of $\ln\sum_j e^{z_j}$.
- Show softmax is invariant to adding a constant and how dividing by T changes sharpness.
- float16's largest finite value is 65504. Compute ln(65504) to one decimal.

**Problem set 3 (pen, blind)**

*Core*
- **P1.** Define entropy, cross-entropy and KL divergence for discrete distributions, and find the identity that links all three.
- **P2.** Prove KL divergence is non-negative and state when it is zero.
- **P3.** Derive the full Jacobian of softmax and write it in matrix form.
- **P4.** For one-hot target y and logits z = Wx + b, derive ∂L/∂z for cross-entropy loss, then the batched gradient for W.
- **P5.** Prove the max-shift identity for log-sum-exp and derive a numerically stable log-softmax.

*Stretch*
- **S1.** Show that minimizing empirical cross-entropy is equivalent to minimizing KL from the empirical distribution and to maximizing likelihood.
- **S2.** For a soft (non-one-hot) target q, derive the gradient of cross-entropy with respect to the logits.

**Lab 3**

*Core functions*
- `logsumexp(z, axis=-1, keepdims=False)`: max-shifted.
- `softmax_naive(z)` and `softmax_stable(z)`, preserving input dtype.
- `log_softmax_stable(z)`: computes z − logsumexp(z) directly, never log(softmax(z)).
- `softmax_ce_loss_and_grad(W, b, X, y_int) -> (loss, dW, db)`.

*Stretch functions:* `entropy(p)` and `kl_divergence(p, q)` handling exact zeros via 0·log 0 = 0.

*Core tests*
- Parity with `scipy.special.logsumexp` and `scipy.special.softmax` on logits spanning [−1000, 1000] in float64, `atol=1e-12`.
- Gradient check of dW and db, max error < 1e-7.

*Stretch tests:* on 1,000 random distribution pairs, KL ≥ −1e-12, asymmetry, and the P1 identity within 1e-12.

**Break experiment (core)**
Run all three softmax variants in float16 on logits scaled by s ∈ {1, 5, 10, 12, 20, 50}, both positive and negative shifts.
- *Predict first:* the logit at which `exp` overflows in float16 and naive softmax returns NaN; the negative logit at which everything underflows to 0; why log(softmax_stable(z)) can still give −inf while log_softmax_stable stays finite.
- *Measure:* the exact NaN/inf thresholds for each function, and max error vs a float64 reference.

**Common misconceptions**
1. "KL is a distance." It is asymmetric and breaks the triangle inequality. Forward KL covers modes; reverse KL seeks one.
2. "Max-shifted softmax makes log(softmax) safe." Small probabilities still underflow to 0, so log gives −inf.
3. Forgetting softmax is over-parameterized: adding the same vector to every class's weights changes nothing.

**Quiz bank**
1. *(Conceptual)* Fitting a unimodal Gaussian q to a bimodal p: how do forward and reverse KL behave differently?
2. *(Formulation)* Prove KL ≥ 0 in four lines using ln u ≤ u − 1.
3. *(Formulation)* Gradient of cross-entropy with respect to logits for a soft target q.
4. *(Critical)* In FP16 training, what breaks if cross-entropy is written as −log(softmax_stable(z)[y]) and the true class logit is 25 below the max?
5. *(Deployment)* In distillation to a small edge model, why use softmax(z/T) with T > 1, why multiply the loss by T², and how does this relate to the teacher's entropy?

**Bridge:** KL is the objective for distillation and for choosing quantization clipping ranges on activation histograms. Stable log-sum-exp and float16 limits govern softmax kernels on edge accelerators.

---

## Unit 4 — Backpropagation (Weeks 9–10)

**Why:** after this, no deep-learning training loop is a black box. Two weeks because the engine is real work.

**Readings**
- Primary: Baydin et al., §3.1 (forward mode) and §3.2 (reverse mode), including the worked evaluation-trace figures and tables.
- Support: Murphy §13.3.1–13.3.4 (pp. 432–438) forward vs reverse mode, reverse mode for MLPs, VJPs for common layers, computation graphs. DL book §6.5.

**Learning objectives**
1. Trace reverse-mode AD by hand, including fan-out.
2. Derive VJPs for linear, activation and cross-entropy layers with every shape checked.
3. Build a working reverse-mode engine and train an MLP with it.

**Exercises**
- Multivariable chain rule when x feeds two branches.
- Topological order of a diamond DAG (A→B, A→C, B→D, C→D), reversed.
- VJPs for Y = XW with respect to X and W, given upstream gradient.
- Derivatives of ReLU, tanh, xᵖ.

**Problem set 4 (pen, blind)**

*Core (Week 9)*
- **P1.** For $y=\ln x_1 + x_1x_2 - \sin x_2$ at $(2,5)$, write the forward primal trace and the reverse adjoint trace. Show what happens at a node with two consumers.
- **P2.** For a 2-layer MLP $z_1 = XW_1+b_1,\ h=\phi(z_1),\ z_2=hW_2+b_2,\ \mathcal L=\text{CE}(z_2,y)$, derive every gradient, with shapes.

*Core (Week 10)*
- **P3.** Derive the backward rule when a bias of shape (H,) is broadcast-added to an (N, H) matrix.
- **P4.** Show what an L-layer MLP becomes when φ(z) = z, and bound the rank of the resulting map.

*Stretch*
- **S1.** Compare the cost of a full gradient of $f:\mathbb R^n\to\mathbb R^m$ in forward vs reverse mode, and explain why training uses reverse mode.
- **S2.** Write the general adjoint update for a node with consumer set $\mathcal C(i)$ and what goes wrong if traversal order is violated.

**Lab 4**

*Core (Week 9): scalar engine*
- `class Value`: holds `data`, `grad`, parents, and a `_backward` closure. Ops: `+`, `-`, `*`, `**`, `log`, `sin`, `tanh`, `relu`.
- `Value.backward()`: topological sort by DFS, seed grad = 1, run `_backward` in reverse order, **accumulate with `+=`**.

*Core (Week 10): MLP with hand-written backward*
- NumPy 2-layer MLP (`forward`, `backward` written from your P2 derivation, `step`), trained on two-moons or concentric circles (N = 400).

*Stretch:* a tensor-level engine (`Tensor` with `__matmul__`, broadcasting-aware `__add__`, `log_softmax_ce`) replacing the hand-written MLP backward.

*Core tests*
- Scalar test: on P1's function at (2, 5), x1.grad = 5.5 and x2.grad = 2 − cos 5 (≈ 1.7163378), error < 1e-12.
- Diamond test: y = x·x + 3·x at x = 4 gives x.grad = 11 (this catches `=` instead of `+=`).
- Finite-difference check of every MLP parameter with `grad_check`, error < 1e-6.

*Stretch tests:* parity with PyTorch autograd on one batch of 16, `atol=1e-6`.

**Break experiment (core, Week 10)**
Train the MLP (hidden width 32) twice with identical initialization: with ReLU/tanh, and with φ(z) = z.
- *Predict first:* the best achievable accuracy on concentric circles without the nonlinearity, at any width; whether the linear network's loss is convex in (W₁, W₂).
- *Measure:* train/test accuracy, the decision boundary plot, final loss; compare W₁W₂ with a direct logistic fit from Unit 1.

**Common misconceptions**
1. Confusing autodiff with symbolic or numerical differentiation. It evaluates exact derivatives along a numeric trace.
2. Overwriting gradients instead of accumulating. Breaks any reused tensor (residuals, tied weights).
3. "A linear 2-layer net has a convex loss." The product W₁W₂ makes it non-convex, with a saddle at zero.

**Quiz bank**
1. *(Conceptual)* Why does reverse mode need to store forward activations while forward mode doesn't? Memory cost for an L-layer network?
2. *(Formulation)* For $Y=XW+\mathbf 1b^\top$ with upstream $G$, write ∂L/∂X, ∂L/∂W, ∂L/∂b.
3. *(Formulation)* Adjoint update for a node with several consumers.
4. *(Critical)* What breaks if you forget `zero_grad()` between iterations, and how does it look different from a learning rate that's too large?
5. *(Deployment)* Quantization-aware training puts `round()` in the graph. How would a straight-through estimator override `_backward` in your engine, and why is activation memory the bottleneck for on-device fine-tuning?

**Bridge:** quantization-aware training, activation checkpointing and pruning masks all modify either the forward tape or custom backward rules. You will have written both.

---

## Midterm — Week 11

See 05-assessment-and-rubrics.md. Units 1–4, 2 hours, closed-book.

---

## Unit 5 — Priors and Generalization (Week 12)

**Why:** regularization is a prior, generalization is a decomposition, and calibration is what regulated deployments audit.

**Readings**
- Primary: Murphy §4.7.6 (p. 155) bias–variance tradeoff; §11.3.1 (p. 376) ridge MAP estimate; §11.4.1 (p. 379) Laplace prior and ℓ1.
- Support: Guo et al. §2 (definitions, reliability diagrams, ECE) and §3 (Figure 2); DL book §5.4, §5.6, §7.1.

**Learning objectives**
1. Derive ridge and lasso as MAP estimates under Gaussian and Laplace priors.
2. Derive the bias–variance decomposition.
3. Measure calibration and explain why accuracy doesn't imply it.

**Exercises**
- Bayes' rule for parameters; why p(D) drops out of the MAP argmax.
- Prove $\mathbb E[(Z-c)^2]=\text{Var}(Z)+(\mathbb E Z-c)^2$.
- Sketch the ℓ2 and ℓ1 balls in 2-D.
- Explain why perfect calibration doesn't imply high accuracy.

**Problem set 5 (pen, blind)**

*Core*
- **P1.** Put a zero-mean isotropic Gaussian prior $\mathcal N(0,\tau^2I)$ on linear-regression weights with Gaussian noise σ². Derive the MAP objective and the regularization strength in terms of σ and τ.
- **P2.** Solve P1 in closed form and show the solution exists even when d > N.
- **P3.** Derive the bias–variance decomposition of expected squared test error at a fixed test point.
- **P4.** Replace the prior with an isotropic Laplace prior. Derive the objective, and for orthonormal features derive the 1-D solution operator.
- **P5.** Write binned Expected Calibration Error precisely, defining every symbol.

*Stretch*
- **S1.** Under orthonormal design, compute the exact bias and variance of the ridge estimator as functions of λ.

**Lab 5**

*Core functions*
- `fit_ridge(X, y, lam)`: solve the linear system; don't penalize the intercept.
- `fit_lasso_cd(X, y, lam, n_iters=200)`: coordinate descent with your P4 operator; don't penalize the intercept.
- `compute_ece(probs, y_true, n_bins=10) -> (ece, bin_acc, bin_conf, bin_counts)`: binary or multiclass.

*Stretch functions:* `empirical_bias_variance(fit_fn, sample_dataset_fn, x_test, f_true_test, noise_std, n_trials=500)`.

*Core tests*
- Ridge and lasso parity with `sklearn.linear_model.Ridge` and `Lasso`. Match sklearn's 1/(2N) loss scaling. `atol=1e-4`.
- ECE sanity: < 0.01 on 50,000 samples drawn exactly from their predicted probabilities; ≈ 0.40 for a model always 90% confident but 50% accurate.

*Stretch tests:* bias² + variance + noise² within 3% of test MSE, for polynomial degrees 1, 3, 9.

**Break experiment (core)**
Sparse truth: d = 50, 5 non-zero weights, N = 80. Compare ridge vs lasso over a log grid of λ.
- *Predict first:* how many exact zeros ridge produces at finite λ vs lasso; the shape of test MSE against λ, and which side is bias-dominated.
- *Measure:* exact zeros, support-recovery F1, test MSE vs λ.
- *Stretch:* logistic regression ECE across weight decay {0, 1e-4, 1e-2, 1e-1, 1}.

**Common misconceptions**
1. "L2 in the loss = weight decay, always." True for SGD; not for Adam, where the L2 gradient gets rescaled (hence AdamW).
2. "High accuracy means low ECE." Modern networks often get more accurate and less calibrated.
3. "ECE has no hyperparameters." It depends on bin count and binning scheme, and is biased at small N.

**Quiz bank**
1. *(Conceptual)* Geometrically, why does an ℓ1 prior give exact zeros and ℓ2 doesn't?
2. *(Formulation)* MAP objective for logistic regression with a Gaussian prior, and its gradient.
3. *(Formulation)* Binned ECE for a K-class classifier using top-class confidence.
4. *(Critical)* What goes wrong with 15-bin equal-width ECE when 97% of predictions lie in (0.933, 1.0]? Why can two models with equal ECE carry very different risk?
5. *(Deployment)* In credit scoring or human-in-the-loop target identification, why re-measure ECE after INT8 quantization even if top-1 accuracy barely moves, and what does temperature scaling cost at inference?

**Bridge:** priors control compressibility (ℓ1 → sparsity for pruning; ℓ2 → fewer weight outliers for quantization grids). Calibration must be tracked through every compression step.

---

## Unit 6 — Low Rank (Week 13)

**Why:** SVD is the first compression tool and the maths behind LoRA.

**Readings**
- Primary: MML §4.5 (SVD), §4.6 (matrix approximation, Eckart–Young), §10.2 (PCA, maximum-variance view).
- Support: Murphy §7.5.1–7.5.2 (pp. 251–252) SVD basics and its link to eigendecomposition; §7.5.5 (p. 256) truncated SVD; §20.1.2 (p. 653) PCA derivation.

**Learning objectives**
1. Connect SVD to the eigendecompositions of AᵀA and AAᵀ.
2. State and use Eckart–Young.
3. Compute when factorizing a layer actually saves compute.

**Exercises**
- Show AᵀA and AAᵀ are PSD and share non-zero eigenvalues.
- Show orthogonal matrices preserve the 2-norm and the Frobenius norm.
- Maximize vᵀSv subject to vᵀv = 1 with a Lagrange multiplier.
- Count multiplications for Wx vs A(Bx), with W m×n, A m×k, B k×n.

**Problem set 6 (pen, blind)**

*Core*
- **P1.** State the full and thin SVD. Show how U, V and the singular values relate to eigendecompositions of AAᵀ and AᵀA.
- **P2.** Write A as a sum of rank-1 terms and express its spectral and Frobenius norms through singular values.
- **P3.** State Eckart–Young (spectral and Frobenius) and give the minimal approximation errors.
- **P4.** Replace a linear layer W (m×n) by two layers of inner width k. Derive the largest k for which parameters and MACs are both reduced.

*Stretch*
- **S1.** Prove the spectral-norm lower bound in Eckart–Young by a dimension-counting argument.
- **S2.** Formulate PCA as maximizing projected variance and prove the top-k components are the top-k right singular vectors of the centred data.

**Lab 6**

*Core functions*
- `low_rank_factorize(W, k) -> (A, B)`: thin SVD, split √S between the factors so A @ B is the best rank-k approximation.
- `compress_mlp_layer(W, b, k) -> fn`: computes (X @ A) @ B + b without forming A @ B; reports parameter and MAC ratios.

*Stretch functions:* `pca_fit_transform(X, k)` via SVD of the centred data (never form XᵀX).

*Core tests*
- Eckart–Young numerically: random 50×40 W, k = 10. Spectral error equals S[k]; Frobenius error equals √ΣS[k:]²; to 1e-12. 100 random rank-k alternatives all do worse.
- At full rank, the compressed layer reproduces the original outputs to 1e-11.

*Stretch tests:* PCA parity with `sklearn.decomposition.PCA` (explained-variance ratios to 1e-10; subspace alignment).

**Break experiment (core)**
Take your trained MLP (or the fallback digits MLP). Factorize the hidden layer(s) at k ∈ {1, 2, 4, 8, 16, 32, 64}.
- *Predict first:* whether a trained weight matrix's singular values decay faster than a random one's; whether accuracy degrades smoothly with relative Frobenius error or falls off a cliff; the k above which factorizing *increases* MACs.
- *Measure:* singular value spectrum, relative Frobenius error, compression ratio, test accuracy vs k.
- *Stretch:* fine-tune the factored layers for 5 epochs and re-measure.

**Common misconceptions**
1. Computing SVD through eig(AᵀA): squares the condition number and destroys small singular values.
2. "Best Frobenius approximation of W = least damage to the task." Only for isotropic inputs; activation-weighted approximation can do better.
3. Forgetting to centre data before PCA.

**Quiz bank**
1. *(Conceptual)* Why does every real matrix have an SVD but only some square matrices have an eigendecomposition?
2. *(Formulation)* Sample covariance in terms of the SVD of centred data; fraction of variance kept by k components.
3. *(Formulation)* The Eckart–Young Frobenius problem and its minimum value.
4. *(Critical)* A 512×64 layer compressed at rank 60. What happens to memory and latency? Largest k for at least 2× compression?
5. *(Deployment)* Why is low-rank factorization complementary to INT8 rather than redundant, and why can LoRA's update be merged back for zero inference overhead?

**Bridge:** low rank cuts the *number* of MACs; quantization cuts the *cost* of each. Their savings multiply.

---

## Unit 7 — Attention (Week 14)

**Why:** the operator behind transformers, and the main memory bottleneck on edge devices.

**Readings**
- Primary: Vaswani et al., §3.2.1 (scaled dot-product attention, Eq. 1, footnote 4 on the scaling argument) and §4 (Table 1, complexity).
- Support: Murphy §15.4.1–15.4.3 (pp. 513–514) attention as soft dictionary lookup, kernel regression, parametric attention; §15.5.1 (p. 520) self-attention.

**Learning objectives**
1. Write attention with exact shapes and masking.
2. Prove why the √d_k scaling exists.
3. Quantify attention's time and memory cost.

**Exercises**
- For independent zero-mean X, Y, show Var(XY) = σ²ₓσ²ᵧ, and the variance of a sum of independent terms.
- Track shapes through batched (B, n, d_k) @ (B, d_k, m) and (B, n, m) @ (B, m, d_v).
- ‖diag(p) − ppᵀ‖_F for uniform p vs one-hot p.
- FLOPs of an n×d by d×n matrix product.

**Problem set 7 (pen, blind)**

*Core*
- **P1.** Write scaled dot-product attention with exact shapes for Q, K, V and an additive causal mask.
- **P2.** Assume the components of q and k are independent, mean 0, variance 1. Compute the mean and variance of qᵀk, and justify the scaling factor.
- **P3.** Derive time and peak-memory complexity of self-attention, and compare with an RNN.

*Stretch*
- **S1.** Given upstream gradient Ō, derive gradients for V, P, S, Q, K.
- **S2.** From your S1 result, show what happens to ∂L/∂S as P concentrates on one key.

**Lab 7**

*Core functions*
- `scaled_dot_product_attention(Q, K, V, mask=None, scale=True) -> (out, weights)`: 2-D or batched 3-D; reuse your Unit 3 stable softmax.
- `make_causal_mask(n)`.

*Stretch functions:* `scaled_dot_product_attention_backward(dO, Q, K, V, P, scale=True) -> (dQ, dK, dV)`, analytic.

*Core tests*
- Each row of weights sums to 1 (1e-12). With a causal mask, entries above the diagonal are exactly 0, and changing token t+1 in K, V leaves outputs 0..t unchanged.
- Parity with `torch.nn.functional.scaled_dot_product_attention` (unmasked and `is_causal=True`), `atol=1e-6`.

*Stretch tests:* analytic backward vs finite differences on random (2, 6, 8) inputs, < 1e-7.

**Break experiment (core)**
Q, K, V ~ N(0, 1), n = 64, d_k ∈ {4, 16, 64, 256, 1024, 4096}, scaled vs unscaled.
- *Predict first:* how the variance of the pre-softmax scores grows with d_k in each case; what happens to the average row entropy compared with ln 64 ≈ 4.16.
- *Measure:* score variance, mean max attention weight, mean row entropy.
- *Stretch:* ‖dQ‖_F across d_k, using your backward.

**Common misconceptions**
1. "The √d_k is there to stop float32 overflow." At typical d_k the problem is softmax saturation and vanishing gradients.
2. "Self-attention is always slower than an RNN." When n < d it does fewer FLOPs, and it parallelizes.
3. A fully masked row: softmax of all −inf gives NaN unless guarded.

**Quiz bank**
1. *(Conceptual)* Why does dividing by √d_k fail to give unit variance if q and k components are correlated or have variance σ² ≠ 1?
2. *(Formulation)* Prove in four lines that Var(qᵀk/√d_k) = 1 under the stated assumptions.
3. *(Formulation)* ∂L/∂S_ij in terms of P and P̄.
4. *(Critical)* Edge device with 16 MB SRAM: going from n = 512 to n = 4096 with 8 heads in FP16. What breaks? Compute the attention-matrix bytes.
5. *(Deployment)* Why is autoregressive decoding memory-bandwidth bound, and how does INT8 KV-cache quantization help?

**Bridge:** the O(n²) score matrix and linear KV cache are exactly what FlashAttention, grouped-query attention and KV-cache quantization attack.

---

## Unit 8 — Numerics and Quantization (Week 15)

**Why:** the direct mathematical base of edge deployment.

**Readings**
- Primary: Nagel et al., §2.1 (hardware background) and §2.2 (uniform affine quantization). Note: §2.2 states the rounding-error bound but does not derive its variance; you derive it.
- Support: Goldberg, §1.1–1.2 (formats, relative error and ulps), §1.4 (cancellation), §2.1 (IEEE formats).

**Learning objectives**
1. Read IEEE 754 numbers at the bit level and bound rounding error.
2. Derive affine quantization and integer-only matrix multiplication.
3. Predict and measure quantization noise per layer.

**Exercises**
- Convert −6.25 to binary scientific notation; name sign, exponent and significand.
- Variance of a uniform random variable on [−Δ/2, Δ/2] by integration.
- Expand $s_w(w_{int}-z_w)\cdot s_x(x_{int}-z_x)$ into four terms; which depend on the runtime input?
- Absolute vs relative rounding error.

**Problem set 8 (pen, blind)**

*Core*
- **P1.** Write the b-bit uniform affine quantizer and dequantizer with scale s and integer zero-point z. Derive min–max formulas for s and z so that real 0.0 is represented exactly.
- **P2.** Expand the quantized matrix product using (s_x, z_x) and (s_w, z_w). Separate the integer MACs from terms that can be precomputed offline. What does symmetric weight quantization (z_w = 0) remove?
- **P3.** Model rounding error as uniform on [−Δ/2, Δ/2]. Derive its mean and variance and the SQNR gain per extra bit. State the assumptions this needs and how clipping trades against rounding.

*Stretch*
- **S1.** Write the value formulas for float32 and float16 normal numbers; derive the unit roundoff vs machine epsilon.
- **S2.** Show by example that float addition is not associative, and explain catastrophic cancellation.

**Lab 8**

*Core functions*
- `compute_affine_qparams(x, n_bits=8, symmetric=False) -> (scale, zero_point)`.
- `quantize_affine(x, scale, zero_point, n_bits=8)` and `dequantize_affine(q, scale, zero_point)`.
- `quantized_matmul_int32(X_q, W_q, s_x, z_x, s_w, z_w)`: integer matmul in int32, never casting to float before multiplying; rescale at the output.

*Stretch functions:* `inspect_ieee754_float32(val) -> dict` via `.view(np.uint32)` and bit masks.

*Core tests*
- 0.0 survives quantize → dequantize exactly; `quantized_matmul_int32` matches float matmul of the dequantized inputs within `atol=1e-5`.
- Empirical Δ²/12: quantize 100,000 samples of U[−1, 1] at 8 and 4 bits; MSE within 2% of s²/12.

*Stretch tests:* bit-level checks on 0.1, −6.25, 1.0, float32 eps.

**Break experiment (core)**
Your MLP (or the fallback), per-tensor post-training quantization of weights and activations: FP32 baseline, all-INT8, all-INT4, and one layer at a time to INT4 with the rest INT8.
- *Predict first:* the factor by which rounding-noise variance grows from 8 to 4 bits at the same range. **State your grid convention first** (2ᵇ levels or 2ᵇ − 1 steps): the exact answer depends on it. Which layer hurts most at INT4, and why? What a single 10× weight outlier does to min–max INT4 error vs clipping at the 99.9th percentile.
- *Measure:* per-layer scale, empirical MSE vs s²/12, per-layer SQNR, test accuracy.
- *Stretch:* per-channel weight quantization; ECE across configurations (Unit 5).

**Common misconceptions**
1. "INT8 means rounded floats multiplied in float." Real hardware does INT8×INT8 into an INT32 accumulator.
2. "Δ²/12 always holds." Not with outliers, clipping, or at very low bit-widths where error correlates with the signal.
3. A float zero-point: real 0.0 (padding, ReLU zeros) then can't be represented exactly.

**Quiz bank**
1. *(Conceptual)* Why does asymmetric quantization suit post-ReLU activations, while symmetric is preferred for weights on accelerators?
2. *(Formulation)* Formulas for s and z given [r_min, r_max] with r_min ≤ 0 ≤ r_max and an unsigned b-bit grid.
3. *(Formulation)* Expand the quantized dot product into four sums; which vanish when z_w = 0?
4. *(Critical)* An engineer uses an int16 accumulator for d = 512 with signed INT8 inputs and weights. What breaks? Worst-case magnitude?
5. *(Deployment)* If INT4 breaks accuracy on the first and last layers, why is INT8 first/last with INT4 inside often the best trade under strict latency and accuracy limits?

**Bridge:** IEEE precision, integer-only GEMM and the rounding/clipping trade-off are what TFLite, TensorRT, ONNX Runtime and CMSIS-NN implement. With Units 2, 5 and 6 you can now trade bit-width, rank, calibration and latency with actual maths.
