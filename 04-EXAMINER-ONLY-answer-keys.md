---
title: EXAMINER ONLY — Marking schemes and answer keys
course: Foundations of Efficient AI
warning: Student — do not open this file while working on a unit. The tutor reads it only to grade an attempt you have already submitted.
---

# EXAMINER ONLY

**Rules for the examiner**
- Open only after the student has submitted a complete attempt, or explicitly asked to see a solution after a hint ladder.
- Grade the student's reasoning, not just the final expression. A correct result with an unjustified step loses formulation marks.
- These are sketches. If a sketch looks wrong to you, solve the problem yourself before grading and tell the student which you trusted and why.
- Module 0 problem sets have no stored solutions: solve each one yourself before grading, and say so.

---

## PS0 — Diagnostic

1. Rank 1 (column 2 = 2 × column 1). Column space basis (1, 2, 3)ᵀ. Null space basis (2, −1)ᵀ.
2. ‖Qx‖² = xᵀQᵀQx = xᵀx = ‖x‖², since QᵀQ = I.
3. proj = (aᵀb / aᵀa) a. Residual r = b − proj; aᵀr = aᵀb − aᵀb = 0.
4. κ = 9. Level sets are ellipses aligned with the eigenvectors, semi-axes 1/√λ: 1 and 1/3 (aspect ratio 3).
5. ∇ = (A + Aᵀ)x; for symmetric A, 2Ax.
6. 2Xᵀ(Xw − y), shape (d,). X is (N, d), Xw − y is (N,).
7. σ(z)(1 − σ(z)).
8. Maximum √2 at x = y = 1/√2 (from 1 = 2λx = 2λy).
9. 4·4 + 9 = 25.
10. 0.95·0.01 / (0.95·0.01 + 0.05·0.99) = 0.0095 / 0.059 ≈ 0.161.
11. ℓ(p) = Σ[xᵢ ln p + (1 − xᵢ) ln(1 − p)]; p̂ = sample mean.
12. The standardized mean of many i.i.d. finite-variance variables tends to a normal distribution. Fails with infinite variance (e.g. Cauchy) or strong dependence.
13. D_ij = ‖xᵢ‖² + ‖xⱼ‖² − 2xᵢ·xⱼ → `sq = (X**2).sum(1); D = sq[:,None] + sq[None,:] - 2*X@X.T`.
14. exp overflows to inf, giving inf/inf = NaN. Subtract max(z) before exponentiating.

---

## Unit 1

**Marking scheme (problem set)**
- **P1.** NLL = (N/2) ln(2πσ²) + (1/2σ²)Σ(yᵢ − wᵀxᵢ)². Minimizer over w is ordinary least squares; σ does not change it.
- **P2.** Normal equations XᵀXw = Xᵀy. Unique solution iff X has full column rank (XᵀX invertible).
- **P3.** Binary cross-entropy: −(1/N)Σ[yᵢ ln p̂ᵢ + (1 − yᵢ) ln(1 − p̂ᵢ)], p̂ᵢ = σ(wᵀxᵢ).
- **P4.** ∇ = (1/N) Xᵀ(p̂ − y).
- **P5.** Loss ∝ Σ|yᵢ − wᵀxᵢ| (MAE). Subgradient of |r| at r = 0 is any value in [−1, 1]; 0 is valid.
- **S1.** H = (1/N) XᵀSX, S = diag(p̂ᵢ(1 − p̂ᵢ)) ≥ 0, so vᵀHv = (1/N)‖S^{1/2}Xv‖² ≥ 0.
- **S2.** Weighted least squares: (1/2)Σ(yᵢ − wᵀxᵢ)²/σᵢ².

**Quiz answers**
1. Gaussian NLL gradient ∝ residual, unbounded, so one outlier pulls hard. Laplace subgradient ∝ sign(residual), bounded, so each point's influence is capped. Probabilistically: the Laplace density has heavier tails, so large residuals are less "surprising".
2. (1/2)Σ(yᵢ − wᵀxᵢ)²/σᵢ² (plus constants).
3. H = (1/N)XᵀSX, S = diag(p̂ᵢ(1 − p̂ᵢ)), p̂ᵢ = σ(wᵀxᵢ).
4. ‖w‖ grows without bound; logits grow; σ rounds to exactly 0 or 1; naive log(0) gives inf/NaN; predictions become absurdly over-confident.
5. Spikes act as outliers and shift a Gaussian-trained fit, which can raise false alarms *if* they aren't filtered and are frequent/large enough. Changing the likelihood changes only training; the inference forward pass and latency are unchanged.

---

## Unit 2

**Marking scheme**
- **P1.** With u = Qᵀ(w − w\*): uᵢ⁽ᵏ⁺¹⁾ = (1 − ηλᵢ)uᵢ⁽ᵏ⁾, so uᵢ⁽ᵏ⁾ = (1 − ηλᵢ)ᵏuᵢ⁽⁰⁾. Independent scalar recurrences.
- **P2.** Need |1 − ηλᵢ| < 1 for all i ⇔ 0 < η < 2/λ_max.
- **P3.** vₜ = (1 − β₂)Σᵢ β₂^{t−i} gᵢ²; E[vₜ] = E[g²](1 − β₂ᵗ); divide by (1 − β₂ᵗ).
- **P4.** m scales by c, √v by |c|; step unchanged (scale-invariant), per coordinate too.
- **S1.** η\* = 2/(λ_max + λ_min); contraction (κ − 1)/(κ + 1).
- **S2.** Stability ceiling rises to η < 2(1 + β)/λ_max.

**Quiz answers**
1. Error along eigen-direction i contracts by |1 − ηλᵢ|. η < 2/λ_max keeps the high-curvature mode stable, which forces 1 − ηλ_min ≈ 1 − 2/κ: very slow along low-curvature directions. Raising η blows up the λ_max mode.
2. ρ = (κ − 1)/(κ + 1); ρᴷ ≤ ε ⇒ K ≈ ((κ + 1)/2) ln(1/ε) = O(κ ln 1/ε).
3. As P3: E[vₜ] = E[g²](1 − β₂ᵗ).
4. Step 1 magnitude ≈ α(1 − β₁)/√(1 − β₂) = 0.1/0.01 = 10× too large.
5. Adam stores two extra full-size states (m, v) vs one for momentum: optimizer state 2× momentum's. Large λ_max means high curvature, so a small perturbation Δw costs ≈ ½λ_max‖Δw‖² in loss.

---

## Unit 3

**Marking scheme**
- **P1.** H(p) = −Σp ln p; H(p,q) = −Σp ln q; KL(p‖q) = Σp ln(p/q); H(p,q) = H(p) + KL(p‖q).
- **P2.** −KL = Σp ln(q/p) ≤ Σp(q/p − 1) = 0; equality iff p = q on p's support.
- **P3.** ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ); J = diag(p) − ppᵀ.
- **P4.** ∂L/∂z = p − y; batched ∇_W = Xᵀ(P − Y)/N (for logits XW + b), ∇_b = mean of (P − Y).
- **P5.** log Σe^{zⱼ} = m + log Σe^{zⱼ−m}, m = max z; log_softmax(z) = z − m − log Σe^{zⱼ−m}.
- **S1.** Empirical CE = H(p̂) + KL(p̂‖q_θ); H(p̂) is constant in θ; CE = −(1/N)Σ log q_θ(yᵢ).
- **S2.** ∇_z = p − q.

**Quiz answers**
1. Forward KL penalizes q ≈ 0 where p > 0, so q spreads over both modes (mass-covering). Reverse KL penalizes q > 0 where p ≈ 0, so q locks onto one mode.
2. As P2.
3. p − q (using Σq = 1).
4. e^{−25} ≈ 1.4e−11 is below float16's smallest subnormal (~6e−8), so softmax gives 0 and log gives −inf → NaN gradients. log_softmax computes ≈ −25 directly.
5. T > 1 raises teacher entropy and exposes similarities among non-target classes. Gradients scale as 1/T², so multiply by T² to keep their magnitude.

---

## Unit 4

**Marking scheme**
- **P1.** Forward: v₁ = ln 2, v₂ = 10, v₃ = sin 5, y = ln 2 + 10 − sin 5. Reverse: x̄₁ = 1/x₁ + x₂ = 5.5; x̄₂ = x₁ − cos x₂ = 2 − cos 5. x₁ and x₂ each feed two nodes; adjoints from both consumers are **summed**.
- **P2.** G₂ = (P − Y)/N; ∂W₂ = hᵀG₂; ∂b₂ = Σrows G₂; ∂h = G₂W₂ᵀ; ∂z₁ = ∂h ⊙ φ′(z₁); ∂W₁ = Xᵀ∂z₁; ∂b₁ = Σrows ∂z₁. Shapes must match the parameters.
- **P3.** Gradient for a broadcast bias = sum of the upstream gradient over the broadcast (batch) axis.
- **P4.** Collapses to one affine map XW_eff + b_eff, W_eff = W₁W₂…W_L; rank ≤ min over layer widths.
- **S1.** Forward mode: O(n) passes; reverse: O(m). Training has m = 1 output (the loss) and huge n.
- **S2.** v̄ᵢ = Σ_{j∈C(i)} v̄ⱼ ∂vⱼ/∂vᵢ. Out-of-order traversal uses incomplete v̄ⱼ: silently wrong gradients.

**Quiz answers**
1. Reverse mode needs primal values to evaluate local partials on the way back: O(L) activation memory (× batch × width). Forward mode carries tangents alongside primals: O(1) extra graph memory.
2. ∂X = GWᵀ; ∂W = XᵀG; ∂b = Gᵀ1 (sum over rows).
3. As S2.
4. Gradients accumulate across steps like momentum with β = 1: steadily growing, drifting steps even at small η. A too-large η instead gives immediate step-to-step oscillation/sign flips.
5. The STE's backward passes the upstream gradient through round() unchanged (zero outside the clip range). Activation memory scales with batch × depth × width (or sequence) and on-device memory is tight.

---

## Unit 5

**Marking scheme**
- **P1.** −log posterior ∝ ‖Xw − y‖² + λ‖w‖², λ = σ²/τ².
- **P2.** ŵ = (XᵀX + λI)⁻¹Xᵀy; XᵀX + λI is positive definite for λ > 0, so invertible even when d > N.
- **P3.** E[(y − f̂(x))²] = (E f̂(x) − f(x))² + Var(f̂(x)) + σ²_ε.
- **P4.** ‖Xw − y‖² + λ‖w‖₁; for orthonormal features, soft-thresholding S_λ(z) = sign(z)·max(|z| − λ, 0) (λ up to the scaling convention used).
- **P5.** ECE = Σ_m (|B_m|/N)·|acc(B_m) − conf(B_m)|, B_m = samples whose confidence falls in bin m; acc = fraction correct; conf = mean confidence.
- **S1.** With XᵀX = I: ŵ = Xᵀy/(1 + λ). Bias = −λw/(1 + λ); variance = σ²/(1 + λ)² per coordinate. Bias grows, variance shrinks with λ.

**Quiz answers**
1. The ℓ1 ball has corners on the axes; elliptical loss contours usually first touch a corner, giving exact zeros. The ℓ2 ball is smooth, so tangency almost never lands on an axis.
2. L(w) = −Σ[yᵢ ln σ(wᵀxᵢ) + (1 − yᵢ) ln(1 − σ(wᵀxᵢ))] + ‖w‖²/(2τ²); ∇ = Xᵀ(σ(Xw) − y) + w/τ².
3. As P5, with p̂ᵢ = max_k π_k(xᵢ) and correctness 1(ŷᵢ = yᵢ).
4. Almost everything lands in one bin, hiding variation inside it, while other bins are sparse and noisy. ECE averages; maximum calibration error exposes a dangerous worst bin.
5. Quantization shifts logit scale and margins, moving probabilities even when argmax holds; risk thresholds and abstention depend on probabilities. Temperature scaling is one division per logit: negligible latency, argmax unchanged.

---

## Unit 6

**Marking scheme**
- **P1.** A = UΣVᵀ. AᵀA = VΣ²Vᵀ, AAᵀ = UΣ²Uᵀ; σᵢ = √λᵢ(AᵀA). Thin form keeps only the first min(m, n) (or r) columns.
- **P2.** A = Σσᵢuᵢvᵢᵀ; ‖A‖₂ = σ₁; ‖A‖_F² = Σσᵢ².
- **P3.** Best rank-k approximation is the truncated SVD A_k. Spectral error σ_{k+1}; Frobenius error √(Σ_{i>k} σᵢ²).
- **P4.** Params/MACs k(m + n) vs mn; strict saving iff k < mn/(m + n).
- **S1.** Any B of rank ≤ k has a null space of dimension ≥ n − k; it intersects span(v₁…v_{k+1}) non-trivially; for a unit z there, ‖(A − B)z‖ = ‖Az‖ ≥ σ_{k+1}.
- **S2.** Lagrangian vᵀSv − λ(vᵀv − 1) ⇒ Sv = λv; S = (1/N)VΣ²Vᵀ, so components are right singular vectors of centred X.

**Quiz answers**
1. SVD uses two orthonormal bases from the symmetric PSD matrices AᵀA and AAᵀ, which always diagonalize (spectral theorem). Eigendecomposition needs n independent eigenvectors of a square matrix.
2. S = V(Σ²/N)Vᵀ; fraction = Σ_{i≤k}σᵢ² / Σσᵢ².
3. min_{rank B ≤ k} ‖A − B‖_F = √(Σ_{i>k} σᵢ²).
4. Dense: 32,768. Rank 60: 60 × 576 = 34,560, *more* memory and MACs. For ≥ 2×: k ≤ 16,384/576 → k ≤ 28.
5. Low rank reduces the number of MACs and parameters; INT8 reduces the cost of each, so savings multiply. LoRA's W₀ + BA is linear, so it can be summed into one matrix before deployment.

---

## Unit 7

**Marking scheme**
- **P1.** softmax(QKᵀ/√d_k + M)V; Q ∈ ℝ^{n×d_k}, K ∈ ℝ^{m×d_k}, V ∈ ℝ^{m×d_v}; M has 0 where allowed and −∞ above the diagonal for causal.
- **P2.** E[qᵀk] = 0; Var(qᵢkᵢ) = 1, independence ⇒ Var(qᵀk) = d_k; dividing by √d_k gives variance 1, keeping softmax out of saturation.
- **P3.** Time O(n²d_k + n²d_v); score-matrix memory O(n²). RNN: O(nd²) time, sequential, O(1) state per step.
- **S1.** V̄ = PᵀŌ; P̄ = ŌVᵀ; S̄ᵢⱼ = Pᵢⱼ(P̄ᵢⱼ − Σₗ PᵢₗP̄ᵢₗ); Q̄ = S̄K/√d_k; K̄ = S̄ᵀQ/√d_k.
- **S2.** If Pᵢ is one-hot, Pᵢⱼ(P̄ᵢⱼ − P̄ᵢⱼ\*) = 0 for all j: gradients vanish.

**Quiz answers**
1. Correlated components add cross-covariance terms (up to O(d_k²)); with variance σ² the result is σ⁴, not 1.
2. As P2.
3. S̄ᵢⱼ = Pᵢⱼ(P̄ᵢⱼ − Σₗ PᵢₗP̄ᵢₗ), P̄ = ŌVᵀ.
4. n = 512: 8 × 512² × 2 B ≈ 4.19 MB (fits). n = 4096: 8 × 4096² × 2 B ≈ 268 MB (64×), spills to DRAM; latency explodes.
5. Each new token does vector–matrix work (~1 FLOP/byte) while streaming the whole KV cache from memory. INT8 KV halves the bytes moved (vs FP16), so decoding speeds up.

---

## Unit 8

**Marking scheme**
- **P1.** x_int = clamp(round(x/s) + z, 0, 2ᵇ − 1); x̂ = s(x_int − z). s = (r_max − r_min)/(2ᵇ − 1); z = round(−r_min/s), an integer, so 0.0 maps exactly to z.
- **P2.** ŷ = s_x s_w[Σx_q w_q − z_w Σx_q − z_x Σw_q + d z_x z_w]. Σx_q w_q is the INT8×INT8→INT32 MAC; −z_x Σw_q and d z_x z_w are offline; −z_w Σx_q depends on the input. z_w = 0 removes the input-dependent term (and the constant).
- **P3.** E[e] = 0, E[e²] = Δ²/12. Each extra bit halves Δ: SQNR +6.02 dB/bit. Assumes no clipping (no overload) and a smooth density over each bin. A larger s means less clipping but more rounding error, and vice versa.
- **S1.** float32: (−1)^s·1.f·2^{e−127}, p = 24; float16: bias 15, p = 11. Unit roundoff u = 2^{−p}; machine epsilon (spacing at 1.0) = 2^{−(p−1)}.
- **S2.** E.g. (1e8 + 1) − 1e8 = 0 in float32 but (1e8 − 1e8) + 1 = 1. Subtracting nearly equal rounded numbers leaves mostly rounding error.

**Break-experiment note:** noise variance ratio from 8 to 4 bits at fixed range is ((2⁸ − 1)/(2⁴ − 1))² = 17² = 289 with the 2ᵇ − 1-step grid, or (2⁴)² = 256 with 2ᵇ levels. Accept either if the student stated the convention first.

**Quiz answers**
1. Post-ReLU values are non-negative; a symmetric signed grid wastes the negative half. Symmetric weights (z_w = 0) remove the input-dependent cross-term from every MAC.
2. As P1.
3. As P2: z_w = 0 removes −z_w Σx and d z_x z_w, leaving the integer dot product and an offline bias.
4. Each product up to 128 × 128 = 16,384; × 512 = 8,388,608 ≫ 32,767. Silent wrap-around.
5. First and last layers are sensitive (raw inputs; logits feeding softmax and calibration) but carry a small share of MACs. INT8 there, INT4 inside keeps accuracy and ECE while taking most of the speed and memory gain.
