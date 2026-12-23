# Numpy Notes
- the shape of a 2D numpy array is `(rows,cols)`
- the shape of a 3D numpy array is `(pages,rows,cols)` =>  i.e number of pages, how many rows per page, how many entires per row
- Slicing 1D array:  `[start:stop:step]` => For 1D array
- Slicing 2D array:  `[:,0]` => all rows, element at index 0
- Slicing: `[0:2,0:2]` => 2D submatrix with first two rows and first two elemebts in them
---
## Numpy Functions
1. Memory footprint of an array and its elements
```python
print(array.nbytes)# this is the memory footpring of the whole array
print(array.itemsize) # this is the memory footprint of each element
assert array[1].nbytes = array.itemsize # this would always return true cause a numpy array must have homogeneous elements unlike a normal python list.
```
2. Reversing any `ndarray` of any dimensions
`np.flip(numpy_array)`
3. Finding indices of non-zero elements in a ndarray
`np.nonzero(array_name)`
4. Adding a border around a pre-exsisiting array
```python
np.pad(array,pad_width=)
    - if pad_width = 1 => padding of 1 around the array so add +1 across each dimension
    - if pad_width = 2 => padding of 2 around the array so add +2 and so on...
```
---
# Learning Einops

**einops** (*Einstein-Inspired Notation for Operations*) is a Python library that replaces cryptic axis numbers (`axis=0`, `reshape(-1, 3)`, `permute(0, 2, 1)`) with readable, self-documenting dimension names across NumPy, PyTorch, JAX, and TensorFlow.

Think of it as `einsum` upgraded for tensor reshaping, reducing, and repeating, with built-in shape validation that catches bugs immediately.
> The rule to remember: in einsum, an index that appears in the inputs but not in the output is summed away.

## The Core Trio of `einops`

Almost everything in `einops` comes down to three functions that share the exact same syntax (`pattern` + optional axis sizes):

| Function | What it replaces | Example |
| :--- | :--- | :--- |
| **`rearrange`** | `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `flatten` | `rearrange(x, 'b h w c -> b c h w')` |
| **`reduce`** | `mean`, `sum`, `max`, `min`, `prod` + pooling | `reduce(x, 'b h w c -> b c', 'mean')` |
| **`repeat`** | `tile`, `repeat`, `expand`, broadcasting | `repeat(x, 'h w -> b h w c', b=4, c=3)` |

### 1. `rearrange`: Moving, Splitting, and Merging Axes

Instead of tracking dimension indices, you name each axis separated by spaces and show the transformation with `->`.

```python
import numpy as np
from einops import rearrange

# Suppose we have a batch of 10 RGB images: (batch, height, width, channels)
images = np.zeros((10, 32, 32, 3))

# 1. Transpose / Permute (HWC -> CHW for PyTorch)
chw = rearrange(images, 'b h w c -> b c h w')  # Shape: (10, 3, 32, 32)

# 2. Merge / Flatten axes using parentheses ()
flat = rearrange(images, 'b h w c -> b (h w c)')  # Shape: (10, 3072)

# 3. Split an axis using parentheses () + specifying one size
# Example: Patching a 32x32 image into 8x8 patches (4x4 grid of patches)
patches = rearrange(images, 'b (h p1) (w p2) c -> b (h w) (p1 p2 c)', p1=8, p2=8)
# Shape: (10, 16, 192) -> 16 patches per image, each flattened to 192 values
```

### 2. `reduce`: Collapsing Axes (and Pooling!)

Any axis present on the left of `->` that *disappears* on the right is reduced using the operation you pass (`'mean'`, `'sum'`, `'max'`, `'min'`, `'prod'`).

```python
from einops import reduce

# 1. Mean across batch (replaces images.mean(axis=0))
mean_img = reduce(images, 'b h w c -> h w c', 'mean')  # Shape: (32, 32, 3)

# 2. Global Average Pooling (replaces images.mean(axis=(1, 2)))
pooled = reduce(images, 'b h w c -> b c', 'mean')  # Shape: (10, 3)

# 3. 2x2 Max Pooling in one readable line!
max_pooled = reduce(images, 'b (h 2) (w 2) c -> b h w c', 'max')  # Shape: (10, 16, 16, 3)

# 4. Keep dimensions for broadcasting using '1' (like keepdims=True)
mean_keep = reduce(images, 'b h w c -> 1 h w c', 'mean')  # Shape: (1, 32, 32, 3)
```

### 3. `repeat`: Duplicating Along New or Existing Axes

Any new axis name or multiplier on the right of `->` repeats the data along that dimension.

```python
from einops import repeat

gray = np.zeros((32, 32))  # Single grayscale image: (h, w)

# 1. Add new axes (e.g., convert grayscale to a batch of 10 RGB images)
rgb_batch = repeat(gray, 'h w -> b h w c', b=10, c=3)  # Shape: (10, 32, 32, 3)

# 2. Upsample / Nearest-neighbor resize by repeating inside parentheses
upsampled = repeat(gray, 'h w -> (h 2) (w 2)')  # Shape: (64, 64)
```

## Why `einops` Beats Raw NumPy/PyTorch Reshaping

- **Automatic shape checking:** If you pass an array with the wrong number of dimensions or incompatible sizes, `einops` throws a clear error instead of silently scrambling your data (a classic bug with `.reshape()`).
- **Framework agnostic:** The exact same `rearrange`, `reduce`, and `repeat` calls work seamlessly on NumPy arrays, PyTorch tensors, JAX arrays, and TensorFlow tensors.
- **`einsum` is built in:** `from einops import einsum` lets you use multi-letter axis names instead of single letters (`einsum(q, k, 'b h i d, b h j d -> b h i j')`).

---

# Variance and Covariance

**Variance** measures how spread out a single variable is from its average, while **covariance** measures how two variables move together.

Both concepts start from the exact same building block: **deviations from the mean** ($x_i - \bar{x}$), which ask *"How far is each data point from what's typical?"*

## 1. Variance: Spread of One Variable

Imagine two archers shooting at a target:
- **Archer A** hits close to the bullseye every time (tight cluster).
- **Archer B** scatters arrows all over the board, though their *average* position is still the bullseye.

Both archers have the same mean, so you need **variance** to capture the difference in consistency:

$$\text{Var}(X) = \frac{1}{N} \sum_{i=1}^{N} (x_i - \bar{x})^2$$

- **Why square the differences?** Points above the average give positive deviations ($+$) and points below give negative deviations ($-$). If you just averaged them, they would cancel out to zero. Squaring makes every distance positive and penalizes extreme outliers heavily.
- **How to read it:**
  - **Low variance:** Data points huddle tightly around the mean (predictable, consistent).
  - **High variance:** Data points are scattered widely (volatile, spread out).
  - **Zero variance:** Every single value is identical.

## 2. Covariance: How Two Variables Move Together

While variance compares a variable against *itself*, **covariance** compares two variables ($X$ and $Y$) across the same observations—like *hours studied ($X$)* and *exam score ($Y$)*.

$$\text{Cov}(X, Y) = \frac{1}{N} \sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})$$

Instead of squaring one deviation, you **multiply** $X$'s deviation by $Y$'s deviation for each data point:

| What happens for a data point | Sign of $(x_i - \bar{x})(y_i - \bar{y})$ | Conceptual Meaning |
| :--- | :--- | :--- |
| Both $X$ and $Y$ are **above** their averages | $(+) \times (+) = \mathbf{+}$ | They rise together. |
| Both $X$ and $Y$ are **below** their averages | $(-) \times (-) = \mathbf{+}$ | They fall together. |
| One is **above** average, the other **below** | $(+) \times (-) = \mathbf{-}$ | They move in opposite directions. |

- **Positive Covariance ($> 0$):** When $X$ increases, $Y$ tends to increase (e.g., height and weight).
- **Negative Covariance ($< 0$):** When $X$ increases, $Y$ tends to decrease (e.g., car speed and travel time).
- **Near-Zero Covariance ($\approx 0$):** Positive and negative products cancel out—there is no linear relationship between them (e.g., shoe size and exam score).

## 3. How They Connect (Why the Covariance Matrix Looks Like It Does)

Remember that `np.einsum('ni,nj->ij', X_centered, X_centered) / N` you just wrote? That produces a $d \times d$ **covariance matrix**, which unifies both concepts into a single grid:

$$\Sigma = \begin{bmatrix} \text{Var}(X_1) & \text{Cov}(X_1, X_2) \\ \text{Cov}(X_2, X_1) & \text{Var}(X_2) \end{bmatrix}$$

1. **The Diagonal ($i = j$):** Notice that $\text{Cov}(X, X) = \frac{1}{N}\sum (x_i - \bar{x})(x_i - \bar{x}) = \text{Var}(X)$. **Variance is literally just a variable's covariance with itself.**
2. **The Off-Diagonal ($i \neq j$):** Shows how every pair of features co-varies. Because multiplication is commutative ($a \times b = b \times a$), the matrix is always symmetric ($\text{Cov}(X_1, X_2) = \text{Cov}(X_2, X_1)$).

> **Practical Caveat:** Covariance depends on units—measuring height in millimeters instead of meters inflates the covariance number by $1{,}000\times$. Dividing covariance by the standard deviations of $X$ and $Y$ removes the units and gives you **correlation**, which is always bounded between $-1$ and $+1$.
---
# Computing the Inverse of a Non-Square ($m \times n$) Matrix

## The Underlying Problem

Given a non-square matrix $A \in \mathbb{R}^{m \times n}$ ($m \neq n$), we want to find an inverse matrix $X$ that undoes the transformation $A$.

Unlike square matrices, a standard two-sided inverse ($AA^{-1} = A^{-1}A = I$) **does not exist** for rectangular matrices, so standard Gauss-Jordan elimination on $[A \mid I]$ will not work. Instead, we compute the **Moore-Penrose pseudoinverse ($A^+$)**, which generalizes the inverse to any shape and reduces to a **left inverse** or **right inverse** when $A$ has full rank.

---

## 1. The Practical Shortcut: The $A^T A$ Trick (Full-Rank Matrices)

The main trick for a non-square matrix is to multiply it by its own transpose to turn it into a **square, symmetric** matrix—then invert *that* using standard methods (Gauss-Jordan, LU, or Cholesky):

* **Tall matrix ($m > n$, full column rank):**
  $$A_{\text{left}}^{-1} = (A^T A)^{-1} A^T$$
  Here, $A^T A$ is a smaller $n \times n$ square matrix. Multiplying on the left gives $A_{\text{left}}^{-1} A = I_n$. *(This is the exact formula behind Ordinary Least Squares linear regression.)*

* **Wide matrix ($n > m$, full row rank):**
  $$A_{\text{right}}^{-1} = A^T (A A^T)^{-1}$$
  Here, $A A^T$ is a smaller $m \times m$ square matrix. Multiplying on the right gives $A A_{\text{right}}^{-1} = I_m$. *(This yields the minimum-norm solution to an underdetermined system.)*

---

## 2. General & Numerically Stable Methods

The $A^T A$ trick has two catches: it fails if $A$ is rank-deficient (linearly dependent rows/columns), and forming $A^T A$ **squares the condition number**, which can cause floating-point precision loss. In practice, numerical libraries rely on factorizations instead:

* **SVD (Gold Standard — used by `np.linalg.pinv`):**
  Factor $A = U \Sigma V^T$. Because $U$ and $V$ are orthogonal ($U^{-1} = U^T$) and $\Sigma$ is diagonal, the pseudoinverse is simply:
  $$A^+ = V \Sigma^+ U^T$$
  To form $\Sigma^+$, take the reciprocal ($1/\sigma_i$) of every non-zero singular value, leave the zeros as zero, and transpose the matrix. This works for **any** shape and **any** rank.

* **QR Decomposition (Faster than SVD, more stable than $A^T A$):**
  For a full-rank tall matrix, factor $A = QR$ (where $Q$ has orthonormal columns and $R$ is upper triangular). Then:
  $$A^+ = R^{-1} Q^T$$
  Because $R$ is triangular, $R^{-1} Q^T$ is fast to compute via back-substitution without squaring the condition number.

---

## 3. Diagonal Damping (Regularization)

If you want to use the fast $(A^T A)^{-1} A^T$ shortcut, but $A^T A$ is singular or numerically unstable, add a tiny multiple of the identity matrix before inverting:

$$(A^T A + \lambda I)^{-1} A^T$$

That small $\lambda I$ nudge shifts all eigenvalues away from zero, guaranteeing invertibility. In machine learning, this is **Ridge Regression** (L2 regularization).
---
# Linear (In)dependence & Pivot Columns

> **Core idea:** Think of linear independence as **"zero redundancy."** A set of vectors is linearly independent if every vector adds a genuinely new direction—meaning the only way to scale and add them to hit the zero vector $\mathbf{0}$ is by setting every weight to $0$.

---

## 1. Formal Definition (Definition 2.12)

Let $V$ be a vector space with $k \in \mathbb{N}$ and vectors $x_1, \dots, x_k \in V$. Consider the equation:

$$\mathbf{0} = \sum_{i=1}^k \lambda_i x_i = \lambda_1 x_1 + \lambda_2 x_2 + \dots + \lambda_k x_k$$

* **Linearly dependent:** There is a **non-trivial solution** where **at least one** scalar weight satisfies $\lambda_i \neq 0$.
* **Linearly independent:** **Only the trivial solution** exists, i.e., $\lambda_1 = \lambda_2 = \dots = \lambda_k = 0$.

### Breaking Down the Notation

* **$V$ and $x_1, \dots, x_k \in V$:** You have $k$ vectors in the same vector space $V$. This can be $\mathbb{R}^n$, but the definition also works for matrices, polynomials, or functions—anything you can add and scale.
* **$\mathbf{0}$ vs. $\lambda_i$:** The left side is the **zero vector** $\mathbf{0} \in V$, while the weights $\lambda_i \in \mathbb{R}$ are **scalars**.
* **Trivial solution ($\lambda_1 = \dots = \lambda_k = 0$):** Setting every scalar to $0$ *always* gives $\mathbf{0}$ no matter what the vectors are, so it tells you nothing about redundancy.
* **Non-trivial solution (at least one $\lambda_i \neq 0$):** You can cancel back to $\mathbf{0}$ using at least one non-zero weight. Crucially, *some* weights are still allowed to be $0$—not every vector needs to participate for the whole set to be dependent.

### Geometric Intuition (in 3D)

Take three vectors $\mathbf{a}, \mathbf{b}, \mathbf{c} \in \mathbb{R}^3$:
* If $\mathbf{c}$ **lifts off the plane** spanned by $\mathbf{a}$ and $\mathbf{b}$, no combination of $\mathbf{a}$ and $\mathbf{b}$ can cancel $\mathbf{c}$ back to the origin $\implies$ **linearly independent**.
* If $\mathbf{c}$ **lies flat inside that plane**, you can build $\mathbf{c}$ from $\mathbf{a}$ and $\mathbf{b}$ and subtract it to hit $\mathbf{0}$ $\implies$ **linearly dependent**.

---

## 2. Quick Properties of Linear Independence

1. **Strictly binary:** Any set of $k$ vectors is either linearly dependent or linearly independent. There is no third option.
2. **Zero vector or duplicates $\implies$ automatic dependence:**
   * **Contains $\mathbf{0}$:** It adds no direction, and you can give it a non-zero weight (e.g., $5 \cdot \mathbf{0} + 0 \cdot x_2 = \mathbf{0}$), breaking independence.
   * **Two identical vectors ($x_1 = x_2$):** The copy is completely redundant ($1 \cdot x_1 - 1 \cdot x_2 = \mathbf{0}$).
3. **One vector is a mix (or multiple) of the others $\iff$ dependence:**
   For non-zero vectors ($x_i \neq \mathbf{0}$) with $k \ge 2$, the set is linearly dependent if and only if at least one vector is a **linear combination** of the others. The simplest special case is when one vector is just a scaled/flipped copy of another: $x_i = \lambda x_j$ ($\lambda \in \mathbb{R}$).

---

## 3. Pivot Columns & the Gaussian Elimination Test

### What is a Pivot Column?

When you apply Gaussian elimination to put a matrix into **row echelon form (REF)**—the "staircase" shape where all entries below each leading entry are zero:
* A **pivot** is the first non-zero entry from the left in each row.
* A **pivot column** is any column that contains a pivot.

Example (already in REF):

$$\begin{bmatrix} \mathbf{1} & 2 & 3 \\ 0 & \mathbf{4} & 5 \\ 0 & 0 & 0 \end{bmatrix}$$

* **Columns 1 and 2** are **pivot columns** (pivots are $\mathbf{1}$ and $\mathbf{4}$).
* **Column 3** has no pivot—it is a **non-pivot (free) column**.

> **Intuition:** Pivot columns correspond to the original vectors that add new directions. Non-pivot columns are redundant—they can be built from the pivot columns.

### How to Test Vectors Practically

1. Stack the vectors $x_1, \dots, x_k$ as the **columns** of a matrix $A$.
2. Run Gaussian elimination until $A$ is in **row echelon form (REF)**.
3. Check the columns:
   * **Every column is a pivot column** $\implies$ **linearly independent**.
   * **At least one column has no pivot** $\implies$ **linearly dependent**.

*Why REF is enough (no need for RREF):* Moving from REF to reduced row-echelon form only scales pivots to $1$ and clears entries *above* them. Those steps never create or remove a pivot, so you already have the answer once you reach REF.

---

## 4. How Everything Connects

Definition 2.12 directly implies both the "linear combination" property and the pivot-column test:

1. **Isolating a redundant vector:**
   If a non-trivial combination sums to $\mathbf{0}$, some specific weight $\lambda_j \neq 0$. Divide through by $\lambda_j$:
   $$x_j = -\sum_{i \neq j} \frac{\lambda_i}{\lambda_j} x_i$$
   That proves $x_j$ can be built purely from the other vectors. If only the trivial solution exists, every $\lambda_j = 0$, so no vector can be isolated this way.

2. **Viewing Definition 2.12 as $A\boldsymbol{\lambda} = \mathbf{0}$:**
   Stack $x_1, \dots, x_k$ as columns of $A$ and pack the scalars into $\boldsymbol{\lambda} = [\lambda_1, \dots, \lambda_k]^T$:

   | REF Result | Solutions to $A\boldsymbol{\lambda} = \mathbf{0}$ | Verdict |
   | :--- | :--- | :--- |
   | **Every column has a pivot** (no free variables) | Only $\boldsymbol{\lambda} = \mathbf{0}$ (trivial) | **Linearly independent** |
   | **At least one non-pivot column** (free variable exists) | Infinitely many $\boldsymbol{\lambda} \neq \mathbf{0}$ (non-trivial) | **Linearly dependent** |

---

## 5. Concrete Examples & Edge Case

* **Linearly dependent (partial redundancy):**
  $$x_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad x_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \quad x_3 = \begin{bmatrix} 2 \\ 0 \end{bmatrix}$$
  Picking $\lambda_1 = 2,\; \lambda_2 = 0,\; \lambda_3 = -1$ gives $2x_1 + 0x_2 - x_3 = \mathbf{0}$. Even though $\lambda_2 = 0$ (so $x_2$ sits out), at least one weight is non-zero—the set $\{x_1, x_2, x_3\}$ is **dependent**.

* **Linearly independent:**
  $$x_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad x_2 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$
  Setting $\lambda_1 x_1 + \lambda_2 x_2 = \begin{bmatrix} \lambda_1 + \lambda_2 \\ \lambda_2 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$ forces $\lambda_2 = 0$ (bottom row), which forces $\lambda_1 = 0$ (top row). Only the trivial solution exists—**independent**.

* **Single-vector edge case ($k = 1$):**
  $\lambda_1 x_1 = \mathbf{0}$ allows $\lambda_1 \neq 0$ only when $x_1 = \mathbf{0}$. So any single non-zero vector is **linearly independent**, while $\{\mathbf{0}\}$ alone is **linearly dependent**.
---

