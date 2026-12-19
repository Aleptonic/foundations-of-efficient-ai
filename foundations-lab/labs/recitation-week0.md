# Week 0 recitation: covariance via `np.einsum('ni,nj -> ij', Xc, Xc) / N`

*Transcribed from the student's own explanation (19 Dec 2026). No ideas added by the tutor.*

In `'ni,nj -> ij'`, `n` indexes samples and `i`, `j` index features. The index `n` is summed over, because it appears in the inputs but not in the output. For each pair of features `(i, j)`, the formula multiplies centered feature `i` by centered feature `j` for every sample, then averages over the samples. Because the features were centered beforehand, that average is the covariance of feature `i` and feature `j`.

**Not yet answered by the student:** what the diagonal (`i = j`) of the result holds, and which function from `lab0.py` it matches.
