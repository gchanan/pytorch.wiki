I've looked into this and what numpy describes as "broadcasting" (see [here](https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html)) are in my opinion multiple different features.

## Pointwise functions

###  Pointwise two-tensor-operand math functions:

For out of the place functions, these follow normal numpy-style broadcast semantics.  In-place functions follow the same rules with the restriction that the resulting tensor cannot change size (this is the same as numpy, although I couldn't find numpy documentation to this effect).  These functions are:
* add
* atan2
* div
* fmod
* lerp
* mul
* pow
* remainder
* dist
* sub (tensor only, no torch.)

###  Pointwise two-tensor-operand comparison functions:

Same semantics as the math functions.  These are:
* eq
* ge
* gt
* le
* lt
* max
* min
* ne

### Pointwise three-tensor-operand math functions:

Same rules as other pointwise functions, although it's actually easier to implement as expanding all 3 together when out of place (a small proof shows this is equivalent).  When in place, the non-result tensors are broadcast to the size of the resulting tensor (i.e. same behavior as the 2-operand case).  These functions are:
* addcdiv
* addcmul

### A note on backwards incompatibility for pointwise functions:

Some torch functions previously allowed relaxed pointwise shape requirements: as long as the number of elements were equal the arguments were accepted and the pointwise operation behaved as if the tensors were 1-d (the result is the same as the first argument).

I implemented the following fallback procedure, preferring broadcasting:
1) check if the arguments are broadcastable, if they are, broadcast and run the function
2) if the arguments are not broadcastable, fall back to previous 1-d behavior.

Note that this is fallback procedure is not backwards compatible in the case where the arguments are broadcastable and have the same number of elements.  For example, consider adding a (1,4) and (4,1) tensors together.  Previously, this would result in a (1,4) tensor, but now it results in a (4,4) tensor.  It is often obvious where the behavior changed because subsequent calls fail due to size mismatches, but this isn't always the case (e.g. imagine taking the sum over the resulting tensor (which represents an error), which now has 4 times as many non-negative elements).

The functions that behave this way are:
* pow
* add
* sub
* mul
* div
* fmod
* remainder
* addcmul
* addcdiv

### Matmul

### (non-fused) BLAS functions

### Fused BLAS functions

### LAPACK functions

There isn't a 1-to-1 mapping of numpy lapack functions to torch lapack functions, but the numpy.linalg package contains close-ish functions.

Many numpy.linalg functions with a single ndarray operand claim they support broadcasting (see e.g. https://docs.scipy.org/doc/numpy/reference/generated/numpy.linalg.svd.html), which is strange because broadcasting is only described in terms of two operands.  What they actually seem to mean is they support "batched/stacked broadcasting" (a-la matmul).  These numpy.linalg functions are: inv, eigvals, eigvalsh, eig, eigh, svd, slogdet, pinv, det, cholesky.

numpy.linalg two n-d array argument functions with torch equivalents are:
* lstsq (~ torch.gels)
No broadcasting
* solve (~ torch.gesv)
Is actually two functions:
  * solve:  (m,m), (m,n)->(m,n)
  * solve1: (m,m,  (m)   ->(m)
both of which support "batched/stacked broadcasting".  solve1 is selected iff ndims(A) -1 == ndims(b).  This leads to some weird results as the dimensions of the tensors change, e.g:
```
# not solve-1
>>> np.linalg.solve(np.random.randn(2,4,5,9,6,6), np.random.randn(6,15)).shape
(2, 4, 5, 9, 6, 15)
# not solve-1
>>> np.linalg.solve(np.random.randn(2,4,5,9,6,6), np.random.randn(9,6,15)).shape
(2, 4, 5, 9, 6, 15)
# not solve-1
>>> np.linalg.solve(np.random.randn(2,4,5,9,6,6), np.random.randn(5,9,6,15)).shape
(2, 4, 5, 9, 6, 15)
# solve-1, old pattern doesn't work:
>>> np.linalg.solve(np.random.randn(2,4,5,9,6,6), np.random.randn(4,5,9,6,15)).shape
Traceback (most recent call last):
...
ValueError: solve1: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (m,m),(m)->(m) (size 15 is different from 6)

# need to match up dimensions according to solve1
>>> np.linalg.solve(np.random.randn(2,4,5,9,6,6), np.random.randn(2,4,5,9,6)).shape
(2, 4, 5, 9, 6)
```

These are:
* btrifact
* btrisolve
* eig
* gels
* geqrf
* gesv
* inverse
* orgqr
*ormqr
* potrf
* potri
* potrs
* pstrf
* qr
* svd
* symeig