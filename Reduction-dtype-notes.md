| Function  | NumPy Equivalent | NumPy Int | NumPy UInt | NumPy Float | PyTorch Int | PyTorch UInt | PyTorch Float |
| ------------- | ------------- | ---------- | --------- | ----------- | ------------- | ---------- | ----- |
| kthvalue  | [numpy.partition](https://docs.scipy.org/doc/numpy-1.10.0/reference/generated/numpy.partition.html)  | Same | Same |  Same | | | |
| max  | [numpy.amax](https://docs.scipy.org/doc/numpy/reference/generated/numpy.amax.html#numpy.amax)  |Same | Same | Same | | | |
| mean  | [numpy.mean](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.mean.html)  | float64| float64 | Same | N/I | N/I | |
| median  | [numpy.median](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.median.html)  | float64 | float64 | Same | Same | Same |  |
| min  | [numpy.amin](https://docs.scipy.org/doc/numpy/reference/generated/numpy.amin.html)  | Same | Same | Same | | | |
| mode  | [scipy.stats.mode](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mode.html)  | Same | Same | Same | | | |
| norm  | [numpy.linalg.norm](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.linalg.norm.html) | float64 | float64 | Same | N/I | N/I | |
| prod  | [numpy.prod](https://docs.scipy.org/doc/numpy/reference/generated/numpy.prod.html)  | int64| uint64| Same | Same | Same | |
| std  | [num.std](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.std.html)  | float64 | float64| Same | N/I | N/I | |
| sum  | [numpy.sum](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.sum.html)  | int64| uint64| same | same |  same |  |
| var  | [numpy.var](https://docs.scipy.org/doc/numpy/reference/generated/numpy.var.html)  | float64 | float64| Same | N/I | N/I | |
| cumprod  | [numpy.cumprod](https://docs.scipy.org/doc/numpy/reference/generated/numpy.cumprod.html)   | int64| uint64| Same | X| X| X|
| cumsum  | [numpy.cumsum](https://docs.scipy.org/doc/numpy/reference/generated/numpy.cumsum.html)  | int64| uint64| Same | X| X| X|
| renorm  | None  | N/A | N/A | N/A | N/I| N/I|  |

- N/I: Not Implemented
- N/A: Not Applicable
- Same: Same input and output type