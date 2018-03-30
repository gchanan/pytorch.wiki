### Same Input and Output Dtype

| Function  | NumPy Equivalent | NumPy Int | NumPy UInt | NumPy Float | PyTorch Int | PyTorch UInt | PyTorch Float |
| ------------- | ------------- | ---------- | --------- | ----------- | ------------- | ---------- | ----- |
| kthvalue  | [numpy.partition](https://docs.scipy.org/doc/numpy-1.10.0/reference/generated/numpy.partition.html)  | same | same |  same | | | |
| max  | [numpy.amax](https://docs.scipy.org/doc/numpy/reference/generated/numpy.amax.html#numpy.amax)  |same | same | same | | | |
| min  | [numpy.amin](https://docs.scipy.org/doc/numpy/reference/generated/numpy.amin.html)  | same | same | same | | | |
| mode  | [scipy.stats.mode](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mode.html)  | same | same | same | | | |

### Float Upcast
| Function  | NumPy Equivalent | NumPy Int | NumPy UInt | NumPy Float | PyTorch Int | PyTorch UInt | PyTorch Float |
| ------------- | ------------- | ---------- | --------- | ----------- | ------------- | ---------- | ----- |

### Integer Upcast
| Function  | NumPy Equivalent | NumPy Int | NumPy UInt | NumPy Float | PyTorch Int | PyTorch UInt | PyTorch Float |
| ------------- | ------------- | ---------- | --------- | ----------- | ------------- | ---------- | ----- |

### Other
| Function  | NumPy Equivalent | NumPy Int | NumPy UInt | NumPy Float | PyTorch Int | PyTorch UInt | PyTorch Float |
| ------------- | ------------- | ---------- | --------- | ----------- | ------------- | ---------- | ----- |
| mean  | [numpy.mean](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.mean.html)  | float64| float64 | same | N/I | N/I | |
| median  | [numpy.median](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.median.html)  | float64 | float64 | same | same | same |  |
| norm  | [numpy.linalg.norm](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.linalg.norm.html) | float64 | float64 | same | N/I | N/I | |
| prod  | [numpy.prod](https://docs.scipy.org/doc/numpy/reference/generated/numpy.prod.html)  | int64| uint64| same | same | same | |
| std  | [num.std](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.std.html)  | float64 | float64| same | N/I | N/I | |
| sum  | [numpy.sum](https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.sum.html)  | int64| uint64| same | same |  same |  |
| var  | [numpy.var](https://docs.scipy.org/doc/numpy/reference/generated/numpy.var.html)  | float64 | float64| same | N/I | N/I | |
| cumprod  | [numpy.cumprod](https://docs.scipy.org/doc/numpy/reference/generated/numpy.cumprod.html)   | int64| uint64| same | same | same | |
| cumsum  | [numpy.cumsum](https://docs.scipy.org/doc/numpy/reference/generated/numpy.cumsum.html)  | int64| uint64| same | same | same |  |
| renorm  | None  | N/A | N/A | N/A | N/I| N/I|  |

- N/I: Not Implemented
- N/A: Not Applicable
- Same: Same input and output type