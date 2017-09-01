## Overview

Link to original PyTorch script: https://gist.github.com/hal3/8c170c4400576eb8d0a8bd94ab231232

Link to original DyNet script: https://gist.github.com/neubig/7d874d327e7d700bb609479f6cf359bb

Initial results:

| Run  | Time (s) |
| ------------- | ------------- |
| DyNet  | 1.206  |
| PyTorch | 13.047 |
| PyTorch (OMP_NUM_THREADS=1) | 8.36 |

## Investigation

Ok, so why are we so slow?  Let's break down the time spent in each operation, starting with the forward.

The following table lists the cumulative running time if we `continue` after each labeled state (these are different runs, so don't match up exactly to the above).
* Everything but `total` only includes the forward
* The DyNet runs include an `npvalue` call at the last stage because of DyNet's lazy evaluation
* The PyTorch runs are with OMP_NUM_THREADS=1

| Run| preprocess | concat | affine_t | rectify	| affine_transform | arg_min | loss | forward | total |
| -- | ---------- | ------ | ---------------- | ------- | ---------------- | ------- | ---- | ------- | ----- |
| Dynet | 0.52 | 0.73 |0.78 |0.82 |0.82 | 0.87 | 0.95 | 1.00 | 1.29 |
| PyTorch | 0.64 | 0.78 | 1.27 | 1.44 | 1.76 | 1.93 |2.37 | 2.91 | 8.71 |

Some observations
* PyTorch really starts to fall behind when we get to affine_transform
* Most of the overhead is in backward + optimize, where PyTorch takes ~5.71 seconds compared to ~.3 seconds for DyNet.

For investigating affine_transform/linear overhead, https://github.com/pytorch/pytorch/issues/2560 includes a simple benchmark -- let's look at that.  I did some binary search over commits:

| Commit | Time |
| ------ | ---- |
| [master](https://github.com/pytorch/pytorch/commit/579fc7e95917ed195ca351a8ff967cf90e2d3c53) | 5.74 |
| [v0.12](https://github.com/pytorch/pytorch/commit/ccd5f4dbfcf8ba4d5903a5b57f0200742833dd54) | 1.94 |
| [added twice differentiation for a bunch of ops](https://github.com/pytorch/pytorch/commit/4e18d8979130f7d837da1acc1eaebb6bc57d1f13) | 3.94 |
| [added twice differentiation for a bunch of ops~1](https://github.com/pytorch/pytorch/commit/de9845588d2b6f411641b442cdb5c5fe7e2dba75) | 1.62 |
| [Use torch.matmul in nn.Linear](https://github.com/pytorch/pytorch/commit/da0fad8a7a3721eccdd60460914b62dda95daff9) | 5.60 |
| [Use torch.matmul in nn.Linear~1](https://github.com/pytorch/pytorch/commit/2c038f20748c588c9e98f3d549036237ab280ff7) | 4.10 |

Those two commits basically represent the entire slowdown and suggest the issue is python overhead: twice differentiation causes the backward to invoke python `Variable` functions (which parse arguments in python) rather than `Tensor` functions.  Using torch.matmul in nn.Linear also increases the python overhead (it's a complicated function written in Python).