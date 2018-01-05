## Axis functions

### Reduction functions
| Function        | NumPy Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| min | error | identity |
| max | error | identity |
| kthvalue | no equivalent, error | identity |
| mode | (SciPy) empty | identity |
| median | NaN |  identity |
| mean | NaN | identity |
| var | NaN | NaN |
| std | NaN | NaN |
| sum | 0 | identity | | |
| prod | 1 | identity | | |
| norm | 0 | 1 | | |

### NN functions
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| glu | Error | Error |
| log_softmax |
| softmax |

### Math functions
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| renorm |
| cumsum |
| cumprod |
| cross |

### Tensor properties
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| size | valid | ? |
| stride | valid | ? | 


### Tensor shape
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| transpose |
| unfold |
| cat |
| chunk |
| permute |
| slice |
| split |
| stack |
| squeeze |
| unsqueeze |

### Uncategorized functions
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| index_select |
| index_copy |
| index_add |
| index_fill |
| scatter_ |
| scatter_add |
| gather |
| sort |
| topk |
| select |


Scalar Tensor behavior:

permute
./TensorShape.cpp:59:    auto dim = maybe_wrap_dim(dims[i], nDims);

select
./TensorShape.cpp:73:  dim = maybe_wrap_dim(dim, ndim);

slice
./TensorShape.cpp:95:  dim = maybe_wrap_dim(dim, ndim);

stack
./TensorShape.cpp:142:  dim = maybe_wrap_dim(dim, tensors[0].dim() + 1);

squeeze
./TensorShape.cpp:202:  dim = maybe_wrap_dim(dim, dims);

squeeze_
./TensorShape.cpp:218:  dim = maybe_wrap_dim(dim, self.dim());

unsqueeze
./TensorShape.cpp:228:  dim = maybe_wrap_dim(dim, self.dim() + 1);

unsqueeze_
./TensorShape.cpp:235:  dim = maybe_wrap_dim(dim, self.dim() + 1);

size
./TensorProperties.cpp:13:  dim = maybe_wrap_dim(dim, self.dim(), false);

stride
./TensorProperties.cpp:19:  dim = maybe_wrap_dim(dim, self.dim(), false);