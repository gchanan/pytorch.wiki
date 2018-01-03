## Axis functions

### Reduction functions
| Function        | NumPy Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| min | error | identity |
| max | error | identity |
| kthvalue | | |
| mode | (SciPy) empty | identity |
| median | NaN |  identity |
| mean | NaN | identity |
| var | NaN | NaN |
| std | NaN | NaN |
| sum | 0 | identity if dim in [0, 1] | | |
| prod | 1 | identity if dim in [0, 1] | | |
| norm | 0 | 1 | | |

### NN functions
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| glu |
| log_softmax |
| softmax |

### Math functions
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| renorm |
| cumsum |
| cumprod |
| cross |


### Uncategorized functions
| Function        | Empty tensor behavior | Scalar tensor behavior | Empty working? | Scalar working? |
| --------------- | -------------         | ---------------------- | -------------- | --------------- |
| transpose |
| index_select |
| index_copy |
| index_add |
| index_fill |
| unfold |
| scatter_ |
| scatter_add |
| gather |
| sort |
| topk |
| cat |
| chunk |
| narrow |
| permute |
| select |
| size |
| slice |
| split |
| squeeze |
| stack |
| stride |
| unsqueeze |

