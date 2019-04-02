is `device_guard: False` valid?

This comes up because we are trying to add caching to the device (see https://github.com/pytorch/pytorch/pull/18751).

Previously, it was valid to to not worry about the device, to do something like:
```
x = THCTensor_new(...)
y.set_(x)
```

and this would automatically change the device.  But this doesn't work (without virtual functions) because of the lack of variable/tensor merge.

| Function | Valid? | Explanation |
| ------------- | ------------- | ----------- |
| as_strided(Tensor(a) self, int[] size, int[] stride, int? storage_offset=None) -> Tensor(a)  | Content Cell  | |
| as_strided_(Tensor(a!) self, int[] size, int[] stride, int? storage_offset=None) -> Tensor(a!)  | Content Cell  | |
| broadcast_tensors(Tensor[] tensors) -> Tensor[] | |
| chunk(Tensor(a) self, int chunks, int dim=0) -> Tensor(a)[] | |
| cudnn_is_acceptable(Tensor self) -> bool | |
| resize_(Tensor(a!) self, int[] size) -> Tensor(a!) | |
| empty(int[] size, *, Tensor(a!) out) -> Tensor(a!) | |
| empty_like(Tensor self) -> Tensor | |
| empty_like(Tensor self, *, ScalarType dtype, Layout layout, Device device, bool pin_memory) -> Tensor | |
| expand(Tensor(a) self, int[] size, *, bool implicit=False) -> Tensor(a) | |
| expand_as(Tensor self, Tensor other) -> Tensor | |
| _cufft_get_plan_cache_size() | |
| _cufft_get_plan_cache_max_size() | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |
| | |