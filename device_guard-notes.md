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
| aten::as_strided(Tensor(a) self, int[] size, int[] stride, int? storage_offset=None) -> Tensor(a) | |
| aten::as_strided_(Tensor(a!) self, int[] size, int[] stride, int? storage_offset=None) -> Tensor(a!) | |
| aten::broadcast_tensors(Tensor[] tensors) -> Tensor[] | |
| aten::chunk(Tensor(a) self, int chunks, int dim=0) -> Tensor(a)[] | |
| aten::cudnn_is_acceptable(Tensor self) -> bool | |
| aten::resize_(Tensor(a!) self, int[] size) -> Tensor(a!) | |
| aten::empty(int[] size, *, Tensor(a!) out) -> Tensor(a!) | |
| aten::empty_like(Tensor self) -> Tensor | |
| aten::empty_like(Tensor self, *, ScalarType dtype, Layout layout, Device device, bool pin_memory) -> Tensor | |
| aten::expand(Tensor(a) self, int[] size, *, bool implicit=False) -> Tensor(a) | |
| aten::expand_as(Tensor self, Tensor other) -> Tensor | |
| aten::isnan(Tensor self) -> Tensor | |
| aten::is_distributed(Tensor self) -> bool | |
| aten::is_floating_point(Tensor self) -> bool | |
| aten::is_complex(Tensor self) -> bool | |
| aten::is_nonzero(Tensor self) -> bool | |
| aten::is_same_size(Tensor self, Tensor other) -> bool | |
| aten::is_signed(Tensor self) -> bool | |
| aten::narrow(Tensor(a) self, int dim, int start, int length) -> Tensor(a) | |
| aten::reshape(Tensor self, int[] shape) -> Tensor | |
| aten::reshape_as(Tensor self, Tensor other) -> Tensor | |
| aten::select(Tensor(a) self, int dim, int index) -> Tensor(a) | |
| aten::size(Tensor self, int dim) -> int | |
| aten::slice(Tensor(a) self, int dim=0, int start=0, int end=9223372036854775807, int step=1) -> Tensor(a) | |
| aten::split(Tensor(a) self, int split_size, int dim=0) -> Tensor(a)[] | |
| aten::split_with_sizes(Tensor self, int[] split_sizes, int dim=0) -> Tensor[] | |
| aten::squeeze(Tensor(a) self) -> Tensor(a) | |
| aten::squeeze(Tensor(a) self, int dim) -> Tensor(a) | |
| aten::squeeze_(Tensor(a!) self) -> Tensor(a!) | |
| aten::squeeze_(Tensor(a!) self, int dim) -> Tensor(a!) | |
| aten::stride(Tensor self, int dim) -> int | |
| aten::sum_to_size(Tensor self, int[] size) -> Tensor | |
| aten::t(Tensor(a) self) -> Tensor(a) | |
| aten::t_(Tensor(a!) self) -> Tensor(a!) | |
| aten::transpose(Tensor(a) self, int dim0, int dim1) -> Tensor(a) | |
| aten::transpose_(Tensor(a!) self, int dim0, int dim1) -> Tensor(a!) | |
| aten::unsqueeze(Tensor(a) self, int dim) -> Tensor(a) | |
| aten::unsqueeze_(Tensor(a!) self, int dim) -> Tensor(a!) | |
| aten::view_as(Tensor self, Tensor other) -> Tensor | |
 aten::sparse_dim(Tensor self) -> int | |
| aten::_dimI(Tensor self) -> int | |
| aten::dense_dim(Tensor self) -> int | |
| aten::_dimV(Tensor self) -> int | |
| aten::_nnz(Tensor self) -> int | |
| aten::is_coalesced(Tensor self) -> bool | |
| aten::_indices(Tensor(a) self) -> Tensor(a) | |
| aten::_values(Tensor(a) self) -> Tensor(a) | |
| aten::_coalesced_(Tensor(a!) self, bool coalesced) -> Tensor(a!) | |
| aten::indices(Tensor(a) self) -> Tensor(a) | |
| aten::values(Tensor(a) self) -> Tensor(a) | |
| aten::numel(Tensor self) -> int | |
| aten::to(Tensor self, *, ScalarType dtype, Layout layout, Device device, bool pin_memory, bool non_blocking=False, bool copy=False) -> Tensor | |
| aten::to(Tensor self, Device device, ScalarType dtype, bool non_blocking=False, bool copy=False) -> Tensor | |
| aten::to(Tensor self, ScalarType dtype, bool non_blocking=False, bool copy=False) -> Tensor | |
| aten::to(Tensor self, Tensor other, bool non_blocking=False, bool copy=False) -> Tensor | |
| aten::data_ptr(Tensor self) -> void* | |
| aten::set_(Tensor(a!) self, Storage source) -> Tensor(a!) | |
| aten::set_(Tensor(a!) self, Storage source, int storage_offset, int[] size, int[] stride=[]) -> Tensor(a!) | |
| aten::set_(Tensor(a!) self, Tensor source) -> Tensor(a!) | |
| aten::set_(Tensor(a!) self) -> Tensor(a!) | |
| aten::is_set_to(Tensor self, Tensor tensor) -> bool | |
| aten::view(Tensor(a) self, int[] size) -> Tensor(a) | |
| aten::unfold(Tensor(a) self, int dimension, int size, int step) -> Tensor(a) | |
