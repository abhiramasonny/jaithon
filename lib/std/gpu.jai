#: Compute on the GPU (device buffers, Metal kernels, common vector ops) with a CPU
#: path for every operation. Facade over the modules in `std/gpu/`.
#:
#: ```
#: vector_add([1.0, 2.0], [3.0, 4.0])    # [4.0, 6.0]
#: dot([1.0, 2.0], [3.0, 4.0])           # 11.0
#: reduce_sum([1.0, 2.0, 3.0])           # 6.0
#: ```
from std.gpu.device import FN_GPU_KERNEL, device_count, device_name, flush, is_available
from std.gpu.device import is_gpu_kernel, mixed_precision, set_device, set_mixed_precision
from std.gpu.device import live_buffers, live_floats, set_touch_hook, synchronize
from std.gpu.kernel import Buffer, Kernel
from std.gpu.ops import conv2d_async, conv2d_data_grad_async, conv2d_weights_grad_async
from std.gpu.ops import labels_valid, matmul_async, mha_async, mlp3_bwd_step, mlp3_sgd_epoch
from std.gpu.ops import mlp3_sgd_step, mlp_bwd_step, mlp_sgd_epoch, mlp_sgd_step
from std.gpu.vector import MIN_GPU_ELEMENTS, dot, map_kernel, matmul, reduce_sum, vector_add
from std.gpu.vector import vector_mul

export { FN_GPU_KERNEL, device_count, device_name, flush, is_available }
export { is_gpu_kernel, live_buffers, live_floats, mixed_precision, set_device }
export { set_mixed_precision, set_touch_hook, synchronize }
export { Buffer, Kernel }
export { conv2d_async, conv2d_data_grad_async, conv2d_weights_grad_async, labels_valid }
export { matmul_async, mha_async, mlp3_bwd_step, mlp3_sgd_epoch, mlp3_sgd_step }
export { mlp_bwd_step, mlp_sgd_epoch, mlp_sgd_step }
export { MIN_GPU_ELEMENTS, dot, map_kernel, matmul, reduce_sum, vector_add, vector_mul }
