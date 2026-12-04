# Examples

Ten programs, each a complete project that shows a different side of Jaithon. Run them from the
repository root after `make`.

| Example | What it shows | Run |
| --- | --- | --- |
| [`tour`](tour/main.jai) | The language in one real program: an interpreter for a small expression language with closures, built from enums, `match`, classes, traits, errors and lambdas | `jaithon run examples/tour/main.jai` |
| [`fractal`](fractal/main.jai) | One Mandelbrot image computed four ways: dynamic code under the JIT, `@compile` on one core, isolates on every core, and a GPU `@kernel`, with timings | `jaithon run examples/fractal/main.jai` |
| [`galaxy`](galaxy/main.jai) | Two galaxies colliding: 24,576-star all-pairs gravity, splatting, bloom and tone mapping, all as Jaithon GPU kernels, encoded to video | `jaithon run examples/galaxy/main.jai` |
| [`cifar_resnet`](cifar_resnet/train.jai) | ResNet-20 trained from scratch on CIFAR-10 on the GPU with `jaitensor`, beside the same recipe in PyTorch | `jaithon run examples/cifar_resnet/train.jai` |
| [`source_gpt`](source_gpt/train.jai) | A byte-level GPT trained on this repository's own Jaithon source, then sampled with a KV cache | `jaithon run examples/source_gpt/train.jai` |
| [`yolo_detect`](yolo_detect/detect.jai) | YOLOv8 object detection: an ONNX model imported and run on the GPU by `jaicv`, no Python at run time | `examples/yolo_detect/fetch_model.sh`, then `jaithon run examples/yolo_detect/detect.jai photo.jpg` |
| [`turtle_patrol`](turtle_patrol/main.jai) | A jaiROS system: turtlesim, a patrol node with a P controller, a service-driven pen, tf2 broadcasting and a chaser that follows through transform lookups | `jaithon run examples/turtle_patrol/main.jai` |
| [`drone_mission`](drone_mission/main.jai) | JaiPX4 (PX4 in Jaithon) flies an x500 mission in jaiZebo, then the flight log is plotted | `jaithon run examples/drone_mission/main.jai` |
| [`quadruped`](quadruped/main.jai) | A Unitree Go2 stands up and trots under a balance controller in jaiZebo, rendered photoreal | `jaithon run examples/quadruped/main.jai` |
| [`flight_controller`](flight_controller/attitude.jai) | A 1 kHz attitude controller written once and run on the Mac, as Cortex-M7 firmware in QEMU and on an STM32H743 in Renode, with identical output | `examples/flight_controller/run.sh` |

Notes:

- `galaxy`, `fractal`'s GPU path, `cifar_resnet`, `source_gpt`, `yolo_detect` and `quadruped`'s
  render need a Metal GPU (any Apple silicon Mac).
- `cifar_resnet` reads CIFAR-10 from `data/cifar-10`; `yolo_detect` exports a model once with `uv`;
  `quadruped` needs a clone of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie);
  `flight_controller` needs `arm-none-eabi-gcc` and QEMU (both in the Brewfile), and uses Renode
  when it is installed.
- More focused jaiROS demos (talker and listener, services, actions, parameters, lifecycle,
  composition) are in `packages/jairos/examples`.
