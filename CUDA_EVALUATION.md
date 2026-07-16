# CUDA feasibility on the installed RTX 5060 Ti

## Decision

CUDA is not the primary optimization path for the faithful `G=1`, FP64
algorithm. The workload contains a serial rejection/update chain:

```text
remove particle -> propose -> query mutable 3x3 cells -> commit -> retry
```

A scratch implementation of that chain was substantially slower on the GPU even
when many independent configurations were batched. The CPU event-driven
scheduler is therefore the implementation target.

This is a measured no-go decision, not a claim that hard-disk algorithms cannot
run efficiently on GPUs. A different relaxation algorithm, many independent
simulations, or a validated mixed-precision representation changes the problem.

## Hardware and toolchain

- GPU: NVIDIA GeForce RTX 5060 Ti, 16 GiB, compute capability 12.0, 36 SMs.
- Link: PCIe 5.0 x8; measured pinned-memory bandwidth about 27 GB/s.
- Required compiler:
  `/usr/local/cuda-12.8/bin/nvcc -arch=sm_120`.
- `/usr/bin/nvcc` is CUDA 12.0 and cannot target this Blackwell GPU.

The scratch GPU kernel used one warp per independent simulation and reproduced
dynamic linked-cell removal/addition, periodic 3x3 neighbor checks, and serial
rejection. Parameters were `N=4096`, 73x73 cells, 1024 accepted relocations, and
roughly 47-51 attempts per accepted relocation.

The CPU comparator used GCC 13 with `-O3 -march=native`, OpenMP across independent
simulations, and the six physical Ryzen 5 9600X cores.

## FP64 measurements

These timings are engineering evidence from the current interactive desktop,
not the final statistical benchmark. GPU numbers are kernel-only and therefore
already exclude transfers and the outer 2536-step scheduling work.

| Independent simulations G | CPU FP64 | RTX FP64 | CPU advantage |
|---:|---:|---:|---:|
| 1 | 1.741 ms | 115.479 ms | 66.3x |
| 6 | 1.780 ms | 122.303 ms | 68.7x |
| 32 | 12.008 ms | 119.333 ms | 9.94x |
| 128 | 38.365 ms | 113.552 ms | 2.96x |
| 512 | 152.336 ms | 297.497 ms | 1.95x |

An empty launch measured 2.33 microseconds. Launching one overlap kernel for all
2536 radius increments would therefore impose at least 5.90 ms of launch latency
alone. A separate `G=1` overlap-scan proxy measured 8.25 microseconds per scan,
or about 20.9 ms over the complete schedule before relaxation and transfers.

## Why FP32 is not a drop-in answer

FP32 crossed the conservative CPU throughput result only for large batches:

| Independent simulations G | CPU | RTX FP32 | GPU speedup |
|---:|---:|---:|---:|
| 128 | 38.84 ms | 36.50 ms | 1.06x |
| 512 | 148.40 ms | 43.28 ms | 3.43x |

Global-coordinate FP32 is not fidelity-safe here. Around `x=73`, one float ULP
is approximately `7.63e-6`, larger than the final radius increment of
approximately `5.00e-6`. A future cell-local or mixed-precision batching mode
would need explicit overlap-decision and ensemble-statistics validation and must
be reported as a separate algorithmic tier.

## Scratch reproduction

The probes are intentionally outside the worktree:

```bash
/usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_120 --use_fast_math -lineinfo \
  /tmp/cuda_dynamic_probe.cu -o /tmp/cuda_dynamic_probe_v2
/tmp/cuda_dynamic_probe_v2

g++ -O3 -march=native -fopenmp -DNDEBUG \
  /tmp/cpu_dynamic_probe.cpp -o /tmp/cpu_dynamic_probe
OMP_PROC_BIND=close OMP_PLACES=cores /tmp/cpu_dynamic_probe
```

The use of `--use_fast_math` makes this a favorable throughput probe for CUDA,
not a correctness-equivalent production build. The current desktop also had
active GPU clients, so the final report treats these numbers as a feasibility
screen rather than headline performance data.
