# Parallel Image Convolution

Team: MohammadJavad, Aland, Hamed and Wenyuan.

## Computer and method

- Computer / CPU: Intel Core i7-13800H, 14 cores and 20 logical processors.
- Operating system: Windows 11.
- Python and Numba versions: Python 3.14.2; Numba: 0.68.1.
- Number of measurements: Sequential Python: 3 runs, median reported.

We used the supplied 5×5 edge kernel on the 600×800 and 1600×2400 images.
We ran the script three times and report the median time for each method.
We warmed up Numba before timing and timed convolution and energy
reduction separately. Process times include starting and joining workers
and setting up and cleaning up shared memory.

## Small-image results

| Method | Median time (s) | Speedup vs sequential Python |
| --- | ---: | ---: |
| Sequential Python | 2.386172 | 1.00× |
| Python threads, 1 | 2.350282 | 1.02× |
| Python threads, 4 | 2.286410 | 1.04× |
| SharedMemory processes, 1 | 2.749274 | 0.87× |
| SharedMemory processes, 4 | 1.107583 | 2.15× |
| Numba threads, 1 | 0.002019 | 1181.86× |
| Numba threads, 4 | 0.000837 | 2850.86× |

| Comparison | One-worker time / four-worker time |
| --- | ---: |
| Python threads | 1.03× |
| SharedMemory processes | 2.48× |
| Numba, small image | 2.41× |
| Numba, large image | 2.12× |

![Sequential edge-detection result](baseline_result.png)

## Large-image Numba results

| Threads | Median convolution time (s) | Median energy reduction time (s) | Energy |
| --- | ---: | ---: | ---: |
| 1 | 0.012519 | 0.001885 | 30201.40042065 |
| 4 | 0.005907 | 0.000795 | 30201.40042075 |

The energy differs by about 0.00000010. Floating-point addition can
round differently when partial sums are combined in a different order.

## Explanation

**Why can the convolution workers run without a lock?**

Each worker reads the same input image and writes to its own output rows.
The output rows are disjoint.

**Why did Python threads give little speedup?**

Most of the work is in Python loops. In standard CPython, the GIL lets
only one thread execute Python bytecode at a time. Going from one to four
threads gave a speedup of 1.03×.

**How do processes and SharedMemory help?**

Separate processes can run the loops on different cores. SharedMemory
lets the workers access the same input and output arrays. Starting one
process added overhead. With four processes, the convolution ran 2.15×
as fast as sequential Python.

**What does Numba change, and how does the energy reduction work?**

Numba compiles the loops into machine code. With `prange`, the threads
process different rows. Each thread sums squared pixel values, then the
partial sums are added. The speedup over Python includes compilation.
The one- and four-thread Numba runs show how the compiled code scales.

## Checks

- On the small image, row chunks, Python threads, SharedMemory processes
  and Numba matched the sequential output within numerical tolerance.
- On the large image, the one- and four-thread Numba outputs matched
  within numerical tolerance.
- Numba kept a zero two-pixel border on both images. Its energy agreed
  with `np.sum(out * out)` within numerical tolerance.
- In a separate Linux check, both shared-memory blocks were released
  after normal runs and after a forced worker error.

## Optional histogram bonus

Each method ran three times on the 480,000-pixel small image. The
parallel versions used four processes.

| Method | Median time (s) | Counts in runs 1, 2 and 3 |
| --- | ---: | --- |
| Sequential | 0.128920 | 480,000 / 480,000 / 480,000 |
| Shared without a lock | 0.509269 | 478,421 / 479,337 / 478,995 |
| Shared with a lock | 3.065877 | 480,000 / 480,000 / 480,000 |
| Private histograms | 0.489690 | 480,000 / 480,000 / 480,000 |

The unlocked version lost 1,579, 663 and 1,005 counts. When two workers
read the same bin count and both write back the incremented value, one
increment can be lost.

The locked and private versions matched the sequential result in all
256 bins. The lock makes workers take turns updating the shared counts.
With private histograms, each worker counts its own rows and the four
histograms are added at the end. The private version took about one
sixth of the locked version's time. Sequential was fastest on this image.
