# Parallel Image Convolution

Team: MohammadJavad, Aland, Hamed and Wenyuan.

## Computer and method

- Computer / CPU: Intel Core i7-13800H, 14 cores and 20 logical processors.
- Operating system: Windows 11.
- Python and Numba versions: Python 3.14.2; Numba: 0.68.1.
- Number of measurements: Sequential Python: 3 runs, median reported.

The input images are 600x800 and 1600x2400. We use the supplied 5x5 edge kernel. The outer two-pixel frame stays zero. Numba is warmed up before timing. Process times include starting and joining the workers, shared-memory setup and cleanup.

Use measurements from the same computer for all methods in each comparison table. If reporting results from another computer, give it a separate table and identify that computer.

## Small-image results

| Method | Time (s) | Sequential Python time / this time |
| --- | --- | --- |
| Sequential Python | 2.504324 | 1.00 |
| Python threads: 1 | To be completed | To be completed |
| Python threads: 4 | To be completed | To be completed |
| SharedMemory processes: 1 | To be completed | To be completed |
| SharedMemory processes: 4 | To be completed | To be completed |
| Numba threads: 1 | To be completed | To be completed |
| Numba threads: 4 | To be completed | To be completed |

| Comparison | T1 / T4 |
| --- | --- |
| Python threads | To be completed |
| SharedMemory processes | To be completed |
| Numba, small image | To be completed |
| Numba, large image | To be completed |

![Sequential edge-detection result](baseline_result.png)


## Large image: Numba

| Threads | Time (s) | Energy |
| --- | --- | --- |
| 1 | To be completed | To be completed |
| 4 | To be completed | To be completed |

## Explanation

Why do the convolution workers not need a lock? 

Each worker reads the input image and writes to its own output rows. 
The output rows do not overlap, so two workers never write to the same pixel.
This means that no lock is needed for the convolution.

Why do Python threads give little speedup for these loops? 

Most of the calculation is done in Python loops. In standard CPython,
the GIL prevents several threads from executing these Python loops at
the same time. Extra threads also add some overhead, so they may give
little speedup.

How do processes and SharedMemory help? 

Separate processes can run the calculations at the same time on
different CPU cores. SharedMemory lets them access the same input and
output arrays without sending a separate copy of the full image to
each worker. Starting the processes and managing shared memory also
take time.

What does Numba change, and how does the energy reduction work? 

Numba compiles the loops into machine code. With prange, different
threads can process different rows. For the energy calculation, the
threads calculate partial sums of the squared pixel values. These
partial sums are then added together.

Speedup over pure Python includes the benefit of compiled code. We use one versus four Numba threads to discuss native parallel scaling.

## Checks

- Sequential row chunks match the baseline: Passed.
- Thread, process and Numba outputs match the baseline: To be completed.
- One-thread and four-thread Numba outputs match on the large image: To be completed.
- Energy agrees with `np.sum(out * out)`: To be completed.
- The outer frame is zero and the image has no chunk seams: To be completed.
- Shared-memory cleanup: To be completed.

## Optional histogram bonus

## Optional histogram bonus

We ran each method three times on `small_image.png`, which has 480,000
pixels. The parallel runs used four processes. The table shows the median
time and the pixel count from each run.

| Method | Median time (s) | Counts in runs 1, 2 and 3 |
| --- | ---: | --- |
| Sequential | 0.134776 | 480,000 / 480,000 / 480,000 |
| Shared without a lock | 0.469966 | 479,117 / 478,775 / 479,163 |
| Shared with a lock | 3.055245 | 480,000 / 480,000 / 480,000 |
| Private histograms | 0.504199 | 480,000 / 480,000 / 480,000 |

The unlocked version missed 883, 1,225 and 837 pixels. When two workers
read the same bin count and both write back an incremented value, one
increment is lost.

The locked and private versions matched the sequential result in all
256 bins. The lock makes workers take turns updating the shared counts.
With private histograms, each worker counts its own rows and we add the
four histograms at the end.

The private version took about one sixth of the locked version's time.
The sequential version was fastest on this image. The parallel timings
include starting the workers and setting up and cleaning up shared memory.
