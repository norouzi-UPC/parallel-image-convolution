# Hamed

   Part: Multiprocessing and SharedMemory.

   What I changed: I added the SharedMemory convolution. Each process
   calculates its own rows. The program waits for the processes to finish
   and releases the shared memory.

   Checks run during review: On Linux, 1 and 4 processes both matched the
   sequential result exactly on the 600 × 800 image. The two-pixel border
   stayed zero. Both shared-memory blocks were released after a normal run
   and after a forced worker error.

   My pull request: [PR #6 — SharedMemory convolution](https://github.com/norouzi-UPC/parallel-image-convolution/pull/6)

   Review I did: I reviewed the SharedMemory timings and correctness checks in [PR #8](https://github.com/norouzi-UPC/parallel-image-convolution/pull/8).
