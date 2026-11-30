# MohammadJavad

Part: Row chunks, final checks and report.

What I changed: I wrote the row-splitting function, ran the sequential
baseline, and added the timing and result image to the report. I also
completed the parallel histogram bonus.

Checks I ran: I tried different row splits, including cases with leftover
rows, and checked that the chunked output matched the sequential output.
I ran each histogram method three times. The locked and private versions
matched the sequential histogram in all 256 bins. The unlocked version
lost some counts.

My pull request: 
- [PR #1](https://github.com/norouzi-UPC/parallel-image-convolution/pull/1) — Row chunks
- [PR #2](https://github.com/norouzi-UPC/parallel-image-convolution/pull/2) — Sequential baseline and report
- [PR #3](https://github.com/norouzi-UPC/parallel-image-convolution/pull/3) — Histogram bonus

Review I did: I tested Hamed's SharedMemory code in [PR #6](https://github.com/norouzi-UPC/parallel-image-convolution/pull/6). I ran the benchmark three times on Windows. The outputs with 1 and 4 processes matched the sequential result in every run. I [posted the results in the PR conversation](https://github.com/norouzi-UPC/parallel-image-convolution/pull/6#issuecomment-7291188421).
