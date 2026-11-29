# Aland

Part: Python threads and GIL comparison.

What I changed: I implemented `convolve_threads` in `starter_convolution.py`. It splits
the interior rows with `make_row_chunks`, starts one `threading.Thread` per chunk running
`convolve_row_range` on the shared `out` array, then joins all threads. No lock is needed
because each thread writes only its own rows and the input image is never modified.

Checks I ran: compared 1 and 4 threads with `convolve_sequential` on a small test image;
both outputs matched (np.allclose). Earlier test on my laptop with the small image
(600x800): 1 thread 4.57 s, 4 threads 4.33 s (1.05x), so practically no speedup,
as expected with the GIL.

My pull request: https://github.com/norouzi-UPC/parallel-image-convolution/pull/4

Review I did: To be added (Wenyuan's Numba PR).