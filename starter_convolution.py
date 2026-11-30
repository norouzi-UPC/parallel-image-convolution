"""
starter_convolution.py — Student Starter Template (Local-Image Edition)
-----------------------------------------------------------------------
Parallel 2D Image Convolution & Synchronization
Group submission approved by the professor, as confirmed by MohammadJavad.
Effort: ~1.5h in-class + up to 1.5h self-paced at home.

Required Local Files in Working Directory:
  - `utilities.py`
  - `small_image.png` (600 x 800 grayscale PNG for Milestones 1-3A & Bonus)
  - `large_image.png` (1600 x 2400 grayscale PNG for Milestone 3B scaling)

Instructions:
  - Complete each TODO section in order (Milestones 1 -> 3, plus Optional Bonus).
  - Run this file frequently: built-in `assert` checks verify correctness at
    every milestone before moving to the next one.
  - Keep the `if __name__ == "__main__":` guard intact so `multiprocessing`
    works safely on Windows, macOS, and Linux.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from contextlib import ExitStack
from multiprocessing import Lock, Process, shared_memory
import numpy as np

from utilities import (
    DEFAULT_LARGE_IMAGE,
    DEFAULT_SMALL_IMAGE,
    get_kernels,
    load_grayscale_image,
    plot_comparison,
)

try:
    from numba import njit, prange, set_num_threads
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


# ==============================================================================
# MILESTONE 1 (25 pts): Sequential Baseline & Row-Wise Domain Decomposition
# ==============================================================================
def convolve_sequential(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute valid 5x5 2D convolution on interior pixels [2..H-2, 2..W-2)."""
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float64)

    for r in range(2, H - 2):
        for c in range(2, W - 2):
            acc = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
            out[r, c] = acc

    return out


def make_row_chunks(
    num_workers: int, start_row: int = 2, end_row: int | None = None
) -> list[tuple[int, int]]:
    """Divide rows between workers, with leftover rows in the last chunk."""
    if end_row is None:
        raise ValueError("Please pass end_row explicitly.")
    if num_workers < 1:
        raise ValueError("num_workers must be at least 1.")
    if end_row < start_row:
        raise ValueError("end_row must be at least start_row.")

    rows_per_worker = (end_row - start_row) // num_workers
    chunks = []

    for worker in range(num_workers):
        first_row = start_row + worker * rows_per_worker
        last_row = first_row + rows_per_worker

        if worker == num_workers - 1:
            last_row = end_row

        chunks.append((first_row, last_row))

    return chunks


def convolve_row_range(
    img: np.ndarray, kernel: np.ndarray, out: np.ndarray, r_start: int, r_end: int
) -> None:
    """Compute 5x5 convolution ONLY for rows `r` in [r_start, r_end)."""
    _, W = img.shape
    for r in range(r_start, r_end):
        for c in range(2, W - 2):
            acc = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
            out[r, c] = acc


# ==============================================================================
# MILESTONE 2 (20 pts): Threading Experiment (Testing the GIL)
# ==============================================================================
def convolve_threads(
    img: np.ndarray, kernel: np.ndarray, num_workers: int = 4
) -> np.ndarray:
    """Run row-chunked 5x5 convolution across `num_workers` Python threads."""
    out = np.zeros_like(img)
    H, W = img.shape
    chunks = make_row_chunks(num_workers, start_row=2, end_row=H - 2)
    threads = [
        threading.Thread(target=convolve_row_range, args=(img, kernel, out, start, end))
        for start, end in chunks
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


# ==============================================================================
# MILESTONE 3A (30 pts): Multiprocessing + Zero-Copy SharedMemory
# ==============================================================================
def _run_processes(processes):
    """Wait for workers and stop with an error if a worker failed."""
    started = []
    try:
        for process in processes:
            process.start()
            started.append(process)
        for process in started:
            process.join()
        for process in started:
            if process.exitcode != 0:
                raise RuntimeError(f"Worker failed with exit code {process.exitcode}")
    finally:
        for process in started:
            if process.is_alive():
                process.terminate()
            process.join()


def _mp_shm_worker(shm_img_name, shm_out_name, shape, kernel, r_start, r_end):
    blocks = []
    try:
        shm_img = shared_memory.SharedMemory(name=shm_img_name)
        blocks.append(shm_img)
        shm_out = shared_memory.SharedMemory(name=shm_out_name)
        blocks.append(shm_out)
        img = np.ndarray(shape, dtype=np.float64, buffer=shm_img.buf)
        out = np.ndarray(shape, dtype=np.float64, buffer=shm_out.buf)
        convolve_row_range(img, kernel, out, r_start, r_end)
    finally:
        for block in blocks:
            block.close()


def convolve_multiprocessing_shm(img, kernel, num_workers=4):
    img = np.ascontiguousarray(img, dtype=np.float64)
    chunks = make_row_chunks(num_workers, 2, img.shape[0] - 2)
    context = mp.get_context("spawn")
    blocks = []
    try:
        shm_img = shared_memory.SharedMemory(create=True, size=img.nbytes)
        blocks.append(shm_img)
        shm_out = shared_memory.SharedMemory(create=True, size=img.nbytes)
        blocks.append(shm_out)
        img_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_img.buf)
        out_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_out.buf)
        img_view[:] = img
        out_view.fill(0.0)

        processes = []
        for r0, r1 in chunks:
            process = context.Process(
                target=_mp_shm_worker,
                args=(shm_img.name, shm_out.name, img.shape, kernel, r0, r1),
            )
            processes.append(process)
        _run_processes(processes)
        return out_view.copy()
    finally:
        for block in blocks:
            try:
                block.close()
            finally:
                block.unlink()
# ==============================================================================
# MILESTONE 3B (25 pts): Native OpenMP-Style SMP with Numba (`prange`)
# ==============================================================================
if NUMBA_AVAILABLE:
    @njit(parallel=True)
    def convolve_numba(img, kernel):
        H, W = img.shape
        out = np.zeros((H, W), dtype=np.float64)
        for r in prange(2, H - 2):
            for c in range(2, W - 2):
                acc = 0.0
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
                out[r, c] = acc
        return out


    @njit(parallel=True)
    def image_energy_numba(out):
        H, W = out.shape
        total = 0.0
        for r in prange(H):
            for c in range(W):
                total += out[r, c] * out[r, c]
        return total
# ==============================================================================
# OPTIONAL BONUS (+15 pts): Non-Obvious Parallelism (256-Bin Brightness Histogram)
# ==============================================================================
# Problem: Count how many pixels fall into each brightness bin:
#     b = max(0, min(255, int(img[r, c] * 255.0)))
# Unlike convolution, write destinations `hist[b]` depend on pixel values and
# collide across workers! Implement and compare 3 multi-process versions below:
#   1. `histogram_mp_broken`  (5 pts): Shared `hist[256]` WITHOUT locks -> data race!
#   2. `histogram_mp_locked`  (5 pts): Shared `hist[256]` WITH `multiprocessing.Lock` -> exact, slow!
#   3. `histogram_mp_private` (5 pts): Per-worker private `local_hist[256]` merged at end -> exact, fast!

def histogram_sequential(img: np.ndarray) -> np.ndarray:
    """Reference single-core 256-bin brightness histogram."""
    hist = np.zeros(256, dtype=np.int64)
    H, W = img.shape
    for r in range(H):
        for c in range(W):
            b = max(0, min(255, int(img[r, c] * 255.0)))
            hist[b] += 1
    return hist


def _histogram_worker(
    image_name,
    histogram_name,
    image_shape,
    image_dtype,
    histogram_shape,
    rows,
    worker_id,
    lock,
):
    with ExitStack() as cleanup:
        image_memory = shared_memory.SharedMemory(name=image_name)
        cleanup.callback(image_memory.close)
        histogram_memory = shared_memory.SharedMemory(name=histogram_name)
        cleanup.callback(histogram_memory.close)

        image = np.ndarray(image_shape, dtype=image_dtype, buffer=image_memory.buf)
        histogram = np.ndarray(
            histogram_shape, dtype=np.int64, buffer=histogram_memory.buf
        )
        first_row, last_row = rows
        pixels = image[first_row:last_row]

        if histogram.ndim == 2:
            histogram[worker_id] = histogram_sequential(pixels)
            return

        for row in pixels:
            for value in row:
                bin_number = max(0, min(255, int(value * 255.0)))
                if lock is None:
                    histogram[bin_number] += 1
                else:
                    with lock:
                        histogram[bin_number] += 1


def _histogram_multiprocessing(img, num_workers, *, private=False, locked=False):
    img = np.ascontiguousarray(img)
    chunks = make_row_chunks(num_workers, 0, img.shape[0])
    histogram_shape = (num_workers, 256) if private else (256,)
    histogram_bytes = int(np.prod(histogram_shape)) * np.dtype(np.int64).itemsize

    with ExitStack() as cleanup:
        image_memory = shared_memory.SharedMemory(
            create=True, size=max(1, img.nbytes)
        )
        cleanup.callback(image_memory.unlink)
        cleanup.callback(image_memory.close)
        histogram_memory = shared_memory.SharedMemory(
            create=True, size=histogram_bytes
        )
        cleanup.callback(histogram_memory.unlink)
        cleanup.callback(histogram_memory.close)

        image = np.ndarray(img.shape, dtype=img.dtype, buffer=image_memory.buf)
        image[:] = img
        histogram = np.ndarray(
            histogram_shape, dtype=np.int64, buffer=histogram_memory.buf
        )
        histogram.fill(0)

        lock = Lock() if locked else None
        workers = []
        try:
            for worker_id, rows in enumerate(chunks):
                worker = Process(
                    target=_histogram_worker,
                    args=(
                        image_memory.name,
                        histogram_memory.name,
                        img.shape,
                        img.dtype,
                        histogram_shape,
                        rows,
                        worker_id,
                        lock,
                    ),
                )
                worker.start()
                workers.append(worker)

            for worker in workers:
                worker.join()
                if worker.exitcode != 0:
                    raise RuntimeError(
                        f"Histogram worker failed with exit code {worker.exitcode}"
                    )

            if private:
                return histogram.sum(axis=0)
            return histogram.copy()
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                worker.close()


def histogram_mp_broken(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Count into one shared histogram without a lock."""
    return _histogram_multiprocessing(img, num_workers)


def histogram_mp_locked(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Count into one shared histogram protected by a lock."""
    return _histogram_multiprocessing(img, num_workers, locked=True)


def histogram_mp_private(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Count each row chunk separately and add the histograms."""
    return _histogram_multiprocessing(img, num_workers, private=True)

# ==============================================================================
# MAIN BENCHMARK & SELF-VERIFICATION HARNESS
# ==============================================================================
def main() -> None:
    kernel = get_kernels()["edges"]
    img = load_grayscale_image(DEFAULT_SMALL_IMAGE)
    H, W = img.shape
    print(f"Small image: {H}x{W}", flush=True)

    t0 = time.perf_counter()
    ref = convolve_sequential(img, kernel)
    t_seq = time.perf_counter() - t0
    print(f"Sequential Python: {t_seq:.6f} s", flush=True)

    chunked = np.zeros_like(img)
    for r0, r1 in make_row_chunks(4, 2, H - 2):
        convolve_row_range(img, kernel, chunked, r0, r1)
    assert np.allclose(ref, chunked), "Row-chunking mismatch"
    print("Row chunks: PASSED", flush=True)

    thread_times = {}
    for workers in [1, 4]:
        t0 = time.perf_counter()
        out = convolve_threads(img, kernel, workers)
        elapsed = time.perf_counter() - t0
        assert np.allclose(ref, out), "Thread output mismatch"
        thread_times[workers] = elapsed
        print(f"Python threads={workers}: {elapsed:.6f} s; "
              f"speedup vs Python={t_seq / elapsed:.2f}x", flush=True)
    print(f"Thread T1/T4: {thread_times[1] / thread_times[4]:.2f}x", flush=True)

    process_times = {}
    for workers in [1, 4]:
        t0 = time.perf_counter()
        out = convolve_multiprocessing_shm(img, kernel, workers)
        elapsed = time.perf_counter() - t0
        assert np.allclose(ref, out), "Process output mismatch"
        process_times[workers] = elapsed
        print(f"SharedMemory processes={workers}: {elapsed:.6f} s; "
              f"speedup vs Python={t_seq / elapsed:.2f}x", flush=True)
    print(f"Process T1/T4: {process_times[1] / process_times[4]:.2f}x", flush=True)

    if NUMBA_AVAILABLE:
        large = load_grayscale_image(DEFAULT_LARGE_IMAGE)
        for name, image in [("small", img), ("large", large)]:
            times = {}
            one_thread_out = None
            for workers in [1, 4]:
                set_num_threads(workers)
                warm = np.ascontiguousarray(image[:20, :20])
                warm_out = convolve_numba(warm, kernel)
                image_energy_numba(warm_out)

                t0 = time.perf_counter()
                out = convolve_numba(image, kernel)
                elapsed = time.perf_counter() - t0
                times[workers] = elapsed

                t0 = time.perf_counter()
                energy = image_energy_numba(out)
                energy_time = time.perf_counter() - t0
                assert np.isclose(energy, np.sum(out * out)), "Energy mismatch"
                assert np.all(out[:2, :] == 0) and np.all(out[-2:, :] == 0)
                assert np.all(out[:, :2] == 0) and np.all(out[:, -2:] == 0)
                if name == "small":
                    assert np.allclose(ref, out), "Numba small-image mismatch"
                if workers == 1:
                    one_thread_out = out
                else:
                    assert np.allclose(one_thread_out, out), "Numba thread-count mismatch"

                print(f"Numba {name}, threads={workers}: {elapsed:.6f} s; "
                      f"energy={energy:.8f}; reduction={energy_time:.6f} s", flush=True)
            print(f"Numba {name} T1/T4: {times[1] / times[4]:.2f}x", flush=True)
            if name == "small":
                plot_comparison(img, out, title="5x5 Edge Detection", save_path="result.png")
    else:
        print("Install Numba in this environment to complete Milestone 3B.")
        plot_comparison(img, ref, title="5x5 Edge Detection", save_path="result.png")

    try:
        t0 = time.perf_counter()
        ref_hist = histogram_sequential(img)
        print(f"Histogram sequential: {time.perf_counter() - t0:.6f} s", flush=True)
        for name, function in [("broken", histogram_mp_broken),
                               ("locked", histogram_mp_locked),
                               ("private", histogram_mp_private)]:
            t0 = time.perf_counter()
            hist = function(img, 4)
            elapsed = time.perf_counter() - t0
            if name != "broken":
                assert np.array_equal(ref_hist, hist), "Histogram bin mismatch"
                assert hist.sum() == img.size, "Histogram count mismatch"
            print(f"Histogram {name}: {elapsed:.6f} s; "
                  f"count={hist.sum()}; expected={img.size}", flush=True)
    except NotImplementedError:
        print("Optional histogram bonus not completed; skipped.", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
