# Exp5 Bubble Sort and Merge sort in CUDA

```
Name: VIGNESH J
Reg.No: 212225230297
Date: 30-11-2026
```

**Objective:**
Implement Bubble Sort and Merge Sort on the GPU using CUDA, analyze the efficiency of this sorting algorithm when parallelized, and explore the limitations of Bubble Sort and Merge Sort for large datasets.
## AIM:
Implement Bubble Sort and Merge Sort on the GPU using CUDA to enhance the performance of sorting tasks by parallelizing comparisons and swaps within the sorting algorithm.

Code Overview:
You will work with the provided CUDA implementation of Bubble Sort and Merge Sort. The code initializes an unsorted array, applies the Bubble Sort, Merge Sort algorithm in parallel on the GPU, and returns the sorted array as output.

## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC, Google Colab with NVCC Compiler, CUDA Toolkit installed, and sample datasets for testing.

## PROCEDURE:

Tasks:

a. Modify the Kernel:

Implement Bubble Sort and Merge Sort using CUDA by assigning each comparison and swap task to individual threads.
Ensure the kernel checks boundaries to avoid out-of-bounds access, particularly for edge cases.

b. Performance Analysis:

Measure the execution time of the CUDA Bubble Sort with different array sizes (e.g., 512, 1024, 2048 elements).
Experiment with various block sizes (e.g., 16, 32, 64 threads per block) to analyze their effect on execution time and efficiency.

c. Comparison:

Compare the performance of the CUDA-based Bubble Sort and Merge Sort with a CPU-based Bubble Sort and Merge Sort implementation.
Discuss the differences in execution time and explain the limitations of Bubble Sort and Merge Sort when parallelized on the GPU.

## PROGRAM:

CUDA program (`sorting.cu`):
```cpp
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <cuda.h>
#include <chrono>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n",                       \
                    cudaGetErrorString(err), __FILE__, __LINE__);             \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel for Bubble Sort (odd-even transposition sort, the parallel form of
// bubble sort).
//  - Pass i compares the pairs (j, j+1) where j has the same parity as i.
//  - All pairs inside one pass are independent, so they run in parallel.
//  - __syncthreads() separates the passes. It only works inside ONE block,
//    so a single block of at most 1024 threads is used and each thread loops
//    over several pairs when n is larger than the number of threads.
// ---------------------------------------------------------------------------
__global__ void bubbleSortKernel(int *d_arr, int n) {
    int temp;
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    // Each thread handles a single bubble sort pass (n passes in total)
    for (int i = 0; i < n; i++) {
        // thread idx starts at pair (2*idx + parity) and strides over the array
        for (int j = 2 * idx + (i & 1); j + 1 < n; j += 2 * blockDim.x) {
            if (d_arr[j] > d_arr[j + 1]) {
                temp = d_arr[j];
                d_arr[j] = d_arr[j + 1];
                d_arr[j + 1] = temp;
            }
        }
        __syncthreads(); // Synchronize threads after each pass
    }
}

// Device function for merging arrays: merges arr[left..mid] and arr[mid+1..right]
__device__ void merge(int *arr, int left, int mid, int right) {
    int i, j, k;
    int n1 = mid - left + 1;
    int n2 = right - mid;

    // Temporary copies of the two halves (device-side malloc)
    int *L = (int*)malloc(n1 * sizeof(int));
    int *R = (int*)malloc(n2 * sizeof(int));
    if (L == NULL || R == NULL) {      // device heap exhausted
        if (L) free(L);
        if (R) free(R);
        return;
    }

    for (i = 0; i < n1; i++)
        L[i] = arr[left + i];
    for (j = 0; j < n2; j++)
        R[j] = arr[mid + 1 + j];

    i = 0;
    j = 0;
    k = left;

    while (i < n1 && j < n2) {
        if (L[i] <= R[j]) {
            arr[k] = L[i];
            i++;
        } else {
            arr[k] = R[j];
            j++;
        }
        k++;
    }
    while (i < n1) {
        arr[k] = L[i];
        i++;
        k++;
    }
    while (j < n2) {
        arr[k] = R[j];
        j++;
        k++;
    }

    free(L);
    free(R);
}

// Kernel for Merge Sort (as given in the template: ONE thread does all merges)
__global__ void mergeSortKernel(int *d_arr, int *d_temp, int n) {
    for (int size = 1; size < n; size *= 2) {
        int left = 0;
        while (left + size < n) {
            int mid = left + size - 1;
            int right = min(left + 2 * size - 1, n - 1);

            merge(d_arr, left, mid, right); // Call device merge
            left += 2 * size;
        }
        // Copy merged result back to d_arr
        for (int i = 0; i < n; i++) {
            d_temp[i] = d_arr[i];
        }
        for (int i = 0; i < n; i++) {
            d_arr[i] = d_temp[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Extra: parallel merge sort. One kernel launch per pass; in every pass each
// thread merges one pair of sorted runs of length `width` (src -> dst).
// Pass 1 has n/2 busy threads, the last pass has only 1.
// ---------------------------------------------------------------------------
__global__ void mergePassKernel(const int *src, int *dst, int n, int width) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    long long start = (long long)t * 2 * width;
    if (start >= n) return;

    int left  = (int)start;
    int mid   = min(left + width, n);
    int right = min(left + 2 * width, n);

    int i = left, j = mid, k = left;
    while (i < mid && j < right)
        dst[k++] = (src[i] <= src[j]) ? src[i++] : src[j++];
    while (i < mid)  dst[k++] = src[i++];
    while (j < right) dst[k++] = src[j++];
}

// Host function for merging arrays
void mergeHost(int *arr, int left, int mid, int right) {
    int i, j, k;
    int n1 = mid - left + 1;
    int n2 = right - mid;

    int *L = (int*)malloc(n1 * sizeof(int));
    int *R = (int*)malloc(n2 * sizeof(int));

    for (i = 0; i < n1; i++)
        L[i] = arr[left + i];
    for (j = 0; j < n2; j++)
        R[j] = arr[mid + 1 + j];

    i = 0;
    j = 0;
    k = left;

    while (i < n1 && j < n2) {
        if (L[i] <= R[j]) {
            arr[k] = L[i];
            i++;
        } else {
            arr[k] = R[j];
            j++;
        }
        k++;
    }

    while (i < n1) {
        arr[k] = L[i];
        i++;
        k++;
    }

    while (j < n2) {
        arr[k] = R[j];
        j++;
        k++;
    }

    free(L);
    free(R);
}

// Bubble Sort on GPU
float bubbleSort(int *arr, int n, int threadsPerBlock) {
    int *d_arr;
    CUDA_CHECK(cudaMalloc((void**)&d_arr, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_arr, arr, n * sizeof(int), cudaMemcpyHostToDevice));

    // Start GPU timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // One block only (needed for __syncthreads), at most 1024 threads
    int threads = threadsPerBlock;
    if (threads > 1024) threads = 1024;
    if (threads > n) threads = n;
    bubbleSortKernel<<<1, threads>>>(d_arr, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // Wait for GPU to finish

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    CUDA_CHECK(cudaMemcpy(arr, d_arr, n * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_arr);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("Bubble Sort (GPU) took %f milliseconds\n", milliseconds);
    return milliseconds;
}

// Merge Sort on GPU (template version: <<<1,1>>>)
float mergeSort(int *arr, int n) {
    int *d_arr, *d_temp;
    CUDA_CHECK(cudaMalloc((void**)&d_arr, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_temp, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_arr, arr, n * sizeof(int), cudaMemcpyHostToDevice));

    // Start GPU timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    mergeSortKernel<<<1, 1>>>(d_arr, d_temp, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // Wait for GPU to finish

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    CUDA_CHECK(cudaMemcpy(arr, d_arr, n * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_arr);
    cudaFree(d_temp);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("Merge Sort (GPU, 1 thread) took %f milliseconds\n", milliseconds);
    return milliseconds;
}

// Merge Sort on GPU, parallel passes (extra)
float mergeSortParallel(int *arr, int n) {
    int *d_a, *d_b;
    CUDA_CHECK(cudaMalloc((void**)&d_a, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_b, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_a, arr, n * sizeof(int), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int *src = d_a, *dst = d_b;
    for (int width = 1; width < n; width *= 2) {
        int pairs = (n + 2 * width - 1) / (2 * width);
        int threads = 256;
        int blocks = (pairs + threads - 1) / threads;
        mergePassKernel<<<blocks, threads>>>(src, dst, n, width);
        int *t = src; src = dst; dst = t;      // ping-pong buffers
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    CUDA_CHECK(cudaMemcpy(arr, src, n * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_a);
    cudaFree(d_b);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("Merge Sort (GPU, parallel passes) took %f milliseconds\n", milliseconds);
    return milliseconds;
}

// Bubble Sort on CPU
float bubbleSortCPU(int *arr, int n) {
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < n - 1; i++) {
        for (int j = 0; j < n - i - 1; j++) {
            if (arr[j] > arr[j + 1]) {
                // Swap
                int temp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = temp;
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    printf("Bubble Sort (CPU) took %f milliseconds\n", duration.count());
    return (float)duration.count();
}

// Merge Sort on CPU
float mergeSortCPU(int *arr, int n) {
    auto start = std::chrono::high_resolution_clock::now();

    for (int size = 1; size < n; size *= 2) {
        int left = 0;
        while (left + size < n) {
            int mid = left + size - 1;
            int right = std::min(left + 2 * size - 1, n - 1);

            mergeHost(arr, left, mid, right); // Call host merge
            left += 2 * size;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    printf("Merge Sort (CPU) took %f milliseconds\n", duration.count());
    return (float)duration.count();
}

// Print the first few elements of an array
void printArray(int *arr, int n) {
    int show = n < 20 ? n : 20;
    for (int i = 0; i < show; i++)
        printf("%d ", arr[i]);
    if (n > show) printf("... (%d elements)", n);
    printf("\n");
}

// Check that an array is sorted
bool isSorted(int *arr, int n) {
    for (int i = 1; i < n; i++)
        if (arr[i - 1] > arr[i]) return false;
    return true;
}

// Main function. Usage: ./sorting [n] [threads per block for bubble sort]
// Defaults: n = 10000, 1024 threads per block
int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 10000;
    int tpb = (argc > 2) ? atoi(argv[2]) : 1024;   // threads per block (bubble sort)

    // The sequential merge kernel uses device malloc: give it a bigger heap
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 128 * 1024 * 1024));

    int *orig = (int*)malloc(n * sizeof(int));
    int *arr  = (int*)malloc(n * sizeof(int));

    // Generating random array (the same data is used for every sort)
    srand(42);
    for (int i = 0; i < n; i++) {
        orig[i] = rand() % 1000;
    }

    printf("n = %d, bubble sort threads per block = %d\n", n, tpb);
    printf("Original array: \n");
    printArray(orig, n);

    float bubCPU, bubGPU, merCPU, merGPU, merPar;

    // Bubble Sort CPU
    memcpy(arr, orig, n * sizeof(int));
    bubCPU = bubbleSortCPU(arr, n);
    printf("Sorted array using Bubble Sort (CPU): \n");
    printArray(arr, n);
    printf("Correct: %s\n", isSorted(arr, n) ? "YES" : "NO");

    // Bubble Sort GPU
    memcpy(arr, orig, n * sizeof(int));
    bubGPU = bubbleSort(arr, n, tpb);
    printf("Sorted array using Bubble Sort (GPU): \n");
    printArray(arr, n);
    printf("Correct: %s\n", isSorted(arr, n) ? "YES" : "NO");

    // Merge Sort CPU
    memcpy(arr, orig, n * sizeof(int));
    merCPU = mergeSortCPU(arr, n);
    printf("Sorted array using Merge Sort (CPU): \n");
    printArray(arr, n);
    printf("Correct: %s\n", isSorted(arr, n) ? "YES" : "NO");

    // Merge Sort GPU (template version, one thread)
    memcpy(arr, orig, n * sizeof(int));
    merGPU = mergeSort(arr, n);
    printf("Sorted array using Merge Sort (GPU): \n");
    printArray(arr, n);
    printf("Correct: %s\n", isSorted(arr, n) ? "YES" : "NO");

    // Merge Sort GPU (parallel passes)
    memcpy(arr, orig, n * sizeof(int));
    merPar = mergeSortParallel(arr, n);
    printf("Sorted array using Merge Sort (GPU, parallel): \n");
    printArray(arr, n);
    printf("Correct: %s\n", isSorted(arr, n) ? "YES" : "NO");

    // One line per run, read by the benchmark cell
    printf("CSV,%d,%f,%f,%f,%f,%f\n", n, bubCPU, bubGPU, merCPU, merGPU, merPar);

    free(orig);
    free(arr);
    return 0;
}
```

Compile and run:
```
!nvcc -o sorting sorting.cu
!./sorting 10000
```

Benchmark for different array sizes:
```python
import subprocess, pandas as pd
import matplotlib.pyplot as plt

sizes = [1000, 5000, 10000, 20000, 50000]
rows = []
for n in sizes:
    out = subprocess.run(['./sorting', str(n)], capture_output=True, text=True).stdout
    assert 'Correct: NO' not in out, f'a sort failed for n={n}'
    line = [l for l in out.splitlines() if l.startswith('CSV,')][0].split(',')
    rows.append(dict(n=n, bubble_cpu=float(line[2]), bubble_gpu=float(line[3]),
                     merge_cpu=float(line[4]), merge_gpu_1thread=float(line[5]),
                     merge_gpu_parallel=float(line[6])))

df = pd.DataFrame(rows)
df['bubble_speedup'] = df.bubble_cpu / df.bubble_gpu
df['merge_par_speedup'] = df.merge_cpu / df.merge_gpu_parallel
display(df)

plt.figure(figsize=(9, 5))
for col, style in [('bubble_cpu', 'r--s'), ('bubble_gpu', 'r-o'),
                   ('merge_cpu', 'b--s'), ('merge_gpu_1thread', 'g-^'),
                   ('merge_gpu_parallel', 'b-o')]:
    plt.plot(df.n, df[col], style, label=col)
plt.xscale('log'); plt.yscale('log')
plt.xlabel('Array size n'); plt.ylabel('Time (ms, log scale)')
plt.title('Bubble sort and merge sort: CPU vs GPU')
plt.legend(); plt.grid(True, which='both', alpha=0.4); plt.show()
```

Block size experiment:
```python
import subprocess, pandas as pd
import matplotlib.pyplot as plt

sizes = [512, 1024, 2048]
block_sizes = [16, 32, 64]
REPEATS = 5                      # median of 5 runs, small sizes are noisy
rows = []
for n in sizes:
    for tpb in block_sizes:
        times, cpu = [], []
        for _ in range(REPEATS):
            out = subprocess.run(['./sorting', str(n), str(tpb)],
                                 capture_output=True, text=True).stdout
            assert 'Correct: NO' not in out, f'a sort failed for n={n}, tpb={tpb}'
            line = [l for l in out.splitlines() if l.startswith('CSV,')][0].split(',')
            cpu.append(float(line[2])); times.append(float(line[3]))
        rows.append(dict(n=n, threads_per_block=tpb,
                         bubble_gpu_ms=sorted(times)[REPEATS // 2],
                         bubble_cpu_ms=sorted(cpu)[REPEATS // 2]))

df2 = pd.DataFrame(rows)
display(df2)
display(df2.pivot(index='n', columns='threads_per_block', values='bubble_gpu_ms'))

plt.figure(figsize=(8, 5))
for tpb, g in df2.groupby('threads_per_block'):
    plt.plot(g.n, g.bubble_gpu_ms, marker='o', label=f'GPU, {tpb} threads/block')
plt.plot(sizes, df2.groupby('n').bubble_cpu_ms.first(), 'k--s', label='CPU')
plt.xlabel('Array size n'); plt.ylabel('Bubble sort time (ms)')
plt.title('CUDA bubble sort: effect of threads per block')
plt.legend(); plt.grid(True); plt.show()
```

## OUTPUT:

**Output 1 - Run with n = 10000**

<img width="1016" height="572" alt="image" src="https://github.com/user-attachments/assets/3b779665-081a-42b4-ba19-a3e9163d806f" />


**Output 2 - Execution time for different array sizes (table and graph)**

<img width="1246" height="726" alt="image" src="https://github.com/user-attachments/assets/f089e6e5-e079-4319-9d37-d371448cfa19" />


**Output 3 - Bubble sort with 16, 32 and 64 threads per block (table and graph)**

<img width="767" height="741" alt="image" src="https://github.com/user-attachments/assets/6beb7764-d0f9-47aa-b07e-929f76342992" />


**Comparison and limitations (task c)**
- GPU Bubble Sort was faster than CPU Bubble Sort for n >= 5000 (21x at n = 10000), but it still does O(n^2) work, so it is far slower than Merge Sort (CPU Merge Sort: 9.9 ms, GPU Bubble Sort: 582 ms at n = 50000).
- Bubble Sort limitations: passes depend on each other, so threads must synchronize after every pass; `__syncthreads()` works only inside one block (maximum 1024 threads).
- GPU Merge Sort with one thread was much slower than CPU Merge Sort (1489 ms against 9.9 ms at n = 50000). With parallel passes it took 13.0 ms, still slower than the CPU for the sizes tested.
- Merge Sort limitations: the number of independent merges halves in every pass, so the last pass uses only one thread; merging is sequential and needs extra memory and one kernel launch per pass.

## RESULT:
Thus, the program has been executed using CUDA to implement Bubble Sort and Merge Sort on the GPU and compare them with the CPU implementations.
