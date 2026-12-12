# Defense questions: Panorama stitching on the GPU (Group 06)

Fifty questions a teacher could ask at the oral defense, grouped by topic, each with short answer notes taken from the code and the notebook's T4 run. Notes marked **(team)** need your own explanation.

## Problem and algorithm

1. **What is a homography, and why is it the right model for stitching two photos?**
    - A 3×3 matrix with 8 degrees of freedom that maps points of plane B to plane A. It is exact for a camera rotating about its centre, or for a planar scene; otherwise parallax breaks it.
2. **Why Harris corners and ORB instead of SIFT?**
    - **(team)** Harris is a per-pixel stencil, easy to parallelise; ORB is a binary 256-bit descriptor compared by XOR + popcount, cheap to match. SIFT needs a scale-space pyramid and float descriptors.
3. **Walk me through stage 2. What do the 5×5 window and the 3×3 NMS do?**
    - Sobel gives Ix, Iy; the products are summed over a 5×5 window (harris_radius 2), R = det − 0.04·trace². NMS keeps pixels that beat their 3×3 neighbours, ignoring a 16-px border, then the top 2,000 are kept.
4. **How does matching reject wrong matches?**
    - Lowe ratio test (best < 0.8 × second best) plus a cross-check: both keypoints must pick each other.
5. **How does RANSAC work here, and how many iterations do you run?**
    - 10,000 random 4-point hypotheses; a match is an inlier if its reprojection error is under 3 px; the H with most inliers wins. Seeds are fixed (2026), so runs are reproducible.
6. **How is the seam blended?**
    - Each pixel's weight is its distance to the nearest edge of its photo; in the overlap the two colours are averaged with those weights (feathering).
7. **Why inverse warping rather than forward warping?**
    - For each output pixel we map back into B with H⁻¹ and sample: every output pixel gets exactly one value, no holes, and each thread writes only its own pixel, so no write conflicts.
8. **Which stages are data-parallel, and which are not?**
    - 1, 2 and 6 are per pixel. 3 is per keypoint, 4 per keypoint pair, 5 per hypothesis: all parallel too, but small and irregular, so we left them on the CPU.

## Parallel design and V1

9. **Why did you only move stages 1, 2 and 6 to the GPU?**
    - They are 85% of V0's time at 1080p and grow ×9 with the pixels; stages 3–5 work on a fixed 2,000 keypoints. Amdahl's ceiling for this choice is 3.5× / 6.6× / 23.6× (720p / 1080p / 4K).
10. **What block size do you use and why?**
    - 32×8 = 256 threads (`BLOCK` in gpu_common.cuh). 32 wide means one warp reads one contiguous row segment, so global loads coalesce. **(team)** say whether you tried other sizes.
11. **How do you handle image sizes that aren't multiples of the block size?**
    - `gridFor` rounds the grid up, and every kernel returns early when x ≥ w or y ≥ h. Neighbour reads clamp coordinates to the image (`clampInt`).
12. **Why is the Gaussian blur separable, and what does it save?**
    - A 2-D Gaussian is the product of two 1-D ones: two passes of 5 taps (radius 2) instead of one 5×5 pass of 25 taps per pixel, at the cost of a temporary buffer.
13. **Your nsys table shows 8 launches each of blurRows and blurCols per run. Why 8?**
    - Per image, 1 blur for preprocessing + 3 for the Harris window over Ix², Iy², IxIy, reusing the same kernels: 4 × 2 images = 8.
14. **How do you collect keypoints in parallel when you don't know how many there are?**
    - `nmsCompactKernel`: each surviving pixel reserves a slot with `atomicAdd` on a counter and writes there (stream compaction), bounded by a capacity.
15. **atomicAdd gives a different order every run. How can V1 still match V0 exactly?**
    - Thrust sorts the candidates with a total order (`KeypointOrder`: score, then position as tie-break), and NMS breaks equal responses by index, so the top 2,000 are always the same set in the same order.
16. **Which data goes back to the CPU, and why?**
    - The 4-byte candidate count, the keypoints and the blurred image (ORB in stage 3 runs on the CPU and needs it), and finally the panorama. That is the device→host time.
17. **Why not compute the Harris response directly in the Sobel kernel?**
    - **(team)** The 5×5 window sum needs neighbours' products, which other threads compute: you'd need a second pass or shared memory anyway. Separate kernels keep each one simple; fusing them is a valid next optimisation.

## V2: shared and constant memory

18. **Explain the row tile. How big is it, and who loads the halo?**
    - (32 + 2r) × 8 floats = 36 × 8 at radius 2. Each thread loads in a loop with stride `blockDim.x`, so the 32 threads of a row also cover the 4 halo pixels; then `__syncthreads()`.
19. **Why does the bounds check come after `__syncthreads()` and not before?**
    - Threads past the image edge must still help load the tile and must reach the barrier; returning early before it would leave the block waiting or the tile half-filled.
20. **The column tile loads 12 rows for 8 outputs (50% extra) but the row tile only 36 for 32 (12.5%). Yet columns improved more (−21% vs −7%). Why?**
    - In V1 a column pass reads pixels one row apart, which are far apart in memory and less cache-friendly (76% vs 78% L1 hits, 5.18 M requests each). Tiling turned them into coalesced row loads.
21. **Do your shared-memory accesses have bank conflicts?**
    - In both tiles, the 32 threads of a warp read 32 consecutive floats of one tile row, which fall in 32 different banks: no conflicts. **(team)** confirm with ncu's shared-memory metrics if asked.
22. **Why constant memory for the Gaussian weights, and when would it be a bad choice?**
    - All threads of a warp read the same weight at the same time: one broadcast from the constant cache. If threads read different addresses, the reads serialise. `c_K` holds the blur and Harris kernels at two offsets (`kIdx`).
23. **Your L1 hit rate fell from 78% to 14%, and to 1% for columns. Isn't that worse?**
    - No: in V2 each pixel is loaded from global memory once per block, and the reuse happens in shared memory, which the L1 hit rate does not count. Requests fell 80–85%.
24. **Tiling cut requests by 72–85% but DRAM bytes and L2 reads barely changed. Why?**
    - L2 reads stayed at ×0.96–1.005 and DRAM bytes at ×0.88–1.06. The reuse in V1 was already caught by L1, so tiling removed L1 traffic and instructions, not memory traffic. That is why the gains are small.
25. **The tiled Sobel is 1.76× slower. Why did you keep it in V2 and V3?**
    - **(team)** It costs about 0.2 ms per run against ~200 ms end to end, and we kept it to show the measured result. The better choice is V1's Sobel; say what you would do.

## V3: texture memory

26. **Why convert B to RGBA? Why not bind the RGB image directly?**
    - CUDA arrays take 1-, 2- or 4-channel formats, not 3. `rgbToRgbaKernel` packs each pixel as `uchar4` (alpha 255), then `cudaMemcpy2DToArrayAsync` copies it into the array. It costs 83 µs.
27. **Which texture settings did you use, and why each?**
    - `cudaFilterModeLinear` (hardware bilinear), `cudaReadModeNormalizedFloat` (8-bit values come back as 0–1, so the kernel multiplies by 255; linear filtering needs a float read mode), `cudaAddressModeClamp` (like `clampInt` on the 4 neighbours in V2), unnormalised coordinates in pixels.
28. **Why do you add 0.5 to the coordinates in `tex2D`?**
    - The texture unit puts texel centres at x + 0.5. Adding 0.5 makes the sample at qx line up with V2's bilinear, which treats integer coordinates as pixel centres.
29. **Is hardware filtering exactly the same as your own bilinear interpolation?**
    - No. The texture unit stores the interpolation weights in low-precision fixed point (8 fractional bits), so colours can differ by about one level. H, keypoints and matches are unaffected, because stage 6 runs after them. **(team)** we didn't measure the pixel difference; say how you would.
30. **What does the texture path actually save inside the kernel?**
    - Per output pixel, V2 does 4 neighbour reads × 3 channels, clamping and 12 weighted sums; V3 does one fetch. Global load requests fell from 1.65 M to 0.19 M and the kernel from 602 to 402 µs (ncu).
31. **The kernel is 33% faster but stage 6 is not. Where did the time go, and how would you fix it?**
    - Per run: `cudaMallocArray` 0.09 ms, `cudaFreeArray` 0.12 ms, extra `cudaStreamSynchronize` (0.44 → 0.78 ms; needed before the staging buffer is freed) and small copies. Allocate the array and texture object once and reuse them across frames.
32. **Why put the inverse homography in `__constant__` memory?**
    - All threads read the same 9 floats: a broadcast from the constant cache. **(team)** V2 passes it as a kernel argument, which also lives in constant memory, so the difference is small; be ready to say so.

## Measurement and profiling

33. **What exactly does your "end to end" time include?**
    - From the start to the end of the version's run function: all six stages, the host↔device copies and the allocations. Loading and saving image files are not timed. Stages are timed with CUDA events.
34. **Why a warm-up run?**
    - The first run pays one-off costs: CUDA context creation, loading kernels, first allocations, the GPU ramping its clocks. Timing it would mostly measure start-up.
35. **Five runs is few. How confident are you in your averages?**
    - Enough for the V0 vs GPU gap (3–14×), not for V1 vs V2 vs V3: identical CPU code varied 124–153 ms between versions. So we compare optimisations with ncu, whose numbers repeat to 0.01% (1,327.36 vs 1,327.26 µs).
36. **Nsight Systems says the V2 warp kernel takes about 425 µs, Nsight Compute says 602 µs. Which is right?**
    - Both, for different purposes. ncu locks the clocks at a fixed (lower) frequency and replays each kernel alone, flushing caches, so its times are stable but longer; nsys shows real clocks in the real pipeline. We use ncu for before/after kernel comparisons and nsys for where the time goes.
37. **What is "global sectors per request", and what is ideal?**
    - A sector is 32 bytes. A warp reading 32 consecutive floats needs 128 bytes = 4 sectors per request. V1's Sobel (4.66) and the warp (4.68) are above that: scattered reads. The texture path's warp kernel drops to 3.0.
38. **Why is device→host so much bigger than host→device?**
    - We send two input images but bring back the blurred images, the keypoints and the panorama, which is bigger than both inputs. Host buffers are pageable, so each copy is staged through a pinned buffer. At 4K, device→host is 70 ms against 22 ms for all GPU stages.
39. **Is 212× on stages 1, 2 and 6 a fair comparison?**
    - **(team)** It is against our own single-threaded V0 compiled with -O3, with identical results. A multi-threaded, SIMD CPU version would be several times faster, so the GPU-vs-best-CPU gap is smaller. Say this before they do.
40. **How do you know the speedup does not come from doing less work?**
    - Every GPU version gives the same keypoints, matches, inliers and H as V0 (0.000 px corner difference) on all 12 pairs, checked automatically in the notebook.
41. **How did you decide what to optimise after V1?**
    - nsys: the blur kernels are 52% of V1's kernel time, then the warp 11%. ncu: blur reads hit L1 76–78%, meaning heavy reuse that shared memory can capture. That gave V2 (blur, Sobel) and V3 (warp).

## Results, correctness, limits and teamwork

42. **Your H is 12.8 px from OpenCV's at 1080p and 107 px at 4K on the same scene. Is your stitching wrong?**
    - The error is measured at the far image corners, where small differences in H's perspective terms grow large (a lever-arm effect). Our keypoints, matching and RANSAC differ from OpenCV's, so both are valid fits to their own inliers; the panoramas line up visually.
43. **Why do inliers fall from 131 to 7 on the challenging scene as the images get bigger?**
    - **(team)** Our hypothesis: 2,000 keypoints and a fixed 31×31 ORB patch cover a smaller part of a 4K image and see finer detail, which matches less well across viewpoints. A multi-scale detector would test it.
44. **What happens if there are fewer than 4 matches, or RANSAC finds no good H?**
    - **(team)** check how `main.cu` and stage 5 handle it and say it plainly; if it is not handled, say so.
45. **Are your results deterministic? Would two runs give the same panorama?**
    - Yes for H and the counts: RANSAC and ORB use fixed seeds (2026, 12345), and the keypoint sort uses a total order, so the atomic order in NMS doesn't matter.
46. **V0 uses double for some maths, your kernels use float. Does that matter?**
    - **(team)** H comes from stage 5 on the CPU in all versions; the GPU warp converts H⁻¹ to float (`Mat3f`). Expect tiny colour differences at most; the 0.000 px check is on H, not on pixels.
47. **Stages 3–5 are now most of the time. How would you parallelise them?**
    - ORB: one thread (or warp) per keypoint, the 256 tests read from the blurred image already on the GPU. Matching: one thread per descriptor of A looping over B with XOR + `__popc`, B tiled in shared memory. RANSAC: one thread or warp per hypothesis with its own random stream, then a reduction for the best inlier count.
48. **Could you use streams to overlap work?**
    - Yes: images A and B are independent through stage 3, so two streams with pinned host memory could overlap their copies and kernels. We scoped the project to V0–V3 and did not build it.
49. **How much GPU memory does a 4K run need, and what limits the image size?**
    - **(team)** Count it: two RGB inputs, float buffers for gray, blur, three products, R, plus the panorama (the largest single buffer). The T4's 16 GB is far from the limit; host memory for the panorama copy matters more.
50. **Who did what, and how did you use AI tools?**
    - **(team)** Answer from the notebook's contribution table and AI declaration: each member names the kernels and analysis they wrote and can explain any line of them.
