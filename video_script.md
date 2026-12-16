# Video script: Panorama stitching on the GPU (Group 06)

## Plan

The video runs about 26 minutes in the four parts the spec asks for, in its order: slides 1–5, then the live demo in Colab, then slides 6–22. Narration is written to be read at about 140 words a minute; the times below include the demo's waiting.

| Part | What is on screen | Target | Spec range | Speaker |
| --- | --- | --- | --- | --- |
| A. Problem overview and approach | Slides 1–5 | 5 min | 4–6 min | [name] |
| B. Live demo of running code | Colab notebook | 8 min | 6–9 min | [name] |
| C. Performance results and analysis | Slides 6–18 | 8 min | 6–9 min | [name] |
| D. Key optimizations and lessons | Slides 19–22 | 5 min | 4–6 min | [name] |

Speakers are left open: each part reads best from whoever wrote that code.

### Before recording

- [ ] Colab runtime set to T4 GPU, and the notebook already run with Run all, so the profiling outputs are there to show
- [ ] A second, empty code cell at the end of the notebook for the demo commands
- [ ] Slides open in present mode; screen recorder at 1920×1080 with the microphone checked
- [ ] After upload: YouTube visibility set to Unlisted, and the link added at the top of the notebook and in the README

## Part A. Problem overview and approach (about 5 minutes)

**Slide 1 — Cover (30 s)**

Hello, we are Group 06: Quách Châu Hạo Kiệt, Phan Thanh Bình and Tôn Thất Minh Đăng. Our final project for Parallel Programming is panorama stitching on the GPU. We built one pipeline in four versions, from plain sequential C++ to CUDA with texture memory, and measured every version on the same Tesla T4.

In the next twenty-odd minutes we explain the problem and our approach, show the program running live on Colab, walk through the performance of each version with profiling evidence, and finish with the optimizations that mattered and what we learned.

**Slide 2 — The question (1 min)**

The input is two photos that overlap, like these two shots of a café. The output is one wide panorama. To get there we solve three problems. First, find points that appear in both photos, each with a descriptor we can compare. Second, estimate the homography H, the 3×3 matrix that maps photo B onto photo A. Third, warp B through H and blend the seam.

Our question is: how fast can a GPU make this, and which optimizations actually pay off? We will answer both with measurements, not guesses.

Why is this a parallel programming problem? A 1080p photo has about two million pixels, and a 4K photo more than eight million. Most of the pipeline repeats the same small computation on every one of those pixels, independently of the others. That is exactly the kind of work a GPU, with thousands of threads, is built for. But not every stage looks like that, and finding out which parts really benefit was a large part of the project.

**Slide 3 — Six-stage pipeline (1 min 15 s)**

The pipeline has six stages. Stage 1 converts to grayscale and blurs. Stage 2 detects Harris corners, suppresses non-maxima and keeps the best 2,000. Stage 3 builds ORB descriptors, stage 4 matches them by Hamming distance, stage 5 runs RANSAC to find H, and stage 6 warps and blends.

The colours show the key split. Stages 1, 2 and 6 work on every pixel, so their cost grows with the image. Stages 3 to 5 work on a fixed 2,000 keypoints, so their cost hardly changes. That is why every GPU version moves stages 1, 2 and 6 to the GPU and keeps 3 to 5 on the CPU. The table shows the four versions: V0 sequential, V1 one thread per pixel, V2 shared and constant memory, V3 texture memory for the warp.

All versions share the same parameters: a 5-tap Gaussian blur, a 5×5 Harris window, 3×3 non-maximum suppression, 2,000 keypoints, 256-bit ORB descriptors, a ratio test of 0.8 with a cross-check, and 10,000 RANSAC iterations with a 3-pixel threshold. Because the parameters and the random seeds are fixed, every version must produce exactly the same homography, which makes correctness easy to check.

**Slide 4 — Dataset (1 min)**

We took all the photos ourselves: four scenes. Indoor is a large room in evening light, close_indoor has walls close to the camera, outdoor is a distant skyline, and challenging has a big change of viewpoint and lots of trees. Each scene comes at three sizes, 720p, 1080p and 4K, so 12 pairs in total. For every pair we also computed a homography with OpenCV, which we use as an independent reference.

Why three sizes? The per-pixel stages scale with the number of pixels, so the larger the photo, the more work the GPU can take over. 4K has nine times the pixels of 720p, and we will see the speedup grow with it. The challenging scene is there on purpose, to show where the algorithm itself starts to struggle.

**Slide 5 — How we measure (1 min)**

All versions run on one Tesla T4 on Colab, in the same session. CPU stages are timed with CPU timers, and GPU stages and copies with CUDA events. We do one warm-up run, then average five timed runs. For correctness, every GPU version must match V0's keypoint, match and inlier counts on all 12 pairs, and the mean corner error of its homography against V0's rounds to 0.000 pixels. For profiling we use Nsight Systems to trace kernels and CUDA API calls, and Nsight Compute to measure the memory traffic of each kernel.

We also keep two kinds of time apart. The stage times show the work itself, and the host-to-device and device-to-host lines show the cost of copying data between the CPU and the GPU, which V0 does not pay. Keeping them separate shows clearly where the GPU wins and where the copies take part of that back.

Before the numbers, let's see the program run.

## Part B. Live demo in Colab (about 8 minutes)

Record the Colab tab. Each step gives what to do, then what to say while it runs. The commands assume the notebook's setup cells have run, so the working folder is `/content/project` and the photos are under `Dataset/`.

**Step 1 — The GPU and the build (1 min 30 s)**

Do: run the first cell (`nvidia-smi`), then the build cell.

> We are on a Colab Tesla T4: 40 streaming multiprocessors, compute capability 7.5, CUDA 13.0. The build cell compiles everything into one program, `stitch`. Each version lives in its own file: `v0_sequential.cpp`, `v1_basic.cu`, `v2_tiled.cu` and `v3_texture.cu`, and `main.cu` picks one with the `--version` flag.

**Step 2 — V0 on the indoor pair (1 min 30 s)**

Do: in the empty cell at the end, run

```bash
!mkdir -p out
!./stitch Dataset/indoor/medium/left.jpg Dataset/indoor/medium/right.jpg out/demo_v0.jpg --version 0 --runs 1 --save-h out/demo_h0.txt
```

> This is V0, the sequential baseline, on two 1080p photos. It prints the time of each stage. Detect and warp are the two biggest, and the whole run takes about one and a third seconds. It finds 243 matches and 153 inliers, and saves its homography, so we can check the GPU versions against it.

**Step 3 — V1, V2 and V3 on the same pair (2 min)**

Do: run

```bash
!./stitch Dataset/indoor/medium/left.jpg Dataset/indoor/medium/right.jpg out/demo_v1.jpg --version 1 --ref-h out/demo_h0.txt
!./stitch Dataset/indoor/medium/left.jpg Dataset/indoor/medium/right.jpg out/demo_v2.jpg --version 2 --ref-h out/demo_h0.txt
!./stitch Dataset/indoor/medium/left.jpg Dataset/indoor/medium/right.jpg out/demo_v3.jpg --version 3 --ref-h out/demo_h0.txt
```

> Now the three CUDA versions, each with one warm-up and five timed runs. Look at stages 1, 2 and 6: they drop from hundreds of milliseconds to around one millisecond or less. Stages 3 to 5 still take about the same time, because they run V0's code on the CPU. The line "corner error vs reference H" says 0.000 px for every version: they find exactly V0's homography. The new lines "host->device" and "device->host" are the copies, which V0 does not need.

**Step 4 — The panorama (45 s)**

Do: run

```python
from IPython.display import Image
Image('out/demo_v3.jpg', width=1000)
```

> Here is V3's panorama. The left photo stays in place, the right one is warped through H, and the overlap is blended with weights that fade towards each photo's edge, so the seam doesn't show.

**Step 5 — The 4K pair (1 min)**

Do: run

```bash
!./stitch Dataset/indoor/large/left.jpg Dataset/indoor/large/right.jpg out/demo_large_v0.jpg --version 0 --runs 1
!./stitch Dataset/indoor/large/left.jpg Dataset/indoor/large/right.jpg out/demo_large_v1.jpg --version 1
```

> At 4K the gap is much bigger. V0 needs several seconds, V1 a few hundred milliseconds. Per-pixel work grows nine times from 720p to 4K, and that is exactly the work the GPU took over.

**Step 6 — The report's own measurements (1 min 15 s)**

Do: scroll up to the V1 correctness table, the V2 Nsight Compute table, and the final comparison chart. Don't re-run them: profiling all versions takes several minutes.

> The notebook repeats these runs on all 12 pairs. This table checks every GPU version against V0 on every pair: same counts, 0.000 px everywhere. These are the Nsight Compute tables, and here is the final comparison, which we go through next on the slides.

## Part C. Performance results and analysis (about 8 minutes)

Back to the slides. All numbers are from the notebook's run on the T4, at 1920×1080 unless a slide says otherwise.

**Slide 6 — V0 profile (40 s)**

We start from the baseline. V0 takes 1.40 seconds per panorama at 1080p, and 85.3% of that is stages 1, 2 and 6: warp and blend take 39.8%, detect 36.1%, preprocessing 9.3%. At 4K V0 needs 4.72 seconds, because stages 1, 2 and 6 take roughly nine times as long as at 720p, while stages 3 to 5 stay almost flat.

Detect is expensive because, for every pixel, it computes Sobel gradients, sums their products over a 5×5 window, and checks a 3×3 neighbourhood. Warp is expensive because every output pixel needs an inverse mapping, bilinear interpolation of three channels, and a blend.

**Slide 7 — Amdahl's ceiling (40 s)**

Before writing any CUDA, we asked how much moving stages 1, 2 and 6 could ever give. If p is their share of V0's time, Amdahl's law gives an ideal speedup of 1 over 1 minus p: it assumes those stages take zero time and everything else stays the same. That is 3.5 times at 720p, 6.8 at 1080p and 23.5 at 4K. Keep these ceilings in mind.

This number guided our plan. It told us that at 720p no amount of kernel tuning can beat 3.5 times, and that the real potential lies at higher resolutions.

**Slide 8 — V1 design (40 s)**

V1 is the direct port: one thread per pixel, all data in global memory. Grayscale, a separable Gaussian blur in two passes, Sobel products, the Harris response, and non-maximum suppression that appends survivors with an atomic counter. Thrust sorts the candidates to keep the best 2,000, and one kernel warps and blends each output pixel.

**Slide 9 — V1 results (40 s)**

This simple port already gets 5.57 times end to end at 1080p: 82% of the ideal 6.8. On stages 1, 2 and 6 alone it is 237 times faster, from 1,192 milliseconds down to 5.04. And on all 12 pairs its counts match V0, with a mean corner error that rounds to 0.000 pixels.

The GPU stages are now so fast that the CPU stages and the copies make up almost all of the remaining time.

**Slide 10 — V1 profile (40 s)**

To pick the next optimization we profiled V1. The two blur kernels take 51.7% of all GPU kernel time. Each blur issues 5.18 million global load requests per run, because every warp loads the pixels and the weights at all five taps. Nsight Compute shows that L1 serves 76 to 78% of the requested sectors: neighbouring threads read mostly the same pixels. Shared-memory tiles let the threads of a block reuse those overlapping pixels explicitly.

This is why we profiled before optimizing: the profile told us both what was slow and why it was slow.

**Slide 11 — V2 design (40 s)**

In V2 each block loads its tile once, plus a halo of r pixels on each side, into shared memory, synchronises, then every thread reads its neighbours from shared memory. We did this for both blur passes and for the 3×3 Sobel. The Gaussian weights go to constant memory, since all threads in a warp read the same weight at once.

**Slide 12 — V2 results (40 s)**

These are Nsight Compute numbers at 1080p. Tiling cut global load requests by 72 to 85%, as planned. The blur got faster: 6.65% for rows and 20.9% for columns, where the aligned tile loads cut requests by 85%. But the tiled Sobel took 76.4% longer, even though its load requests fell by 72%, and its DRAM reads rose by 6.2%.

Why did fewer requests not make the blur much faster? In V1 most of that data was already coming from the L1 cache, so the shared-memory tile mainly saved cache lookups, not trips to DRAM.

**Slide 13 — V2 lesson (40 s)**

Why? V1's Sobel already hit L1 on 82.4% of its global-load sectors: the cache was reusing the small 3×3 window for free. The shared-memory loads themselves were clean, with zero excess wavefronts. But tiling adds halo loads and a syncthreads barrier, and saved nothing below L1: L2 read sectors rose 0.6%, and DRAM reads rose 6.2%. Shared memory only pays when the cache is not already doing the job.

**Slide 14 — V3 design (40 s)**

V3 targets the warp. In V2 each output pixel reads four neighbours for each of three channels, clamps the sampled coordinates and interpolates them itself. In V3 one tex2D call returns the interpolated colour, with the hardware doing the filtering and the clamping. To set it up, rgbToRgbaKernel packs photo B into a temporary RGBA buffer, and a copy fills the CUDA array behind the texture object. The nine coefficients of the inverse homography move to constant memory.

The texture path also has its own cache, built for two-dimensional locality, which suits the irregular reads of a warp, where neighbouring output pixels map to nearby but not consecutive input pixels.

**Slide 15 — V3 results (40 s)**

The warp kernel is 33.1% faster, from 602 to 402 microseconds, and its global load requests fall from 1.65 million to 0.19 million. Even with the RGBA conversion, the V3 warp work takes 486 microseconds. But stage 6 as a whole took longer: at 1080p its mean rose from 1.06 to 1.87 milliseconds, because allocating the array, copying into it and the extra synchronisation now happen on every run, inside the stage timer. Freeing the array comes after it.

**Slide 16 — All versions (40 s)**

End to end, the GPU versions ran between 2.88 and 13.80 times faster than V0. In this sweep V1 had the lowest mean at 1080p, and V3 the lowest at 720p and 4K. At 1080p V3 was the slowest, at 4.23 times.

At 4K the speedup reaches between 11.3 and 13.8 times, still well below the ideal 23.5, partly because the copies grow with the image too.

**Slide 17 — Reading the numbers (45 s)**

Should we read that order as a ranking of the optimizations? Not directly. The CPU timing varied across versions and scenes. Matching runs the same C++ code in V1, V2 and V3, yet at 1080p it took 153, 154 and 190 milliseconds. V3's slow 1080p mean comes from one scene: close indoor took 547 milliseconds, while the other two took 219 to 224. GPU timings varied too: kernels that did not change took 27.6% longer in the V2 run, and we could not verify the GPU clocks. So the end-to-end rankings describe this sweep, and the per-kernel profiles show what each optimization really changed inside the GPU stages.

**Slide 18 — What is left (40 s)**

After V1, the GPU stage timers account for only 2% of the time at 1080p. Matching is 61.1%, describing another 16.1%, the copy back 6.4% and homography 5.2%. The remaining 8.1% outside the bars is allocation and host set-up. At 4K the device-to-host copies take 63.3 milliseconds, against 20.3 for stages 1, 2 and 6 together. So the next speedups must come from the CPU stages and the transfers.

Pinned memory for the copies, and moving matching to the GPU, are therefore the two natural next steps.

## Part D. Key optimizations and lessons learned (about 5 minutes)

**Slide 19 — Output (40 s)**

Here is the indoor panorama at 1080p: 243 matches and 153 inliers. Its corners are on average 12.8 pixels from where OpenCV's homography puts them, and for V1 to V3 the corner error against V0 rounds to 0.000 pixels. V3 samples photo B through the texture unit, so its pixel colours can differ very slightly, but the geometry is the same.

In the overlap you can see the feathering: the weight of each photo falls off towards its edge, so differences in exposure fade smoothly instead of forming a hard line. The black regions are simply parts of the canvas that neither photo covers. The notebook's results gallery shows the panoramas of the other scenes as well, built by the same code.

**Slide 20 — Where stitching gets fragile (1 min)**

Stitching is not equally reliable everywhere. On the challenging scene, inliers fall from 131 at 720p to 35 at 1080p and only 7 at 4K. Outdoor drops to 10 at 4K. This is the same in every version, because stages 3 to 5 are V0's code: it is a limit of the algorithm, not of the parallelisation. Our best explanation is that with a fixed budget of 2,000 keypoints and fixed-size ORB patches, larger images likely leave fewer reliable matches between two viewpoints. A multi-scale detector should help.

It is important to keep these two questions apart. Parallelisation changed how fast we get the answer, but not the answer itself. A better answer on hard scenes needs changes to the algorithm, such as an image pyramid or a keypoint budget that grows with the image size.

**Slide 21 — What we learned (2 min 30 s)**

Three lessons, one from each GPU version.

First, from V1: move the per-pixel work. The simplest port, one thread per pixel in global memory, already runs 5.57 times faster at 1080p and 12.64 times faster at 4K end to end. Most of the speedup came from choosing the right stages, not from clever kernels. In other words, choosing what to parallelise mattered more than how cleverly we parallelised it.

Second, from V2: profile before tiling. The tiled blurs took 7 to 21% less time, but the tiled Sobel took 76% longer and read 6% more from DRAM, because L1 was already reusing its small window. Fewer load requests did not mean a faster kernel; Nsight Compute showed us why.

Third, from V3: count the set-up. Texture sampling cut the warp kernel's time by 33.1%, but setting up the texture on every run made stage 6 as a whole take longer.

Two more general lessons. Measuring carefully is as important as optimizing: end-to-end times on a shared Colab machine vary from run to run, so we relied on per-kernel profiles to judge each change. And correctness checks come first: because every version was compared against V0 on all 12 pairs, we could change kernels freely and know at once if something broke.

With more time we would do three things. Move stages 3 to 5 to the GPU: ORB descriptors per keypoint, brute-force Hamming matching, and RANSAC hypotheses in parallel, since they are now most of the time. Use pinned host memory for the device-to-host copies, which take 63.3 milliseconds at 4K in V1. And allocate the texture array once and reuse it across frames.

**Slide 22 — Thank you (20 s)**

That is our project: four versions, one result, and a GPU pipeline up to 13.80 times faster end to end.

To summarise: V1 alone gave 5.57 times at 1080p and 12.64 times at 4K, V2 showed that shared memory only helps when the cache is not already doing the job, and V3 showed that set-up costs can cancel a faster kernel. The code is on GitHub at HaoKiet10/Panorama-Stitching. Thank you for watching.