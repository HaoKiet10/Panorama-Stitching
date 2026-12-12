# Video script: Panorama stitching on the GPU (Group 06)

## Plan

The video runs about 26 minutes in the four parts the spec asks for, in its order: slides 1–5, then the live demo in Colab, then slides 6–22. Narration is written to be read at about 130 words a minute; the times below include the demo's waiting.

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

**Slide 2 — The question (1 min)**

The input is two photos that overlap, like these two shots of a café. The output is one wide panorama. To get there we solve three problems. First, find points that appear in both photos, each with a descriptor we can compare. Second, estimate the homography H, the 3×3 matrix that maps photo B onto photo A. Third, warp B through H and blend the seam.

Our question is: how fast can a GPU make this, and which optimizations actually pay off? We will answer both with measurements, not guesses.

**Slide 3 — Six-stage pipeline (1 min 15 s)**

The pipeline has six stages. Stage 1 converts to grayscale and blurs. Stage 2 detects Harris corners, suppresses non-maxima and keeps the best 2,000. Stage 3 builds ORB descriptors, stage 4 matches them by Hamming distance, stage 5 runs RANSAC to find H, and stage 6 warps and blends.

The colours show the key split. Stages 1, 2 and 6 work on every pixel, so their cost grows with the image. Stages 3 to 5 work on a fixed 2,000 keypoints, so their cost hardly changes. That is why every GPU version moves stages 1, 2 and 6 to the GPU and keeps 3 to 5 on the CPU. The table shows the four versions: V0 sequential, V1 one thread per pixel, V2 shared and constant memory, V3 texture memory for the warp.

**Slide 4 — Dataset (1 min)**

We took all the photos ourselves: four scenes. Indoor is a large room in evening light, close_indoor has walls close to the camera, outdoor is a distant skyline, and challenging has a big change of viewpoint and lots of trees. Each scene comes at three sizes, 720p, 1080p and 4K, so 12 pairs in total. For every pair we also computed a homography with OpenCV, which we use as an independent reference.

**Slide 5 — How we measure (1 min)**

All versions run on one Tesla T4 on Colab, in the same session. We time every stage and every copy with CUDA events, do one warm-up run, then average five timed runs. For correctness, every GPU version must give exactly V0's keypoints, matches and inliers, and the same H: on all 12 pairs the difference is 0.000 pixels. For profiling we use Nsight Systems for kernel and API time, and Nsight Compute for memory metrics.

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

We start from the baseline. V0 takes 1.35 seconds per panorama at 1080p. 85% of that is the three per-pixel stages: detect and warp take 37.6% each, preprocessing almost 10%. At 4K V0 needs 4.63 seconds, because the per-pixel stages grow nine times while stages 3 to 5 stay flat.

**Slide 7 — Amdahl's ceiling (40 s)**

Before writing any CUDA, we asked how much moving stages 1, 2 and 6 could ever give. If p is their share of the time, the end-to-end speedup cannot pass 1 over 1 minus p. That is 3.5 times at 720p, 6.6 at 1080p and 23.6 at 4K. Keep these ceilings in mind.

**Slide 8 — V1 design (40 s)**

V1 is the direct port: one thread per pixel, all data in global memory. Grayscale, a separable Gaussian blur in two passes, Sobel products, the Harris response, and non-maximum suppression that appends survivors with an atomic counter. Thrust sorts the candidates to keep the best 2,000, and one kernel warps and blends each output pixel.

**Slide 9 — V1 results (40 s)**

This simple port already gets 6.17 times end to end at 1080p: 93% of the 6.6 ceiling. On stages 1, 2 and 6 alone it is 212 times faster, from 1,144 milliseconds down to 5.4. And the result is identical to V0 on all 12 pairs.

**Slide 10 — V1 profile (40 s)**

To pick the next optimization we profiled V1. The two blur kernels are more than half of all GPU time. Each thread reads its whole neighbourhood straight from global memory, 5.18 million load requests per run. Nsight Compute shows a 76 to 78% L1 hit rate: neighbouring threads read mostly the same pixels. That reuse is what shared memory is made for.

**Slide 11 — V2 design (40 s)**

In V2 each block loads its tile once, plus a halo of r pixels on each side, into shared memory, synchronises, then every thread reads its neighbours from shared memory. We did this for both blur passes and for the 3×3 Sobel. The Gaussian weights go to constant memory, since all threads in a warp read the same weight at once.

**Slide 12 — V2 results (40 s)**

These are Nsight Compute numbers, with clocks locked. Load requests fell by 72 to 85%, as planned. The blur got faster: 7% for rows and 21% for columns, whose vertical neighbours were the least cache-friendly. But the tiled Sobel became 1.76 times slower.

**Slide 13 — V2 lesson (40 s)**

Why? V1's Sobel already hit L1 82% of the time: the cache was reusing the small 3×3 window for free. Tiling added a load phase and a barrier, and saved nothing below L1: its L2 reads are unchanged. Shared memory only pays when the cache is not already doing the job.

**Slide 14 — V3 design (40 s)**

V3 targets the warp. In V2 each output pixel reads four neighbours per channel and interpolates them itself. In V3 photo B is stored once as RGBA in a CUDA array behind a texture object with linear filtering, so one tex2D call returns the interpolated colour. The inverse homography moves to constant memory.

**Slide 15 — V3 results (40 s)**

The warp kernel is 33% faster, 602 against 402 microseconds, with about nine times fewer global load requests. Even with the 83-microsecond RGBA conversion, the GPU work is 19% less. But stage 6 as a whole is not faster: allocating, filling and freeing the array every run, and the extra synchronisation, cost about what we saved.

**Slide 16 — All versions (40 s)**

End to end, every GPU version is between 3 and 14 times faster than V0, and close to the ceiling at 720p and 1080p. But look at V1, V2 and V3: their order changes from one size to the next.

**Slide 17 — Reading the numbers (45 s)**

That is noise. Stage 4 runs the same CPU code in all three GPU versions, yet took 124, 153 and 123 milliseconds. That swing alone is bigger than all of V1's GPU work. Colab's GPU clocks also vary: V1's GPU stages took 6.0 milliseconds in one session and 5.4 in the next. Nsight Compute locks the clocks and repeats to within 0.01%, so that is how we judge each optimization.

**Slide 18 — What is left (40 s)**

After V1, the GPU stages are under 3% of the time. Matching is more than half, describing another 18%, and copying data back 7.5%. At 4K the copy back takes 70 milliseconds, against 22 for all the GPU stages together. So the next speedups must come from the CPU stages and the transfers.

## Part D. Key optimizations and lessons learned (about 5 minutes)

**Slide 19 — Output (40 s)**

Here is the indoor panorama at 1080p: 243 matches and 153 inliers. Its corners are on average 12.8 pixels from where OpenCV's homography puts them, and every version computes exactly the same H. V3 samples photo B through the texture unit, so its pixel colours can differ very slightly, but the geometry is identical.

**Slide 20 — Where stitching gets fragile (1 min)**

Stitching is not equally reliable everywhere. On the challenging scene, inliers fall from 131 at 720p to 35 at 1080p and only 7 at 4K. Outdoor drops to 10 at 4K. This is the same in every version, because stages 3 to 5 are V0's code: it is a limit of the algorithm, not of the parallelisation. Our best explanation is that a fixed budget of 2,000 keypoints and fixed-size ORB patches see finer detail at 4K, which matches less well between two viewpoints. A multi-scale detector should help.

**Slide 21 — What we learned (2 min 30 s)**

Three lessons, one from each GPU version.

First, from V1: move the per-pixel work. The simplest port, one thread per pixel in global memory, already reached 6.17 of a possible 6.6 at 1080p, and 12 times at 4K. Most of the speedup came from choosing the right stages, not from clever kernels.

Second, from V2: profile before tiling. Shared memory sped up the blur by 7 to 21%, but made Sobel 1.76 times slower, because L1 was already reusing its small window. Fewer load requests did not mean a faster kernel; Nsight Compute showed us why.

Third, from V3: count the set-up. The texture unit made the warp kernel a third faster, but creating and freeing the texture array on every run took that gain back inside stage 6.

With more time we would do three things. Move stages 3 to 5 to the GPU: ORB descriptors per keypoint, brute-force Hamming matching, and RANSAC hypotheses in parallel, since they are now most of the time. Use pinned host memory for the panorama copy back, which costs 70 milliseconds at 4K. And allocate the texture array once and reuse it between frames.

**Slide 22 — Thank you (20 s)**

That is our project: four versions, one result, and a GPU pipeline up to 13.85 times faster end to end. The code is on GitHub at HaoKiet10/Panorama-Stitching. Thank you for watching.
