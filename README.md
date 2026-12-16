# CSC14120 Final Project: Panorama Stitching (Group 06)

Stitches two overlapping photos into one panorama with a six-stage pipeline (grayscale + blur, Harris corners, ORB descriptors, Hamming matching, RANSAC homography, warping + feathering), in a sequential version (V0) and three CUDA versions (V1–V3). One program runs every version, selected with `--version`.

| Version | Name | What changes |
|---|---|---|
| V0 | sequential | single-threaded C++ reference |
| V1 | basic CUDA | stages 1, 2 and 6 on the GPU in global memory; stages 3–5 run V0's code on the CPU |
| V2 | tiled stencils | V1 + shared-memory tiles with halos for the blur and Sobel kernels, blur weights in constant memory |
| V3 | texture warp | V2 + stage 6 samples B through a texture (hardware bilinear filtering), H⁻¹ in constant memory |

**Team:** Quách Châu Hạo Kiệt (23127178), Phan Thanh Bình (23127028), Tôn Thất Minh Đăng (23127037)

**Presentation video:** [https://youtu.be/WSnH1ySO_tQ](https://youtu.be/WSnH1ySO_tQ)

## Layout

```
Group06_Final.ipynb        final report (Colab): results, profiling, analysis
Makefile                   Linux / Colab build
build.bat                  Windows build (CUDA Toolkit + Visual Studio Build Tools)
src/
  common.h                 shared types, parameters, ORB pattern, RANSAC samples, homography helpers
  versions.h               the runVN interface and the version table
  cuda_utils.cuh           CHECK macro, CUDA-event GpuTimer, GPU name
  gpu_common.cuh           small types and helpers shared by the GPU versions
  main.cu                  command line, image I/O, warm-up, repeated runs, timing report
  stb_impl.cpp             stb_image / stb_image_write implementation
  stb_image.h, stb_image_write.h
  v0_sequential.cpp        V0: single-threaded reference (stage functions in v0_stages.h)
  v1_basic.cu              V1: basic CUDA (kernels declared in v1_kernels.cuh)
  v2_tiled.cu              V2: tiled stencils (v2_kernels.cuh)
  v3_texture.cu            V3: texture warp (v3_kernels.cuh)
tools/
  prepare_dataset.py       crop to 16:9 and resize to 1280x720 / 1920x1080 / 3840x2160
  generate_reference.py    OpenCV reference homography H_ref.txt for each pair
requirements.txt           Python packages for the tools and the notebook
dataset/<site>/<small|medium|large>/left.jpg, right.jpg, H_ref.txt
```

The dataset is not in git; it is on Google Drive: [Group06_Dataset_ZIP](https://drive.google.com/file/d/19f2lNy37TMzK08LO_i0CzrAccBBzpgAc/view?usp=sharing). Sites: `indoor`, `outdoor`, `close_indoor`, and `challenging` (failure analysis).

## Requirements

- **GPU:** an NVIDIA GPU with compute capability 7.5 or newer. Tested on a Tesla T4 (16 GB, Google Colab) and a GeForce RTX 5060 Laptop GPU (8 GB). The large (3840×2160) pairs allocate several hundred MB on the GPU (the largest panorama, 11520×10136 RGB, is about 350 MB on its own).
- **CUDA Toolkit 12 or newer** (tested with 13.0 on Colab and 13.4 on Windows). The only CUDA library used is Thrust (top-K sort in stage 2), which ships with the toolkit.
- **Host compiler:** C++17; g++ on Linux/Colab, Visual Studio 2022+ C++ Build Tools on Windows.
- **Python 3** with the packages in `requirements.txt` (preinstalled on Colab) for the tools and the notebook: `pip install -r requirements.txt`.
- **Profiling (notebook only):** Nsight Systems (`nsys`) and Nsight Compute (`ncu`), both included with the CUDA Toolkit on Colab.

## Build

Colab / Linux:

```bash
make                       # or: make ARCH=-arch=sm_75   (T4) if -arch=native is not supported
```

Windows (from a normal command prompt; the script loads the Visual Studio compiler environment itself):

```bat
build.bat
```

Both produce one executable, `stitch` (`stitch.exe` on Windows), that contains all four versions.

## Run

```bash
./stitch <left_image> <right_image> <output_image> --version <0|1|2|3> [--runs N]
```

| Option | Meaning |
|---|---|
| `--version N` | pipeline version: 0 sequential, 1 basic CUDA, 2 tiled stencils, 3 texture warp |
| `--runs N` | timed runs after one warm-up run, averaged (default 5) |
| `--gt H.txt` | ground-truth homography (B to A); prints the corner error |
| `--ref-h H.txt` | reference homography, e.g. V0's, to check a GPU version; prints the corner error |
| `--save-h H.txt` | write the estimated homography |
| `--keypoints K`, `--ratio R`, `--iters N`, `--thresh PX` | override the main parameters |

Examples:

```bash
# V0 on the indoor pair, saving its homography
./stitch dataset/indoor/medium/left.jpg dataset/indoor/medium/right.jpg out/indoor_v0.jpg --version 0 --save-h out/h0.txt

# V3 on the same pair, checked against V0 (corner error 0.000 px when they agree)
./stitch dataset/indoor/medium/left.jpg dataset/indoor/medium/right.jpg out/indoor_v3.jpg --version 3 --ref-h out/h0.txt
```

## Expected output

The program prints the version and GPU, a per-stage timing table (average of the timed runs, after one warm-up; image loading and saving are not timed), the host↔device copy times, the end-to-end time with its minimum, the keypoint/match/inlier counts, H, the panorama size, and a final `CSV,...` line that the notebook parses. Example (V3, indoor medium, RTX 5060 Laptop GPU):

```
V3 texture warp | A 1920x1080 | B 1920x1080 | runs 5
GPU: NVIDIA GeForce RTX 5060 Laptop GPU (compute 12.0, 26 SMs)

stage                avg ms   share
1 preprocess          0.419    0.5%
2 detect              1.686    2.1%
3 describe           21.548   26.6%
4 match              23.841   29.4%
5 homography          8.748   10.8%
6 warp+blend          1.120    1.4%
stages total         57.361
host->device          1.631
device->host          4.662
end to end           81.075   (min 80.292)

keypoints A 2000, B 2000 | matches 243 | inliers 153
H (B -> A):
      0.439526    -0.013093   823.820211
     -0.194342     0.789065   168.648198
     -0.000270    -0.000034     1.000000
panorama 3716x1881 saved to out/indoor_v3.jpg
CSV,3,1920,1080,5,0.4186,1.6856,21.5477,23.8406,8.7477,1.1203,1.6311,4.6625,81.0745,80.2922,2000,2000,243,153,-1.0000,-1.0000
```

Every version finds the same keypoints, matches, inliers and H as V0 on every pair (corner error 0.000 px with `--ref-h`). Times depend on the GPU; the notebook reports them for the T4.

## Dataset preparation

1. Shoot each pair by rotating the camera in place, with 30–50% overlap.
2. Put the photos in `raw/<site>/left.jpg` and `raw/<site>/right.jpg` (3 standard sites plus one folder whose name starts with `challeng` for the challenging pair).
3. Run `python tools/prepare_dataset.py raw dataset`, then `python tools/generate_reference.py --dataset dataset` for the `H_ref.txt` files.

## Final submission

Zip as `Group06_Final.zip`: `Group06_Final.ipynb` (run on Colab with all outputs saved), its PDF export, `src/`, `Makefile`, `build.bat`, `tools/`, `requirements.txt` and this README. To run the notebook, upload the unzipped `Group06_Final` folder to the top of My Drive, open the notebook in Colab with a T4 runtime, and use Runtime → Run all; the dataset is downloaded from the link above.
