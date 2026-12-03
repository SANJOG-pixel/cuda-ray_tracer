# AetherTrace — Advanced CUDA GPU Path Tracer

<p align="center">

  <img src="https://img.shields.io/badge/C%2B%2B-17%2B-blue?style=for-the-badge&logo=c%2B%2B" />

  <img src="https://img.shields.io/badge/CUDA-GPU%20Accelerated-76B900?style=for-the-badge&logo=nvidia" />

  <img src="https://img.shields.io/badge/Rendering-Path%20Tracing-8A2BE2?style=for-the-badge" />

  <img src="https://img.shields.io/badge/PBR-GGX%20%7C%20Fresnel-orange?style=for-the-badge" />

  <img src="https://img.shields.io/badge/Acceleration-BVH-green?style=for-the-badge" />

</p>

<p align="center">

  <b>A from-scratch CUDA path tracer implementing Monte Carlo light transport, physically based materials, importance sampling, BVH acceleration, custom geometry, and GPU-oriented optimizations.</b>

</p>

## Preview

<p align="center">

  <img src="assets/final_render_img.png" width="100%" alt="AetherTrace final industrial sci-fi path-traced render"/>

</p>

<p align="center">

  <em>Industrial sci-fi atrium rendered with CUDA path tracing, reflective metals, dielectric geometry, emissive lighting, importance sampling, and BVH acceleration.</em>

</p>

---

## Overview

AetherTrace is a **GPU-accelerated path tracer written from scratch in C++17 and NVIDIA CUDA**. It combines Monte Carlo light transport, physically based materials, and device-side scene construction for a hand-built **industrial / sci-fi atrium**.

The integrator combines cosine-weighted diffuse sampling, GGX visible-normal sampling, and explicit light sampling. Registered emitters use multiple importance sampling (MIS) to balance light samples against BSDF hits. Persistent per-pixel random state and FP64 linear accumulation support batched rendering, with checkpoint and tile controls for long renders.

---

## CPU vs CUDA Version

The CPU ray tracer focuses mainly on rendering algorithms, materials, sampling, and image quality.

The CUDA version keeps those foundations and adds a second engineering layer:

```text
CPU Ray Tracer
      |
      +--> Rendering algorithms
      +--> Materials
      +--> Sampling
      +--> Image quality
CUDA Ray Tracer
      |
      +--> Rendering algorithms
      +--> Materials
      +--> Sampling
      |
      +--> GPU parallelism
      +--> Memory behavior
      +--> BVH acceleration
      +--> CUDA execution
      +--> Kernel optimization
```

---

## Features

| Feature | Description |
|---|---|
| 🎯 Monte Carlo Path Tracing | Multi-sample stochastic multi-bounce light transport. |
| ⚡ CUDA Rendering | Pixels are mapped to CUDA threads for GPU-parallel rendering. |
| 🌳 BVH | Hierarchical scene traversal that rejects large groups of primitives. |
| 📦 AABB | Slab-based bounding-box intersection for BVH nodes. |
| 🌤️ Lambertian | Cosine-weighted diffuse importance sampling. |
| 💡 Multiple Lights | Eleven physical spheres, five registered rectangular faces, and five virtual spherical fills. |
| 🔦 NEE and MIS | Direct light sampling with shadow rays and power-heuristic weighting for registered emitters. |
| ✨ GGX / Cook-Torrance | Microfacet metallic BRDF with visible-normal sampling, Fresnel, and Smith masking-shadowing. |
| 💎 Dielectric | Reflection, refraction, Fresnel, and total internal reflection. |
| 🔆 Emission | Emissive materials and visible architectural light accents. |
| 🎲 Russian Roulette | Probabilistic termination of low-contribution paths. |
| 🔺 Custom Geometry | Triangles, triangular prisms, and rotated objects. |
| 💾 Progressive Rendering | Batched FP64 accumulation, tile rendering, and Linux checkpoint/resume. |
| 🎰 CURAND | Persistent per-pixel random states. |
| 🧠 GPU Scene Construction | Device-side construction of geometry/material objects. |
| 🚀 GPU Optimizations | BVH traversal, precomputed triangle normals, constant-memory lights, and bounded batch launches. |
| ⏱️ GPU Timing | CUDA events report render-kernel time. |
| 🖼️ Image Output | Binary P6 PPM and optional ungraded linear RGB PFM. |

---

## Final Sci-Fi Scene

The showcase environment is designed as an **industrial / sci-fi atrium** with a central visual hierarchy.

It contains:

- reflective metallic floor
- dark ceiling and enclosed walls
- structural pillars and overhead beams
- raised platforms
- engineered staircase and guard rails
- architectural panels and shelves
- industrial machinery-like assemblies
- metallic braces and geometric supports
- glass / dielectric sculptures
- metallic triangular-prism sculptures
- emissive architectural light panels
- a central chrome hero sphere
- secondary metal, diffuse, and dielectric props

The architecture is intentionally designed rather than randomly generated.

### Composition

```text
                    CEILING / STRUCTURE
                 =========================
                    |      LIGHT       |
                    |                  |
     STAIRCASE      |   HERO OBJECT    |       MACHINERY
        /           |        ●         |       /|\\
       /            |      GLASS       |      / | \\
      /             |    SCULPTURE     |     △  △  △
-----/--------------+------------------+----------------
              REFLECTIVE METALLIC FLOOR
```

The center acts as the primary focal region. The staircase, machinery, and geometric sculptures provide depth and asymmetry without turning the image into a random collection of objects.

The default beauty preset intentionally avoids heavy atmospheric haze.

---

## Scene Geometry

The current architectural layer contains **89 top-level solids**:

| Geometry | Count |
|---|---:|
| Cuboids | 74 |
| Standalone triangle faces | 12 |
| Triangular-prism objects | 3 |
| **Top-level architectural solids** | **89** |

Each triangular prism contains eight internal triangles, but is represented as one top-level compound object.

The spherical layer includes 11 physical emitters among the scene’s spheres. Five additional virtual spheres contribute illumination through sampling. Five architectural faces act as registered rectangular emitters and are included in the solid counts above.

---

## Rendering Pipeline

```text
                         HOST / CPU
                              |
                              v
                     Scene Configuration
                              |
               +--------------+--------------+
               |              |              |
               v              v              v
            Spheres      Architecture      Lights
               |              |              |
               +--------------+--------------+
                              |
                              v
                     GPU Scene Construction
                              |
                              v
                         BVH Building
                              |
                              v
                         Final World
                              |
                              v
                        CUDA Render
                              |
                +-------------+-------------+
                |             |             |
                v             v             v
             Camera      Ray Traversal     CURAND
                |             |             |
                +-------------+-------------+
                              |
                              v
                       Path Integration
                              |
                +-------------+-------------+
                |             |             |
                v             v             v
            Materials     Light Sampling   NEE + MIS
                |             |             |
                +-------------+-------------+
                              |
                              v
                     Russian Roulette
                              |
                              v
                     FP64 RGB Accumulation
                              |
                              v
                       GPU Framebuffer
                              |
                              v
                        GPU -> CPU Copy
                              |
                              v
                 +------------+-------------+
                 |                          |
                 v                          v
          Linear RGB PFM             Display Grade / Gamma
            (optional)                      |
                                            v
                                       Binary P6 PPM
```

---

## Path Tracing

At a surface, the rendering equation combines emitted and reflected radiance.

```math
L_o(x,\omega_o)=L_e(x,\omega_o)+\int_{\Omega^+} f_r(x,\omega_i,\omega_o)L_i(x,\omega_i)(n\cdot\omega_i)\,d\omega_i
```

For a sampled reflection direction, the Monte Carlo continuation factor multiplies the current path throughput $\beta$. The renderer averages $S$ camera-path samples per pixel.

```math
\widehat L_{\mathrm{pixel}} = \frac{1}{S}\sum_{s=1}^{S} L_s,\qquad
\beta_{\mathrm{next}}=\beta\,\frac{f_r(\omega_i,\omega_o)\max(0,n\cdot\omega_i)}{p_B(\omega_i)}
```

The iterative integrator adds direct lighting and reachable emission to the radiance estimate. It uses a **24-interaction limit** and begins Russian roulette at **zero-based depth 4**. Surviving paths divide their throughput by their survival probability.

---

## Materials

### Lambertian Diffuse

Diffuse surfaces use:

```math
f_r=\frac{\rho}{\pi}
```

with cosine-weighted sampling:

```math
p(\omega)=\frac{\cos\theta}{\pi}
```

### GGX / Cook-Torrance Metal

Metallic surfaces use a microfacet model:

```math
f_r=\frac{D(h)F(v,h)G(l,v,h)}{4(n\cdot l)(n\cdot v)}
```

The implementation uses the isotropic GGX distribution, Schlick Fresnel with RGB reflectance, and separable Smith masking-shadowing. Roughness controls the width of the lobe. GGX visible normals supply the reflection directions and matching PDFs.

### Dielectric / Glass

Dielectrics are delta interfaces. They use Snell refraction and Schlick reflectance for branch selection, with total internal reflection when the transmitted direction is infeasible. Except for total internal reflection, the reflection branch uses Schlick’s approximation for refractive index $i_r$ and incidence cosine $c$. An index-matched interface transmits directly.

```math
R(c)=R_0+(1-R_0)(1-c)^5,\qquad R_0=\left(\frac{1-i_r}{1+i_r}\right)^2.
```

With $\eta=\eta_i/\eta_t$, the radiance-mode transmission branch carries an $\eta^2$ throughput factor.

Selected glass faces use an RGB reflective film. If the film reflection branch is drawn with probability $q$, it carries $R/q$ for RGB film reflectance $R$. The complementary branch carries $(1-R)/(1-q)$ in addition to the underlying dielectric transport. This pairs the film's reflected and transmitted shares.

### Emissive Materials

Emissive surfaces contribute radiance when reached by the path. Registered physical spheres and rectangle faces also have matching light-sampling entries and emitter identities for MIS.

### Optional Volumetric Support

`constant_medium.h` and isotropic scattering remain implemented in the repository, but **volumetrics are disabled in the default showcase** with:

```cpp
#define ENABLE_VOLUMETRICS 0
```

This keeps the main render clean and avoids unnecessary stochastic volume work and haze.

---

## Importance Sampling

Lambertian continuation samples the cosine-weighted hemisphere. Metal samples the GGX distribution of microfacet normals visible from the view direction. With $v$ and $\ell$ pointing away from the surface, $h=\operatorname{normalize}(v+\ell)$ and $\alpha=\mathrm{roughness}^2$.

```text
Surface hit
  +--> Lambertian --> cosine hemisphere --> diffuse direction
  +--> Metal -------> view-stretched GGX --> visible normal h --> reflect about h
```

For an above-surface reflection, the visible-normal PDF and the corresponding solid-angle PDF are

```math
p_h(h\mid v)=\frac{D(h)G_1(v)(v\cdot h)}{n\cdot v},\qquad
p_B(\ell\mid v)=\frac{p_h(h\mid v)}{4(v\cdot h)}
=\frac{D(h)}{2\left(c+\sqrt{c^2+\alpha^2(1-c^2)}\right)},\qquad c=n\cdot v.
```

The same reflection PDF is used for sampled metal continuation and for evaluating the competing BSDF proposal during direct lighting.

---

## Multiple-Light Sampling and NEE

| Group | Count | Transport |
|---|---:|---|
| Overhead key, stair fixtures, and display bulbs | 11 | Registered spherical geometry, sampled by NEE and reachable by BSDF continuation |
| Virtual spherical fills | 5 | Illumination-only shells with a two-sided sampling model |
| Rectangular fixtures | 5 | Registered emitting faces, sampled by NEE and reachable by BSDF continuation |

One light is selected at each non-delta interaction. The sphere group has approximately 55% of the selection mass and uses square-root area-times-luminance weights blended with a uniform component. Rectangles share the remaining mass uniformly. The host uploads thresholds on the 32-bit CURAND lattice and precomputes the actual selection PMFs used in PDF evaluation.

For uniform area sampling on a sphere or rectangle, the PDF for the selected endpoint includes the emitter-selection probability $q_j$.

```math
p_L=\frac{q_j\,\|y-x\|^2}{A_j\,|n_y\cdot(-\omega_i)|},\qquad
w_L=\frac{p_L^2}{p_L^2+p_B^2},\qquad
w_B=\frac{p_B^2}{p_L^2+p_B^2}.
```

Physical endpoints require a positive emitter-side cosine. With visibility established, the light-sampled surface contribution is $\beta f_r L_e \max(0,n\cdot\omega_i)w_L/p_L$. A BSDF ray that reaches the same registered face uses the complementary MIS weight $w_B$. Camera hits, delta-chain hits, and emission without a competing light proposal receive full weight. At the depth limit only the light proposal is available.

```text
Non-delta surface
  +--> Registered light --> area sample --> visible endpoint --> light MIS weight
  +--> BSDF continuation --> registered emitter hit ---------> BSDF MIS weight
  +--> Virtual fill -----> area sample or glossy shell query -> weighted fill
```

Virtual spheres have no ordinary emissive hit and receive no registered-emitter MIS weight. At a continuing glossy interaction, the renderer reuses the sampled BSDF direction to query the chosen virtual shell. Each positive, unblocked crossing contributes with the BSDF throughput and inverse light-selection probability. Diffuse and terminal-bounce interactions retain explicit area sampling for these fills.

---

## BVH and AABB Acceleration

A naïve tracer scans every primitive for every ray.

This renderer uses BVHs with AABB rejection:

```text
                         BVH Root
                       /          \\
                    Node A      Node B
                   /    \       /    \\
                 ...    ...   ...    ...
```

```text
Ray
 |
 v
AABB Test
 |
 +--> Miss --> reject entire subtree
 |
 +--> Hit  --> traverse children
```

After a closer hit is found, the traversal range is reduced so farther intersections can be skipped.

The important architectural optimization is that the custom industrial geometry is also spatially accelerated instead of being left as one large flat list.

The current AABB test computes slab intersections with double-precision division. Cached inverse directions belonged to an earlier implementation.

---

## Custom Geometry

### Triangles

Triangle primitives provide arbitrary non-axis-aligned surfaces and are used for the glass and sculptural elements.

Static triangle information such as edge vectors and face normals is prepared at construction time.

### Triangular Prisms

Each showcase triangular prism is built from:

```text
2 triangular end faces
+
6 triangular side faces
=
8 internal triangles
```

The compound prism retains the closest valid intersection and exposes one top-level scene object.

### Rotated Geometry

Y- and Z-axis rotation wrappers transform rays into local object space and return hit positions and normals in world space. Their AABBs enclose the transformed corners.

---

## CUDA Architecture

Each pixel is mapped to a CUDA thread:

```text
Pixel 0  --> CUDA Thread 0
Pixel 1  --> CUDA Thread 1
Pixel 2  --> CUDA Thread 2
   ...
Pixel N  --> CUDA Thread N
```

For width $W$, height $H$, and $S$ samples per pixel:

```math
N_{\text{primary}} = WHS
```

with additional secondary rays generated by the path tracer.

The current kernel uses a 2D grid with **8 × 8 threads per block**.

```cpp
dim3 threads(tx, ty);
dim3 blocks(
    (image_width + tx - 1) / tx,
    (image_height + ty - 1) / ty
);
```

Each thread loads its RNG state, generates camera samples, traces paths, accumulates radiance, and stores the updated RNG state.

---

## CURAND and Batched Rendering

Each pixel retains its XORWOW CURAND state between launches. The normal preset uses 128 SPP in batches of eight, the preview defaults to eight SPP in batches of four, and custom renders accept a batch size. Each pixel accumulates linear RGB in FP64. Custom renders add samples in sequence across batch and resume boundaries.

### Progressive Rendering and Checkpointing

```text
Full-frame geometry, seed, and tile bounds
                 |
     Initialize state or load checkpoint
                 |
        Validate and restore on resume
                 |
                 v
      Trace the next CUDA sample batch <-------------------+
                 |                                         |
      Update FP64 RGB sums and XORWOW state                |
                 |                                         |
      At a save boundary, copy and publish state          |
                 |                                         |
      Target reached or stop requested? -- no -------------+
                 |
                yes
                 v
       Write display PPM and optional linear PFM
```

A checkpoint stores completed SPP and, for each pixel, three FP64 sums, the diagnostic count, and the six XORWOW words used by the uniform generator. The reader checks the version, payload length, FNV-1a checksum, source and integrator identity, CUDA runtime version, GPU compute capability, seed, full-frame dimensions, tile and framing. Resume with a target SPP greater than the stored count and keep the CUDA toolchain and build options fixed.

Tiles use global pixel coordinates for camera jitter and RNG sequence numbering. The origin is at the lower left of the full image. Output contains only the requested tile.

With checkpointing enabled, a planned stop can shorten a batch to reach the exact requested SPP. SIGINT or SIGTERM requests a stop at a completed batch boundary. The renderer holds a per-checkpoint file lock on Linux, syncs a temporary file in the target directory, atomically renames it, and syncs the parent directory. A clean stop also writes the partial image averaged over completed SPP.

---

## GPU Optimization Pass

The optimization pass is designed to reduce redundant work without intentionally lowering the target sampling quality.

### BVH over architectural geometry

The architectural solids are spatially organized, reducing unnecessary primitive intersection tests.

### Precomputed triangle data

Triangle objects retain edge vectors and face normals computed during construction.

### Zero-aperture camera fast path

The showcase uses:

```cpp
const float aperture = 0.0f;
```

so the camera skips unnecessary lens-disk random sampling when depth of field is disabled.

### Constant-memory light table

Sphere and rectangle metadata, integer selection thresholds and matching probabilities are uploaded to CUDA constant memory before rendering.

### Batched launches and resource diagnostics

Each 8 × 8 launch processes a bounded sample batch with resident RNG and framebuffer state. The console reports render-kernel registers, local and shared bytes, and theoretical occupancy from CUDA’s active-block estimate. The GPU-tested final build reported 122 registers per thread and 50% theoretical occupancy on the Tesla T4 at 768 × 314 and 256 SPP.

### Binary PPM output

P6 output avoids formatting every RGB value as decimal text, reducing CPU-side output overhead.

### GPU timing

CUDA events bracket each render launch. The console reports their sum as `kernel_ms` and also records host wall time, scene setup, RNG initialization, transfer, output, and checkpoint costs.

---

## Device-Side Scene Construction

Geometry and materials are constructed through CUDA kernels on the GPU.

The object hierarchy follows a common interface:

```text
hittable
   |
   +--> sphere
   +--> triangle
   +--> cuboid
   +--> rotate_y / rotate_z
   +--> triangular_prism
   +--> constant_medium
```

Materials follow a common abstraction:

```text
material
   |
   +--> lambertian
   +--> metal
   +--> dielectric
   +--> emit_light
   +--> isotropic
```

This allows heterogeneous scene construction while keeping the renderer interface uniform.

---

## Camera

The perspective camera supports:

- camera position
- target position
- vertical field of view
- camera basis vectors
- aperture
- focus distance

Default and preview camera:

```cpp
vec lookfrom(4.80f, 3.20f, 0.90f);
vec lookat(0.10f, 2.45f, -8.80f);
const float vfov = 58.0f;
const float aperture = 0.0f;
```

The zero-aperture fast path skips lens-disk sampling. The horizontal-FOV framing mode adjusts vertical FOV to preserve the preview's horizontal angle at the requested aspect ratio.

---

## Current Rendering Configuration

| Parameter | Default render | Preview | High-resolution showcase configuration |
|---|---:|---:|---:|
| Frame | 1500 × 613 | 768 × 314 | 3000 × 1500 |
| Target SPP | 128 | 8, overridable | 1024 |
| Batch size | 8 | 4 | 4 |
| Framing | 22:9 camera aspect | 22:9 camera aspect | 2:1, horizontal FOV preserved |
| Seed | 1234 | 1234 | 1234 |
| Execution | Whole frame | Whole frame | 12 tiles of 750 × 500 |

All presets use an **8 × 8** block, a depth cap of **24**, Russian roulette from **depth 4**, and a zero-aperture camera. Optional volumes and the floor postfilter are disabled.

---

## Rendering Quality

Increase SPP with the custom render command for cleaner glossy and dim regions. Shorter sample batches reduce the duration of individual launches. Checkpoint cadence controls how often progressive state is copied and written to disk.

---

## Color Processing and Output

1. Copy the accumulated FP64 framebuffer to the host and divide by completed SPP.
2. If requested, write a linear RGB PFM as 32-bit floats before display grading.
3. Apply exposure **0.49** and saturation **1.08**, then the ACES-style highlight curve and $1/2.2$ display gamma.
4. Quantize to 8-bit RGB and write binary **P6 PPM**. The optional floor-band filter is disabled by default.

Without an explicit output path, each run creates a `gallery-run-<timestamp>-<attempt>/` directory. Smoke and preview write `gallery_refined_preview.ppm`. Normal and custom renders write `gallery_refined.ppm`. `--output` publishes PPM to the specified path on Linux, and `AETHERTRACE_LINEAR_PFM` selects a separate file for linear output. The PFM path is written directly.

---

## Performance and Validation

### Measured CUDA performance

| Comparison | Workload and conditions | CUDA kernel time |
|---|---|---:|
| Round 6 → Round 7 CUDA-only | 768 × 314, 32 SPP, four-SPP batches, medians across three matched seeds. Same sampling and scene, with integer thresholds and precomputed PMFs in the CUDA-only build. | 1.011× speedup, byte-identical linear output |
| Round 7 → Round 8 | 768 × 314, 8 SPP, medians across three matched seeds. Includes the glossy fill sampler and scene/lighting changes. | 15.006 s → 10.228 s, 1.467× speedup |
| Round 7 → Round 8 sampling-only | 768 × 314, 8 SPP, seed 1234, same scene. | 15.006 s → 10.093 s |
| Final color and lighting freeze | 768 × 314, 256 SPP total, resumed from 128 SPP. | 350.6 s summed over both stages |

The measurements above used a Tesla T4 (compute capability 7.5) on Linux with CUDA 13.0.88. Times are summed CUDA render-event intervals. Scene construction, transfers, checkpoint I/O and output are measured separately.

The Round 7 integrated VNDF build reduced median full-frame linear RGB MSE by **54.4%** at 32 SPP versus Round 6 under the matched three-seed T4 protocol above, using an independent 256-SPP reference. Measured efficiency, defined as $1/(\mathrm{MSE}\times\text{kernel seconds})$, improved **2.20×**. One 128-SPP run exposed a rare bright floor sample, which motivated the follow-up below.

### Reproduced glossy-light outlier

A native Tesla T4 replay of the 768 × 314, 128-SPP preview (seed 1234) traced the bright floor pixel at display coordinates (567, 300) to a virtual-light area sample aligned with the narrow GGX lobe. The isolated sampler change reduced the pixel from approximately linear RGB **(350, 545, 873)** to **(0.136, 0.209, 0.334)** at the same seed and scene. The new proposal reuses BSDF directions and preserves both valid shell crossings without a radiance clamp. Rare bright paths and residual noise remain possible.

### Validation and provenance

| Check | Recorded result |
|---|---|
| Host regression (Round 9) | 26,608 passing assertions and zero BVH or analytical mismatches across 271,152 rays. |
| Native CUDA and emitter controls | Eight native regression checks, 52 GPU endpoint cases, optical controls and smoke passed in Round 9. The final freeze retained matching optical and endpoint controls. |
| Compute Sanitizer | Final production smoke on the Tesla T4 reported zero errors and zero leaked bytes. |
| Resume equivalence | A Round 9 3+4-SPP tile matched a continuous 7-SPP tile byte for byte. At 3000 × 1500, the final freeze stopped at 1 SPP and resumed to 2 SPP, with the selected region matching an independent tile bit for bit. |
| Production preview | The final 768 × 314 verification reached 256 SPP with zero rejected nonfinite contributions or weights. |

The engineering results are from the original GPU-tested production snapshots. The published, readability-formatted translation unit was checked against the original with CUDA token and preprocessing comparisons in the default and shadow-diagnostic configurations. CUDA diagnostic line numbers account for the recorded preprocessing differences.

### High-resolution showcase

The high-resolution workflow targets 3000 × 1500 at 1024 SPP with preserved horizontal FOV, 750 × 500 tiles, and seed 1234. The preserved Tesla T4 archive contains the completed 3000 × 1500, 512-SPP display PNG and its matching SHA-256 manifest. On the Tesla T4 with CUDA 13.0.88, the measured 3000 × 1500 one-SPP render and one-SPP resume took **21.18 s** and **21.22 s** of kernel time respectively. The reported **6.03-hour** projection for 1024 SPP extrapolates those two measurements and excludes checkpoint I/O and transfer.

---

## Project Structure

```text
AetherTrace/
├── .vscode/
├── assets/
│   └── final_render_img.png
├── include/                       # 15 production headers
│   ├── aabb.h                     # slab intersection
│   ├── bvh_node.h                 # hierarchy and traversal
│   ├── material.h                 # scattering and emission
│   ├── pdf.h                      # sampling distributions
│   ├── progressive_checkpoint.h  # render CLI and persistence
│   └── ...
├── src/
│   └── main.cu
├── .gitignore
├── LICENSE
└── README.md
```

---

## Build Requirements

### Hardware

Use an NVIDIA GPU supported by the installed CUDA Toolkit and a compatible driver. The recorded native configuration was a **Tesla T4**, compute capability **7.5**, with **CUDA 13.0.88** on Linux.

### Software

- CUDA Toolkit with `nvcc`.
- A CUDA-supported **C++17** host compiler and standard library, such as GCC on Linux or MSVC on Windows.
- Linux for checkpoint/resume and the atomic `--output` path. Use a writable local filesystem that supports advisory locking, same-directory atomic rename and file/directory sync.

Use `-arch=sm_75` for the T4. For another GPU, select its compute capability with an architecture flag supported by your CUDA Toolkit. Keep `-rdc=true` and link through `nvcc` for the device code and device-side object hierarchy. [NVIDIA CUDA Compiler Driver documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-compiler-driver-nvcc/index.html)

---

## Build & Run

### Compile

From the repository root, build the normal renderer on Linux.

```bash
nvcc -std=c++17 -O2 -lineinfo -rdc=true -Xptxas=-v -arch=sm_75 \
  -Iinclude src/main.cu -o tracer
```

For checkpointing, build from the exact source files you intend to resume with. This command hashes a deterministic, pathname-ordered manifest of the translation unit and all 15 headers as they exist on disk.

```bash
source_id=$(
  set -o pipefail
  printf '%s\n' src/main.cu include/*.h |
    LC_ALL=C sort |
    xargs -d '\n' sha256sum |
    sha256sum | cut -d ' ' -f 1
) || exit 1
nvcc -std=c++17 -O2 -lineinfo -rdc=true -Xptxas=-v -arch=sm_75 \
  "-DAETHERTRACE_SOURCE_ID=\"$source_id\"" -Iinclude src/main.cu -o tracer
```

Keep source bytes, including line endings, and the build toolchain and flags consistent across sessions. Prefer reusing the same executable with a matching CUDA runtime and GPU architecture. Regenerate the source ID after source changes or reformatting.

### Run

```bash
./tracer                               # Default render, 1500 × 613 at 128 SPP
./tracer --smoke                       # 64 × 26 at 1 SPP
./tracer --preview 16                  # 768 × 314 at 16 SPP
./tracer --render --width 1200 --height 600 --spp 64 --batch 4 \
  --framing horizontal-fov
./tracer --render --width 3000 --height 1500 --spp 1024 --batch 4 \
  --framing horizontal-fov
AETHERTRACE_LINEAR_PFM=preview.pfm ./tracer --preview
```

On Windows, use the normal single-step build in a CUDA-supported Visual Studio developer shell, replace the executable output argument with `-o tracer.exe`, and run `.\tracer.exe --smoke`. Generated PPM files use the renderer's run directories.

### Save and resume a tile

These Linux commands stop the lower-left 750 × 500 tile at 32 SPP and resume that tile to 1024 SPP. They use the checkpoint-enabled build and preserve the full-frame projection.

```bash
tile=(--render --width 3000 --height 1500 --framing horizontal-fov
      --tile 0 0 750 500 --spp 1024 --batch 4 --seed 1234
      --checkpoint tile-0-0.atckpt --checkpoint-batches 8)
./tracer "${tile[@]}" --stop-after 32
AETHERTRACE_LINEAR_PFM=tile-0-0.pfm \
  ./tracer "${tile[@]}" --resume --output tile-0-0.ppm
```

---

## Google Colab

Select a GPU runtime and open the repository in the notebook's local filesystem. Confirm the GPU and compiler with `nvidia-smi` and `nvcc --version`. From the repository root, run the following in a notebook cell for a T4.

```bash
%%bash
set -e
nvcc -std=c++17 -O2 -lineinfo -rdc=true -Xptxas=-v -arch=sm_75 \
  -Iinclude src/main.cu -o tracer
./tracer --smoke
./tracer --preview
```

For checkpointed Colab runs, use the source-identity build above in a Bash cell. Save to the runtime's local Linux filesystem and copy published checkpoints to persistent storage between sessions. Restore the checkpoint to local storage before resuming.

---

## Configuration

Use only one top-level mode. All named render settings follow `--render`.

| Control | Behavior |
|---|---|
| `--smoke` | 64 × 26 and one sample per pixel. Takes no arguments. |
| `--preview [SPP]` | 768 × 314. Optional positive SPP, default 8. |
| `--render` | Custom mode. Requires `--width`, `--height`, `--spp` and `--framing`. |
| `--width W`, `--height H` | Positive full-frame dimensions. Height is limited to 524,280 and total pixels to `INT_MAX`. |
| `--spp N` | Positive cumulative target samples per pixel. |
| `--batch N` | Positive samples per launch in custom mode, default 4. The final batch can be shorter. |
| `--seed N` | Unsigned 64-bit RNG seed, default 1234. |
| `--framing MODE` | `preview` fixes the camera aspect at 22:9. `vertical-fov` preserves the 58° vertical FOV at the requested aspect. `horizontal-fov` preserves the preview horizontal FOV at the requested aspect. |
| `--tile X Y W H` | Render a rectangle inside the full frame, measured from its lower-left corner. Defaults to the whole frame. |
| `--checkpoint PATH` | Enable Linux checkpoint publication. Use a fresh path for a new render. |
| `--resume` | Restore from `--checkpoint PATH`. No separate path argument. |
| `--stop-after N` | With a checkpoint, stop at this cumulative SPP, capped at the target. Zero disables the planned stop. On resume, a nonzero stop must exceed stored SPP. |
| `--checkpoint-batches N` | Save every N launches with checkpointing enabled, default 1. A stop or completion also triggers a write. |
| `--output PATH` | Atomically publish the P6 PPM to an explicit Linux path in an existing directory. Use a path distinct from the checkpoint. |
| `AETHERTRACE_LINEAR_PFM=PATH` | Environment variable for separate, ungraded linear PFM output. |
| `AETHERTRACE_BENCH_SEED=N` | Environment variable for the unsigned 64-bit seed in default, smoke and preview modes. Custom mode uses `--seed`. |

Scene placement, material values, camera position, aperture, path depth, roulette and the volume and postfilter switches remain source-level settings.

---

## Numerical Robustness

- **AABB and BVH intersections.** Slab tests validate bounds and ray inputs, handle parallel axes explicitly, and widen double-precision slab intervals outward to accommodate rounding. The BVH tightens the maximum hit distance after a closer hit and tests a duplicated single-object leaf once.
- **Self-intersection.** Secondary origins move to the outgoing side of the surface by representable float steps. Exact axis-aligned planes receive a one-step offset along their plane axis.
- **Emitter endpoints.** The physical-sphere support-plane test rejects back-facing, tangent and interior samples before filtering the sampled sphere from its shadow segment. Other geometry can still block that segment. Rectangles accept a matching front-facing emitter and face ID only near the segment endpoint.
- **Sampling consistency.** Proposal PDFs use the probabilities encoded by the integer light-selection thresholds. Rectangle index selection uses rejection to keep all indices equiprobable.
- **Diagnostics and accumulation.** The transport tracks rejected invalid contributions or weights and accumulates accepted linear RGB in FP64. The glossy virtual-shell estimator addresses the reproduced extreme sample by changing the proposal while retaining the shell integral.

---

## Key Mathematical Concepts

### Linear Algebra

- vectors
- dot products
- cross products
- normalization
- coordinate systems
- geometric transformations
- surface normals

### Probability and Statistics

- PDFs
- Monte Carlo integration
- importance sampling
- mixture distributions
- Russian roulette
- variance reduction

### Optics

- reflection
- refraction
- Snell's law
- Fresnel reflectance
- total internal reflection

### Microfacet Theory

- half-vectors
- GGX distribution
- Smith masking-shadowing
- Fresnel response
- Cook-Torrance BRDF

### GPU Computing

- CUDA kernels
- SIMT execution
- thread grids
- CURAND
- constant memory
- memory management
- kernel timing
- GPU optimization

---

## Current Implementation Summary

| System | Implementation |
|---|---|
| Rendering | Monte Carlo path tracing |
| GPU API | NVIDIA CUDA |
| RNG | CURAND |
| Diffuse | Lambertian |
| Metal | GGX / Cook-Torrance |
| Glass | Dielectric |
| Fresnel | Schlick approximation |
| Emission | Emissive materials |
| Light sources | Registered spheres and rectangles, plus virtual fills |
| Diffuse sampling | Cosine-weighted |
| Light sampling | Precomputed selection PMFs and sphere/rectangle area proposals |
| PDF strategy | Cosine-weighted diffuse and GGX VNDF continuation |
| Direct lighting | NEE with power-heuristic MIS for registered endpoints |
| Termination | Russian roulette + max depth |
| Acceleration | BVH + AABB |
| Geometry | Sphere, cuboid, triangle, triangular prism |
| Rotation | Y / Z axis wrappers |
| RNG state | Persistent per-pixel state |
| Light metadata | CUDA constant memory |
| Triangle setup | Precomputed face normals and stored edge vectors |
| AABB intersection | Outward-rounded double-precision slabs |
| Accumulation | FP64 RGB with persistent CURAND and Linux checkpoints |
| Output | Binary P6 PPM and optional linear PFM |
| GPU timing | CUDA events |
| Optional volumes | Constant-medium / isotropic scattering |
| Showcase volumes | Disabled |

---

## Future Work

Potential next steps include:

- wavefront path tracing
- compact data-oriented scene representation
- removal of device virtual dispatch
- specialized geometry-intersection kernels
- improved GPU memory layouts
- texture and normal mapping
- full-frame denoising
- CUDA streams and asynchronous execution
- persistent kernels
- deeper occupancy and register optimization
- Nsight Compute profiling
- improved volumetric light transport
- larger benchmark scenes for single-GPU evaluation

---

## Inspiration and References

The project is inspired by Peter Shirley's **Ray Tracing in One Weekend** series and extends those fundamentals into a CUDA-based physically based renderer.

The implementation builds on standard concepts from:

- Monte Carlo rendering
- ray tracing
- physically based rendering
- microfacet BRDF theory
- importance sampling
- global illumination
- bounding volume hierarchies
- CUDA GPU programming

---

## License

This project is released under the **MIT License**.

See [`LICENSE`](LICENSE) for the complete license text.

---

## Author

**Sanjog Santra**

**Computer Graphics × Physically Based Rendering × CUDA × GPU Computing**
