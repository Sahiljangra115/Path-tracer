# Path Tracer (C++17 + CUDA)

A physically based Monte Carlo path tracer built from first principles. A single-file C++17 CPU reference implementation (`first_image.c++`) plus a parallel CUDA port (`cuda_raytrace.cu`), with zero external dependencies.

<p align="center">
  <img src="preview.png" alt="Path traced render: spheres with diffuse, metal, and glass materials over a ground plane" width="640">
</p>
<p align="center">
  <em>Procedurally generated scene rendered by the CPU path tracer (400&times;266, jittered supersampling, gamma corrected).</em>
</p>

Despite the historical filename, this is a recursive multi-bounce path tracer, not a single-bounce ray caster: rays scatter and accumulate color along the path up to a configurable depth.

It supports:
- Diffuse (`lambertian`), metal (`metal`), and glass-like (`dielectric`) materials
- Recursive ray scattering with configurable bounce depth
- Depth of field camera (aperture + focus distance)
- Deterministic rendering via a configurable RNG seed
- Plain PPM image output for maximum portability

## Quick Start

### Build

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic first_image.c++ -o raytrace
```

Or with Make:

```bash
make build
```

### Build (CUDA GPU)

Requirements:
- NVIDIA driver working (`nvidia-smi`)
- CUDA toolkit installed (`nvcc` in PATH)

```bash
make gpu-build
```

### Render with Defaults

```bash
./raytrace
```

This writes `image.ppm` by default.

With Make (fast preset):

```bash
make render-fast
```

### Render with Custom Settings

```bash
./raytrace --width 800 --samples 100 --depth 50 --seed 20260419 --output first_image.ppm
```

With Make (final-quality preset):

```bash
make render-final
```

### Render on GPU (CUDA)

```bash
make gpu-preview
make gpu-final
```

Or directly:

```bash
./raytrace_gpu --width 1000 --samples 96 --depth 20 --aperture 0 --seed 1337 --output gpu_custom.ppm
```

## CLI Options

```text
--width <int>      Image width (default: 400)
--samples <int>    Samples per pixel (default: 25)
--depth <int>      Max ray recursion depth (default: 25)
--output <path>    Output PPM file path (default: image.ppm)
--seed <uint64>    RNG seed for deterministic renders (default: 1337)
--aperture <float> Camera aperture; 0.0 disables depth-of-field blur (default: 0.0)
--help             Show help
```

`raytrace_gpu` supports the same flags.

## Deterministic Output

Renders are deterministic for identical inputs and seed values.

Example:

```bash
./raytrace --seed 1337 --output run_a.ppm
./raytrace --seed 1337 --output run_b.ppm
cmp run_a.ppm run_b.ppm
```

If `cmp` prints nothing and exits successfully, the files are byte-identical.

## Converting PPM to PNG

PPM is intentionally simple and easy to emit from C++. For viewing/sharing, convert it:

```bash
magick image.ppm image.png
```

If your system uses ImageMagick v6:

```bash
convert image.ppm image.png
```

## Gallery

| Preview preset | Fast preset |
|:--:|:--:|
| <img src="preview.png" alt="Preview render, 400x266" width="360"> | <img src="fast.png" alt="Fast render, 320x213" width="360"> |
| `--width 400 --samples 12 --depth 12` | `--width 320 --samples 10 --depth 10` |

Higher sample counts cut Monte Carlo noise at a roughly linear cost. See [Performance Notes](#performance-notes).

## Scene and Materials Overview

The renderer builds a randomized scene (`random_scene`) made of many spheres:
- Large ground sphere with diffuse material
- Three feature spheres (glass, diffuse, polished metal)
- Grid of small random spheres assigned one of:
  - Diffuse: random albedo
  - Metal: random albedo + fuzz
  - Dielectric: index of refraction `1.5`

Material behavior:
- `lambertian`: scatters rays in a hemisphere for matte surfaces
- `metal`: reflects rays with optional fuzz blur
- `dielectric`: mixes reflection/refraction with Schlick reflectance approximation

## Render Pipeline (High Level)

1. Parse CLI args into `RenderOptions`.
2. Seed `std::mt19937_64` with `--seed`.
3. Generate scene geometry and materials.
4. Configure camera and viewport.
5. For each pixel, trace many jittered camera rays (`--samples`).
6. Recursively scatter until hit miss or `--depth` exhaustion.
7. Gamma-correct (`sqrt`) and write PPM RGB values.

## Performance Notes

- Increasing `--width` increases pixel count (and total work) linearly in each dimension.
- Increasing `--samples` reduces noise but scales render cost roughly linearly.
- Increasing `--depth` allows more light paths but can increase recursion cost.

Suggested progression:
1. `--width 300 --samples 10 --depth 10` for quick checks
2. `--width 800 --samples 100 --depth 50` for final quality

## Project Layout

```text
first_image.c++   # entire renderer implementation
cuda_raytrace.cu  # CUDA GPU renderer implementation
Makefile          # build/render presets and cleanup
raytrace          # compiled binary (if built with that output name)
raytrace_gpu      # compiled CUDA binary (if built with that output name)
*.ppm             # rendered images
```

## Make Targets

```text
make help         # list targets
make build        # compile raytrace
make render-fast  # quick render (fast.ppm)
make render-final # high-quality render (final.ppm)
make preview      # medium-quality preview + convert to preview.png (CPU-friendly)
make gpu-build    # compile CUDA renderer (requires nvcc)
make gpu-preview  # CUDA preview render (gpu_preview.ppm)
make gpu-final    # CUDA final render (gpu_final.ppm)
make clean        # remove binary and .ppm outputs
```

## License / Attribution

This code structure and many concepts follow the educational "Ray Tracing in One Weekend" style of renderer design.
