# Ray Tracing in One Weekend (Single-File C++17)

A compact, single-file C++17 ray tracer based on the classic weekend ray tracing approach, implemented in `first_image.c++`.

This repo also includes a CUDA GPU renderer in `cuda_raytrace.cu` for faster rendering on NVIDIA GPUs.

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
