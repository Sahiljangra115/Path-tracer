APP := raytrace
SRC := first_image.c++
GPU_APP := raytrace_gpu
GPU_SRC := cuda_raytrace.cu

CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -pedantic
NVCC ?= nvcc
NVCCFLAGS := -O2 -std=c++17

FAST_WIDTH := 320
FAST_SAMPLES := 10
FAST_DEPTH := 10
FAST_SEED := 1337
FAST_OUT := fast.ppm

PREVIEW_WIDTH := 400
PREVIEW_SAMPLES := 12
PREVIEW_DEPTH := 12
PREVIEW_SEED := 1337
PREVIEW_OUT := preview.ppm

FINAL_WIDTH := 800
FINAL_SAMPLES := 100
FINAL_DEPTH := 50
FINAL_SEED := 1337
FINAL_OUT := final.ppm
GPU_PREVIEW_OUT := gpu_preview.ppm
GPU_FINAL_OUT := gpu_final.ppm

.PHONY: help build render-fast render-final preview gpu-build gpu-preview gpu-final clean

help:
	@printf "Targets:\n"
	@printf "  make build       Build $(APP)\n"
	@printf "  make render-fast Build and render quick preview ($(FAST_OUT))\n"
	@printf "  make render-final Build and render high quality image ($(FINAL_OUT))\n"
	@printf "  make preview     Render sharper preview and convert to PNG (preview.png)\n"
	@printf "  make gpu-build   Build CUDA renderer ($(GPU_APP))\n"
	@printf "  make gpu-preview Render CUDA preview (gpu_preview.ppm)\n"
	@printf "  make gpu-final   Render CUDA final (gpu_final.ppm)\n"
	@printf "  make clean       Remove binary and generated ppm files\n"

build:
	$(CXX) $(CXXFLAGS) $(SRC) -o $(APP)

render-fast: build
	./$(APP) --width $(FAST_WIDTH) --samples $(FAST_SAMPLES) --depth $(FAST_DEPTH) --seed $(FAST_SEED) --output $(FAST_OUT)

render-final: build
	./$(APP) --width $(FINAL_WIDTH) --samples $(FINAL_SAMPLES) --depth $(FINAL_DEPTH) --seed $(FINAL_SEED) --output $(FINAL_OUT)

preview: build
	./$(APP) --width $(PREVIEW_WIDTH) --samples $(PREVIEW_SAMPLES) --depth $(PREVIEW_DEPTH) --seed $(PREVIEW_SEED) --aperture 0 --output $(PREVIEW_OUT)
	@if command -v magick >/dev/null 2>&1; then \
		magick $(PREVIEW_OUT) preview.png; \
		printf "Wrote preview.png\n"; \
	elif command -v convert >/dev/null 2>&1; then \
		convert $(PREVIEW_OUT) preview.png; \
		printf "Wrote preview.png\n"; \
	else \
		printf "ImageMagick not found. Install it to enable PPM->PNG conversion.\n"; \
	fi

gpu-build:
	@if ! command -v $(NVCC) >/dev/null 2>&1; then \
		printf "nvcc not found. Install CUDA toolkit to build GPU renderer.\n"; \
		exit 1; \
	fi
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) -o $(GPU_APP)

gpu-preview: gpu-build
	./$(GPU_APP) --width 640 --samples 16 --depth 12 --aperture 0 --seed 1337 --output $(GPU_PREVIEW_OUT)

gpu-final: gpu-build
	./$(GPU_APP) --width 1200 --samples 128 --depth 20 --aperture 0 --seed 1337 --output $(GPU_FINAL_OUT)

clean:
	rm -f $(APP) $(GPU_APP) *.ppm *.png
