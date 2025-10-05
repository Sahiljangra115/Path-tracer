#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

struct RenderOptions {
    int image_width = 800;
    int samples_per_pixel = 64;
    int max_depth = 20;
    float aperture = 0.0f;
    std::uint64_t seed = 1337;
    std::string output_path = "gpu_image.ppm";
};

void print_help(const char* exe) {
    std::cout
        << "Usage: " << exe << " [options]\n\n"
        << "Options:\n"
        << "  --width <int>       Image width (default: 800)\n"
        << "  --samples <int>     Samples per pixel (default: 64)\n"
        << "  --depth <int>       Max bounce depth (default: 20)\n"
        << "  --aperture <float>  Camera aperture (default: 0.0)\n"
        << "  --seed <uint64>     Random seed (default: 1337)\n"
        << "  --output <path>     Output PPM file path (default: gpu_image.ppm)\n"
        << "  --help              Show this help message\n";
}

bool parse_args(int argc, char** argv, RenderOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        auto require_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help") {
            print_help(argv[0]);
            return false;
        } else if (arg == "--width") {
            const char* value = require_value("--width");
            if (!value) return false;
            opts.image_width = std::atoi(value);
            if (opts.image_width <= 0) {
                std::cerr << "--width must be > 0\n";
                return false;
            }
        } else if (arg == "--samples") {
            const char* value = require_value("--samples");
            if (!value) return false;
            opts.samples_per_pixel = std::atoi(value);
            if (opts.samples_per_pixel <= 0) {
                std::cerr << "--samples must be > 0\n";
                return false;
            }
        } else if (arg == "--depth") {
            const char* value = require_value("--depth");
            if (!value) return false;
            opts.max_depth = std::atoi(value);
            if (opts.max_depth <= 0) {
                std::cerr << "--depth must be > 0\n";
                return false;
            }
        } else if (arg == "--aperture") {
            const char* value = require_value("--aperture");
            if (!value) return false;
            opts.aperture = static_cast<float>(std::strtod(value, nullptr));
            if (opts.aperture < 0.0f) {
                std::cerr << "--aperture must be >= 0\n";
                return false;
            }
        } else if (arg == "--seed") {
            const char* value = require_value("--seed");
            if (!value) return false;
            opts.seed = static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10));
        } else if (arg == "--output") {
            const char* value = require_value("--output");
            if (!value) return false;
            opts.output_path = value;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_help(argv[0]);
            return false;
        }
    }

    return true;
}

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::cerr << what << ": " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

struct vec3 {
    float x;
    float y;
    float z;

    __host__ __device__ vec3() : x(0), y(0), z(0) {}
    __host__ __device__ vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    __host__ __device__ vec3 operator-() const { return vec3(-x, -y, -z); }
    __host__ __device__ vec3& operator+=(const vec3& v) {
        x += v.x; y += v.y; z += v.z; return *this;
    }
    __host__ __device__ vec3& operator*=(float t) {
        x *= t; y *= t; z *= t; return *this;
    }
    __host__ __device__ vec3& operator/=(float t) {
        return *this *= (1.0f / t);
    }
    __host__ __device__ float length_squared() const { return x * x + y * y + z * z; }
    __host__ __device__ float length() const { return sqrtf(length_squared()); }
    __host__ __device__ bool near_zero() const {
        const float s = 1e-8f;
        return fabsf(x) < s && fabsf(y) < s && fabsf(z) < s;
    }
};

__host__ __device__ inline vec3 operator+(const vec3& a, const vec3& b) {
    return vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline vec3 operator-(const vec3& a, const vec3& b) {
    return vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline vec3 operator*(const vec3& a, const vec3& b) {
    return vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__host__ __device__ inline vec3 operator*(float t, const vec3& v) {
    return vec3(t * v.x, t * v.y, t * v.z);
}
__host__ __device__ inline vec3 operator*(const vec3& v, float t) {
    return t * v;
}
__host__ __device__ inline vec3 operator/(const vec3& v, float t) {
    return (1.0f / t) * v;
}
__host__ __device__ inline float dot(const vec3& a, const vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline vec3 cross(const vec3& a, const vec3& b) {
    return vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}
__host__ __device__ inline vec3 unit_vector(const vec3& v) {
    return v / v.length();
}
__host__ __device__ inline vec3 reflect(const vec3& v, const vec3& n) {
    return v - 2.0f * dot(v, n) * n;
}
__host__ __device__ inline vec3 refract(const vec3& uv, const vec3& n, float etai_over_etat) {
    float cos_theta = fminf(dot(-uv, n), 1.0f);
    vec3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    vec3 r_out_parallel = -sqrtf(fabsf(1.0f - r_out_perp.length_squared())) * n;
    return r_out_perp + r_out_parallel;
}

struct ray {
    vec3 origin;
    vec3 direction;

    __host__ __device__ ray() : origin(), direction() {}
    __host__ __device__ ray(const vec3& o, const vec3& d) : origin(o), direction(d) {}
    __host__ __device__ vec3 at(float t) const { return origin + t * direction; }
};

enum MaterialType {
    MAT_LAMBERTIAN = 0,
    MAT_METAL = 1,
    MAT_DIELECTRIC = 2,
};

struct Material {
    int type;
    vec3 albedo;
    float fuzz;
    float ir;
};

struct Sphere {
    vec3 center;
    float radius;
    int material_id;
};

struct HitRecord {
    vec3 p;
    vec3 normal;
    float t;
    int material_id;
    bool front_face;
};

struct Camera {
    vec3 origin;
    vec3 lower_left_corner;
    vec3 horizontal;
    vec3 vertical;
    vec3 u;
    vec3 v;
    vec3 w;
    float lens_radius;
};

__device__ inline std::uint32_t rng_next(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__device__ inline float random_float(std::uint32_t& state) {
    return (rng_next(state) & 0x00FFFFFF) / 16777216.0f;
}

__device__ inline float random_float(float min, float max, std::uint32_t& state) {
    return min + (max - min) * random_float(state);
}

__device__ vec3 random_in_unit_sphere(std::uint32_t& state) {
    while (true) {
        vec3 p(
            random_float(-1.0f, 1.0f, state),
            random_float(-1.0f, 1.0f, state),
            random_float(-1.0f, 1.0f, state));
        if (p.length_squared() < 1.0f) return p;
    }
}

__device__ vec3 random_unit_vector(std::uint32_t& state) {
    return unit_vector(random_in_unit_sphere(state));
}

__device__ vec3 random_in_unit_disk(std::uint32_t& state) {
    while (true) {
        vec3 p(
            random_float(-1.0f, 1.0f, state),
            random_float(-1.0f, 1.0f, state),
            0.0f);
        if (p.length_squared() < 1.0f) return p;
    }
}

__device__ inline void set_face_normal(const ray& r, const vec3& outward_normal, HitRecord& rec) {
    rec.front_face = dot(r.direction, outward_normal) < 0.0f;
    rec.normal = rec.front_face ? outward_normal : -outward_normal;
}

__device__ bool hit_world(
    const Sphere* spheres,
    int sphere_count,
    const ray& r,
    float t_min,
    float t_max,
    HitRecord& rec) {
    HitRecord temp;
    bool hit_anything = false;
    float closest = t_max;

    for (int i = 0; i < sphere_count; ++i) {
        const Sphere& s = spheres[i];
        vec3 oc = r.origin - s.center;
        float a = r.direction.length_squared();
        float half_b = dot(oc, r.direction);
        float c = oc.length_squared() - s.radius * s.radius;
        float discriminant = half_b * half_b - a * c;
        if (discriminant < 0.0f) continue;
        float sqrtd = sqrtf(discriminant);

        float root = (-half_b - sqrtd) / a;
        if (root < t_min || root > closest) {
            root = (-half_b + sqrtd) / a;
            if (root < t_min || root > closest) continue;
        }

        temp.t = root;
        temp.p = r.at(root);
        vec3 outward_normal = (temp.p - s.center) / s.radius;
        set_face_normal(r, outward_normal, temp);
        temp.material_id = s.material_id;

        closest = root;
        rec = temp;
        hit_anything = true;
    }

    return hit_anything;
}

__device__ inline float schlick(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

__device__ bool scatter(
    const Material* materials,
    const ray& r_in,
    const HitRecord& rec,
    vec3& attenuation,
    ray& scattered,
    std::uint32_t& rng_state) {
    const Material& mat = materials[rec.material_id];

    if (mat.type == MAT_LAMBERTIAN) {
        vec3 direction = rec.normal + random_unit_vector(rng_state);
        if (direction.near_zero()) direction = rec.normal;
        scattered = ray(rec.p, direction);
        attenuation = mat.albedo;
        return true;
    }

    if (mat.type == MAT_METAL) {
        vec3 reflected = reflect(unit_vector(r_in.direction), rec.normal);
        scattered = ray(rec.p, reflected + mat.fuzz * random_in_unit_sphere(rng_state));
        attenuation = mat.albedo;
        return dot(scattered.direction, rec.normal) > 0.0f;
    }

    attenuation = vec3(1.0f, 1.0f, 1.0f);
    float refraction_ratio = rec.front_face ? (1.0f / mat.ir) : mat.ir;
    vec3 unit_direction = unit_vector(r_in.direction);
    float cos_theta = fminf(dot(-unit_direction, rec.normal), 1.0f);
    float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);
    bool cannot_refract = refraction_ratio * sin_theta > 1.0f;

    vec3 direction;
    if (cannot_refract || schlick(cos_theta, refraction_ratio) > random_float(rng_state)) {
        direction = reflect(unit_direction, rec.normal);
    } else {
        direction = refract(unit_direction, rec.normal, refraction_ratio);
    }

    scattered = ray(rec.p, direction);
    return true;
}

__device__ ray get_camera_ray(const Camera& cam, float s, float t, std::uint32_t& rng_state) {
    vec3 rd = cam.lens_radius * random_in_unit_disk(rng_state);
    vec3 offset = cam.u * rd.x + cam.v * rd.y;
    vec3 dir = cam.lower_left_corner + s * cam.horizontal + t * cam.vertical - cam.origin - offset;
    return ray(cam.origin + offset, dir);
}

__device__ vec3 ray_color(
    const ray& input_ray,
    const Sphere* spheres,
    int sphere_count,
    const Material* materials,
    int max_depth,
    std::uint32_t& rng_state) {
    vec3 throughput(1.0f, 1.0f, 1.0f);
    ray current = input_ray;

    for (int depth = 0; depth < max_depth; ++depth) {
        HitRecord rec;
        if (hit_world(spheres, sphere_count, current, 0.001f, 1e30f, rec)) {
            ray scattered;
            vec3 attenuation;
            if (!scatter(materials, current, rec, attenuation, scattered, rng_state)) {
                return vec3(0.0f, 0.0f, 0.0f);
            }
            throughput = throughput * attenuation;
            current = scattered;
        } else {
            vec3 unit_dir = unit_vector(current.direction);
            float tt = 0.5f * (unit_dir.y + 1.0f);
            vec3 sky = (1.0f - tt) * vec3(1.0f, 1.0f, 1.0f) + tt * vec3(0.5f, 0.7f, 1.0f);
            return throughput * sky;
        }
    }

    return vec3(0.0f, 0.0f, 0.0f);
}

__global__ void render_kernel(
    vec3* framebuffer,
    int width,
    int height,
    int samples_per_pixel,
    int max_depth,
    std::uint64_t seed,
    Camera cam,
    const Sphere* spheres,
    int sphere_count,
    const Material* materials) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    std::uint32_t rng_state = static_cast<std::uint32_t>((seed ^ (idx * 9781ULL) ^ 0xA2B3C4D5ULL) & 0xFFFFFFFFULL);
    if (rng_state == 0) rng_state = 1;

    vec3 pixel(0.0f, 0.0f, 0.0f);
    for (int s = 0; s < samples_per_pixel; ++s) {
        float u = (x + random_float(rng_state)) / (width - 1.0f);
        float v = (y + random_float(rng_state)) / (height - 1.0f);
        ray r = get_camera_ray(cam, u, v, rng_state);
        pixel += ray_color(r, spheres, sphere_count, materials, max_depth, rng_state);
    }

    framebuffer[idx] = pixel / static_cast<float>(samples_per_pixel);
}

Camera make_camera(float aspect_ratio, float aperture) {
    const float pi = 3.1415926535897932385f;
    vec3 lookfrom(13.0f, 2.0f, 3.0f);
    vec3 lookat(0.0f, 0.0f, 0.0f);
    vec3 vup(0.0f, 1.0f, 0.0f);
    float vfov = 20.0f;
    float dist_to_focus = 10.0f;

    float theta = vfov * pi / 180.0f;
    float h = std::tan(theta / 2.0f);
    float viewport_height = 2.0f * h;
    float viewport_width = aspect_ratio * viewport_height;

    Camera cam;
    cam.w = unit_vector(lookfrom - lookat);
    cam.u = unit_vector(cross(vup, cam.w));
    cam.v = cross(cam.w, cam.u);

    cam.origin = lookfrom;
    cam.horizontal = dist_to_focus * viewport_width * cam.u;
    cam.vertical = dist_to_focus * viewport_height * cam.v;
    cam.lower_left_corner = cam.origin - cam.horizontal / 2.0f - cam.vertical / 2.0f - dist_to_focus * cam.w;
    cam.lens_radius = aperture / 2.0f;
    return cam;
}

void build_scene(std::uint64_t seed, std::vector<Sphere>& spheres, std::vector<Material>& materials) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);

    auto randf = [&]() { return dist01(rng); };
    auto rand_range = [&](float min, float max) { return min + (max - min) * randf(); };

    auto add_lambert = [&](const vec3& albedo) {
        materials.push_back(Material{MAT_LAMBERTIAN, albedo, 0.0f, 1.0f});
        return static_cast<int>(materials.size() - 1);
    };
    auto add_metal = [&](const vec3& albedo, float fuzz) {
        materials.push_back(Material{MAT_METAL, albedo, fuzz < 1.0f ? fuzz : 1.0f, 1.0f});
        return static_cast<int>(materials.size() - 1);
    };
    auto add_dielectric = [&](float ir) {
        materials.push_back(Material{MAT_DIELECTRIC, vec3(1.0f, 1.0f, 1.0f), 0.0f, ir});
        return static_cast<int>(materials.size() - 1);
    };

    int ground = add_lambert(vec3(0.5f, 0.5f, 0.5f));
    spheres.push_back(Sphere{vec3(0.0f, -1000.0f, 0.0f), 1000.0f, ground});

    for (int a = -8; a < 8; ++a) {
        for (int b = -8; b < 8; ++b) {
            float choose_mat = randf();
            vec3 center(a + 0.9f * randf(), 0.2f, b + 0.9f * randf());
            vec3 to_main = center - vec3(4.0f, 0.2f, 0.0f);
            if (to_main.length() <= 0.9f) continue;

            int mat_id;
            if (choose_mat < 0.8f) {
                vec3 albedo(randf() * randf(), randf() * randf(), randf() * randf());
                mat_id = add_lambert(albedo);
            } else if (choose_mat < 0.95f) {
                vec3 albedo(rand_range(0.5f, 1.0f), rand_range(0.5f, 1.0f), rand_range(0.5f, 1.0f));
                float fuzz = rand_range(0.0f, 0.5f);
                mat_id = add_metal(albedo, fuzz);
            } else {
                mat_id = add_dielectric(1.5f);
            }
            spheres.push_back(Sphere{center, 0.2f, mat_id});
        }
    }

    int glass = add_dielectric(1.5f);
    int diffuse = add_lambert(vec3(0.4f, 0.2f, 0.1f));
    int metal = add_metal(vec3(0.7f, 0.6f, 0.5f), 0.0f);

    spheres.push_back(Sphere{vec3(0.0f, 1.0f, 0.0f), 1.0f, glass});
    spheres.push_back(Sphere{vec3(-4.0f, 1.0f, 0.0f), 1.0f, diffuse});
    spheres.push_back(Sphere{vec3(4.0f, 1.0f, 0.0f), 1.0f, metal});
}

int main(int argc, char** argv) {
    RenderOptions options;
    if (!parse_args(argc, argv, options)) {
        return 0;
    }

    float aspect_ratio = 3.0f / 2.0f;
    int image_width = options.image_width;
    int image_height = static_cast<int>(image_width / aspect_ratio);

    std::vector<Sphere> host_spheres;
    std::vector<Material> host_materials;
    build_scene(options.seed, host_spheres, host_materials);

    Camera cam = make_camera(aspect_ratio, options.aperture);

    vec3* device_fb = nullptr;
    Sphere* device_spheres = nullptr;
    Material* device_materials = nullptr;

    std::size_t fb_size = static_cast<std::size_t>(image_width) * image_height * sizeof(vec3);
    std::size_t spheres_size = host_spheres.size() * sizeof(Sphere);
    std::size_t materials_size = host_materials.size() * sizeof(Material);

    check_cuda(cudaMalloc(&device_fb, fb_size), "cudaMalloc framebuffer");
    check_cuda(cudaMalloc(&device_spheres, spheres_size), "cudaMalloc spheres");
    check_cuda(cudaMalloc(&device_materials, materials_size), "cudaMalloc materials");

    check_cuda(cudaMemcpy(device_spheres, host_spheres.data(), spheres_size, cudaMemcpyHostToDevice), "cudaMemcpy spheres");
    check_cuda(cudaMemcpy(device_materials, host_materials.data(), materials_size, cudaMemcpyHostToDevice), "cudaMemcpy materials");

    dim3 block(16, 16);
    dim3 grid(
        (image_width + block.x - 1) / block.x,
        (image_height + block.y - 1) / block.y);

    std::cerr << "Launching CUDA kernel: " << image_width << "x" << image_height
              << ", spp=" << options.samples_per_pixel
              << ", depth=" << options.max_depth << "\n";

    render_kernel<<<grid, block>>>(
        device_fb,
        image_width,
        image_height,
        options.samples_per_pixel,
        options.max_depth,
        options.seed,
        cam,
        device_spheres,
        static_cast<int>(host_spheres.size()),
        device_materials);

    check_cuda(cudaGetLastError(), "render kernel launch");
    check_cuda(cudaDeviceSynchronize(), "render kernel sync");

    std::vector<vec3> host_fb(static_cast<std::size_t>(image_width) * image_height);
    check_cuda(cudaMemcpy(host_fb.data(), device_fb, fb_size, cudaMemcpyDeviceToHost), "cudaMemcpy framebuffer");

    std::ofstream out(options.output_path, std::ios::out | std::ios::trunc);
    if (!out) {
        std::cerr << "Failed to open output file: " << options.output_path << "\n";
        return 1;
    }

    out << "P3\n" << image_width << ' ' << image_height << "\n255\n";
    for (int j = image_height - 1; j >= 0; --j) {
        for (int i = 0; i < image_width; ++i) {
            const vec3& pixel = host_fb[static_cast<std::size_t>(j) * image_width + i];
            float r = sqrtf(fmaxf(pixel.x, 0.0f));
            float g = sqrtf(fmaxf(pixel.y, 0.0f));
            float b = sqrtf(fmaxf(pixel.z, 0.0f));

            int ir = static_cast<int>(256.0f * fminf(fmaxf(r, 0.0f), 0.999f));
            int ig = static_cast<int>(256.0f * fminf(fmaxf(g, 0.0f), 0.999f));
            int ib = static_cast<int>(256.0f * fminf(fmaxf(b, 0.0f), 0.999f));
            out << ir << ' ' << ig << ' ' << ib << '\n';
        }
    }

    cudaFree(device_fb);
    cudaFree(device_spheres);
    cudaFree(device_materials);

    std::cerr << "Done. Wrote " << options.output_path << "\n";
    return 0;
}
