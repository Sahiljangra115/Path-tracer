#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Render options and CLI
// -----------------------------------------------------------------------------

struct RenderOptions {
    int image_width = 400;
    int samples_per_pixel = 25;
    int max_depth = 25;
    std::string output_path = "image.ppm";
    std::uint64_t seed = 1337;
    double aperture = 0.0;
};

void print_help(const char* exe) {
    std::cout
        << "Usage: " << exe << " [options]\n\n"
        << "Options:\n"
        << "  --width <int>      Image width (default: 400)\n"
        << "  --samples <int>    Samples per pixel (default: 25)\n"
        << "  --depth <int>      Max ray recursion depth (default: 25)\n"
        << "  --output <path>    Output PPM file path (default: image.ppm)\n"
        << "  --seed <uint64>    RNG seed for deterministic renders (default: 1337)\n"
        << "  --aperture <float> Camera aperture; 0.0 disables depth-of-field blur (default: 0.0)\n"
        << "  --help             Show this help message\n";
}

bool parse_args(int argc, char** argv, RenderOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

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
        }
        if (arg == "--width") {
            const char* value = require_value("--width");
            if (!value) return false;
            opts.image_width = std::atoi(value);
            if (opts.image_width <= 0) {
                std::cerr << "--width must be > 0\n";
                return false;
            }
            continue;
        }
        if (arg == "--samples") {
            const char* value = require_value("--samples");
            if (!value) return false;
            opts.samples_per_pixel = std::atoi(value);
            if (opts.samples_per_pixel <= 0) {
                std::cerr << "--samples must be > 0\n";
                return false;
            }
            continue;
        }
        if (arg == "--depth") {
            const char* value = require_value("--depth");
            if (!value) return false;
            opts.max_depth = std::atoi(value);
            if (opts.max_depth <= 0) {
                std::cerr << "--depth must be > 0\n";
                return false;
            }
            continue;
        }
        if (arg == "--output") {
            const char* value = require_value("--output");
            if (!value) return false;
            opts.output_path = value;
            continue;
        }
        if (arg == "--seed") {
            const char* value = require_value("--seed");
            if (!value) return false;
            opts.seed = static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10));
            continue;
        }
        if (arg == "--aperture") {
            const char* value = require_value("--aperture");
            if (!value) return false;
            opts.aperture = std::strtod(value, nullptr);
            if (opts.aperture < 0.0) {
                std::cerr << "--aperture must be >= 0\n";
                return false;
            }
            continue;
        }

        std::cerr << "Unknown option: " << arg << "\n";
        print_help(argv[0]);
        return false;
    }

    return true;
}

// -----------------------------------------------------------------------------
// Math
// -----------------------------------------------------------------------------

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double pi = 3.1415926535897932385;

inline double degrees_to_radians(double degrees) {
    return degrees * pi / 180.0;
}

inline double clamp(double x, double min, double max) {
    if (x < min) return min;
    if (x > max) return max;
    return x;
}

class vec3 {
public:
    double e[3];

    vec3() : e{0, 0, 0} {}
    vec3(double e0, double e1, double e2) : e{e0, e1, e2} {}

    double x() const { return e[0]; }
    double y() const { return e[1]; }
    double z() const { return e[2]; }

    vec3 operator-() const { return vec3(-e[0], -e[1], -e[2]); }
    double operator[](int i) const { return e[i]; }
    double& operator[](int i) { return e[i]; }

    vec3& operator+=(const vec3& v) {
        e[0] += v.e[0];
        e[1] += v.e[1];
        e[2] += v.e[2];
        return *this;
    }

    vec3& operator*=(double t) {
        e[0] *= t;
        e[1] *= t;
        e[2] *= t;
        return *this;
    }

    vec3& operator/=(double t) {
        return *this *= 1 / t;
    }

    double length() const {
        return std::sqrt(length_squared());
    }

    double length_squared() const {
        return e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    }

    bool near_zero() const {
        const auto s = 1e-8;
        return (std::fabs(e[0]) < s) && (std::fabs(e[1]) < s) && (std::fabs(e[2]) < s);
    }
};

using point3 = vec3;
using color = vec3;

inline std::ostream& operator<<(std::ostream& out, const vec3& v) {
    return out << v.e[0] << ' ' << v.e[1] << ' ' << v.e[2];
}

inline vec3 operator+(const vec3& u, const vec3& v) {
    return vec3(u.e[0] + v.e[0], u.e[1] + v.e[1], u.e[2] + v.e[2]);
}

inline vec3 operator-(const vec3& u, const vec3& v) {
    return vec3(u.e[0] - v.e[0], u.e[1] - v.e[1], u.e[2] - v.e[2]);
}

inline vec3 operator*(const vec3& u, const vec3& v) {
    return vec3(u.e[0] * v.e[0], u.e[1] * v.e[1], u.e[2] * v.e[2]);
}

inline vec3 operator*(double t, const vec3& v) {
    return vec3(t * v.e[0], t * v.e[1], t * v.e[2]);
}

inline vec3 operator*(const vec3& v, double t) {
    return t * v;
}

inline vec3 operator/(vec3 v, double t) {
    return (1 / t) * v;
}

inline double dot(const vec3& u, const vec3& v) {
    return u.e[0] * v.e[0] + u.e[1] * v.e[1] + u.e[2] * v.e[2];
}

inline vec3 cross(const vec3& u, const vec3& v) {
    return vec3(
        u.e[1] * v.e[2] - u.e[2] * v.e[1],
        u.e[2] * v.e[0] - u.e[0] * v.e[2],
        u.e[0] * v.e[1] - u.e[1] * v.e[0]);
}

inline vec3 unit_vector(vec3 v) {
    return v / v.length();
}

inline double random_double(std::mt19937_64& rng) {
    static thread_local std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng);
}

inline double random_double(double min, double max, std::mt19937_64& rng) {
    return min + (max - min) * random_double(rng);
}

inline int random_int(int min, int max, std::mt19937_64& rng) {
    return static_cast<int>(random_double(min, max + 1, rng));
}

vec3 random_vec3(std::mt19937_64& rng) {
    return vec3(random_double(rng), random_double(rng), random_double(rng));
}

vec3 random_vec3(double min, double max, std::mt19937_64& rng) {
    return vec3(
        random_double(min, max, rng),
        random_double(min, max, rng),
        random_double(min, max, rng));
}

vec3 random_in_unit_sphere(std::mt19937_64& rng) {
    while (true) {
        auto p = random_vec3(-1, 1, rng);
        if (p.length_squared() >= 1) continue;
        return p;
    }
}

vec3 random_unit_vector(std::mt19937_64& rng) {
    return unit_vector(random_in_unit_sphere(rng));
}

vec3 random_in_unit_disk(std::mt19937_64& rng) {
    while (true) {
        auto p = vec3(random_double(-1, 1, rng), random_double(-1, 1, rng), 0);
        if (p.length_squared() >= 1) continue;
        return p;
    }
}

vec3 reflect(const vec3& v, const vec3& n) {
    return v - 2 * dot(v, n) * n;
}

vec3 refract(const vec3& uv, const vec3& n, double etai_over_etat) {
    auto cos_theta = std::fmin(dot(-uv, n), 1.0);
    vec3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    vec3 r_out_parallel = -std::sqrt(std::fabs(1.0 - r_out_perp.length_squared())) * n;
    return r_out_perp + r_out_parallel;
}

// -----------------------------------------------------------------------------
// Ray
// -----------------------------------------------------------------------------

class ray {
public:
    point3 orig;
    vec3 dir;

    ray() {}
    ray(const point3& origin, const vec3& direction) : orig(origin), dir(direction) {}

    point3 origin() const { return orig; }
    vec3 direction() const { return dir; }

    point3 at(double t) const {
        return orig + t * dir;
    }
};

// -----------------------------------------------------------------------------
// Hittables
// -----------------------------------------------------------------------------

class material;

struct hit_record {
    point3 p;
    vec3 normal;
    std::shared_ptr<material> mat;
    double t;
    bool front_face;

    inline void set_face_normal(const ray& r, const vec3& outward_normal) {
        front_face = dot(r.direction(), outward_normal) < 0;
        normal = front_face ? outward_normal : -outward_normal;
    }
};

class hittable {
public:
    virtual ~hittable() = default;
    virtual bool hit(const ray& r, double t_min, double t_max, hit_record& rec) const = 0;
};

class sphere : public hittable {
public:
    point3 center;
    double radius;
    std::shared_ptr<material> mat;

    sphere() : center(), radius(0), mat(nullptr) {}
    sphere(point3 cen, double r, std::shared_ptr<material> m) : center(cen), radius(r), mat(std::move(m)) {}

    bool hit(const ray& r, double t_min, double t_max, hit_record& rec) const override {
        vec3 oc = r.origin() - center;
        auto a = r.direction().length_squared();
        auto half_b = dot(oc, r.direction());
        auto c = oc.length_squared() - radius * radius;

        auto discriminant = half_b * half_b - a * c;
        if (discriminant < 0) return false;
        auto sqrtd = std::sqrt(discriminant);

        auto root = (-half_b - sqrtd) / a;
        if (root < t_min || root > t_max) {
            root = (-half_b + sqrtd) / a;
            if (root < t_min || root > t_max)
                return false;
        }

        rec.t = root;
        rec.p = r.at(rec.t);
        vec3 outward_normal = (rec.p - center) / radius;
        rec.set_face_normal(r, outward_normal);
        rec.mat = mat;

        return true;
    }
};

class hittable_list : public hittable {
public:
    std::vector<std::shared_ptr<hittable>> objects;

    hittable_list() {}
    explicit hittable_list(std::shared_ptr<hittable> object) { add(std::move(object)); }

    void clear() { objects.clear(); }
    void add(std::shared_ptr<hittable> object) { objects.push_back(std::move(object)); }

    bool hit(const ray& r, double t_min, double t_max, hit_record& rec) const override {
        hit_record temp_rec;
        bool hit_anything = false;
        auto closest_so_far = t_max;

        for (const auto& object : objects) {
            if (object->hit(r, t_min, closest_so_far, temp_rec)) {
                hit_anything = true;
                closest_so_far = temp_rec.t;
                rec = temp_rec;
            }
        }

        return hit_anything;
    }
};

// -----------------------------------------------------------------------------
// Materials
// -----------------------------------------------------------------------------

class material {
public:
    virtual ~material() = default;
    virtual bool scatter(
        const ray& r_in,
        const hit_record& rec,
        color& attenuation,
        ray& scattered,
        std::mt19937_64& rng) const = 0;
};

class lambertian : public material {
public:
    color albedo;

    explicit lambertian(const color& a) : albedo(a) {}

    bool scatter(
        const ray&,
        const hit_record& rec,
        color& attenuation,
        ray& scattered,
        std::mt19937_64& rng) const override {
        auto scatter_direction = rec.normal + random_unit_vector(rng);

        if (scatter_direction.near_zero())
            scatter_direction = rec.normal;

        scattered = ray(rec.p, scatter_direction);
        attenuation = albedo;
        return true;
    }
};

class metal : public material {
public:
    color albedo;
    double fuzz;

    metal(const color& a, double f) : albedo(a), fuzz(f < 1 ? f : 1) {}

    bool scatter(
        const ray& r_in,
        const hit_record& rec,
        color& attenuation,
        ray& scattered,
        std::mt19937_64& rng) const override {
        vec3 reflected = reflect(unit_vector(r_in.direction()), rec.normal);
        scattered = ray(rec.p, reflected + fuzz * random_in_unit_sphere(rng));
        attenuation = albedo;
        return (dot(scattered.direction(), rec.normal) > 0);
    }
};

class dielectric : public material {
public:
    double ir;

    explicit dielectric(double index_of_refraction) : ir(index_of_refraction) {}

    static double reflectance(double cosine, double ref_idx) {
        auto r0 = (1 - ref_idx) / (1 + ref_idx);
        r0 = r0 * r0;
        return r0 + (1 - r0) * std::pow((1 - cosine), 5);
    }

    bool scatter(
        const ray& r_in,
        const hit_record& rec,
        color& attenuation,
        ray& scattered,
        std::mt19937_64& rng) const override {
        attenuation = color(1.0, 1.0, 1.0);
        double refraction_ratio = rec.front_face ? (1.0 / ir) : ir;

        vec3 unit_direction = unit_vector(r_in.direction());
        double cos_theta = std::fmin(dot(-unit_direction, rec.normal), 1.0);
        double sin_theta = std::sqrt(1.0 - cos_theta * cos_theta);

        bool cannot_refract = refraction_ratio * sin_theta > 1.0;
        vec3 direction;

        if (cannot_refract || reflectance(cos_theta, refraction_ratio) > random_double(rng))
            direction = reflect(unit_direction, rec.normal);
        else
            direction = refract(unit_direction, rec.normal, refraction_ratio);

        scattered = ray(rec.p, direction);
        return true;
    }
};

// -----------------------------------------------------------------------------
// Camera
// -----------------------------------------------------------------------------

class camera {
public:
    point3 origin;
    point3 lower_left_corner;
    vec3 horizontal;
    vec3 vertical;
    vec3 u, v, w;
    double lens_radius;

    camera(
        point3 lookfrom,
        point3 lookat,
        vec3 vup,
        double vfov,
        double aspect_ratio,
        double aperture,
        double focus_dist) {
        auto theta = degrees_to_radians(vfov);
        auto h = std::tan(theta / 2);
        auto viewport_height = 2.0 * h;
        auto viewport_width = aspect_ratio * viewport_height;

        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup, w));
        v = cross(w, u);

        origin = lookfrom;
        horizontal = focus_dist * viewport_width * u;
        vertical = focus_dist * viewport_height * v;
        lower_left_corner = origin - horizontal / 2 - vertical / 2 - focus_dist * w;

        lens_radius = aperture / 2;
    }

    ray get_ray(double s, double t, std::mt19937_64& rng) const {
        vec3 rd = lens_radius * random_in_unit_disk(rng);
        vec3 offset = u * rd.x() + v * rd.y();
        return ray(origin + offset, lower_left_corner + s * horizontal + t * vertical - origin - offset);
    }
};

// -----------------------------------------------------------------------------
// Rendering
// -----------------------------------------------------------------------------

color ray_color(const ray& r, const hittable& world, int depth, std::mt19937_64& rng) {
    if (depth <= 0)
        return color(0, 0, 0);

    hit_record rec;
    if (world.hit(r, 0.001, infinity, rec)) {
        ray scattered;
        color attenuation;
        if (rec.mat->scatter(r, rec, attenuation, scattered, rng))
            return attenuation * ray_color(scattered, world, depth - 1, rng);
        return color(0, 0, 0);
    }

    vec3 unit_direction = unit_vector(r.direction());
    auto t = 0.5 * (unit_direction.y() + 1.0);
    return (1.0 - t) * color(1.0, 1.0, 1.0) + t * color(0.5, 0.7, 1.0);
}

void write_color(std::ostream& out, color pixel_color, int samples_per_pixel) {
    auto r = pixel_color.x();
    auto g = pixel_color.y();
    auto b = pixel_color.z();

    auto scale = 1.0 / samples_per_pixel;
    r = std::sqrt(scale * r);
    g = std::sqrt(scale * g);
    b = std::sqrt(scale * b);

    out << static_cast<int>(256 * clamp(r, 0.0, 0.999)) << ' '
        << static_cast<int>(256 * clamp(g, 0.0, 0.999)) << ' '
        << static_cast<int>(256 * clamp(b, 0.0, 0.999)) << '\n';
}

hittable_list random_scene(std::mt19937_64& rng) {
    hittable_list world;

    auto ground_material = std::make_shared<lambertian>(color(0.5, 0.5, 0.5));
    world.add(std::make_shared<sphere>(point3(0, -1000, 0), 1000, ground_material));

    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            auto choose_mat = random_double(rng);
            point3 center(a + 0.9 * random_double(rng), 0.2, b + 0.9 * random_double(rng));

            if ((center - point3(4, 0.2, 0)).length() > 0.9) {
                std::shared_ptr<material> sphere_material;

                if (choose_mat < 0.8) {
                    auto albedo = random_vec3(rng) * random_vec3(rng);
                    sphere_material = std::make_shared<lambertian>(albedo);
                    world.add(std::make_shared<sphere>(center, 0.2, sphere_material));
                } else if (choose_mat < 0.95) {
                    auto albedo = random_vec3(0.5, 1.0, rng);
                    auto fuzz = random_double(0, 0.5, rng);
                    sphere_material = std::make_shared<metal>(albedo, fuzz);
                    world.add(std::make_shared<sphere>(center, 0.2, sphere_material));
                } else {
                    sphere_material = std::make_shared<dielectric>(1.5);
                    world.add(std::make_shared<sphere>(center, 0.2, sphere_material));
                }
            }
        }
    }

    auto material1 = std::make_shared<dielectric>(1.5);
    world.add(std::make_shared<sphere>(point3(0, 1, 0), 1.0, material1));

    auto material2 = std::make_shared<lambertian>(color(0.4, 0.2, 0.1));
    world.add(std::make_shared<sphere>(point3(-4, 1, 0), 1.0, material2));

    auto material3 = std::make_shared<metal>(color(0.7, 0.6, 0.5), 0.0);
    world.add(std::make_shared<sphere>(point3(4, 1, 0), 1.0, material3));

    return world;
}

int main(int argc, char** argv) {
    RenderOptions options;
    if (!parse_args(argc, argv, options)) {
        return 0;
    }

    const double aspect_ratio = 3.0 / 2.0;
    const int image_width = options.image_width;
    const int image_height = static_cast<int>(image_width / aspect_ratio);

    std::mt19937_64 rng(options.seed);

    auto world = random_scene(rng);

    point3 lookfrom(13, 2, 3);
    point3 lookat(0, 0, 0);
    vec3 vup(0, 1, 0);
    auto dist_to_focus = 10.0;
    auto aperture = options.aperture;

    camera cam(lookfrom, lookat, vup, 20, aspect_ratio, aperture, dist_to_focus);

    std::ofstream out(options.output_path, std::ios::out | std::ios::trunc);
    if (!out) {
        std::cerr << "Failed to open output file: " << options.output_path << "\n";
        return 1;
    }

    out << "P3\n" << image_width << ' ' << image_height << "\n255\n";

    for (int j = image_height - 1; j >= 0; --j) {
        std::cerr << "\rScanlines remaining: " << j << "   " << std::flush;
        for (int i = 0; i < image_width; ++i) {
            color pixel_color(0, 0, 0);
            for (int s = 0; s < options.samples_per_pixel; ++s) {
                auto u = (i + random_double(rng)) / (image_width - 1);
                auto v = (j + random_double(rng)) / (image_height - 1);
                ray r = cam.get_ray(u, v, rng);
                pixel_color += ray_color(r, world, options.max_depth, rng);
            }
            write_color(out, pixel_color, options.samples_per_pixel);
        }
    }

    std::cerr << "\rDone. Wrote " << options.output_path << "\n";
    return 0;
}
