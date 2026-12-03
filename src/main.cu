#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <new>
#include <array>
#include <cstdint>
#include <climits>
#include <filesystem>
#include <chrono>
#include <stdexcept>
#include <type_traits>
#include <charconv>
#include "ray.h"
#include "vec.h"
#include "random.h"
#include "hittable.h"
#include "hittable_list.h"
#include "sphere.h"
#include "bvh_node.h"
#include "material.h"
#include "pdf.h"
#include "camera.h"
#include "cuboid.h"
#include "triangle.h"
#include "constant_medium.h"

#define CUDA_CHECK(call)                                                                    \
    do {                                                                                    \
        cudaError_t err__ = (call);                                                         \
        if (err__ != cudaSuccess) {                                                         \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__                    \
                      << " - " << cudaGetErrorString(err__) << std::endl;                   \
            throw std::runtime_error("CUDA operation failed");                              \
        }                                                                                   \
    } while (0)

struct cuda_resources {
    std::array<void*, 32> buffers{};
    size_t used = 0;
    cudaEvent_t start = nullptr, stop = nullptr;

    void allocate(void** pointer, size_t size) {
        if (used == buffers.size())
            throw std::runtime_error("CUDA resource capacity exceeded");
        CUDA_CHECK(cudaMalloc(pointer, size));
        buffers[used++] = *pointer;
        CUDA_CHECK(cudaMemset(*pointer, 0, size));
    }

    bool release() noexcept {
        bool ok = true;
        auto check = [&](cudaError_t status) {
            if (status != cudaSuccess) {
                std::cerr << "CUDA release failed: " << cudaGetErrorString(status) << '\n';
                ok = false;
            }
        };
        if (stop) {
            check(cudaEventDestroy(stop));
            stop = nullptr;
        }
        if (start) {
            check(cudaEventDestroy(start));
            start = nullptr;
        }
        while (used)
            check(cudaFree(buffers[--used]));
        return ok;
    }

    ~cuda_resources() {
        release();
    }
};

template <class Cleanup> struct scope_cleanup {
    Cleanup function;

    ~scope_cleanup() {
        function();
    }
};
template <class Cleanup> scope_cleanup(Cleanup) -> scope_cleanup<Cleanup>;

// Use the sphere PMF from pdf.h and sample uniformly within the rectangle group.
// Group sampling keeps the key light from dominating smaller fixtures.
constexpr float SPHERE_GROUP_PMF = 0.55f;
constexpr int REGISTERED_RECT_LIGHTS = 5;
static_assert(REGISTERED_RECT_LIGHTS <= MAX_SCENE_LIGHTS);

#define ENABLE_BILATERAL_POSTFILTER 0 // disabled: a screen-space band is not a floor mask

inline float clamp01(float f) {
    return f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
}

inline float tone_map_aces(double x) {
    x = fmin(fmax(x, 0.0), 1.0e6);
    const double highlight = fmax(x - 1.0, 0.0);
    x = fmin(x, 1.0) + 5.0 * highlight / (5.0 + highlight);
    return clamp01((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

class rotate_y : public hittable {
public:
    hittable* obj;
    vec pivot;
    float sin_theta, cos_theta;

    __host__ __device__ rotate_y(hittable* o, vec pivot_, float degrees)
        : obj(o),
          pivot(pivot_) {
        float radians = degrees * 3.14159265359f / 180.0f;
        sin_theta = sinf(radians);
        cos_theta = cosf(radians);
    }

    __host__ __device__ virtual bool hit(
        const ray& r,
        float t_min,
        float t_max,
        hit_record& rec,
        curandState* local_state
    ) const override {
        vec d = r.origin() - pivot;
        vec local_o(
            cos_theta * d.x() - sin_theta * d.z(),
            d.y(),
            sin_theta * d.x() + cos_theta * d.z()
        );
        vec dir = r.direction();
        vec local_d(
            cos_theta * dir.x() - sin_theta * dir.z(),
            dir.y(),
            sin_theta * dir.x() + cos_theta * dir.z()
        );

        ray local_ray(local_o + pivot, local_d, r.sphere_emitter_to_skip());
        if (!obj->hit(local_ray, t_min, t_max, rec, local_state))
            return false;

        vec p = rec.p - pivot;
        vec n = rec.normal;
        vec world_p(
            cos_theta * p.x() + sin_theta * p.z(),
            p.y(),
            -sin_theta * p.x() + cos_theta * p.z()
        );
        vec world_n(
            cos_theta * n.x() + sin_theta * n.z(),
            n.y(),
            -sin_theta * n.x() + cos_theta * n.z()
        );

        rec.p = world_p + pivot;
        rec.normal = world_n;
        rec.exact_plane_axis = -1;
        return true;
    }

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        aabb local_box;
        if (!obj->bounding_box(local_box))
            return false;

        vec mn(1e30f, 1e30f, 1e30f);
        vec mx(-1e30f, -1e30f, -1e30f);

        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                for (int k = 0; k < 2; k++) {
                    float x = i ? local_box.max().x() : local_box.min().x();
                    float y = j ? local_box.max().y() : local_box.min().y();
                    float z = k ? local_box.max().z() : local_box.min().z();

                    vec p = vec(x, y, z) - pivot;
                    vec world_corner = pivot + vec(cos_theta * p.x() + sin_theta * p.z(),
                                                   p.y(),
                                                   -sin_theta * p.x() + cos_theta * p.z());

                    mn =
                        vec(fminf(mn.x(), world_corner.x()),
                            fminf(mn.y(), world_corner.y()),
                            fminf(mn.z(), world_corner.z()));
                    mx =
                        vec(fmaxf(mx.x(), world_corner.x()),
                            fmaxf(mx.y(), world_corner.y()),
                            fmaxf(mx.z(), world_corner.z()));
                }
            }
        }
        output_box = outward_box(mn, mx);
        return true;
    }
};

class rotate_z : public hittable {
public:
    hittable* obj;
    vec pivot;
    float sin_theta, cos_theta;

    __host__ __device__ rotate_z(hittable* o, vec pivot_, float degrees)
        : obj(o),
          pivot(pivot_) {
        float radians = degrees * 3.14159265359f / 180.0f;
        sin_theta = sinf(radians);
        cos_theta = cosf(radians);
    }

    __host__ __device__ virtual bool hit(
        const ray& r,
        float t_min,
        float t_max,
        hit_record& rec,
        curandState* local_state
    ) const override {
        vec d = r.origin() - pivot;
        vec local_o(
            cos_theta * d.x() + sin_theta * d.y(),
            -sin_theta * d.x() + cos_theta * d.y(),
            d.z()
        );
        vec dir = r.direction();
        vec local_d(
            cos_theta * dir.x() + sin_theta * dir.y(),
            -sin_theta * dir.x() + cos_theta * dir.y(),
            dir.z()
        );

        ray local_ray(local_o + pivot, local_d, r.sphere_emitter_to_skip());
        if (!obj->hit(local_ray, t_min, t_max, rec, local_state))
            return false;

        vec p = rec.p - pivot;
        vec n = rec.normal;
        vec world_p(
            cos_theta * p.x() - sin_theta * p.y(),
            sin_theta * p.x() + cos_theta * p.y(),
            p.z()
        );
        vec world_n(
            cos_theta * n.x() - sin_theta * n.y(),
            sin_theta * n.x() + cos_theta * n.y(),
            n.z()
        );

        rec.p = world_p + pivot;
        rec.normal = world_n;
        rec.exact_plane_axis = -1;
        return true;
    }

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        aabb local_box;
        if (!obj->bounding_box(local_box))
            return false;

        vec mn(1e30f, 1e30f, 1e30f);
        vec mx(-1e30f, -1e30f, -1e30f);

        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                for (int k = 0; k < 2; k++) {
                    float x = i ? local_box.max().x() : local_box.min().x();
                    float y = j ? local_box.max().y() : local_box.min().y();
                    float z = k ? local_box.max().z() : local_box.min().z();

                    vec p = vec(x, y, z) - pivot;
                    vec world_corner = pivot + vec(cos_theta * p.x() - sin_theta * p.y(),
                                                   sin_theta * p.x() + cos_theta * p.y(),
                                                   p.z());

                    mn =
                        vec(fminf(mn.x(), world_corner.x()),
                            fminf(mn.y(), world_corner.y()),
                            fminf(mn.z(), world_corner.z()));
                    mx =
                        vec(fmaxf(mx.x(), world_corner.x()),
                            fmaxf(mx.y(), world_corner.y()),
                            fmaxf(mx.z(), world_corner.z()));
                }
            }
        }
        output_box = outward_box(mn, mx);
        return true;
    }
};

// The cells in the softbox's light-control grid are aimed at the nearest
// display. In geometric optics a ray outside the opening strikes the louver.
class louvered_softbox final : public rotate_y {
public:
    __device__ louvered_softbox(
        hittable* source,
        const vec& pivot,
        float yaw,
        const vec& aim,
        material* louver,
        float corner_radius = 0.0f
    )
        : rotate_y(source, pivot, yaw),
          aim_(aim),
          louver_(louver),
          corner_radius_(corner_radius) {
    }

    __host__ __device__ bool hit(
        const ray& incoming,
        float t_min,
        float t_max,
        hit_record& result,
        curandState* state
    ) const override {
        if (!rotate_y::hit(incoming, t_min, t_max, result, state))
            return false;
        constexpr float opening_radius = 0.042f;
        constexpr float cell_depth = 0.34f;
        const vec axis = unit_vector(aim_ - result.p);
        const float axial = dot(unit_vector(-incoming.direction()), axis);
        const float transverse_squared = fmaxf(0.0f, 1.0f - axial * axial);
        if (axial <= 0.0f ||
            cell_depth * cell_depth * transverse_squared >
                opening_radius * opening_radius * axial * axial ||
            outside_aperture(result.p)) {
            result.mat = louver_;
        }
        return true;
    }

private:
    __host__ __device__ bool outside_aperture(const vec& position) const {
        if (corner_radius_ <= 0.0f)
            return false;
        const auto* panel = static_cast<const cuboid*>(obj);
        const vec mid = 0.5f * (panel->min_bounds + panel->max_bounds);
        const vec half = 0.5f * (panel->max_bounds - panel->min_bounds);
        const vec delta = position - pivot;
        const float x = pivot.x() + cos_theta * delta.x() - sin_theta * delta.z();
        const float dx = fmaxf(fabsf(x - mid.x()) - half.x() + corner_radius_, 0.0f);
        const float dy = fmaxf(fabsf(position.y() - mid.y()) - half.y() + corner_radius_, 0.0f);
        return dx * dx + dy * dy > corner_radius_ * corner_radius_;
    }

    vec aim_;
    material* louver_;
    float corner_radius_;
};

// The dichroic film reflects a wavelength-dependent share at either side of
// the interface. The complementary share sees the normal glass interface.
class prism_beamsplitter final : public dielectric {
public:
    __device__ explicit prism_beamsplitter(
        float ior,
        const vec& film_reflectance = vec(0.70f, 0.76f, 0.82f),
        float reflection_probability = 0.79f
    )
        : dielectric(ior),
          film_reflectance_(film_reflectance),
          reflection_probability_(reflection_probability) {
    }

    __device__ bool scatter(
        const ray& incoming,
        const hit_record& hit,
        vec& attenuation,
        ray& outgoing,
        curandState* state
    ) const override {
        if (random_float(state) < reflection_probability_) {
            const vec direction = reflect(unit_vector(incoming.direction()), hit.normal);
            if (!valid_direction(direction))
                return false;
            attenuation = film_reflectance_ / reflection_probability_;
            outgoing = ray(hit.p, direction);
            return true;
        }
        if (!dielectric::scatter(incoming, hit, attenuation, outgoing, state))
            return false;
        attenuation =
            attenuation * ((vec(1, 1, 1) - film_reflectance_) / (1 - reflection_probability_));
        return true;
    }

private:
    vec film_reflectance_;
    float reflection_probability_;
};

// A solid triangular prism made from eight faces. The prism owns its faces.
// The scene owns the material and releases it once in clear_extra_geometry().

class triangular_prism : public hittable {
public:
    triangular_prism(const triangular_prism&) = delete;
    triangular_prism& operator=(const triangular_prism&) = delete;
    triangle* faces[8];
    vec verts[6];

    __host__ __device__ triangular_prism(
        const vec& A,
        const vec& B,
        const vec& C,
        const vec& D,
        const vec& E,
        const vec& F,
        material* mat
    ) {
        verts[0] = A;
        verts[1] = B;
        verts[2] = C;
        verts[3] = D;
        verts[4] = E;
        verts[5] = F;

        for (int i = 0; i < 8; ++i)
            faces[i] = nullptr;

        // Front / back triangular faces.
        faces[0] = new triangle(
            A,
            C,
            B,
            mat
        );
        faces[1] = new triangle(
            D,
            E,
            F,
            mat
        );

        // Three rectangular side walls, each split into two triangles.
        faces[2] = new triangle(
            A,
            E,
            D,
            mat
        );
        faces[3] = new triangle(
            A,
            B,
            E,
            mat
        );

        faces[4] = new triangle(
            B,
            F,
            E,
            mat
        );
        faces[5] = new triangle(
            B,
            C,
            F,
            mat
        );

        faces[6] = new triangle(
            C,
            D,
            F,
            mat
        );
        faces[7] = new triangle(
            C,
            A,
            D,
            mat
        );
    }

    __host__ __device__ virtual ~triangular_prism() {
        for (int i = 0; i < 8; ++i) {
            delete faces[i];
            faces[i] = nullptr;
        }
    }

    __host__ __device__ virtual bool hit(
        const ray& r,
        float t_min,
        float t_max,
        hit_record& rec,
        curandState* local_state
    ) const override {
        bool hit_anything = false;
        float closest_so_far = t_max;
        hit_record temp_rec;

        for (int i = 0; i < 8; ++i) {
            if (faces[i] && faces[i]->hit(r, t_min, closest_so_far, temp_rec, local_state)) {
                hit_anything = true;
                closest_so_far = temp_rec.t;
                rec = temp_rec;
            }
        }

        return hit_anything;
    }

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        vec mn = verts[0];
        vec mx = verts[0];

        for (int i = 1; i < 6; ++i) {
            mn =
                vec(fminf(mn.x(), verts[i].x()),
                    fminf(mn.y(), verts[i].y()),
                    fminf(mn.z(), verts[i].z()));

            mx =
                vec(fmaxf(mx.x(), verts[i].x()),
                    fmaxf(mx.y(), verts[i].y()),
                    fmaxf(mx.z(), verts[i].z()));
        }

        // Tiny padding avoids zero-thickness AABB edge cases.
        const float eps = 1e-4f;
        output_box = aabb(
            vec(mn.x() - eps, mn.y() - eps, mn.z() - eps),
            vec(mx.x() + eps, mx.y() + eps, mx.z() + eps)
        );
        return true;
    }
};

// Direct lighting and multiple importance sampling
// Diffuse and glossy surfaces use one-light next-event estimation (NEE).
// Physical sphere emitters and five room-facing rectangular panels participate in NEE.
// Five sampled-only sphere lights illuminate the scene without intersectable geometry.
// Retain emission at every BSDF-hit emitter. MIS downweights emitters also sampled by NEE.

__device__ inline float positive_luminance(const vec& c) {
    return fmaxf(0.0f, 0.2126f * c.x() + 0.7152f * c.y() + 0.0722f * c.z());
}

__device__ inline vec safely_normalized(const vec& v) {
    return unit_vector(v);
}

__device__ inline float power_heuristic(float a, float b) {
    if (!(a > 0.0f))
        return 0.0f;
    if (!(b > 0.0f))
        return 1.0f;
    if (a > FLT_MAX || b > FLT_MAX)
        return a > FLT_MAX ? (b > FLT_MAX ? .5f : 1.f) : 0.f;
    const float m = fmaxf(a, b);
    const float x = a / m;
    const float y = b / m;
    return (x * x) / (x * x + y * y);
}

__device__ inline float sphere_group_probability(int sphere_count, int rect_count) {
    if (sphere_count == 0)
        return 0.0f;
    if (rect_count == 0)
        return 1.0f;
    return SPHERE_GROUP_PMF;
}

__host__ __device__ inline double lattice_probability(float upper, float lower) {
    constexpr double bins = 4294967296.0;
    return (ceil(double(upper) * bins) - ceil(double(lower) * bins)) / bins;
}

__constant__ float g_sphere_pmf[MAX_SCENE_LIGHTS];
__constant__ float g_rectangle_pmf;
__constant__ unsigned g_sphere_threshold[MAX_SCENE_LIGHTS];
__constant__ unsigned g_sphere_group_threshold;

__device__ inline float sphere_selection_pmf(int index, int sphere_count, int) {
    if (index < 0 || index >= sphere_count)
        return 0;
    return g_sphere_pmf[index];
}

__device__ inline float rect_selection_pmf(int index, int, int rect_count) {
    if (index < 0 || index >= rect_count)
        return 0;
    return g_rectangle_pmf;
}

__device__ inline float continuation_pdf(
    const material* mat,
    const hit_record& rec,
    const vec& view,
    const vec& wi
) {
    return mat->directional_pdf(rec, view, wi);
}

__device__ inline vec offset_origin(const hit_record& rec, const vec& direction) {
    if (rec.mat->is_volumetric())
        return rec.p;
    vec point = rec.p;
    const vec normal = dot(rec.normal, direction) >= 0 ? rec.normal : -rec.normal;
    if (rec.exact_plane_axis >= 0) {
        const int axis = rec.exact_plane_axis;
        point[axis] = nextafterf(point[axis], normal[axis] > 0 ? INFINITY : -INFINITY);
        return point;
    }
    for (int i = 0; i < 3; ++i)
        if (normal[i] != 0) {
            const float toward = normal[i] > 0 ? INFINITY : -INFINITY;
            for (int step = 0; step < 4; ++step)
                point[i] = nextafterf(point[i], toward);
        }
    return point;
}

struct sampled_area_light {
    vec point;
    vec normal;
    vec emission;
    vec sphere_center;
    float sphere_radius = 0;
    float area;
    float selection_pmf;
    bool is_registered_geometry;
    int emitter_id;
    int face_id;
};

__device__ inline bool sample_area_light(
    int sphere_count,
    int rect_count,
    int visible_sphere_count,
    curandState* state,
    sampled_area_light& result
) {
    if (sphere_count < 0 || sphere_count > MAX_SCENE_LIGHTS || rect_count < 0 ||
        rect_count > REGISTERED_RECT_LIGHTS || visible_sphere_count < 0 ||
        visible_sphere_count > sphere_count || sphere_count + rect_count == 0)
        return false;
    const bool choose_sphere =
        sphere_count > 0 && (rect_count <= 0 || curand(state) < g_sphere_group_threshold);

    if (choose_sphere) {
        const unsigned choice = curand(state);
        int chosen = sphere_count - 1;
        for (int k = 0; k < sphere_count - 1; ++k) {
            if (choice < g_sphere_threshold[k]) {
                chosen = k;
                break;
            }
        }
        const float4 cr = g_light_center_radius[chosen];
        const float4 e = g_light_emission[chosen];
        const vec centre(cr.x, cr.y, cr.z);
        const float radius = cr.w;
        if (!(radius > 0.0f))
            return false;
        const vec surface_normal = random_unit_sphere(state);
        result.point = centre + radius * surface_normal;
        result.normal = surface_normal;
        result.sphere_center = centre;
        result.sphere_radius = radius;
        result.area = 4.0f * PI * radius * radius;
        result.emission = vec(e.x, e.y, e.z);
        result.selection_pmf = sphere_selection_pmf(chosen, sphere_count, rect_count);
        result.is_registered_geometry = chosen < visible_sphere_count;
        result.emitter_id = chosen;
        result.face_id = -1;
    } else {
        int chosen = uniform_index(rect_count, state);
        const float4 c = g_rect_light_center[chosen];
        const float4 u = g_rect_light_axis_u[chosen];
        const float4 v = g_rect_light_axis_v[chosen];
        const float4 e = g_rect_light_emission[chosen];
        const vec axis_u(u.x, u.y, u.z);
        const vec axis_v(v.x, v.y, v.z);
        const vec cross_uv = cross(axis_u, axis_v);
        const float cross_len = cross_uv.length();
        if (!(cross_len > 1e-10f))
            return false;
        result.point = vec(c.x, c.y, c.z) + (2.0f * random_float(state) - 1.0f) * axis_u +
                       (2.0f * random_float(state) - 1.0f) * axis_v;
        result.normal = cross_uv / cross_len;
        result.area = 4.0f * cross_len;
        result.emission = vec(e.x, e.y, e.z);
        result.selection_pmf = rect_selection_pmf(chosen, sphere_count, rect_count);
        result.is_registered_geometry = true;
        result.emitter_id = MAX_SCENE_LIGHTS + chosen;
        result.face_id = chosen == 0 ? 2 : 5;
    }
    return (result.area > 0.0f && result.selection_pmf > 0.0f);
}

__device__ inline float endpoint_pdf(
    const vec& from,
    const vec& point,
    const vec& normal,
    float area,
    float pmf,
    bool two_sided
) {
    const vec displacement = point - from;
    const vec wi = unit_vector(displacement);
    if (!valid_direction(wi))
        return 0;
    const float facing = dot(normal, -wi);
    const float cosine = two_sided ? fabsf(facing) : facing;
    if (!(cosine > 0 && area > 0 && pmf > 0))
        return 0;
    const double d2 = double(displacement.x()) * displacement.x() +
                      double(displacement.y()) * displacement.y() +
                      double(displacement.z()) * displacement.z();
    const double pdf = pmf * d2 / (double(area) * cosine);
    return pdf <= FLT_MAX ? float(pdf) : 0;
}

// The plane through P = C + r*n with outward normal n supports the sphere.
// The open segment O--P stays outside when dot(O-C, n) - r is positive.
// Inside origins, tangents and far-side samples fail this test before their
// emitter can be excluded from traversal.
__host__ __device__ inline float sphere_light_segment(
    const vec& from,
    const vec& center,
    float radius,
    const vec& normal,
    float area,
    float pmf,
    vec& toward
) {
    const double nx = normal.x(), ny = normal.y(), nz = normal.z();
    const double length = sqrt(nx * nx + ny * ny + nz * nz);
    if (!(length > 0 && length <= DBL_MAX && radius > 0 && area > 0 && pmf > 0))
        return 0;
    const double x = double(from.x()) - center.x(), y = double(from.y()) - center.y(),
                 z = double(from.z()) - center.z();
    const double facing = fma(x, nx, fma(y, ny, z * nz)) / length - radius;
    if (!(facing > 0))
        return 0;
    const double radial = radius / length;
    const double dx = fma(radial, nx, -x), dy = fma(radial, ny, -y), dz = fma(radial, nz, -z);
    toward = vec(float(dx), float(dy), float(dz));
    const double d2 = dx * dx + dy * dy + dz * dz;
    const double pdf = pmf * d2 * sqrt(d2) / (double(area) * facing);
    return pdf <= FLT_MAX ? float(pdf) : 0;
}

__host__ __device__ inline bool light_segment_visible(
    const hittable& world,
    const ray& segment,
    bool registered,
    int emitter_id,
    int face_id,
    curandState* state
) {
    hit_record blocker;
    if (!world.hit(segment, 0.0f, 1.0f, blocker, state))
        return true;
    // Physical spheres reach this query only after passing the support-plane
    // test above. Every hit on their filtered segment is a distinct blocker.
    return segment.sphere_emitter_to_skip() < 0 && registered && blocker.emitter_id == emitter_id &&
           blocker.face_id == face_id && blocker.front_face && blocker.t >= 1 - 4 * FLT_EPSILON;
}

#if defined(AETHERTRACE_SHADOW_DIAGNOSTICS)
enum sphere_shadow_event {
    sphere_attempted,
    sphere_back_facing,
    sphere_invalid_segment,
    sphere_below_surface,
    sphere_blocked,
    sphere_visible,
    sphere_recovered,
    sphere_event_count
};

__device__ unsigned long long g_sphere_shadow_events[sphere_event_count];
__device__ double g_recovered_direct_luminance;
#endif

__device__ inline float emitter_hit_light_pdf(
    const vec& from,
    const hit_record& hit,
    int sphere_count,
    int rect_count,
    int visible_sphere_count
) {
    if (!hit.front_face || hit.emitter_id < 0 || sphere_count > MAX_SCENE_LIGHTS ||
        rect_count > REGISTERED_RECT_LIGHTS)
        return 0;
    if (hit.emitter_id < visible_sphere_count && hit.emitter_id < sphere_count) {
        const float4 cr = g_light_center_radius[hit.emitter_id];
        vec toward;
        return sphere_light_segment(
            from,
            vec(cr.x, cr.y, cr.z),
            cr.w,
            hit.normal,
            4 * PI * cr.w * cr.w,
            sphere_selection_pmf(hit.emitter_id, sphere_count, rect_count),
            toward
        );
    }
    const int i = hit.emitter_id - MAX_SCENE_LIGHTS;
    if (i < 0 || i >= rect_count || hit.face_id != (i == 0 ? 2 : 5))
        return 0;
    const float4 u = g_rect_light_axis_u[i], v = g_rect_light_axis_v[i];
    const float area = 4 * cross(vec(u.x, u.y, u.z), vec(v.x, v.y, v.z)).length();
    return endpoint_pdf(
        from,
        hit.p,
        hit.normal,
        area,
        rect_selection_pmf(i, sphere_count, rect_count),
        false
    );
}

struct radiance {
    double channel[3]{};
    unsigned long long invalid = 0;
    __host__ __device__ radiance() = default;

    __host__ __device__ explicit radiance(double x)
        : channel{x, x, x} {
    }

    __host__ __device__ bool add(int i, double value) {
        const double next = channel[i] + value;
        if (!(value >= 0 && next <= DBL_MAX)) {
            ++invalid;
            return false;
        }
        channel[i] = next;
        return true;
    }

    __host__ __device__ void merge(const radiance& other) {
        invalid += other.invalid;
        for (int i = 0; i < 3; ++i)
            add(i, other.channel[i]);
    }
};

static_assert(
    std::is_trivially_copyable<radiance>::value && std::is_standard_layout<radiance>::value
);

// A sampled-only sphere contributes once for each visible positive shell crossing.
// Sampling a continuation direction instead of surface area cancels the
// solid-angle Jacobian and pairs the narrow glossy lobe with its own proposal.
__device__ __noinline__ void add_virtual_sphere_radiance(
    int index,
    const vec& origin,
    const vec& direction,
    const hittable& world,
    curandState* state,
    const radiance& weighted_throughput,
    radiance& output
) {
    const float4 center_radius = g_light_center_radius[index];
    const float4 emission = g_light_emission[index];
    const double x = double(origin.x()) - center_radius.x;
    const double y = double(origin.y()) - center_radius.y;
    const double z = double(origin.z()) - center_radius.z;
    const double dx = direction.x(),
                 dy = direction.y(),
                 dz = direction.z();
    const double a = dx * dx + dy * dy + dz * dz;
    const double b = x * dx + y * dy + z * dz;
    const double c = x * x + y * y + z * z - double(center_radius.w) * center_radius.w;
    const double discriminant = b * b - a * c;
    if (!(discriminant > 0))
        return;
    const double root = -b - copysign(sqrt(discriminant), b);
    const double t0 = root / a,
                 t1 = c / root;
    const float near_distance = float(fmin(t0, t1)), far_distance = float(fmax(t0, t1));
    if (!(far_distance > 0 && far_distance <= FLT_MAX))
        return;

    int visible_crossings = 0;
    if (near_distance > 0 &&
        light_segment_visible(world, ray(origin, near_distance * direction), false, -1, -1, state))
        ++visible_crossings;
    if (light_segment_visible(world, ray(origin, far_distance * direction), false, -1, -1, state))
        ++visible_crossings;
    const double inverse_selection = double(visible_crossings) / g_sphere_pmf[index];
    output.add(0, weighted_throughput.channel[0] * emission.x * inverse_selection);
    output.add(1, weighted_throughput.channel[1] * emission.y * inverse_selection);
    output.add(2, weighted_throughput.channel[2] * emission.z * inverse_selection);
}

__device__ radiance estimate_direct_lighting(
    const hit_record& rec,
    const ray& curr_ray,
    hittable** world,
    curandState* state,
    int sphere_count,
    int rect_count,
    int visible_sphere_count,
    bool can_continue,
    int& glossy_fill
) {
    if (rec.mat->is_delta())
        return radiance();
    if (sphere_count + rect_count <= 0)
        return radiance();

    const vec origin = offset_origin(rec, rec.normal);
    sampled_area_light light;
    if (!sample_area_light(sphere_count, rect_count, visible_sphere_count, state, light))
        return radiance();

    if (can_continue && !light.is_registered_geometry && !rec.mat->uses_pdf_sampling() &&
        !rec.mat->is_volumetric()) {
        glossy_fill = light.emitter_id;
        return radiance();
    }
    const bool physical_sphere = light.is_registered_geometry && light.sphere_radius > 0;
    vec toward = light.point - origin;
    float light_pdf;
    if (physical_sphere) {
        light_pdf = sphere_light_segment(
            origin,
            light.sphere_center,
            light.sphere_radius,
            light.normal,
            light.area,
            light.selection_pmf,
            toward
        );
    } else {
        light_pdf = endpoint_pdf(
            origin,
            light.point,
            light.normal,
            light.area,
            light.selection_pmf,
            !light.is_registered_geometry
        );
    }
#if defined(AETHERTRACE_SHADOW_DIAGNOSTICS)
    if (physical_sphere) {
        atomicAdd(&g_sphere_shadow_events[sphere_attempted], 1ULL);
        if (!(light_pdf > 0)) {
            const vec offset = origin - light.sphere_center;
            const double facing = double(offset.x()) * light.normal.x() +
                                  double(offset.y()) * light.normal.y() +
                                  double(offset.z()) * light.normal.z();
            const double length = sqrt(
                double(light.normal.x()) * light.normal.x() +
                double(light.normal.y()) * light.normal.y() +
                double(light.normal.z()) * light.normal.z()
            );
            const auto event = facing <= light.sphere_radius * length ? sphere_back_facing
                                                                      : sphere_invalid_segment;
            atomicAdd(&g_sphere_shadow_events[event], 1ULL);
        }
    }
#endif
    if (!(light_pdf > 0))
        return radiance();
    const vec wi = unit_vector(toward);
    if (!valid_direction(wi))
        return radiance();
    const float cos_surface = rec.mat->is_volumetric() ? 1.0f : fmaxf(0.0f, dot(rec.normal, wi));
    if (!(cos_surface > 0)) {
#if defined(AETHERTRACE_SHADOW_DIAGNOSTICS)
        if (physical_sphere)
            atomicAdd(&g_sphere_shadow_events[sphere_below_surface], 1ULL);
#endif
        return radiance();
    }
    const ray segment(origin, toward, physical_sphere ? light.emitter_id : -1);
    const bool visible = light_segment_visible(
        **world,
        segment,
        light.is_registered_geometry,
        light.emitter_id,
        light.face_id,
        state
    );
#if defined(AETHERTRACE_SHADOW_DIAGNOSTICS)
    bool recovered = false;
    if (physical_sphere) {
        atomicAdd(&g_sphere_shadow_events[visible ? sphere_visible : sphere_blocked], 1ULL);
        // The legacy ray uses a rounded world-space point and never filters a leaf.
        // Use a copy of the random state so optional media cannot alter this path.
        if (visible) {
            curandState legacy_state = *state;
            hit_record legacy;
            const vec old_toward = light.point - origin;
            if (dot(light.normal, -unit_vector(old_toward)) > 0 &&
                (rec.mat->is_volumetric() || dot(rec.normal, unit_vector(old_toward)) > 0) &&
                (*world)->hit(ray(origin, old_toward), 0, 1, legacy, &legacy_state) &&
                legacy.emitter_id == light.emitter_id && legacy.t < 1 - 4 * FLT_EPSILON) {
                recovered = true;
                atomicAdd(&g_sphere_shadow_events[sphere_recovered], 1ULL);
            }
        }
    }
#endif
    if (!visible)
        return radiance();

    const vec view = safely_normalized(-curr_ray.direction());
    const vec brdf = rec.mat->evaluate_brdf(wi, view, rec);
    radiance result;
    if (!finite_vec(brdf)) {
        ++result.invalid;
        return result;
    }

    // Only actual emitter geometry is a possible BSDF-hit competitor.
    const float p_bsdf = light.is_registered_geometry && can_continue
                             ? continuation_pdf(rec.mat, rec, view, wi)
                             : 0.0f;
    const float mis = light.is_registered_geometry ? power_heuristic(light_pdf, p_bsdf) : 1.0f;
    for (int i = 0; i < 3; ++i)
        result.add(i, double(brdf[i]) * light.emission[i] * cos_surface * mis / light_pdf);
#if defined(AETHERTRACE_SHADOW_DIAGNOSTICS)
    if (recovered)
        atomicAdd(
            &g_recovered_direct_luminance,
            0.2126 * result.channel[0] + 0.7152 * result.channel[1] + 0.0722 * result.channel[2]
        );
#endif
    return result;
}

__device__ radiance ray_color(
    const ray& r,
    hittable** world,
    curandState* state,
    int sphere_count,
    int rect_count,
    int visible_sphere_count
) {
    radiance throughput(1);
    radiance accumulated;
    ray current = r;

    bool previous_delta = true; // camera ray and ideal reflection see full emission
    float previous_bsdf_pdf = 0.0f;
    vec previous_origin = r.origin();
    constexpr int max_depth = 24;
    constexpr int rr_start_depth = 4;

    if (!valid_direction(r.direction())) {
        ++accumulated.invalid;
        return accumulated;
    }
    for (int depth = 0; depth < max_depth; ++depth) {
        hit_record rec;
        if (!(*world)->hit(current, nextafterf(0, 1), FLT_MAX, rec, state)) {
            const vec d = safely_normalized(current.direction());
            const float t = 0.5f * (d.y() + 1.0f);
            const vec sky =
                (1.0f - t) * vec(0.105f, 0.112f, 0.122f) + t * vec(0.165f, 0.185f, 0.205f);
            for (int i = 0; i < 3; ++i)
                accumulated.add(i, throughput.channel[i] * sky[i]);
            break;
        }

        if (!rec.mat || !finite_vec(rec.p) || !finite_vec(rec.normal)) {
            ++accumulated.invalid;
            break;
        }
        const vec emission = rec.mat->emitted();
        if (!finite_vec(emission)) {
            ++accumulated.invalid;
            break;
        }
        if (positive_luminance(emission) > 0.0f) {
            float emission_weight = 1.0f;
            if (!previous_delta && previous_bsdf_pdf > 0.0f) {
                const float light_pdf = emitter_hit_light_pdf(
                    previous_origin,
                    rec,
                    sphere_count,
                    rect_count,
                    visible_sphere_count
                );
                if (light_pdf > 0.0f)
                    emission_weight = power_heuristic(previous_bsdf_pdf, light_pdf);
            }
            for (int i = 0; i < 3; ++i)
                accumulated.add(i, throughput.channel[i] * emission[i] * emission_weight);
            break;
        }

        int glossy_fill = -1;
        // Explicit NEE for Lambertian, GGX and (if enabled) isotropic volumes.
        if (!rec.mat->is_delta()) {
            const auto direct = estimate_direct_lighting(
                rec,
                current,
                world,
                state,
                sphere_count,
                rect_count,
                visible_sphere_count,
                depth + 1 < max_depth,
                glossy_fill
            );
            accumulated.invalid += direct.invalid;
            for (int i = 0; i < 3; ++i)
                accumulated.add(i, throughput.channel[i] * direct.channel[i]);
        }
        if (depth + 1 == max_depth)
            break;

        const vec view = safely_normalized(-current.direction());
        vec next_direction(0, 0, 0);
        vec next_weight(1, 1, 1);
        float next_pdf = 0.0f;
        bool next_delta = rec.mat->is_delta();

        if (rec.mat->uses_pdf_sampling()) {
            cosine_pdf cosine_part(rec.normal);
            next_direction = safely_normalized(cosine_part.generate(state));
            next_pdf = cosine_part.value(next_direction);
            const float cosine = fmaxf(dot(rec.normal, next_direction), 0.0f);
            if (!(next_pdf > 0 && cosine > 0.0f))
                break;
            next_weight = rec.mat->evaluate_brdf(next_direction, view, rec) * (cosine / next_pdf);
        } else {
            ray scattered;
            if (!rec.mat->scatter(current, rec, next_weight, scattered, state))
                break;
            next_direction = safely_normalized(scattered.direction());
            if (!valid_direction(next_direction)) {
                ++accumulated.invalid;
                break;
            }
            if (rec.mat->is_volumetric()) {
                next_pdf = 1.0f / (4.0f * PI);
            } else if (!next_delta) {
                next_pdf = continuation_pdf(rec.mat, rec, view, next_direction);
            }
        }
        bool valid = true;
        for (int i = 0; i < 3; ++i) {
            throughput.channel[i] *= next_weight[i];
            valid = valid && throughput.channel[i] >= 0 && throughput.channel[i] <= DBL_MAX;
        }
        if (!valid) {
            ++accumulated.invalid;
            break;
        }

        previous_delta = next_delta;
        previous_bsdf_pdf = next_pdf;
        previous_origin = offset_origin(rec, next_direction);
        if (glossy_fill >= 0)
            add_virtual_sphere_radiance(
                glossy_fill,
                previous_origin,
                next_direction,
                **world,
                state,
                throughput,
                accumulated
            );
        current = ray(previous_origin, next_direction);

        if (depth >= rr_start_depth) {
            const float survive = float(fmin(
                .95,
                fmax(
                    .05,
                    fmax(throughput.channel[0], fmax(throughput.channel[1], throughput.channel[2]))
                )
            ));
            if (random_float(state) > survive)
                break;
            bool finite = true;
            for (double& channel : throughput.channel) {
                channel /= survive;
                finite = finite && channel <= DBL_MAX;
            }
            if (!finite) {
                ++accumulated.invalid;
                break;
            }
        }
    }
    return accumulated;
}

#include "progressive_checkpoint.h"

__global__ void checkpoint_random_words(
    curandState* state,
    progressive::RandomWords* words,
    int count,
    bool restore
) {
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count)
        return;
    if (restore) {
        curandState restored{};
        restored.d = words[index].d;
        for (int i = 0; i < 5; ++i)
            restored.v[i] = words[index].v[i];
        state[index] = restored;
    } else {
        words[index].d = state[index].d;
        for (int i = 0; i < 5; ++i)
            words[index].v[i] = state[index].v[i];
    }
}

__global__ void init_random_states(
    curandState* states,
    int max_x,
    int max_y,
    radiance* fb,
    uint64_t seed,
    int full_width,
    int x0,
    int y0
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int j = blockDim.y * blockIdx.y + threadIdx.y;

    if ((i >= max_x) || (j >= max_y))
        return;
    int pixel_idx = j * max_x + i;

    new (fb + pixel_idx) radiance();
    new (states + pixel_idx) curandState;
    curand_init(
        seed,                                     // seed
        uint64_t(j + y0) * full_width + (i + x0), // global pixel sequence
        0,                                        // offset
        &states[pixel_idx]
    );
}

__global__ void render_kernel(
    radiance* fb,
    int max_x,
    int max_y,
    camera cam,
    hittable** world,
    curandState* states,
    int light_count,
    int rectangle_light_count,
    int visible_sphere_light_count,
    int samples_this_batch,
    int full_width,
    int full_height,
    int x0,
    int y0,
    bool sequential_accumulation
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int j = blockDim.y * blockIdx.y + threadIdx.y;

    if ((i >= max_x) || (j >= max_y))
        return;

    int pixel_idx = j * max_x + i;

    curandState local_state = states[pixel_idx];

    radiance color_sum;
    if (sequential_accumulation)
        color_sum = fb[pixel_idx];

    for (int s = 0; s < samples_this_batch; ++s) {
        // Jitter inside the pixel for antialiasing.
        float u = (float(i + x0) + curand_uniform(&local_state)) / float(full_width);

        float v = (float(j + y0) + curand_uniform(&local_state)) / float(full_height);

        ray r = cam.get_ray(u, v, &local_state);

        color_sum.merge(ray_color(
            r,
            world,
            &local_state,
            light_count,
            rectangle_light_count,
            visible_sphere_light_count
        ));
    }

    if (sequential_accumulation)
        fb[pixel_idx] = color_sum;
    else
        fb[pixel_idx].merge(color_sum);
    states[pixel_idx] = local_state;
}

enum MaterialType { MAT_LAMBERTIAN, MAT_METAL, MAT_DIELECTRIC, MAT_LIGHT };

struct sphereDesc {
    vec centre;
    float radius;
    MaterialType mat_type;
    vec albedo;  // used by lambertian, metal, light emission
    float param; // roughness for metal, ir for dielectric
    int emitter_id = -1;
};

static_assert(
    std::is_trivially_copyable<sphereDesc>::value && std::is_standard_layout<sphereDesc>::value
);

__global__ void initialize_scene_storage(
    sphereDesc* descriptors,
    int descriptor_count,
    bvh_slot* sphere_pool,
    int sphere_capacity,
    bvh_slot* extra_pool,
    int extra_capacity,
    bvh_slot* final_pool,
    int final_capacity
) {
    if (threadIdx.x || blockIdx.x)
        return;
    for (int i = 0; i < descriptor_count; ++i)
        new (descriptors + i) sphereDesc;
    for (int i = 0; i < sphere_capacity; ++i)
        new (sphere_pool + i) bvh_slot;
    for (int i = 0; i < extra_capacity; ++i)
        new (extra_pool + i) bvh_slot;
    for (int i = 0; i < final_capacity; ++i)
        new (final_pool + i) bvh_slot;
}

__global__ void create_world(
    hittable** list,
    hittable** world,
    material** materials,
    sphereDesc* desc,
    int count,
    bvh_slot* node_pool,
    int* scene_status,
    int* node_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    if (count <= 0 || count > (INT_MAX - 1) / 2) {
        *scene_status = 102;
        return;
    }
    for (int i = 0; i < count; i++) {
        material* m = nullptr;
        switch (desc[i].mat_type) {
        case MAT_LAMBERTIAN:
            m = new lambertian(desc[i].albedo);
            break;

        case MAT_METAL:
            m = new metal(desc[i].albedo, desc[i].param);
            break;

        case MAT_DIELECTRIC:
            m = new dielectric(desc[i].param);
            break;
        case MAT_LIGHT:
            m = new emit_light(desc[i].albedo);
            break;
        }
        materials[i] = m;
        sphere* object = m ? new sphere(
            desc[i].centre,
            desc[i].radius,
            m
        ) : nullptr;
        if (object)
            object->emitter_id = desc[i].emitter_id;
        list[i] = object;
        if (!materials[i] || !list[i]) {
            *scene_status = 101; // device heap allocation failure
            return;
        }
    }

    if (count == 1) {
        *world = list[0];
        return;
    }

    // Build a BVH over the sphere objects to avoid a linear intersection scan per ray.

    curandState local_state;
    curand_init(1984ULL, 0, 0, &local_state);

    int pool_index = 0;
    auto* root = build_bvh(list, 0, count, &local_state, node_pool, 2 * count - 1, pool_index);
    if (!root) {
        destroy_bvh(node_pool, pool_index);
        *scene_status = 103;
        return;
    }
    *node_count = pool_index;
    *world = root;
}

__global__ void clear_world(
    hittable** list,
    material** materials,
    int count,
    bvh_slot* pool,
    const int* node_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    destroy_bvh(pool, *node_count);

    for (int i = 0; i < count; i++) {
        delete list[i];
        delete materials[i];
    }
    // Scene owners and placement-constructed nodes have separate lifetimes.
}

// Atrium geometry
// The scene uses explicit cuboid and triangle assemblies. Spheres are placed individually.
// Volumetrics are optional and disabled by default.

#define NUM_EXTRA_CUBOIDS 74
#define NUM_EXTRA_TRIANGLE_FACES 12
#define NUM_EXTRA_TRIANGULAR_PRISMS 3
#define NUM_EXTRA_SOLIDS (NUM_EXTRA_CUBOIDS + NUM_EXTRA_TRIANGLE_FACES + NUM_EXTRA_TRIANGULAR_PRISMS)

__global__ void create_extra_geometry(
    hittable** sphere_world,
    hittable** extra_world,
    hittable** cuboid_boundaries,
    material** extra_materials,
    hittable** final_shapes,
    hittable** extra_top_list,
    bvh_slot* extra_bvh_pool,
    int* scene_status,
    int* node_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    int m = 0;
    int c = 0;

    // Room shell
    // Reflective floor.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.164f, 0.174f, 0.193f), 0.125f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-10.0f, 0.0f, -20.0f),
        vec(10.0f, 0.22f, 2.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Dark concrete ceiling.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.125f, 0.135f, 0.15f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-10.0f, 7.70f, -20.0f),
        vec(10.0f, 8.0f, 2.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Back wall.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.17f, 0.18f, 0.20f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-10.0f, 0.0f, -20.0f),
        vec(10.0f, 7.7f, -19.55f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Left wall.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.125f, 0.135f, 0.15f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-10.0f, 0.0f, -20.0f),
        vec(-9.55f, 7.7f, 2.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Right wall.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.082f, 0.095f, 0.119f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(9.55f, 0.0f, -20.0f),
        vec(10.0f, 7.7f, 2.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Structural pillars and beams
    // Four dark metal structural pillars.
    const vec pillar_centres[4] = {
        vec(-7.8f, 3.7f, -15.8f),
        vec(7.8f, 3.7f, -15.8f),
        vec(-7.8f, 3.7f, -4.2f),
        vec(7.8f, 3.7f, -4.2f)
    };
    for (int i = 0; i < 4; ++i) {
        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(
            i < 2    ? vec(0.13f, 0.145f, 0.17f)
            : i == 2 ? vec(0.057f, 0.052f, 0.046f)
                     : vec(0.085f, 0.093f, 0.105f),
            i < 2    ? 0.30f
            : i == 2 ? 0.59f
                     : 0.47f
        );
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        vec p = pillar_centres[i];
        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(p.x() - 0.34f, 0.0f, p.z() - 0.34f),
            vec(p.x() + 0.34f, 7.45f, p.z() + 0.34f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Overhead cross-beams
    const float beam_z[3] = {-4.5f, -10.0f, -15.5f};
    for (int i = 0; i < 3; ++i) {
        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(vec(0.16f, 0.18f, 0.22f), 0.20f);
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(-8.9f, 6.85f, beam_z[i] - 0.22f),
            vec(8.9f, 7.25f, beam_z[i] + 0.22f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Raised side platforms
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.29f, 0.31f, 0.34f), 0.38f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-9.0f, 2.35f, -13.0f),
        vec(-5.3f, 2.65f, -7.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // The full display has a continuous slate-colored ledge.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.25f, 0.28f, 0.32f), 0.38f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(5.68f, 2.10f, -8.75f),
        vec(9.50f, 2.40f, -7.25f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Five-step staircase.
    const float step_y0[5] = {0.22f, 0.55f, 0.88f, 1.21f, 1.54f};
    const float step_z0[5] = {-4.8f, -5.8f, -6.8f, -7.8f, -8.8f};
    for (int i = 0; i < 5; ++i) {
        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new lambertian(vec(0.36f, 0.37f, 0.39f));
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(-8.0f, step_y0[i], step_z0[i]),
            vec(-4.7f, step_y0[i] + 0.30f, step_z0[i] + 1.10f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Stair rails and supports
    // Four handrail posts, two rails, and two platform supports.
    const float rail_x[2] = {-7.86f, -4.86f};
    const float rail_z[2] = {-5.25f, -7.55f};
    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < 2; ++i) {
            if (m >= NUM_EXTRA_SOLIDS) {
                *scene_status = 201;
                return;
            }
            extra_materials[m] = new metal(vec(0.40f, 0.39f, 0.38f), 0.25f);
            if (!extra_materials[m]) {
                *scene_status = 202;
                return;
            }

            float x = rail_x[side];
            float z = rail_z[i];
            if (c >= NUM_EXTRA_CUBOIDS) {
                *scene_status = 201;
                return;
            }
            cuboid_boundaries[c] = new cuboid(
                vec(x - 0.09f, 0.65f, z - 0.09f),
                vec(x + 0.09f, 2.65f, z + 0.09f),
                extra_materials[m]
            );
            if (!cuboid_boundaries[c]) {
                *scene_status = 203;
                return;
            }
            final_shapes[m] = cuboid_boundaries[c];
            ++m;
            ++c;
        }

        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(vec(0.29f, 0.28f, 0.27f), 0.37f);
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        float x = rail_x[side];
        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(x - 0.09f, 2.55f, -8.90f),
            vec(x + 0.09f, 2.74f, -4.75f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // The right post seats against the underside of the display shelf.
    const float support_x[2] = {-7.2f, 9.26f};
    for (int i = 0; i < 2; ++i) {
        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(
            i == 0 ? vec(0.16f, 0.18f, 0.22f) : vec(0.10f, 0.11f, 0.13f),
            i == 0 ? 0.22f : 0.38f
        );
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        const float x = support_x[i];
        const float half_width = i == 0 ? 0.18f : 0.10f;
        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(x - half_width, 0.0f, i == 0 ? -8.20f : -8.70f),
            vec(x + half_width, i == 0 ? 2.48f : 2.10f, i == 0 ? -7.55f : -8.40f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Wall panels and shelves
    // Back wall shelves.
    for (int i = 0; i < 2; ++i) {
        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(vec(0.30f, 0.32f, 0.36f), 0.16f);
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        float y = 2.25f + 2.25f * i;
        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(-7.0f, y, -19.25f),
            vec(7.0f, y + 0.18f, -18.75f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Side-wall architectural panels.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.11f, 0.13f, 0.16f), 0.18f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-9.25f, 1.5f, -15.8f),
        vec(-9.0f, 5.8f, -11.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.11f, 0.13f, 0.16f), 0.18f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(9.0f, 1.5f, -15.8f),
        vec(9.25f, 5.8f, -11.0f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Ceiling inset frames.
    for (int side = -1; side <= 1; side += 2) {
        if (m >= NUM_EXTRA_SOLIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(
            side < 0 ? vec(0.085f, 0.090f, 0.102f) : vec(0.16f, 0.18f, 0.21f),
            side < 0 ? 0.42f : 0.25f
        );
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        float x0 = (side < 0) ? -8.0f : 2.2f;
        float x1 = (side < 0) ? -2.2f : 8.0f;
        if (c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        cuboid_boundaries[c] = new cuboid(
            vec(x0, 7.45f, -12.5f),
            vec(x1, 7.62f, -5.0f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Central display platform and frame
    // Central raised platform for the chrome orb / glass prism.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.18f, 0.20f, 0.24f), 0.20f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-4.8f, 0.22f, -10.1f),
        vec(4.8f, 0.52f, -6.1f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.48f, 0.50f, 0.55f), 0.11f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-4.3f, 0.52f, -9.7f),
        vec(4.3f, 0.68f, -6.5f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // A rigid frame around the central reflective orb.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.76f, 0.80f, 0.86f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-2.18f, 0.68f, -9.35f),
        vec(-1.84f, 3.88f, -8.92f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.76f, 0.80f, 0.86f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(1.84f, 0.68f, -9.35f),
        vec(2.18f, 3.88f, -8.92f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.76f, 0.80f, 0.86f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-2.18f, 3.58f, -9.35f),
        vec(2.18f, 3.91f, -8.92f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.47f, 0.50f, 0.55f), 0.13f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-2.30f, 0.34f, -9.55f),
        vec(2.30f, 0.61f, -9.08f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Metal sculpture and machinery
    // Mirrored deck braces. Their front tips seat in the back of the
    // main rail. The shallow yaw keeps both braces inside the display opening
    // between the glass solids, with their feet on the upper platform.
    for (int side = 0; side < 2; ++side) {
        const float sign = side == 0 ? 1.0f : -1.0f;
        const float x = sign * 2.45f;
        if (m >= NUM_EXTRA_SOLIDS || c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(vec(0.52f, 0.55f, 0.60f), 0.13f);
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        cuboid_boundaries[c] = new cuboid(
            vec(x - 0.16f, 0.68f, -8.86f),
            vec(x + 0.16f, 0.76f, -6.44f),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = new rotate_y(
            cuboid_boundaries[c],
            vec(x, 0.72f, -7.65f),
            -14.0f * sign
        );
        if (!final_shapes[m]) {
            *scene_status = 202;
            return;
        }

        ++m;
        ++c;
    }

    // The main rail spans the lower tier's front rim. Its front face
    // clears the deck lip while the back still receives both brace tips.
    if (m >= NUM_EXTRA_SOLIDS || c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.46f, 0.58f, 0.77f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    cuboid_boundaries[c] = new cuboid(
        vec(-2.55f, 0.41f, -6.50f),
        vec(4.50f, 0.79f, -6.06f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // The low return wraps around the deck edge. Its rear end bears on
    // the exposed lower tier and a steel foot supports the outer joint.
    const vec main_joint(4.35f, 0.0f, -6.38f);
    const vec return_joint(6.40f, 0.0f, -6.90f);
    const vec return_tip(4.56f, 0.0f, -9.28f);
    const vec rail_ends[2][2] = {{main_joint, return_joint}, {return_joint, return_tip}};
    const float rail_bottom[2] = {0.46f, 0.52f};
    const float rail_top[2] = {0.56f, 0.66f};
    const float rail_half_width[2] = {0.082f, 0.094f};
    for (int rail_i = 0; rail_i < 2; ++rail_i) {
        const vec p0 = rail_ends[rail_i][0], p1 = rail_ends[rail_i][1];
        const float dx = p1.x() - p0.x(), dz = p1.z() - p0.z();
        const float half_length = 0.5f * sqrtf(dx * dx + dz * dz);
        const float yaw = -atan2f(dz, dx) * 180.0f / PI;
        const vec center((p0.x() + p1.x()) * 0.5f, 0.0f, (p0.z() + p1.z()) * 0.5f);
        if (m >= NUM_EXTRA_SOLIDS || c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] =
            new lambertian(rail_i == 0 ? vec(0.39f, 0.49f, 0.66f) : vec(0.38f, 0.51f, 0.72f));
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        cuboid_boundaries[c] = new cuboid(
            vec(center.x() - half_length, rail_bottom[rail_i], center.z() - rail_half_width[rail_i]
            ),
            vec(center.x() + half_length, rail_top[rail_i], center.z() + rail_half_width[rail_i]),
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = new rotate_y(
            cuboid_boundaries[c],
            center,
            yaw
        );
        if (!final_shapes[m]) {
            *scene_status = 202;
            return;
        }

        ++m;
        ++c;
    }

    // A shallow bracket joins the shelf and supports the pale bulb
    // at its tangent point on the y=2.40 shelf plane.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.38f, 0.42f, 0.48f), 0.16f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(5.49f, 2.35f, -8.59f),
        vec(5.68f, 2.40f, -8.41f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // A recessed shielding panel blocks steep floor-to-cyan-strip paths.
    // The service ledge, plinth, and uprights form the visible enclosure in front.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.125f, 0.137f, 0.160f), 0.46f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(5.08f, 0.22f, -13.25f),
        vec(9.55f, 2.14f, -11.18f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.20f, 0.22f, 0.26f), 0.12f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(6.15f, 2.14f, -12.90f),
        vec(6.65f, 3.95f, -12.35f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.58f, 0.18f, 0.08f), 0.14f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(5.70f, 3.75f, -12.65f),
        vec(9.25f, 4.15f, -11.15f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.06f, 0.34f, 0.52f), 0.13f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(8.45f, 2.14f, -12.50f),
        vec(9.00f, 3.8f, -11.95f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.14f, 0.16f, 0.19f), 0.15f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(6.90f, 2.14f, -11.25f),
        vec(7.45f, 3.7f, -10.75f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.25f, 0.28f, 0.32f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(5.30f, 1.37f, -11.74f),
        vec(9.40f, 1.58f, -10.52f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.30f, 0.32f, 0.36f), 0.12f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-7.1f, 0.55f, -16.9f),
        vec(-4.4f, 1.35f, -15.3f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Diffuse props near the practical lights
    // Diffuse surfaces show the warm stair lighting and the cool right-side lighting.
    // Left / staircase zone: three small matte equipment boxes.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.50f, 0.52f, 0.56f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-8.85f, 0.30f, -4.15f),
        vec(-8.05f, 0.92f, -3.45f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.46f, 0.49f, 0.53f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-8.75f, 0.55f, -10.25f),
        vec(-7.95f, 1.18f, -9.35f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.52f, 0.54f, 0.58f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-5.05f, 2.72f, -12.55f),
        vec(-4.20f, 3.38f, -11.70f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    struct CasePart {
        vec lo, hi, color;
        float roughness;
    };

    const CasePart front_case[] = {
        {vec(5.08f, 0.22f, -11.74f), vec(9.52f, 0.48f, -10.50f), vec(0.20f, 0.22f, 0.25f), 0.38f},
        {vec(5.08f, 1.94f, -11.74f), vec(9.52f, 2.14f, -10.70f), vec(0.28f, 0.30f, 0.34f), 0.36f},
        {vec(5.27f, 0.48f, -10.87f), vec(5.49f, 1.94f, -10.64f), vec(0.17f, 0.18f, 0.20f), 0.33f},
        {vec(9.16f, 0.48f, -10.87f), vec(9.38f, 1.94f, -10.64f), vec(0.17f, 0.18f, 0.20f), 0.33f},
        {vec(7.30f, 0.48f, -11.30f), vec(7.48f, 1.37f, -10.89f), vec(0.085f, 0.095f, 0.11f), 0.43f}
    };
    for (const auto& part : front_case) {
        if (m >= NUM_EXTRA_SOLIDS || c >= NUM_EXTRA_CUBOIDS) {
            *scene_status = 201;
            return;
        }
        extra_materials[m] = new metal(part.color, part.roughness);
        if (!extra_materials[m]) {
            *scene_status = 202;
            return;
        }

        cuboid_boundaries[c] = new cuboid(
            part.lo,
            part.hi,
            extra_materials[m]
        );
        if (!cuboid_boundaries[c]) {
            *scene_status = 203;
            return;
        }
        final_shapes[m] = cuboid_boundaries[c];
        ++m;
        ++c;
    }

    // Two matte architectural wall panels on the left.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.30f, 0.32f, 0.35f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-9.25f, 1.25f, -7.10f),
        vec(-9.02f, 2.95f, -5.45f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.34f, 0.36f, 0.39f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-9.25f, 3.50f, -11.15f),
        vec(-9.02f, 5.30f, -9.20f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // One small matte platform-side object.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.55f, 0.57f, 0.61f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-8.15f, 2.68f, -14.15f),
        vec(-7.15f, 3.45f, -13.20f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Recessed foot under the shared rail joint.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.075f, 0.085f, 0.10f), 0.40f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    material* const charcoal_finish = extra_materials[m];
    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(6.28f, 0.22f, -6.99f),
        vec(6.47f, 0.46f, -6.80f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // The off-camera softbox and its light-control grid serve the near display.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new emit_light(vec(2.37f, 2.63f, 3.18f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(4.0442f, 0.22f, -0.555f),
        vec(10.4158f, 6.88f, -0.495f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = new louvered_softbox(
        cuboid_boundaries[c],
        vec(7.23f, 0.0f, -0.525f),
        44.3f,
        vec(6.02f, 0.80f, -4.90f),
        charcoal_finish,
        1.55f
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.54f, 0.56f, 0.60f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(4.35f, 0.75f, -13.55f),
        vec(5.55f, 1.45f, -13.25f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Two small matte vertical architectural modules on the right wall.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.25f, 0.27f, 0.30f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(8.95f, 1.40f, -6.45f),
        vec(9.22f, 3.30f, -5.45f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.31f, 0.33f, 0.36f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(8.95f, 3.65f, -10.35f),
        vec(9.22f, 5.60f, -9.05f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Five visible emissive architectural lights; each room-facing
    // rectangle is registered for direct-light sampling and MIS.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new emit_light(vec(6.6f, 5.5f, 4.65f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-2.85f, 7.30f, -9.60f),
        vec(2.85f, 7.48f, -6.50f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    if (cuboid_boundaries[c])
        static_cast<cuboid*>(cuboid_boundaries[c])->emitter_id = MAX_SCENE_LIGHTS + 0;
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new emit_light(vec(7.0f, 0.22f, 0.10f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-7.2f, 5.35f, -19.05f),
        vec(-2.4f, 5.55f, -18.86f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    if (cuboid_boundaries[c])
        static_cast<cuboid*>(cuboid_boundaries[c])->emitter_id = MAX_SCENE_LIGHTS + 1;
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new emit_light(vec(0.21f, 1.31f, 3.35f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(2.4f, 5.29f, -19.05f),
        vec(7.2f, 5.61f, -18.86f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    if (cuboid_boundaries[c])
        static_cast<cuboid*>(cuboid_boundaries[c])->emitter_id = MAX_SCENE_LIGHTS + 2;
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new emit_light(vec(7.6f, 4.5f, 0.52f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(-8.9f, 3.3f, -19.1f),
        vec(-8.72f, 5.8f, -18.85f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    if (cuboid_boundaries[c])
        static_cast<cuboid*>(cuboid_boundaries[c])->emitter_id = MAX_SCENE_LIGHTS + 3;
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new emit_light(vec(0.18f, 2.4f, 7.0f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(8.72f, 3.3f, -19.1f),
        vec(8.9f, 5.8f, -18.85f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    if (cuboid_boundaries[c])
        static_cast<cuboid*>(cuboid_boundaries[c])->emitter_id = MAX_SCENE_LIGHTS + 4;
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Ceiling mount keeps the overhead key light visibly attached to the room.
    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.16f, 0.18f, 0.22f), 0.20f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    if (c >= NUM_EXTRA_CUBOIDS) {
        *scene_status = 201;
        return;
    }
    cuboid_boundaries[c] = new cuboid(
        vec(0.72f, 7.20f, -8.95f),
        vec(0.98f, 7.70f, -8.55f),
        extra_materials[m]
    );
    if (!cuboid_boundaries[c]) {
        *scene_status = 203;
        return;
    }
    final_shapes[m] = cuboid_boundaries[c];
    ++m;
    ++c;

    // Glass prism and tetrahedral crystal
    // The closed glass prism clears the stairs and brace. The three
    // camera-facing triangles share the partially reflective coating.
    const vec A(-4.58f, 0.68f, -9.06f);
    const vec B(-3.15f, 0.68f, -9.06f);
    const vec C(-4.15f, 3.62f, -9.06f);
    const vec D(-4.58f, 0.68f, -7.38f);
    const vec E(-3.15f, 0.68f, -7.38f);
    const vec F(-4.15f, 3.62f, -7.38f);

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.50f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        A,
        C,
        B,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.54f, 0.64f, 0.77f), 0.34f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        D,
        E,
        F,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.50f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        A,
        E,
        D,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.50f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        A,
        B,
        E,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new prism_beamsplitter(
        1.50f,
        vec(0.49f, 0.55f, 0.62f),
        0.57f
    );
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        B,
        F,
        E,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new prism_beamsplitter(
        1.50f,
        vec(0.49f, 0.55f, 0.62f),
        0.57f
    );
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        B,
        C,
        F,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.50f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        C,
        D,
        F,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.50f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        C,
        A,
        D,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    // Four dielectric triangles form the tetrahedral crystal.
    const vec T(4.20f, 3.68f, -8.85f);
    const vec L(2.90f, 1.08f, -7.42f);
    const vec R(5.50f, 1.08f, -7.42f);
    const vec Q(4.20f, 0.68f, -10.10f);

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    // A lightly coated entrance face distinguishes the front plane while retaining refraction.
    extra_materials[m] = new prism_beamsplitter(
        1.47f,
        vec(0.085f, 0.092f, 0.103f),
        0.10f
    );
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        T,
        L,
        R,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.47f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        T,
        R,
        Q,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.47f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        T,
        Q,
        L,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new dielectric(1.47f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangle(
        L,
        Q,
        R,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    // Three solid triangular prisms
    // Stagger three upright prisms along the shelf. Their front faces
    // leave a strip of shelf in front for the mounted practicals.
    // Left prism
    const vec P0(5.74f, 2.40f, -8.53f);
    const vec P1(6.74f, 2.40f, -8.53f);
    const vec P2(6.24f, 4.29f, -8.53f);
    const vec P3(5.74f, 2.40f, -8.18f);
    const vec P4(6.74f, 2.40f, -8.18f);
    const vec P5(6.24f, 4.29f, -8.18f);

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new lambertian(vec(0.88f, 0.87f, 0.84f));
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangular_prism(
        P0,
        P1,
        P2,
        P3,
        P4,
        P5,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    // Center prism
    const vec M0(6.91f, 2.40f, -8.52f);
    const vec M1(7.93f, 2.40f, -8.52f);
    const vec M2(7.42f, 4.50f, -8.52f);
    const vec M3(6.91f, 2.40f, -8.18f);
    const vec M4(7.93f, 2.40f, -8.18f);
    const vec M5(7.42f, 4.50f, -8.18f);

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.17f, 0.37f, 0.67f), 0.40f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangular_prism(
        M0,
        M1,
        M2,
        M3,
        M4,
        M5,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    // Right prism
    // The front face clears the near pillar in the original camera.
    const vec N0(8.00f, 2.40f, -8.60f);
    const vec N1(9.12f, 2.40f, -8.60f);
    const vec N2(8.56f, 4.55f, -8.60f);
    const vec N3(8.00f, 2.40f, -8.27f);
    const vec N4(9.12f, 2.40f, -8.27f);
    const vec N5(8.56f, 4.55f, -8.27f);

    if (m >= NUM_EXTRA_SOLIDS) {
        *scene_status = 201;
        return;
    }
    extra_materials[m] = new metal(vec(0.25f, 0.27f, 0.31f), 0.30f);
    if (!extra_materials[m]) {
        *scene_status = 202;
        return;
    }

    final_shapes[m] = new triangular_prism(
        N0,
        N1,
        N2,
        N3,
        N4,
        N5,
        extra_materials[m]
    );
    if (!final_shapes[m]) {
        *scene_status = 202;
        return;
    }

    ++m;

    // The configured counts must match the 74 cuboids, 12 faces, and 3 solid prisms built above.
    if (m != NUM_EXTRA_SOLIDS || c != NUM_EXTRA_CUBOIDS) {
        printf(
            "Scene geometry count mismatch: materials/shapes=%d expected=%d, cuboids=%d expected=%d\n",
            m,
            NUM_EXTRA_SOLIDS,
            c,
            NUM_EXTRA_CUBOIDS
        );
        *scene_status = 201;
        return;
    }
    // Check all device heap allocations before any BVH dereferences.
    for (int i = 0; i < NUM_EXTRA_SOLIDS; ++i) {
        if (!extra_materials[i] || !final_shapes[i]) {
            *scene_status = 202;
            return;
        }
    }
    for (int i = 0; i < NUM_EXTRA_CUBOIDS; ++i) {
        if (!cuboid_boundaries[i]) {
            *scene_status = 203;
            return;
        }
    }
    for (int i = NUM_EXTRA_CUBOIDS + NUM_EXTRA_TRIANGLE_FACES; i < NUM_EXTRA_SOLIDS; ++i) {
        triangular_prism* prism = static_cast<triangular_prism*>(final_shapes[i]);
        for (int f = 0; f < 8; ++f) {
            if (!prism->faces[f]) {
                *scene_status = 204;
                return;
            }
        }
    }

    // Use the sphere BVH as one leaf of the base-scene BVH and add the architectural solids as the
    // other leaves.

    extra_top_list[0] = *sphere_world;
    for (int i = 0; i < NUM_EXTRA_SOLIDS; ++i) {
        extra_top_list[i + 1] = final_shapes[i];
    }

    curandState bvh_state;
    curand_init(3151ULL, 0, 0, &bvh_state);
    int pool_index = 0;
    auto* root = build_bvh(
        extra_top_list,
        0,
        NUM_EXTRA_SOLIDS + 1,
        &bvh_state,
        extra_bvh_pool,
        2 * (NUM_EXTRA_SOLIDS + 1) - 1,
        pool_index
    );
    if (!root) {
        destroy_bvh(extra_bvh_pool, pool_index);
        *scene_status = 205;
        return;
    }
    *node_count = pool_index;
    *extra_world = root;
}

__global__ void clear_extra_geometry(
    hittable** cuboid_boundaries,
    material** extra_materials,
    hittable** final_shapes,
    bvh_slot* pool,
    const int* node_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    destroy_bvh(pool, *node_count);
    for (int i = 0; i < NUM_EXTRA_SOLIDS; ++i) {
        // Most axis-aligned cuboids are included directly (no 0-degree wrapper).
        // Delete a rotated wrapper only when distinct from its owned cuboid.
        if (i >= NUM_EXTRA_CUBOIDS || final_shapes[i] != cuboid_boundaries[i]) {
            delete final_shapes[i];
        }
        delete extra_materials[i];
    }

    // Rotated wrappers never own their child cuboid; release it exactly once.
    // Each triangular_prism already deletes its own eight triangle faces.
    for (int i = 0; i < NUM_EXTRA_CUBOIDS; ++i) {
        delete cuboid_boundaries[i];
    }
}

// Localized low-density haze

#define NUM_FOG_VOLUMES 6
#define ENABLE_VOLUMETRICS 0  // 0 = clean/faster showcase; 1 = volumetric showcase

__global__ void create_volumetrics(
    hittable** in_world,
    hittable** out_world,
    hittable** fog_boundaries,
    material** fog_materials,
    hittable** fog_media,
    hittable** top_list,
    bvh_slot* final_bvh_pool,
    vec hero0,
    vec hero1,
    vec hero2,
    int* scene_status,
    int* node_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    int idx = 0;

    // Thin floor-level haze.
    if (idx >= NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    fog_boundaries[idx] = new cuboid(
        vec(-9.2f, 0.05f, -18.5f),
        vec(9.2f, 0.70f, -2.0f),
        nullptr
    );
    fog_materials[idx] = new isotropic(vec(0.88f, 0.90f, 0.94f));
    fog_media[idx] = new constant_medium(
        fog_boundaries[idx],
        0.008f,
        fog_materials[idx]
    );
    ++idx;

    // Mist around the glass prism.
    if (idx >= NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    fog_boundaries[idx] = new sphere(
        hero0,
        2.20f,
        nullptr
    );
    fog_materials[idx] = new isotropic(vec(0.95f, 0.84f, 0.78f));
    fog_media[idx] = new constant_medium(
        fog_boundaries[idx],
        0.001f,
        fog_materials[idx]
    );
    ++idx;

    // Mist around the central chrome hero.
    if (idx >= NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    fog_boundaries[idx] = new sphere(
        hero1,
        2.0f,
        nullptr
    );
    fog_materials[idx] = new isotropic(vec(0.90f, 0.92f, 0.96f));
    fog_media[idx] = new constant_medium(
        fog_boundaries[idx],
        0.001f,
        fog_materials[idx]
    );
    ++idx;

    // Mist around the transparent crystal.
    if (idx >= NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    fog_boundaries[idx] = new sphere(
        hero2,
        2.35f,
        nullptr
    );
    fog_materials[idx] = new isotropic(vec(0.78f, 0.89f, 1.00f));
    fog_media[idx] = new constant_medium(
        fog_boundaries[idx],
        0.001f,
        fog_materials[idx]
    );
    ++idx;

    // Haze against the back wall for visible depth / light shafts.
    if (idx >= NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    fog_boundaries[idx] = new cuboid(
        vec(-8.6f, 1.0f, -18.8f),
        vec(8.6f, 6.8f, -17.0f),
        nullptr
    );
    fog_materials[idx] = new isotropic(vec(0.84f, 0.88f, 0.94f));
    fog_media[idx] = new constant_medium(
        fog_boundaries[idx],
        0.006f,
        fog_materials[idx]
    );
    ++idx;

    // Soft haze around the main overhead light.
    if (idx >= NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    fog_boundaries[idx] = new sphere(
        vec(0.85f, 6.45f, -8.75f),
        1.70f,
        nullptr
    );
    fog_materials[idx] = new isotropic(vec(0.86f, 0.90f, 0.96f));
    fog_media[idx] = new constant_medium(
        fog_boundaries[idx],
        0.006f,
        fog_materials[idx]
    );
    ++idx;

    if (idx != NUM_FOG_VOLUMES) {
        *scene_status = 301;
        return;
    }
    for (int i = 0; i < idx; ++i) {
        if (!fog_boundaries[i] || !fog_materials[i] || !fog_media[i]) {
            *scene_status = 302;
            return;
        }
    }

    // Put the base scene and all six volume regions in a single BVH.
    top_list[0] = *in_world;
    for (int i = 0; i < idx; ++i) {
        top_list[i + 1] = fog_media[i];
    }

    curandState bvh_state;
    curand_init(6027ULL, 0, 0, &bvh_state);
    int pool_index = 0;
    auto* root = build_bvh(
        top_list,
        0,
        idx + 1,
        &bvh_state,
        final_bvh_pool,
        2 * (NUM_FOG_VOLUMES + 1) - 1,
        pool_index
    );
    if (!root) {
        destroy_bvh(final_bvh_pool, pool_index);
        *scene_status = 303;
        return;
    }
    *node_count = pool_index;
    *out_world = root;
}

__global__ void clear_volumetrics(
    hittable** fog_boundaries,
    material** fog_materials,
    hittable** fog_media,
    bvh_slot* pool,
    const int* node_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    destroy_bvh(pool, *node_count);
    for (int i = 0; i < NUM_FOG_VOLUMES; ++i) {
        delete fog_media[i];
        delete fog_materials[i];
        delete fog_boundaries[i];
    }
    // BVH nodes live in final_bvh_pool and are released with cudaFree.
}

std::filesystem::path write_render(
    bool preview,
    int width,
    int height,
    const std::vector<unsigned char>& pixels,
    long long stamp
) {
    namespace fs = std::filesystem;
    if (width <= 0 || height <= 0 || size_t(width) > SIZE_MAX / size_t(height) / 3 ||
        pixels.size() != size_t(width) * size_t(height) * 3)
        throw std::runtime_error("Invalid P6 dimensions or payload");
    fs::path run_dir;
    for (unsigned attempt = 0; attempt < 10000; ++attempt) {
        const auto candidate =
            fs::path("gallery-run-" + std::to_string(stamp) + "-" + std::to_string(attempt));
        if (fs::create_directory(candidate)) {
            run_dir = candidate;
            break;
        }
    }
    if (run_dir.empty())
        throw std::runtime_error("Could not reserve a render directory");
    const auto output = run_dir / (preview ? "gallery_refined_preview.ppm" : "gallery_refined.ppm");
    const auto temporary = run_dir / "output.partial";
    scope_cleanup remove_partial{[&] {
        std::error_code ignored;
        fs::remove(temporary, ignored);
    }};
    const auto header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    std::ofstream file(temporary, std::ios::binary);
    if (!file)
        throw std::runtime_error("Could not open temporary render");
    file.write(header.data(), header.size());
    file.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
    file.flush();
    file.close();
    if (!file || fs::file_size(temporary) != header.size() + pixels.size())
        throw std::runtime_error("Incomplete render output");
    fs::rename(temporary, output);
    return output;
}

void write_linear(
    const char* name,
    int width,
    int height,
    int spp,
    const std::vector<radiance>& fb
) {
    std::ofstream file(name, std::ios::binary);
    if (!file)
        throw std::runtime_error("Could not open linear PFM");
    file << "PF\n" << width << " " << height << "\n-1.0\n";
    for (const auto& pixel : fb) {
        const float rgb[] = {
            float(pixel.channel[0] / spp),
            float(pixel.channel[1] / spp),
            float(pixel.channel[2] / spp)
        };
        file.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
    }
    file.close();
    if (!file)
        throw std::runtime_error("Could not write linear PFM");
}

int main(int argc, char** argv) try {
    const auto timing_origin = std::chrono::steady_clock::now();
    const auto seconds = [](auto earlier, auto later) {
        return std::chrono::duration<double>(later - earlier).count();
    };
    uint64_t benchmark_seed = 1234;
    if (const char* value = std::getenv("AETHERTRACE_BENCH_SEED")) {
        const char* end = value + std::strlen(value);
        const auto result = std::from_chars(value, end, benchmark_seed);
        if (result.ec != std::errc{} || result.ptr != end)
            throw std::runtime_error("Invalid benchmark seed");
    }
    size_t free_before = 0, free_render = 0, total_device = 0;
    cuda_resources resources;
    // The diagnostic preview reduces resolution and samples while retaining the scene and camera.

    const bool custom = argc >= 2 && std::strcmp(argv[1], "--render") == 0;
    const auto config = custom ? progressive::parse(argc, argv) : progressive::Config{};
    const bool smoke = argc == 2 && std::strcmp(argv[1], "--smoke") == 0;
    const bool preview = argc >= 2 && std::strcmp(argv[1], "--preview") == 0;
    int preview_samples = 8;
    bool valid_args = argc == 1 || smoke || (preview && argc == 2);
    if (preview && argc == 3) {
        const char* end = argv[2] + std::strlen(argv[2]);
        const auto parsed = std::from_chars(argv[2], end, preview_samples);
        valid_args = parsed.ec == std::errc{} && parsed.ptr == end && preview_samples > 0;
    }
    if (!valid_args && !custom) {
        std::cerr << "Usage: gallery [--smoke|--preview [spp]|--render options]\n";
        return EXIT_FAILURE;
    }

    // Showcase scene
    // The 20:9 framing includes the staircase, right-side machinery, and prism sculpture.

    const float legacy_aspect = 22.0f / 9.0f;
    const float aspect_ratio = custom && config.framing != "preview"
                                   ? float(config.width) / float(config.height)
                                   : legacy_aspect;
    const int image_width = custom ? config.tile_width : (smoke ? 64 : (preview ? 768 : 1500));
    const int image_height = custom ? config.tile_height : int(image_width / aspect_ratio);
    const int full_width = custom ? config.width : image_width;
    const int full_height = custom ? config.height : image_height;

    const int total_pixels = image_height * image_width;
    const size_t fb_size = size_t(total_pixels) * sizeof(radiance);

    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_device));
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 64ull * 1024 * 1024));
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 16384));

    // Lighting setup
    // Keep broad neutral fills subdued so the atrium retains dark contrast;
    // local warm and cyan practicals provide the colored architectural accents.
    const vec central_light_centre(0.85f, 6.45f, -8.75f);
    const float central_light_radius = 0.78f;
    const vec central_light_emission(57.0f, 47.0f, 36.8f);

    std::vector<sphereDesc> h_scene;
    std::vector<scene_light> h_lights;

    auto add_light = [&](const vec& centre, float radius, const vec& emission) {
        h_scene.push_back(
            {centre, radius, MAT_LIGHT, emission, 0.0f, static_cast<int>(h_lights.size())}
        );

        h_lights.push_back({centre, radius, 4.0f * 3.14159265359f * radius * radius, emission});
    };

    // Overhead key light

    add_light(central_light_centre, central_light_radius, central_light_emission);

    // Staircase lights
    // Five small warm spherical lights, one per stair tread.  They sit just
    // inside the inner guard rail, high enough to illuminate the tread and
    // rail surfaces without becoming giant visible emitters.
    const float stair_step_y0[5] = {0.22f, 0.55f, 0.88f, 1.21f, 1.54f};

    const float stair_step_z0[5] = {-4.8f, -5.8f, -6.8f, -7.8f, -8.8f};

    const vec stair_light_emission(19.5f, 13.3f, 5.2f);
    const float stair_light_radius = 0.12f;

    for (int i = 0; i < 5; ++i) {
        vec centre(-5.15f, stair_step_y0[i] + 0.30f + stair_light_radius, stair_step_z0[i] + 0.50f);

        add_light(centre, stair_light_radius, stair_light_emission);
    }

    // Right-side display lights
    // Append visible bulbs before sampled-only fills so emitter_hit_light_pdf() can identify the
    // first visible_sphere_light_count records. Centers come from inverse camera projection.
    // The upper bulbs hang in front of the wall. The lower bulbs sit in front of the prism faces.

    add_light(vec(8.25f, 5.66f, -13.00f), 0.12f, vec(17.0f, 18.5f, 21.0f));
    add_light(vec(8.84f, 4.36f, -10.40f), 0.10f, vec(17.5f, 19.0f, 22.0f));
    add_light(vec(5.59f, 2.50f, -8.50f), 0.10f, vec(10.0f, 11.8f, 14.0f));
    add_light(vec(8.31f, 2.48f, -7.45f), 0.08f, vec(3.8f, 9.9f, 15.8f));
    add_light(vec(8.55f, 2.49f, -7.38f), 0.09f, vec(13.0f, 14.5f, 16.0f));

    // Camera-side fills are sampled only: they illuminate the foreground and
    // floor without becoming visible spherical objects.
    h_lights.push_back(
        {vec(1.10f, 4.80f, 0.80f),
         2.80f,
         4.0f * 3.14159265359f * 2.80f * 2.80f,
         vec(0.43f, 0.40f, 0.36f)}
    );

    h_lights.push_back(
        {vec(0.20f, 2.35f, -3.35f),
         1.35f,
         4.0f * 3.14159265359f * 1.35f * 1.35f,
         vec(0.024f, 0.016f, 0.009f)}
    );

    // Soft neutral key for the pale sculpture, centered in front of its face.
    h_lights.push_back(
        {vec(5.95f, 3.50f, -6.70f),
         0.70f,
         4.0f * 3.14159265359f * 0.70f * 0.70f,
         vec(4.80f, 4.70f, 4.60f)}
    );

    // Low camera-side floor fill: a restrained neutral lift for foreground reflections.
    h_lights.push_back(
        {vec(1.80f, 1.65f, 0.70f),
         2.20f,
         4.0f * 3.14159265359f * 2.20f * 2.20f,
         vec(0.38f, 0.28f, 0.19f)}
    );

    // A dim steel-blue bounce under the shelf leaves the floor glossy.
    h_lights.push_back(
        {vec(7.60f, 1.45f, -9.80f),
         1.90f,
         4.0f * 3.14159265359f * 1.90f * 1.90f,
         vec(0.078f, 0.093f, 0.117f)}
    );

    // The first eleven lights have intersectable emissive spheres. The remaining five are
    // sampled-only fills.

    const int visible_sphere_light_count =
        static_cast<int>(std::count_if(h_scene.begin(), h_scene.end(), [](const sphereDesc& entry) {
            return entry.emitter_id >= 0;
        }));
    const int light_count = static_cast<int>(h_lights.size());
    if (light_count > MAX_SCENE_LIGHTS || visible_sphere_light_count > light_count) {
        std::cerr << "Too many scene lights for constant-memory table." << std::endl;
        return 1;
    }

    for (int i = 0; i < visible_sphere_light_count; ++i) {
        if (h_scene[i].emitter_id != i || h_scene[i].mat_type != MAT_LIGHT)
            throw std::runtime_error("Physical emitter descriptors must precede virtual lights");
    }

    // Spherical props

    const vec hero_spheres[3] = {
        vec(0.00f, 1.80f, -8.85f),  // centered chrome orb; radius 1.12, base y=0.68
        vec(7.10f, 0.88f, -14.55f), // chrome sphere seated on the floor
        vec(2.70f, 0.58f, -4.50f)   // small front-centre sphere, seated on the floor
    };

    // Central nearly-perfect chrome orb: the primary focal point.
    h_scene.push_back({hero_spheres[0], 1.12f, MAT_METAL, vec(0.95f, 0.97f, 1.00f), 0.055f});

    // Smaller warm Lambertian sphere retained in the background.
    h_scene.push_back({hero_spheres[1], 0.66f, MAT_METAL, vec(0.86f, 0.89f, 0.94f), 0.075f});

    // Small front-centre dielectric sphere.
    h_scene.push_back({hero_spheres[2], 0.36f, MAT_DIELECTRIC, vec(1.0f, 1.0f, 1.0f), 1.50f});

    // Visible sphere geometry

    h_scene.push_back(
        {vec(-6.95f, 0.68f, -2.88f), 0.46f, MAT_LAMBERTIAN, vec(0.72f, 0.10f, 0.045f), 0.0f}
    );

    h_scene.push_back(
        {vec(-8.45f, 0.48f, -5.45f), 0.26f, MAT_METAL, vec(0.62f, 0.34f, 0.10f), 0.16f}
    );

    h_scene.push_back(
        {vec(-1.92f, 0.89f, -5.30f), 0.67f, MAT_DIELECTRIC, vec(1.0f, 1.0f, 1.0f), 1.50f}
    );

    h_scene.push_back({vec(7.75f, 0.58f, -8.90f), 0.36f, MAT_METAL, vec(0.72f, 0.75f, 0.80f), 0.08f}
    );

    h_scene.push_back(
        {vec(6.02f, 0.66f, -4.90f), 0.44f, MAT_METAL, vec(0.65f, 0.70f, 0.77f), 0.145f}
    );

    const int object_count = static_cast<int>(h_scene.size());

    // Camera framing

    vec lookfrom(4.80f, 3.20f, 0.90f);
    vec lookat(0.10f, 2.45f, -8.80f);
    vec vup(0.0f, 1.0f, 0.0f);
    constexpr float preview_vfov = 58.0f;
    const float vfov =
        custom && config.framing == "horizontal-fov"
            ? 2.0f * atanf(tanf(preview_vfov * PI / 360.0f) * legacy_aspect / aspect_ratio) *
                  180.0f / PI
            : preview_vfov;
    const float aperture = 0.0f;
    const float focus_dist = (lookfrom - hero_spheres[0]).length();

    camera cam(lookfrom, lookat, vup, vfov, aspect_ratio, aperture, focus_dist);

    if (!cam.valid || image_width <= 0 || image_height <= 0)
        return EXIT_FAILURE;
    std::cout << "Mode: " << (smoke ? "smoke" : (preview ? "preview" : "final")) << ", resolution "
              << image_width << "x" << image_height << "\n";
    std::cout << "Scene sphere/light count: " << object_count << std::endl;
    std::cout << "Sampled spherical lights: " << light_count << std::endl;
    std::cout << "Architectural solids: " << NUM_EXTRA_SOLIDS << " (" << NUM_EXTRA_CUBOIDS
              << " cuboids, " << NUM_EXTRA_TRIANGLE_FACES << " triangle faces, "
              << NUM_EXTRA_TRIANGULAR_PRISMS << " triangular prisms)" << std::endl;

    // GPU allocations

    sphereDesc* d_descs;
    resources.allocate((void**)&d_descs, object_count * sizeof(sphereDesc));

    std::vector<radiance> h_fb(total_pixels);
    const bool checkpointing = !config.checkpoint.empty();
    progressive::CheckpointLock checkpoint_lock(config.checkpoint);
    std::vector<progressive::RandomWords> rng_words;
    progressive::RandomWords* device_words = nullptr;
    int completed = 0;
    double checkpoint_load_s = 0;
    std::string checkpoint_id;
    if (checkpointing) {
        cudaDeviceProp properties{};
        int device = 0, runtime = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        checkpoint_id =
            progressive::identity(config, runtime, 10 * properties.major + properties.minor);
        rng_words.resize(total_pixels);
        if (config.resume) {
            const auto load_start = std::chrono::steady_clock::now();
            completed = progressive::read(config, checkpoint_id, h_fb, rng_words);
            checkpoint_load_s = seconds(load_start, std::chrono::steady_clock::now());
            if (config.stop_after > 0 && config.stop_after <= completed)
                throw std::runtime_error(
                    "The new stop boundary must follow the checkpoint sample count"
                );
        } else if (std::filesystem::exists(config.checkpoint))
            throw std::runtime_error(
                "Checkpoint already exists. Use --resume or choose a different path."
            );
        resources.allocate((void**)&device_words, rng_words.size() * sizeof(rng_words[0]));
        std::signal(SIGINT, progressive::request_stop);
        std::signal(SIGTERM, progressive::request_stop);
    }
    radiance* d_fb;
    resources.allocate((void**)&d_fb, fb_size);

    curandState* d_states;
    resources.allocate((void**)&d_states, total_pixels * sizeof(curandState));

    auto copy_checkpoint_state = [&](bool to_device) {
        const size_t word_bytes = rng_words.size() * sizeof(rng_words[0]);
        if (to_device)
            CUDA_CHECK(
                cudaMemcpy(device_words, rng_words.data(), word_bytes, cudaMemcpyHostToDevice)
            );
        checkpoint_random_words<<<1 + (total_pixels - 1) / 256, 256>>>(
            d_states,
            device_words,
            total_pixels,
            to_device
        );
        CUDA_CHECK(cudaGetLastError());
        if (!to_device) {
            CUDA_CHECK(
                cudaMemcpy(rng_words.data(), device_words, word_bytes, cudaMemcpyDeviceToHost)
            );
            CUDA_CHECK(cudaMemcpy(h_fb.data(), d_fb, fb_size, cudaMemcpyDeviceToHost));
        } else
            CUDA_CHECK(cudaMemcpy(d_fb, h_fb.data(), fb_size, cudaMemcpyHostToDevice));
    };

    hittable** d_list;
    resources.allocate((void**)&d_list, object_count * sizeof(hittable*));

    material** d_materials;
    resources.allocate((void**)&d_materials, object_count * sizeof(material*));

    hittable** d_world;
    resources.allocate((void**)&d_world, sizeof(hittable*));

    bvh_slot* d_node_pool;
    int node_pool_count = object_count > 1 ? 2 * object_count - 1 : 1;

    // Separate pools keep the prebuilt BVHs independently addressable.
    bvh_slot* d_extra_bvh_pool;
    const int extra_bvh_node_count = 2 * (NUM_EXTRA_SOLIDS + 1) - 1;

    bvh_slot* d_final_bvh_pool;
    const int final_bvh_node_count = 2 * (NUM_FOG_VOLUMES + 1) - 1;

    resources.allocate((void**)&d_node_pool, node_pool_count * sizeof(bvh_slot));

    resources.allocate((void**)&d_extra_bvh_pool, extra_bvh_node_count * sizeof(bvh_slot));

    resources.allocate((void**)&d_final_bvh_pool, final_bvh_node_count * sizeof(bvh_slot));

    initialize_scene_storage<<<1, 1>>>(
        d_descs,
        object_count,
        d_node_pool,
        node_pool_count,
        d_extra_bvh_pool,
        extra_bvh_node_count,
        d_final_bvh_pool,
        final_bvh_node_count
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        d_descs,
        h_scene.data(),
        object_count * sizeof(sphereDesc),
        cudaMemcpyHostToDevice
    ));

    // Square-root power weights and a uniform floor keep small emitters sampled.
    // Use the same stored CDF to evaluate the sampling PDF.
    std::vector<float> light_weights(light_count);
    float total_light_weight = 0.0f;
    for (int i = 0; i < light_count; ++i) {
        const vec e = h_lights[i].emission;
        const float l = 0.2126f * e.x() + 0.7152f * e.y() + 0.0722f * e.z();
        light_weights[i] = sqrtf(fmaxf(h_lights[i].area * l, 1e-7f));
        total_light_weight += light_weights[i];
    }
    const float average_weight = light_count ? total_light_weight / float(light_count) : 0;
    total_light_weight = 0.0f;
    for (int i = 0; i < light_count; ++i) {
        light_weights[i] = 0.70f * light_weights[i] + 0.30f * average_weight;
        total_light_weight += light_weights[i];
    }
    std::vector<float> h_light_selection_cdf(light_count);
    if (light_count && !(total_light_weight > 0 && std::isfinite(total_light_weight)))
        throw std::runtime_error("Invalid light power");
    float cumulative = 0.0f;
    for (int i = 0; i < light_count; ++i) {
        cumulative += light_weights[i] / total_light_weight;
        const float previous = i ? h_light_selection_cdf[i - 1] : 0;
        const float value = (i == light_count - 1) ? 1.0f : cumulative;
        if (!(value > previous && value <= 1 && lattice_probability(value, previous) > 0))
            throw std::runtime_error("Invalid light CDF");
        h_light_selection_cdf[i] = value;
    }

    // Upload the small light table once. Built-in float4 records are trivially
    // constructible, so CUDA can place them directly in constant memory.
    std::vector<float4> h_light_center_radius(light_count);
    std::vector<float4> h_light_emission(light_count);

    for (int i = 0; i < light_count; ++i) {
        h_light_center_radius[i] = make_float4(
            h_lights[i].centre.x(),
            h_lights[i].centre.y(),
            h_lights[i].centre.z(),
            h_lights[i].radius
        );

        h_light_emission[i] = make_float4(
            h_lights[i].emission.x(),
            h_lights[i].emission.y(),
            h_lights[i].emission.z(),
            0.0f
        );
    }

    CUDA_CHECK(cudaMemcpyToSymbol(
        g_light_center_radius,
        h_light_center_radius.data(),
        light_count * sizeof(float4)
    ));

    CUDA_CHECK(
        cudaMemcpyToSymbol(g_light_emission, h_light_emission.data(), light_count * sizeof(float4))
    );

    CUDA_CHECK(cudaMemcpyToSymbol(
        g_light_selection_cdf,
        h_light_selection_cdf.data(),
        light_count * sizeof(float)
    ));

    // Sample one room-facing face per architectural emitter. The centers and half-edges match
    // create_extra_geometry().

    struct RectangleLightDesc {
        vec centre, axis_u, axis_v, emission;
    };

    const RectangleLightDesc rect_lights[REGISTERED_RECT_LIGHTS] = {
        {vec(0.0f, 7.30f, -8.05f), vec(2.85f, 0, 0), vec(0, 0, 1.55f), vec(6.6f, 5.5f, 4.65f)},
        {vec(-4.8f, 5.45f, -18.86f), vec(2.40f, 0, 0), vec(0, 0.10f, 0), vec(7.0f, 0.22f, 0.10f)},
        {vec(4.8f, 5.45f, -18.86f), vec(2.40f, 0, 0), vec(0, 0.16f, 0), vec(0.21f, 1.31f, 3.35f)},
        {vec(-8.81f, 4.55f, -18.85f), vec(0.09f, 0, 0), vec(0, 1.25f, 0), vec(7.6f, 4.5f, 0.52f)},
        {vec(8.81f, 4.55f, -18.85f), vec(0.09f, 0, 0), vec(0, 1.25f, 0), vec(0.18f, 2.4f, 7.0f)}
    };
    const int rectangle_light_count = REGISTERED_RECT_LIGHTS;
    float4 h_rect_center[MAX_SCENE_LIGHTS]{};
    float4 h_rect_axis_u[MAX_SCENE_LIGHTS]{};
    float4 h_rect_axis_v[MAX_SCENE_LIGHTS]{};
    float4 h_rect_emission[MAX_SCENE_LIGHTS]{};
    for (int i = 0; i < rectangle_light_count; ++i) {
        const auto& r = rect_lights[i];
        h_rect_center[i] = make_float4(r.centre.x(), r.centre.y(), r.centre.z(), 0);
        h_rect_axis_u[i] = make_float4(r.axis_u.x(), r.axis_u.y(), r.axis_u.z(), 0);
        h_rect_axis_v[i] = make_float4(r.axis_v.x(), r.axis_v.y(), r.axis_v.z(), 0);
        h_rect_emission[i] = make_float4(r.emission.x(), r.emission.y(), r.emission.z(), 0);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(g_rect_light_center, h_rect_center, sizeof(h_rect_center)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_rect_light_axis_u, h_rect_axis_u, sizeof(h_rect_axis_u)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_rect_light_axis_v, h_rect_axis_v, sizeof(h_rect_axis_v)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_rect_light_emission, h_rect_emission, sizeof(h_rect_emission)));

    // The 32-bit integer draw selects k iff it is below ceil(2^32 * CDF[k]).
    // The last CDF is one; that entry is the fallback and cannot fit in uint32_t.
    constexpr double lattice_size = 4294967296.0;
    const float group =
        light_count == 0 ? 0.0f : (rectangle_light_count == 0 ? 1.0f : SPHERE_GROUP_PMF);
    const double group_mass = lattice_probability(group, 0);
    const unsigned group_threshold = group < 1 ? unsigned(group_mass * lattice_size) : 0;
    const float rect_pmf =
        rectangle_light_count ? float((1 - group_mass) / rectangle_light_count) : 0;
    std::array<unsigned, MAX_SCENE_LIGHTS> thresholds{};
    std::array<float, MAX_SCENE_LIGHTS> sphere_pmf{};
    for (int i = 0; i < light_count; ++i) {
        const float lower = i == 0 ? 0 : h_light_selection_cdf[i - 1];
        const float upper = h_light_selection_cdf[i];
        sphere_pmf[i] = float(group_mass * lattice_probability(upper, lower));
        if (i + 1 < light_count)
            thresholds[i] = unsigned(lattice_probability(upper, 0) * lattice_size);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(g_sphere_pmf, sphere_pmf.data(), sizeof(sphere_pmf)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_rectangle_pmf, &rect_pmf, sizeof(rect_pmf)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_sphere_threshold, thresholds.data(), sizeof(thresholds)));
    CUDA_CHECK(
        cudaMemcpyToSymbol(g_sphere_group_threshold, &group_threshold, sizeof(group_threshold))
    );

    // Extra architectural layer.
    hittable** d_extra_world;
    hittable** d_cuboid_boundaries;
    material** d_extra_materials;
    hittable** d_final_shapes;
    hittable** d_extra_top_list;

    resources.allocate((void**)&d_extra_world, sizeof(hittable*));
    resources.allocate((void**)&d_cuboid_boundaries, NUM_EXTRA_CUBOIDS * sizeof(hittable*));

    resources.allocate((void**)&d_extra_materials, NUM_EXTRA_SOLIDS * sizeof(material*));

    resources.allocate((void**)&d_final_shapes, NUM_EXTRA_SOLIDS * sizeof(hittable*));

    resources.allocate((void**)&d_extra_top_list, (NUM_EXTRA_SOLIDS + 1) * sizeof(hittable*));

    // Volumetric layer.
    hittable** d_fog_boundaries;
    material** d_fog_materials;
    hittable** d_fog_media;
    hittable** d_top_list;

    resources.allocate((void**)&d_fog_boundaries, NUM_FOG_VOLUMES * sizeof(hittable*));

    resources.allocate((void**)&d_fog_materials, NUM_FOG_VOLUMES * sizeof(material*));

    resources.allocate((void**)&d_fog_media, NUM_FOG_VOLUMES * sizeof(hittable*));

    resources.allocate((void**)&d_top_list, (NUM_FOG_VOLUMES + 1) * sizeof(hittable*));

    hittable** d_final_world;
    resources.allocate((void**)&d_final_world, sizeof(hittable*));

    int tx = 8;
    int ty = 8;
    dim3 threads(tx, ty);
    dim3 blocks((image_width + tx - 1) / tx, (image_height + ty - 1) / ty);

    // Build the scene

    int* d_node_counts = nullptr;
    resources.allocate((void**)&d_node_counts, 3 * sizeof(int));
    int* d_scene_status = nullptr;
    resources.allocate((void**)&d_scene_status, sizeof(int));
    CUDA_CHECK(cudaMemset(d_scene_status, 0, sizeof(int)));
    auto confirm_scene_creation = [&](const char* stage) {
        int status = 0;
        CUDA_CHECK(cudaMemcpy(&status, d_scene_status, sizeof(int), cudaMemcpyDeviceToHost));
        if (status != 0) {
            std::cerr << "Device scene construction failed at " << stage << " (status " << status
                      << ")\n";
            throw std::runtime_error("Device scene construction failed");
        }
    };
    bool sphere_started = false, extra_started = false, fog_started = false;
    auto destroy_scene = [&] {
        bool ok = true;
        auto sync_cleanup = [&] {
            const auto launch = cudaGetLastError();
            const auto sync = cudaDeviceSynchronize();
            if (launch != cudaSuccess || sync != cudaSuccess) {
                std::cerr << "Device cleanup failed: " << cudaGetErrorString(launch)
                          << "; synchronization: " << cudaGetErrorString(sync) << '\n';
                ok = false;
            }
        };
        if (fog_started) {
            fog_started = false;
            clear_volumetrics<<<1, 1>>>(
                d_fog_boundaries,
                d_fog_materials,
                d_fog_media,
                d_final_bvh_pool,
                d_node_counts + 2
            );
            sync_cleanup();
        }
        if (extra_started) {
            extra_started = false;
            clear_extra_geometry<<<1, 1>>>(
                d_cuboid_boundaries,
                d_extra_materials,
                d_final_shapes,
                d_extra_bvh_pool,
                d_node_counts + 1
            );
            sync_cleanup();
        }
        if (sphere_started) {
            sphere_started = false;
            clear_world<<<1, 1>>>(d_list, d_materials, object_count, d_node_pool, d_node_counts);
            sync_cleanup();
        }
        return ok;
    };
    scope_cleanup cleanup{[&] {
        destroy_scene();
    }};
    sphere_started = true;
    create_world<<<1, 1>>>(
        d_list,
        d_world,
        d_materials,
        d_descs,
        object_count,
        d_node_pool,
        d_scene_status,
        d_node_counts + 0
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    confirm_scene_creation("sphere BVH");

    extra_started = true;
    create_extra_geometry<<<1, 1>>>(
        d_world,
        d_extra_world,
        d_cuboid_boundaries,
        d_extra_materials,
        d_final_shapes,
        d_extra_top_list,
        d_extra_bvh_pool,
        d_scene_status,
        d_node_counts + 1
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    confirm_scene_creation("architecture BVH");

    const vec hero0(-4.00f, 2.06f, -8.20f);
    const vec hero1(0.00f, 1.80f, -8.85f);
    const vec hero2(3.40f, 1.63f, -8.31f);

#if ENABLE_VOLUMETRICS
    fog_started = true;
    create_volumetrics<<<1, 1>>>(
        d_extra_world,
        d_final_world,
        d_fog_boundaries,
        d_fog_materials,
        d_fog_media,
        d_top_list,
        d_final_bvh_pool,
        hero0,
        hero1,
        hero2,
        d_scene_status,
        d_node_counts + 2
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    confirm_scene_creation("volumetrics BVH");
#else
    // No volumetric pass in the clean showcase. Reuse the already built
    // surface/base-scene BVH without another traversal layer.
    CUDA_CHECK(cudaMemcpy(d_final_world, d_extra_world, sizeof(hittable*), cudaMemcpyDeviceToDevice)
    );
#endif

    // Render batches

    const auto scene_ready = std::chrono::steady_clock::now();
    if (completed > 0)
        copy_checkpoint_state(true);
    else
        init_random_states<<<blocks, threads>>>(
            d_states,
            image_width,
            image_height,
            d_fb,
            custom ? config.seed : benchmark_seed,
            full_width,
            config.x,
            config.y
        );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto rng_ready = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemGetInfo(&free_render, &total_device));
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, render_kernel));
    int blocks_per_sm = 0, device_index = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device_index));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device_index));
    CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, render_kernel, tx * ty, 0)
    );
    std::cout << "R7 resource registers=" << attributes.numRegs
              << " local_bytes=" << attributes.localSizeBytes
              << " shared_bytes=" << attributes.sharedSizeBytes
              << " device_used_delta=" << (int64_t(free_before) - int64_t(free_render))
              << " block=" << tx << "x" << ty << " theoretical_occupancy="
              << double(blocks_per_sm * tx * ty) / properties.maxThreadsPerMultiProcessor << '\n';

    // The 768-pixel-wide preview uses 8 samples per pixel. The final default is 128.
    const int samples_per_pixel =
        custom ? config.spp : (smoke ? 1 : (preview ? preview_samples : 128));
    const int samples_per_batch =
        custom ? config.batch : (preview ? 4 : 8); // bounded kernel duration
    const int launch_target =
        config.stop_after > 0 ? std::min(config.stop_after, samples_per_pixel) : samples_per_pixel;
    const int num_batches = 1 + (launch_target - completed - 1) / samples_per_batch;

    auto& render_start = resources.start;
    auto& render_stop = resources.stop;
    CUDA_CHECK(cudaEventCreate(&render_start));
    CUDA_CHECK(cudaEventCreate(&render_stop));
    double kernel_ms = 0, checkpoint_copy_s = 0, checkpoint_write_s = 0;
    const auto rendering_start = std::chrono::steady_clock::now();

    for (int batch = 0; batch < num_batches; ++batch) {
        int this_batch = std::min(samples_per_batch, launch_target - completed);

        CUDA_CHECK(cudaEventRecord(render_start));
        render_kernel<<<blocks, threads>>>(
            d_fb,
            image_width,
            image_height,
            cam,
            d_final_world,
            d_states,
            light_count,
            rectangle_light_count,
            visible_sphere_light_count,
            this_batch,
            full_width,
            full_height,
            config.x,
            config.y,
            custom
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(render_stop));
        CUDA_CHECK(cudaEventSynchronize(render_stop));
        float batch_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&batch_ms, render_start, render_stop));
        kernel_ms += batch_ms;

        completed += this_batch;
        const bool stop =
            checkpointing &&
            (progressive::interrupted || (config.stop_after > 0 && completed >= config.stop_after));
        if (checkpointing && (stop || completed == samples_per_pixel ||
                              (batch + 1) % config.checkpoint_batches == 0)) {
            const auto copy_start = std::chrono::steady_clock::now();
            copy_checkpoint_state(false);
            const auto write_start = std::chrono::steady_clock::now();
            progressive::save(config, checkpoint_id, completed, h_fb, rng_words);
            checkpoint_copy_s += seconds(copy_start, write_start);
            checkpoint_write_s += seconds(write_start, std::chrono::steady_clock::now());
            std::cout << "Checkpoint: " << completed << "/" << samples_per_pixel << " SPP\n";
        }
        if (stop && completed < samples_per_pixel) {
            std::cout << "Stopped after " << completed << " SPP\n";
            break;
        }
        std::cout << "Completed batch " << (batch + 1) << "/" << num_batches << std::endl;
    }

    const auto rendering_done = std::chrono::steady_clock::now();
#if defined(AETHERTRACE_SHADOW_DIAGNOSTICS)
    unsigned long long events[sphere_event_count];
    double recovered_luminance;
    CUDA_CHECK(cudaMemcpyFromSymbol(events, g_sphere_shadow_events, sizeof(events)));
    CUDA_CHECK(
        cudaMemcpyFromSymbol(&recovered_luminance, g_recovered_direct_luminance, sizeof(double))
    );
    std::cout << "Physical sphere samples: " << events[sphere_attempted]
              << ", back-facing: " << events[sphere_back_facing]
              << ", invalid segment: " << events[sphere_invalid_segment]
              << ", below shading surface: " << events[sphere_below_surface]
              << ", distinct blocker: " << events[sphere_blocked]
              << ", visible: " << events[sphere_visible]
              << ", previously self-occluded: " << events[sphere_recovered]
              << ", recovered local direct luminance sum: " << recovered_luminance << '\n';
#endif
    if (checkpointing)
        std::cout << "R8 checkpoint read_s=" << checkpoint_load_s
                  << " device_copy_s=" << checkpoint_copy_s << " write_s=" << checkpoint_write_s
                  << '\n';
    std::cout << "R7 timing kernel_ms=" << kernel_ms
              << " render_wall_s=" << seconds(rendering_start, rendering_done)
              << " scene_s=" << seconds(timing_origin, scene_ready)
              << " rng_s=" << seconds(scene_ready, rng_ready)
              << " samples=" << uint64_t(total_pixels) * completed << '\n';
    const auto transfer_start = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(h_fb.data(), d_fb, fb_size, cudaMemcpyDeviceToHost));

    // Write render output

    const auto transfer_done = std::chrono::steady_clock::now();
    std::cout << "R7 transfer seconds=" << seconds(transfer_start, transfer_done) << '\n';
    if (const char* raw_path = std::getenv("AETHERTRACE_LINEAR_PFM"))
        write_linear(raw_path, image_width, image_height, completed, h_fb);
    // Binary PPM avoids formatting every color component as a decimal integer.

    std::vector<unsigned char> pixels(size_t(total_pixels) * 3);
    unsigned long long invalid_contributions = 0;
    for (int j = image_height - 1; j >= 0; --j) {
        for (int i = 0; i < image_width; ++i) {
            int pixel_index = j * image_width + i;
            const auto& pixel_color = h_fb[pixel_index];
            invalid_contributions += pixel_color.invalid;

            // Apply display exposure and color balance after preserving linear radiance.
            constexpr float display_exposure = 0.49f;
            double r_ = display_exposure * (pixel_color.channel[0] / completed);
            double g_ = display_exposure * (pixel_color.channel[1] / completed);
            double b_ = display_exposure * (pixel_color.channel[2] / completed);

            const double grade_luma = 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_;
            constexpr float saturation = 1.08f;
            r_ = grade_luma + (r_ - grade_luma) * saturation;
            g_ = grade_luma + (g_ - grade_luma) * saturation;
            b_ = grade_luma + (b_ - grade_luma) * saturation;

            r_ = powf(tone_map_aces(r_), 1.0f / 2.2f);
            g_ = powf(tone_map_aces(g_), 1.0f / 2.2f);
            b_ = powf(tone_map_aces(b_), 1.0f / 2.2f);

            const int output_row = image_height - 1 - j;
            size_t out_idx = (size_t(output_row) * size_t(image_width) + size_t(i)) * 3;
            pixels[out_idx + 0] = static_cast<unsigned char>(255.999f * r_);
            pixels[out_idx + 1] = static_cast<unsigned char>(255.999f * g_);
            pixels[out_idx + 2] = static_cast<unsigned char>(255.999f * b_);
        }
    }

    // This postfilter cannot identify the actual floor. Keep disabled for
    // faithful chrome / glass / neon reflections until G-buffer-guided denoise.
#if ENABLE_BILATERAL_POSTFILTER
    {
        constexpr int radius = 3;
        constexpr float spatial_sigma = 3.0f;
        constexpr float color_sigma = 45.0f;
        const int floor_start = image_height * 56 / 100;
        std::vector<unsigned char> denoised = pixels;

        for (int y = floor_start; y < image_height; ++y) {
            for (int x = 0; x < image_width; ++x) {
                const size_t center = (size_t(y) * size_t(image_width) + size_t(x)) * 3;
                const float center_r = pixels[center];
                const float center_g = pixels[center + 1];
                const float center_b = pixels[center + 2];
                float sum_r = 0.0f;
                float sum_g = 0.0f;
                float sum_b = 0.0f;
                float weight_sum = 0.0f;

                for (int dy = -radius; dy <= radius; ++dy) {
                    const int sample_y = std::max(floor_start, std::min(image_height - 1, y + dy));
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int sample_x = std::max(0, std::min(image_width - 1, x + dx));
                        const size_t sample =
                            (size_t(sample_y) * size_t(image_width) + size_t(sample_x)) * 3;
                        const float dr = float(pixels[sample]) - center_r;
                        const float dg = float(pixels[sample + 1]) - center_g;
                        const float db = float(pixels[sample + 2]) - center_b;
                        const float color_distance = dr * dr + dg * dg + db * db;
                        const float spatial_distance = float(dx * dx + dy * dy);
                        const float weight =
                            expf(-spatial_distance / (2.0f * spatial_sigma * spatial_sigma)) *
                            expf(-color_distance / (6.0f * color_sigma * color_sigma));
                        sum_r += weight * float(pixels[sample]);
                        sum_g += weight * float(pixels[sample + 1]);
                        sum_b += weight * float(pixels[sample + 2]);
                        weight_sum += weight;
                    }
                }

                denoised[center] = static_cast<unsigned char>(sum_r / weight_sum);
                denoised[center + 1] = static_cast<unsigned char>(sum_g / weight_sum);
                denoised[center + 2] = static_cast<unsigned char>(sum_b / weight_sum);
            }
        }
        pixels.swap(denoised);
    }
#endif

    const bool scene_released = destroy_scene();
    const bool resources_released = resources.release();
    if (!scene_released || !resources_released)
        return EXIT_FAILURE;
    std::filesystem::path output_file = config.output;
    if (!output_file.empty()) {
        progressive::publish(output_file, [&](std::ostream& file) {
            file << "P6\n" << image_width << " " << image_height << "\n255\n";
            file.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
            if (!file)
                throw std::runtime_error("Incomplete render output");
        });
    } else
        output_file = write_render(
            preview || smoke,
            image_width,
            image_height,
            pixels,
            std::chrono::system_clock::now().time_since_epoch().count()
        );
    std::cout << "R7 output seconds=" << seconds(transfer_done, std::chrono::steady_clock::now())
              << '\n';
    std::cout << "Rejected nonfinite contributions or weights: " << invalid_contributions << '\n';

    // Scoped owners release scene objects before releasing their raw storage.
    std::cout << "Successfully rendered " << output_file << "!" << std::endl;
    return 0;
} catch (const std::exception& error) {

    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}
