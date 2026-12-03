#ifndef PDF_H
#define PDF_H

#include "ray.h"
#include "random.h"
#include "hittable.h"
#define PI 3.14159265359f
#define MAX_SCENE_LIGHTS 16

// Constant-memory sphere-light table shared by PDF evaluations.

struct scene_light {
    vec centre;
    float radius;
    float area;
    vec emission;
};

__constant__ float4 g_light_center_radius[MAX_SCENE_LIGHTS];
__constant__ float4 g_light_emission[MAX_SCENE_LIGHTS];
// Reserved for weighted sphere-light selection; current samplers use a uniform PMF.
__constant__ float g_light_selection_cdf[MAX_SCENE_LIGHTS];

// Rectangular/parallelogram emitter table, also in constant memory.
// Each entry stores XYZ in .xyz; .w is unused. axis_u and axis_v are HALF-EDGE
// vectors, so a sampled point is center + a*axis_u + b*axis_v, a,b in [-1,1].
__constant__ float4 g_rect_light_center[MAX_SCENE_LIGHTS];
__constant__ float4 g_rect_light_axis_u[MAX_SCENE_LIGHTS];
__constant__ float4 g_rect_light_axis_v[MAX_SCENE_LIGHTS];
__constant__ float4 g_rect_light_emission[MAX_SCENE_LIGHTS];

struct onb {
    vec axis[3];

    __device__ onb(const vec& w) {
        axis[2] = unit_vector(w); // Local Z axis.
        vec a = (fabsf(axis[2].x()) > 0.9f)
                    ? vec(0.0f, 1.0f, 0.0f)
                    : vec(1.0f, 0.0f, 0.0f);      // Pick an axis away from the local Z direction.
        axis[1] = unit_vector(cross(axis[2], a)); // Local Y axis.
        axis[0] = cross(axis[2], axis[1]);        // Local X axis.
    }

    __device__ vec local(float x, float y, float z) const { return x * axis[0] + y * axis[1] + z * axis[2]; }

    __device__ vec local(const vec& v) { return local(v.x(), v.y(), v.z()); }
};

__device__ inline double cone_width(double radius, double distance_squared) {
    const double ratio = radius * radius / distance_squared;
    return ratio / (1 + sqrt(fmax(0.0, 1 - ratio)));
}

__device__ inline vec random_to_sphere(float radius, double distance_squared, curandState* state) {
    const double h = curand_uniform(state) * cone_width(radius, distance_squared);
    const double phi = 2.0 * PI * curand_uniform(state);
    const double sine = sqrt(h * (2 - h));
    return vec(float(cos(phi) * sine), float(sin(phi) * sine), float(1 - h));
}

/* Lambertian continuation samples the hemisphere about the surface normal.
 * The density is cos(theta) / pi and goes to zero at grazing angles.
 */
class cosine_pdf {
public:
    onb uvw;

    __device__ cosine_pdf(const vec& normal) : uvw(normal) {};

    __device__ float value(const vec& direction) const {
        // Avoid normalizing a zero/invalid direction.
        const float length_squared = direction.length_squared();
        if (!(length_squared > 1e-20f)) {
            return 0.0f;
        }
        const float cosine = dot(direction / sqrtf(length_squared), uvw.axis[2]);
        return cosine > 0.0f ? cosine / PI : 0.0f;
    }

    __device__ vec generate(curandState* local_state) {
        return uvw.local(random_cosine_direction(local_state));
    }
};

class sphere_pdf {
public:
    vec origin;
    vec centre;
    float radius;

    __device__ sphere_pdf(const vec& orig, const vec& cen, float r) : origin(orig), centre(cen), radius(r) {}

    // Below this angular scale, binary32 world-direction rounding can dominate
    // the cone width. Use a uniform sphere proposal with the matching density.
    __device__ static bool uniform_fallback(double ratio) {
        constexpr double min_sine = 64.0 * FLT_EPSILON;
        return ratio < min_sine * min_sine;
    }

    __device__ float value(const vec& direction) const {
        if (!valid_direction(direction) || !finite_vec(centre) || !finite_vec(origin) ||
            !(radius > 0 && radius <= FLT_MAX))
            return 0;
        const double x = double(centre.x()) - origin.x(), y = double(centre.y()) - origin.y(),
                     z = double(centre.z()) - origin.z();
        const double d2 = x * x + y * y + z * z, r2 = double(radius) * radius;
        if (d2 < r2 || uniform_fallback(r2 / d2))
            return 1 / (4 * PI);
        const double dx = direction.x(), dy = direction.y(), dz = direction.z();
        const double along = x * dx + y * dy + z * dz;
        if (d2 == r2)
            return along >= 0 ? 1 / (2 * PI) : 0;
        const double cx = y * dz - z * dy, cy = z * dx - x * dz, cz = x * dy - y * dx;
        if (along <= 0 || cx * cx + cy * cy + cz * cz > r2 * (dx * dx + dy * dy + dz * dz))
            return 0;
        return float(1 / (2 * PI * cone_width(radius, d2)));
    }

    __device__ vec generate(curandState* state) const {
        if (!finite_vec(centre) || !finite_vec(origin) || !(radius > 0 && radius <= FLT_MAX))
            return vec();
        const double x = double(centre.x()) - origin.x(), y = double(centre.y()) - origin.y(),
                     z = double(centre.z()) - origin.z();
        const double d2 = x * x + y * y + z * z, r2 = double(radius) * radius;
        if (d2 < r2 || uniform_fallback(r2 / d2))
            return random_unit_sphere(state);
        const double distance = sqrt(d2);
        const double nx = x / distance, ny = y / distance, nz = z / distance;
        const bool use_x = fabs(nx) < .9;
        const double tx = use_x ? 0 : -nz, ty = use_x ? nz : 0, tz = use_x ? -ny : nx;
        const double length = sqrt(tx * tx + ty * ty + tz * tz);
        const double ux = tx / length, uy = ty / length, uz = tz / length;
        const double bx = ny * uz - nz * uy, by = nz * ux - nx * uz, bz = nx * uy - ny * ux;
        const double h = curand_uniform(state) * cone_width(radius, d2);
        const double phi = 2.0 * PI * curand_uniform(state), sine = sqrt(h * (2 - h));
        const double a = sine * cos(phi), b = sine * sin(phi);
        const vec direction(
            float(nx * (1 - h) + ux * a + bx * b),
            float(ny * (1 - h) + uy * a + by * b),
            float(nz * (1 - h) + uz * a + bz * b)
        );
        // A boundary sample rounded outside the cone is a null event.
        return value(direction) > 0 ? direction : vec();
    }
};

// PDF for a uniformly sampled rectangular/parallelogram area light.
// axis_u and axis_v are half-edge vectors, not full side lengths. This form
// supports arbitrary orientation; rectangular lights use perpendicular axes.
class rectangle_pdf {
public:
    vec origin;
    vec centre;
    vec axis_u;
    vec axis_v;

    __device__ rectangle_pdf(const vec& orig, const vec& cen, const vec& u, const vec& v)
        : origin(orig), centre(cen), axis_u(u), axis_v(v) {}

    __device__ float value(const vec& direction) const {
        const vec wi = unit_vector(direction);
        if (!valid_direction(wi))
            return 0;
        double u[3], v[3], n[3];
        for (int i = 0; i < 3; ++i) {
            u[i] = axis_u[i];
            v[i] = axis_v[i];
        }
        for (int i = 0; i < 3; ++i)
            n[i] = u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3];
        int k = 0;
        for (int i = 1; i < 3; ++i)
            if (fabs(n[i]) > fabs(n[k]))
                k = i;
        const int x = (k + 1) % 3, y = (k + 2) % 3;
        if (!(fabs(n[k]) > 0))
            return 0;
        double nd = 0, plane = 0;
        for (int i = 0; i < 3; ++i) {
            nd += n[i] * wi[i];
            plane += n[i] * (double(centre[i]) - origin[i]);
        }
        if (nd == 0)
            return 0;
        const double t = plane / nd;
        if (!(t > 0))
            return 0;
        const double px = double(origin[x]) - centre[x] + t * wi[x],
                     py = double(origin[y]) - centre[y] + t * wi[y];
        const double alpha = (px * v[y] - py * v[x]) / n[k], beta = (u[x] * py - u[y] * px) / n[k];
        if (!(fabs(alpha) <= 1 + 8 * FLT_EPSILON && fabs(beta) <= 1 + 8 * FLT_EPSILON))
            return 0;
        const double density = t * t / (4 * fabs(nd));
        return density <= FLT_MAX ? float(density) : 0;
    }

    __device__ vec generate(curandState* local_state) const {
        const float alpha = 2.0f * random_float(local_state) - 1.0f;
        const float beta = 2.0f * random_float(local_state) - 1.0f;
        const vec target = centre + alpha * axis_u + beta * axis_v;
        const vec to_target = target - origin;
        const vec direction = unit_vector(to_target);
        return value(direction) > 0 ? direction : vec();
    }
};

/*
if only smaple cosine pdf -- we will miss small bright lights causing high noise
if only smaple sphere pdf -- high reflective / glossy surf will lose shape & be incorrect look
so solution is combine them with 50 50
*/
class mixture_pdf {
public:
    cosine_pdf p0;
    sphere_pdf p1;

    __device__ mixture_pdf(const cosine_pdf& p0, const sphere_pdf& p1) : p0(p0), p1(p1) {};

    __device__ float value(const vec& direction) const {
        return 0.5 * p0.value(direction) + 0.5 * p1.value(direction);
    }

    __device__ vec generate(curandState* local_state) {
        // Select one of the two component distributions with equal probability.

        if (curand_uniform(local_state) < 0.5f) {
            return p0.generate(local_state);
        } else {
            return p1.generate(local_state);
        }
    }
};

class multi_sphere_pdf {
public:
    vec origin;
    int light_count;

    __device__ multi_sphere_pdf(const vec& orig, int count) : origin(orig), light_count(count) {}

    // Constant-memory arrays have MAX_SCENE_LIGHTS entries. Clamp the effective
    // count at use sites so a bad caller count cannot read beyond those arrays.
    __device__ int active_light_count() const {
        if (light_count <= 0)
            return 0;
        return light_count > MAX_SCENE_LIGHTS ? MAX_SCENE_LIGHTS : light_count;
    }

    __device__ float value(const vec& direction) const {
        const int count = active_light_count();
        if (count == 0) {
            // generate() uses a uniform-sphere fallback when the list is empty.
            return 1.0f / (4.0f * PI);
        }

        // Uniform selection among the registered spherical lights.
        const float selection_probability = 1.0f / float(count);
        float result = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float4 cr = g_light_center_radius[i];
            const sphere_pdf light_pdf(origin, vec(cr.x, cr.y, cr.z), cr.w);
            result += selection_probability * light_pdf.value(direction);
        }
        return result;
    }

    __device__ vec generate(curandState* local_state) {
        const int count = active_light_count();
        if (count == 0) {
            // This is only a defensive fallback. A zero-light mixture should
            // choose its cosine component directly instead (see below).
            return random_unit_sphere(local_state);
        }

        int light_index = uniform_index(count, local_state);

        const float4 cr = g_light_center_radius[light_index];
        const sphere_pdf selected_light(origin, vec(cr.x, cr.y, cr.z), cr.w);
        return selected_light.generate(local_state);
    }
};

// Mixture PDF for multiple rectangular area lights, using the rectangular-light
// constant-memory table declared above. Each emitter is selected uniformly.
class multi_rectangle_pdf {
public:
    vec origin;
    int light_count;

    __device__ multi_rectangle_pdf(const vec& orig, int count) : origin(orig), light_count(count) {}

    __device__ int active_light_count() const {
        if (light_count <= 0)
            return 0;
        return light_count > MAX_SCENE_LIGHTS ? MAX_SCENE_LIGHTS : light_count;
    }

    __device__ float value(const vec& direction) const {
        const int count = active_light_count();
        if (count == 0) {
            // generate() uses a uniform-sphere fallback when the list is empty.
            return 1.0f / (4.0f * PI);
        }

        const float selection_probability = 1.0f / float(count);
        float result = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float4 c = g_rect_light_center[i];
            const float4 u = g_rect_light_axis_u[i];
            const float4 v = g_rect_light_axis_v[i];
            const rectangle_pdf light_pdf(origin, vec(c.x, c.y, c.z), vec(u.x, u.y, u.z), vec(v.x, v.y, v.z));
            result += selection_probability * light_pdf.value(direction);
        }
        return result;
    }

    __device__ vec generate(curandState* local_state) const {
        const int count = active_light_count();
        if (count == 0) {
            return random_unit_sphere(local_state); // defensive fallback only
        }

        int light_index = uniform_index(count, local_state);

        const float4 c = g_rect_light_center[light_index];
        const float4 u = g_rect_light_axis_u[light_index];
        const float4 v = g_rect_light_axis_v[light_index];
        const rectangle_pdf selected_light(origin, vec(c.x, c.y, c.z), vec(u.x, u.y, u.z), vec(v.x, v.y, v.z));
        return selected_light.generate(local_state);
    }
};

// A single light distribution over both spherical and rectangular emitters.
// Each registered light has equal selection probability; the returned PDF is
// the matching mixture density, so importance weights remain consistent.
class multi_scene_light_pdf {
public:
    vec origin;
    int sphere_count;
    int rectangle_count;

    __device__ multi_scene_light_pdf(const vec& orig, int spheres, int rectangles)
        : origin(orig), sphere_count(spheres), rectangle_count(rectangles) {}

    __device__ int active_sphere_count() const {
        if (sphere_count <= 0)
            return 0;
        return sphere_count > MAX_SCENE_LIGHTS ? MAX_SCENE_LIGHTS : sphere_count;
    }

    __device__ int active_rectangle_count() const {
        if (rectangle_count <= 0)
            return 0;
        return rectangle_count > MAX_SCENE_LIGHTS ? MAX_SCENE_LIGHTS : rectangle_count;
    }

    __device__ int active_light_count() const { return active_sphere_count() + active_rectangle_count(); }

    __device__ float value(const vec& direction) const {
        const int spheres = active_sphere_count();
        const int rectangles = active_rectangle_count();
        const int total = spheres + rectangles;
        if (total == 0) {
            // generate() uses a uniform-sphere fallback when no lights exist.
            return 1.0f / (4.0f * PI);
        }

        float weighted_pdf = 0.0f;
        if (spheres > 0) {
            const multi_sphere_pdf sphere_part(origin, spheres);
            weighted_pdf += float(spheres) * sphere_part.value(direction);
        }
        if (rectangles > 0) {
            const multi_rectangle_pdf rectangle_part(origin, rectangles);
            weighted_pdf += float(rectangles) * rectangle_part.value(direction);
        }
        return weighted_pdf / float(total);
    }

    __device__ vec generate(curandState* local_state) const {
        const int spheres = active_sphere_count();
        const int rectangles = active_rectangle_count();
        const int total = spheres + rectangles;
        if (total == 0) {
            return random_unit_sphere(local_state); // defensive fallback only
        }

        int selected = uniform_index(total, local_state);

        // Selecting a type in proportion to its count, followed by uniform
        // selection within that type, gives every emitter probability 1/total.
        if (selected < spheres) {
            multi_sphere_pdf sphere_part(origin, spheres);
            return sphere_part.generate(local_state);
        }

        multi_rectangle_pdf rectangle_part(origin, rectangles);
        return rectangle_part.generate(local_state);
    }
};

class multi_mixture_pdf {
public:
    cosine_pdf cosine_part;
    multi_scene_light_pdf light_part;

    __device__ multi_mixture_pdf(const cosine_pdf& cosine, const multi_scene_light_pdf& lights)
        : cosine_part(cosine), light_part(lights.origin, lights.sphere_count, lights.rectangle_count) {}

    // Preserve compatibility with code that previously supplied only spheres.
    __device__ multi_mixture_pdf(const cosine_pdf& cosine, const multi_sphere_pdf& spheres)
        : cosine_part(cosine), light_part(spheres.origin, spheres.active_light_count(), 0) {}

    // Also allow a scene with rectangular lights only.
    __device__ multi_mixture_pdf(const cosine_pdf& cosine, const multi_rectangle_pdf& rectangles)
        : cosine_part(cosine), light_part(rectangles.origin, 0, rectangles.active_light_count()) {}

    __device__ float value(const vec& direction) const {
        // With no registered lights, the sampling distribution is cosine-only.
        // Its reported PDF must exactly match the distribution generate() uses.
        if (light_part.active_light_count() == 0) {
            return cosine_part.value(direction);
        }
        return 0.5f * cosine_part.value(direction) + 0.5f * light_part.value(direction);
    }

    __device__ vec generate(curandState* local_state) {
        // Do not generate a fake spherical direction when no lights exist:
        // that would make generate() disagree with value().
        if (light_part.active_light_count() == 0) {
            return cosine_part.generate(local_state);
        }

        if (curand_uniform(local_state) < 0.5f) {
            return cosine_part.generate(local_state);
        }
        return light_part.generate(local_state);
    }
};
#endif
