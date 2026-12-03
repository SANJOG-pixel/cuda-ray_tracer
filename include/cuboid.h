#ifndef CUBOID_H
#define CUBOID_H
#include"hittable.h"
#include"ray.h"
#include  "aabb.h"
#include "random.h"
#include <utility>
#include <cfloat>
class material;

template <typename T> __host__ __device__ inline void device_swap(T& a, T& b) {
    T temp = a;
    a = b;
    b = temp;
}

class cuboid : public hittable {
public:
    vec min_bounds;
    vec max_bounds;
    int emitter_id = -1;
    material* mat_ptr;

    __host__ __device__ cuboid() : min_bounds(), max_bounds(), mat_ptr(nullptr) {}

    __host__ __device__ cuboid(vec min_b, vec max_b, material* m)
        : min_bounds(min_b), max_bounds(max_b), mat_ptr(m) {}

    __host__ __device__ virtual bool
    hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState* local_state) const override;

    __host__ __device__ bool slab_interval(const ray&, double&, double&, vec&, vec&) const;

    __host__ __device__ bool boundary_interval(const ray& r, double& lo, double& hi) const override {
        vec entry, exit;
        return slab_interval(r, lo, hi, entry, exit);
    }

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        // Reject invalid bounds rather than inserting an inverted AABB into the BVH.
        // The <= form also rejects NaN coordinates.
        if (!finite_vec(min_bounds) || !finite_vec(max_bounds) || !(min_bounds.x() < max_bounds.x()) ||
            !(min_bounds.y() < max_bounds.y()) || !(min_bounds.z() < max_bounds.z())) {
            return false;
        }

        output_box = outward_box(min_bounds, max_bounds);
        return true;
    }
};

__host__ __device__ inline bool
cuboid::slab_interval(const ray& r, double& t_enter, double& t_exit, vec& enter_normal, vec& exit_normal)
    const {
    if (!finite_vec(r.origin()) || !valid_direction(r.direction()))
        return false;
    t_enter = -INFINITY;
    t_exit = INFINITY;
    bool has_nonparallel_axis = false;
    for (int axis = 0; axis < 3; ++axis) {
        const float lower = min_bounds[axis];
        const float upper = max_bounds[axis];
        const float origin = r.origin()[axis];
        const float direction = r.direction()[axis];

        // Reject invalid bounds and NaN ray components before they can leave
        // the entry/exit values unchanged and produce a zero-normal hit.
        if (!(lower < upper) || !(fabsf(lower) <= FLT_MAX && fabsf(upper) <= FLT_MAX)) {
            return false;
        }

        if (direction == 0) {
            // A parallel ray misses if its origin is outside this slab.
            if (origin < lower || origin > upper) {
                return false;
            }
            // Otherwise this axis imposes no finite entry/exit constraint.
            continue;
        }

        has_nonparallel_axis = true;

        double t_near = (double(lower) - origin) / direction;
        double t_far = (double(upper) - origin) / direction;

        vec near_normal(0.0f, 0.0f, 0.0f);
        vec far_normal(0.0f, 0.0f, 0.0f);
        near_normal[axis] = -1.0f; // outward normal of the lower face
        far_normal[axis] = 1.0f;   // outward normal of the upper face

        // Ensure near/far are ordered by t, while keeping their normals paired.
        if (t_near > t_far) {
            device_swap(t_near, t_far);
            device_swap(near_normal, far_normal);
        }

        // The latest entering slab determines the entry face.
        if (t_near > t_enter) {
            t_enter = t_near;
            enter_normal = near_normal;
        }

        // The earliest exiting slab determines the exit face.
        if (t_far < t_exit) {
            t_exit = t_far;
            exit_normal = far_normal;
        }

        // A zero-width (tangent) interval is not treated as a solid-volume hit.
        if (t_exit <= t_enter) {
            return false;
        }
    }
    // A zero direction vector is not a ray and has no well-defined surface hit.
    if (!has_nonparallel_axis) {
        return false;
    }

    return true;
}

__host__ __device__ inline bool
cuboid::hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState*) const {
    double t_enter, t_exit;
    vec enter_normal, exit_normal;
    if (!(t_min <= t_max) || !slab_interval(r, t_enter, t_exit, enter_normal, exit_normal))
        return false;
    double surface_t;
    vec outward_normal;

    // If the entry is inside the requested interval, return the near surface.
    // Otherwise the interval starts inside the box (or after entry), so the
    // next valid surface is the exit. Crucially, never fabricate t_min as a hit.
    if (float(t_enter) >= t_min) {
        surface_t = t_enter;
        outward_normal = enter_normal;
    } else {
        surface_t = t_exit;
        outward_normal = exit_normal;
    }

    const float hit_t = float(surface_t);
    if (!(hit_t >= t_min && hit_t <= t_max && fabsf(hit_t) <= FLT_MAX)) {
        return false;
    }

    // Defensive check: a valid surface hit must have a face normal.
    if (!(outward_normal.length_squared() > 0.0f)) {
        return false;
    }

    rec.t = hit_t;
    for (int axis = 0; axis < 3; ++axis) {
        if (outward_normal[axis] != 0)
            rec.p[axis] = outward_normal[axis] > 0 ? max_bounds[axis] : min_bounds[axis];
        else
            rec.p[axis] = float(fma(surface_t, double(r.direction()[axis]), double(r.origin()[axis])));
    }
    if (!finite_vec(rec.p))
        return false;
    rec.set_face_normal(r, outward_normal);
    rec.mat = mat_ptr;
    rec.emitter_id = emitter_id;
    for (int i = 0; i < 3; ++i)
        if (outward_normal[i] != 0) {
            rec.face_id = 2 * i + (outward_normal[i] > 0);
            rec.exact_plane_axis = i;
        }
    return true;
}
#endif
