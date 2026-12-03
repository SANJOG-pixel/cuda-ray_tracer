#ifndef SPHERE_H
#define SPHERE_H
#include"ray.h"
#include"hittable.h"
#include  "aabb.h"
#include "random.h"

class material;

class sphere : public hittable {
public:
    vec centre;
    float radius;
    int emitter_id = -1;
    material* mat_ptr;

    __host__ __device__ sphere() : centre(), radius(0.0f), mat_ptr(nullptr) {}

    __host__ __device__ sphere(vec cen, float r, material* m) : centre(cen), radius(r), mat_ptr(m) {}

    __host__ __device__ virtual bool
    hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState* local_state) const override;

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        if (!finite_vec(centre) || !(radius > 0 && radius <= FLT_MAX))
            return false;
        vec lo, hi;
        for (int axis = 0; axis < 3; ++axis) {
            lo[axis] = outward_bound(double(centre[axis]) - radius, -INFINITY);
            hi[axis] = outward_bound(double(centre[axis]) + radius, INFINITY);
        }
        output_box = aabb(lo, hi);
        return output_box.valid();
    }

    __host__ __device__ bool boundary_interval(const ray& r, double& near, double& far) const override {
        if (!(radius > 0 && radius <= FLT_MAX) || !finite_vec(centre) || !finite_vec(r.origin()) ||
            !valid_direction(r.direction()))
            return false;
        const double x = double(r.origin().x()) - centre.x(), y = double(r.origin().y()) - centre.y(),
                     z = double(r.origin().z()) - centre.z();
        const double dx = r.direction().x(), dy = r.direction().y(), dz = r.direction().z();
        const double a = dx * dx + dy * dy + dz * dz;
        const double along = -(x * dx + y * dy + z * dz) / a;
        const double cx = y * dz - z * dy, cy = z * dx - x * dz, cz = x * dy - y * dx;
        const double height = double(radius) * radius - (cx * cx + cy * cy + cz * cz) / a;
        if (!(height >= 0))
            return false;
        const double span = sqrt(height / a);
        near = along - span;
        far = along + span;
        return true;
    }
};

__host__ __device__ inline bool
sphere::hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState*) const {
    if (emitter_id >= 0 && emitter_id == r.sphere_emitter_to_skip())
        return false;
    double near, far;
    if (!boundary_interval(r, near, far) || !(t_min <= t_max))
        return false;
    double t = near;
    if (float(t) < t_min)
        t = far;
    const float rounded = float(t);
    if (!(rounded >= t_min && rounded <= t_max && fabsf(rounded) <= FLT_MAX))
        return false;
    vec point, normal;
    for (int i = 0; i < 3; ++i) {
        point[i] = float(fma(t, double(r.direction()[i]), double(r.origin()[i])));
        normal[i] = float(fma(t, double(r.direction()[i]), double(r.origin()[i]) - centre[i]) / radius);
    }
    normal = unit_vector(normal);
    if (!finite_vec(point) || !valid_direction(normal))
        return false;
    rec.exact_plane_axis = -1;
    rec.t = rounded;
    rec.p = point;
    rec.set_face_normal(r, normal);
    rec.mat = mat_ptr;
    rec.emitter_id = emitter_id;
    rec.face_id = -1;
    return true;
}
#endif
