#ifndef HITTABLE_H
#define HITTABLE_H

#include"ray.h"
#include "aabb.h"
#include "random.h"
class material;

struct hit_record {
    vec p;
    vec normal;
    float t;
    bool front_face;
    material* mat;
    int emitter_id = -1;
    int face_id = -1;
    // Axis of a directly reconstructed, exactly representable cuboid plane.
    int exact_plane_axis = -1;

    __host__ __device__ inline void set_face_normal(const ray& r, const vec& outward_normal) {
        front_face =
            (double(r.direction().x()) * outward_normal.x() + double(r.direction().y()) * outward_normal.y() +
             double(r.direction().z()) * outward_normal.z()) < 0.0f;
        normal = front_face ? outward_normal : -outward_normal;
    }
};

class hittable {
public:
    __host__ __device__ virtual bool
    hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState* local_state) const = 0;

    __host__ __device__ virtual bool boundary_interval(const ray&, double&, double&) const { return false; }

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const = 0;

    __host__ __device__ virtual ~hittable(){};
};
#endif