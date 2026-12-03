#ifndef CONSTANT_MEDIUM_H
#define CONSTANT_MEDIUM_H
#include "hittable.h"
#include "material.h"

class constant_medium : public hittable {
    hittable* boundary;
    material* phase;
    float density;

public:
    __host__ __device__ constant_medium(hittable* b, float d, material* m)
        : boundary(b), phase(m), density(d) {}

    __host__ __device__ bool bounding_box(aabb& box) const override {
        return boundary && phase && density > 0 && density <= FLT_MAX && boundary->bounding_box(box);
    }

    __host__ __device__ bool flight(const ray& r, float lo, float hi, float u, hit_record& rec) const {
        double entry, exit;
        if (!boundary || !phase || !(density > 0 && density <= FLT_MAX && u > 0 && u <= 1) || !(lo <= hi) ||
            !boundary->boundary_interval(r, entry, exit))
            return false;
        entry = fmax(entry, fmax(lo, 0.0));
        exit = fmin(exit, hi);
        if (!(exit > entry))
            return false;
        const double x = r.direction().x(), y = r.direction().y(), z = r.direction().z();
        const double t = entry - log(double(u)) / (density * sqrt(x * x + y * y + z * z));
        if (!(t < exit && fabs(t) <= FLT_MAX))
            return false;
        rec.exact_plane_axis = -1;
        rec.t = float(t);
        rec.p = r.parametric_eqn(rec.t);
        rec.normal = vec(1, 0, 0);
        rec.front_face = true;
        rec.mat = phase;
        rec.emitter_id = rec.face_id = -1;
        return finite_vec(rec.p);
    }

    __host__ __device__ bool
    hit(const ray& r, float lo, float hi, hit_record& rec, curandState* state) const override {
#if defined(__CUDA_ARCH__)
        return state && flight(r, lo, hi, curand_uniform(state), rec);
#else
        (void)r;
        (void)lo;
        (void)hi;
        (void)rec;
        (void)state;
        return false;
#endif
    }
};
#endif
