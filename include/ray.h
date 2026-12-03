#ifndef RAY_H
#define RAY_H
#include "vec.h"
#include <cfloat>

class ray {
private:
    vec orig;
    vec dir;
    int skipped_sphere_emitter = -1;

public:
    __host__ __device__ ray() : orig(), dir() {}

    // P(t)=origin+t*direction; physical distance scales with |direction|.
    __host__ __device__ ray(const vec& origin, const vec& direction) : orig(origin), dir(direction) {}

    // Only a shadow segment with a validated near-side endpoint supplies this ID.
    __host__ __device__ ray(const vec& origin, const vec& direction, int emitter_to_skip)
        : orig(origin), dir(direction), skipped_sphere_emitter(emitter_to_skip) {}

    __host__ __device__ int sphere_emitter_to_skip() const { return skipped_sphere_emitter; }

    __host__ __device__ const vec& origin() const { return orig; }

    __host__ __device__ const vec& direction() const { return dir; }

    __host__ __device__ vec parametric_eqn(float t) const {
        return vec(fmaf(t, dir.x(), orig.x()), fmaf(t, dir.y(), orig.y()), fmaf(t, dir.z(), orig.z()));
    }
};
#endif