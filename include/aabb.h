#ifndef AABB_H
#define AABB_H
#include "ray.h"

class aabb {
public:
    vec minimum;
    vec maximum;

    __device__ __host__ aabb() : minimum(), maximum() {}

    __device__ __host__ aabb(const vec& a, const vec& b) : minimum(a), maximum(b) {}

    __device__ __host__ const vec& min() const { return minimum; }

    __device__ __host__ const vec& max() const { return maximum; }

    __device__ __host__ bool valid() const {
        return finite_vec(minimum) && finite_vec(maximum) && minimum.x() <= maximum.x() &&
               minimum.y() <= maximum.y() && minimum.z() <= maximum.z();
    }

    __device__ __host__ inline bool hit(const ray& r, float t_min, float t_max) const {
        if (!valid() || !finite_vec(r.origin()) || !finite_vec(r.direction()) || !(t_min <= t_max))
            return false;
        // The primitive returns a rounded float t. Enclose its rounding cell.
        double lo = nextafterf(t_min, -INFINITY), hi = nextafterf(t_max, INFINITY);
        for (int axis = 0; axis < 3; ++axis) {
            const double o = r.origin()[axis], d = r.direction()[axis];
            if (d == 0) {
                if (o < minimum[axis] || o > maximum[axis])
                    return false;
                continue;
            }
            const double a = (minimum[axis] - o) / d, b = (maximum[axis] - o) / d;
            lo = fmax(lo, nextafter(fmin(a, b), -double(INFINITY)));
            hi = fmin(hi, nextafter(fmax(a, b), double(INFINITY)));
            if (lo > hi)
                return false;
        }
        return true;
    }
};

__host__ __device__ inline float outward_bound(double x, float direction) {
    const float rounded = static_cast<float>(x);
    const float next = nextafterf(rounded, direction);
    return fabsf(next) <= FLT_MAX ? next : rounded;
}

__host__ __device__ inline aabb outward_box(const vec& lo, const vec& hi) {
    return aabb(
        vec(outward_bound(lo.x(), -INFINITY), outward_bound(lo.y(), -INFINITY), outward_bound(lo.z(), -INFINITY)
        ),
        vec(outward_bound(hi.x(), INFINITY), outward_bound(hi.y(), INFINITY), outward_bound(hi.z(), INFINITY))
    );
}
#endif
