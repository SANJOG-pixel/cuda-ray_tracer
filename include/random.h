#ifndef RANDOM_H
#define RANDOM_H

#include <curand_kernel.h>
#include "vec.h"

__device__ inline float random_float(curandState* local_state) {
    return curand_uniform(local_state);
}

__device__ inline float random_float(float min, float max, curandState* local_state) {
    return min + (max - min) * curand_uniform(local_state);
}

// Rejection of incomplete bins makes all indices equiprobable.
__device__ inline unsigned uniform_index(unsigned count, curandState* state) {
    if (!count)
        return 0;
    const unsigned threshold = (0u - count) % count;
    unsigned value;
    do {
        value = curand(state);
    } while (value < threshold);
    return value % count;
}

// Rejection sampling inside the unit sphere.
__device__ inline vec random_unit_sphere(curandState* local_state) {
    while (true) {
        vec p =
            vec(random_float(-1.0f, 1.0f, local_state),
                random_float(-1.0f, 1.0f, local_state),
                random_float(-1.0f, 1.0f, local_state));
        float len_sq = p.length_squared();
        if (len_sq >= 1.0f || len_sq < 1e-8f)
            continue;

        return unit_vector(p);
    }
}

__device__ inline vec random_cosine_direction(curandState* local_state) {
    float r1 = curand_uniform(local_state);
    float r2 = curand_uniform(local_state);

    float phi = 2 * 3.14159265359f * r1;

    // The square root gives equal probability per unit disk area.
    float x = sqrtf(r2) * cosf(phi);
    float y = sqrtf(r2) * sinf(phi);

    // Malley's method: lift the disk sample onto the positive hemisphere.
    float z = sqrtf(1 - r2);
    return vec(x, y, z);
}

__device__ inline vec sample_light_point(const vec& centre, float radius, curandState* local_state) {
    return centre + radius * random_unit_sphere(local_state);
}

#endif