#ifndef CAMERA_H
#define CAMERA_H
#include "ray.h"
#include "vec.h"
#include "random.h"

__device__ inline vec random_unit_disk(curandState* local_state) {
    while (true) {
        vec p = vec(random_float(-1.0f, 1.0f, local_state), random_float(-1.0f, 1.0f, local_state), 0.0f);

        if (p.length_squared() >= 1)
            continue;
        return p;
    }
}

class camera {
public:
    vec origin;
    vec lower_left_corner;
    vec horizontal;
    vec vertical;
    vec u, v, w; // u points right, v points up, and w points backward.

    float focus_dist;
    float lens_radius = 0;
    bool valid = false;

    __host__ __device__
    camera(vec lookfrom, vec lookat, vec vup, float vfov, float aspect_ratio, float aperture, float focus_dist)
        : focus_dist(focus_dist) {

        if (!finite_vec(lookfrom) || !finite_vec(lookat) || !finite_vec(vup) ||
            !(vfov > 0 && vfov < 180 && aspect_ratio > 0 && aspect_ratio <= FLT_MAX && aperture >= 0 &&
              aperture <= FLT_MAX && focus_dist > 0 && focus_dist <= FLT_MAX))
            return;
        float theta = vfov * (3.14159265f / 180.0f);
        float h = tan(theta / 2.0f); // Half the viewport height at unit distance.
        float viewport_height = 2.0f * h;
        float viewport_width = aspect_ratio * viewport_height;

        // Orthonormal camera basis.
        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup, w));
        v = cross(w, u);

        origin = lookfrom;
        horizontal = viewport_width * focus_dist * u;
        vertical = viewport_height * focus_dist * v;
        lower_left_corner = origin - (horizontal / 2.0f) - (vertical / 2.0f) - (focus_dist * w);

        // The lens offset uses the aperture radius.

        lens_radius = aperture / 2.0f;
        valid = valid_direction(u) && valid_direction(w) && finite_vec(lower_left_corner) &&
                valid_direction(horizontal) && valid_direction(vertical);
    }

    __device__ ray get_ray(float s, float t, curandState* local_state) const {
        if (!valid)
            return ray();
        if (lens_radius <= 0.0f) {
            return ray(origin, unit_vector(lower_left_corner + s * horizontal + t * vertical - origin));
        }
        vec rd = lens_radius * random_unit_disk(local_state);
        vec offset = rd.x() * u + rd.y() * v;

        return ray(
            origin + offset,
            unit_vector(lower_left_corner + s * horizontal + t * vertical - origin - offset)
        );
    }
};
#endif