#ifndef TRIANGLE_H
#define TRIANGLE_H
#include "ray.h"
#include "hittable.h"
#include "aabb.h"
#include "random.h"
class material;

class triangle : public hittable {
public:
    vec v0, v1, v2;
    vec edge1, edge2;
    vec face_normal;
    material* mat_ptr;

    __host__ __device__ triangle() : v0(), v1(), v2(), edge1(), edge2(), face_normal(), mat_ptr(nullptr) {}

    __host__ __device__ triangle(vec a, vec b, vec c, material* m)
        : v0(a), v1(b), v2(c), edge1(b - a), edge2(c - a), mat_ptr(m) {
        double u[3], v[3], n[3];
        for (int i = 0; i < 3; ++i) {
            u[i] = double(b[i]) - a[i];
            v[i] = double(c[i]) - a[i];
        }
        for (int i = 0; i < 3; ++i)
            n[i] = u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3];
        const double length = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (length > 0 && finite_vec(a) && finite_vec(b) && finite_vec(c))
            face_normal = vec(float(n[0] / length), float(n[1] / length), float(n[2] / length));
    }

    __host__ __device__ virtual bool
    hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState* local_state) const override;

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        if (!valid_direction(face_normal))
            return false;
        vec min_point(
            fminf(v0.x(), fminf(v1.x(), v2.x())),
            fminf(v0.y(), fminf(v1.y(), v2.y())),
            fminf(v0.z(), fminf(v1.z(), v2.z()))
        );

        vec max_point(
            fmaxf(v0.x(), fmaxf(v1.x(), v2.x())),
            fmaxf(v0.y(), fmaxf(v1.y(), v2.y())),
            fmaxf(v0.z(), fmaxf(v1.z(), v2.z()))
        );

        output_box = outward_box(min_point, max_point);

        return true;
    }
};

__host__ __device__ inline bool
triangle::hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState*) const {
    if (!valid_direction(face_normal) || !finite_vec(r.origin()) || !valid_direction(r.direction()) ||
        !(t_min <= t_max))
        return false;
    int kz = 0;
    for (int i = 1; i < 3; ++i)
        if (fabsf(r.direction()[i]) > fabsf(r.direction()[kz]))
            kz = i;
    const int kx = (kz + 1) % 3, ky = (kx + 1) % 3;
    const double dz = r.direction()[kz], sx = r.direction()[kx] / dz, sy = r.direction()[ky] / dz;
    const vec vertices[] = {v0, v1, v2};
    double x[3], y[3], z[3];
    for (int i = 0; i < 3; ++i) {
        const double depth = double(vertices[i][kz]) - r.origin()[kz];
        x[i] = (double(vertices[i][kx]) - r.origin()[kx]) - sx * depth;
        y[i] = (double(vertices[i][ky]) - r.origin()[ky]) - sy * depth;
        z[i] = depth / dz;
    }
    // Identical shared endpoints produce opposite edge signs under reversal.
    double edge[3];
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        volatile double product = x[j] * y[k];
        volatile double reversed = y[j] * x[k];
        edge[i] = product - reversed;
    }
    if ((edge[0] < 0 || edge[1] < 0 || edge[2] < 0) && (edge[0] > 0 || edge[1] > 0 || edge[2] > 0))
        return false;
    const double determinant = edge[0] + edge[1] + edge[2];
    if (determinant == 0)
        return false;
    const double t = (edge[0] * z[0] + edge[1] * z[1] + edge[2] * z[2]) / determinant;
    const float rounded = float(t);
    if (!(rounded >= t_min && rounded <= t_max && fabsf(rounded) <= FLT_MAX))
        return false;
    rec.p =
        vec(float(fma(t, double(r.direction().x()), double(r.origin().x()))),
            float(fma(t, double(r.direction().y()), double(r.origin().y()))),
            float(fma(t, double(r.direction().z()), double(r.origin().z()))));
    if (!finite_vec(rec.p))
        return false;
    rec.exact_plane_axis = -1;
    rec.t = rounded;
    rec.set_face_normal(r, face_normal);
    rec.mat = mat_ptr;
    rec.emitter_id = rec.face_id = -1;
    return true;
}
#endif
