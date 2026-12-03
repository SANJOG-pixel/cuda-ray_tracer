#ifndef BVH_NODE_H
#define BVH_NODE_H

#include "hittable.h"
#include "aabb.h"
#include <curand_kernel.h>
#include <new>

// Choose uniformly among the X, Y, and Z axes.

__device__ inline int random_axis(curandState* local_state) {
    return curand(local_state) % 3;
}

// Compare the lower bounds along the selected axis.
__device__ inline bool compare(hittable* a, hittable* b, int axis) {

    aabb box_a, box_b;

    a->bounding_box(box_a);
    b->bounding_box(box_b);

    if (axis == 0) {
        return box_a.min().x() < box_b.min().x();
    } else if (axis == 1) {
        return box_a.min().y() < box_b.min().y();
    } else {
        return box_a.min().z() < box_b.min().z();
    }
}

// Sort objects in the half-open range [start, end).
__device__ inline void sort_objects(hittable** src_objects, int start, int end, int axis) {
    int left = start;
    int right = end - 1;

    if (left >= right)
        return;

    hittable* pivot = src_objects[left + (right - left) / 2];

    while (left <= right) {
        while (compare(src_objects[left], pivot, axis)) {
            left++;
        }
        while (compare(pivot, src_objects[right], axis)) {
            right--;
        }

        if (left <= right) {

            hittable* temp = src_objects[left];
            src_objects[left] = src_objects[right];
            src_objects[right] = temp;
            left++;
            right--;
        }
    }

    sort_objects(src_objects, start, right + 1, axis);
    sort_objects(src_objects, left, end, axis);
}

class bvh_node : public hittable {
public:
    hittable* left;
    hittable* right;
    aabb box;

    __host__ __device__ bvh_node() : left(nullptr), right(nullptr), box() {}

    __host__ __device__ bvh_node(hittable* l, hittable* r, aabb b) : left(l), right(r), box(b) {}

    __host__ __device__ virtual bool
    hit(const ray& r, float t_min, float t_max, hit_record& rec, curandState* local_state) const override {

        if (!left || !right || !box.hit(r, t_min, t_max)) {
            return false;
        }
        // A single-object leaf stores the same child in both slots.
        if (left == right) {
            return left->hit(r, t_min, t_max, rec, local_state);
        }

        bool hit_left = left->hit(r, t_min, t_max, rec, local_state);

        // After a left-child hit, the right child can only replace it with a closer hit.

        float closest_allowed = hit_left ? rec.t : t_max;

        bool hit_right = right->hit(r, t_min, closest_allowed, rec, local_state);

        return hit_left || hit_right;
    }

    __host__ __device__ static aabb surrounding_box(const aabb& box0, const aabb& box1) {
        vec small(
            fminf(box0.min().x(), box1.min().x()),
            fminf(box0.min().y(), box1.min().y()),
            fminf(box0.min().z(), box1.min().z())
        );

        vec large(
            fmaxf(box0.max().x(), box1.max().x()),
            fmaxf(box0.max().y(), box1.max().y()),
            fmaxf(box0.max().z(), box1.max().z())
        );

        return aabb(small, large);
    }

    __host__ __device__ virtual bool bounding_box(aabb& output_box) const override {
        output_box = box;
        return left && right && box.valid();
    }
};

struct alignas(bvh_node) bvh_slot {
    unsigned char bytes[sizeof(bvh_node)];
};

__device__ inline bvh_node* build_bvh_range(
    hittable** objects,
    int start,
    int end,
    curandState* state,
    bvh_slot* pool,
    int capacity,
    int& used
) {
    if (used >= capacity)
        return nullptr;
    const int span = end - start;
    sort_objects(objects, start, end, random_axis(state));
    hittable* left = objects[start];
    hittable* right = span == 1 ? left : objects[start + 1];
    if (span > 2) {
        const int mid = start + span / 2;
        left = build_bvh_range(objects, start, mid, state, pool, capacity, used);
        if (!left)
            return nullptr;
        right = build_bvh_range(objects, mid, end, state, pool, capacity, used);
        if (!right || used >= capacity)
            return nullptr;
    }
    aabb a, b;
    if (!left->bounding_box(a) || !right->bounding_box(b))
        return nullptr;
    return new (pool[used++].bytes) bvh_node(left, right, bvh_node::surrounding_box(a, b));
}

__device__ inline bvh_node*
build_bvh(hittable** objects, int start, int end, curandState* state, bvh_slot* pool, int capacity, int& used) {
    if (!objects || !state || !pool || start < 0 || end <= start || used < 0 || used >= capacity)
        return nullptr;
    for (int i = start; i < end; ++i) {
        aabb box;
        if (!objects[i] || !objects[i]->bounding_box(box) || !box.valid())
            return nullptr;
    }
    return build_bvh_range(objects, start, end, state, pool, capacity, used);
}

__device__ inline void destroy_bvh(bvh_slot* pool, int used) {
    while (used > 0)
        reinterpret_cast<bvh_node*>(pool[--used].bytes)->~bvh_node();
}
#endif
