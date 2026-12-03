#ifndef MATERIAL_H
#define MATERIAL_H
#include"ray.h"
#include "hittable.h"
#include "random.h"

__device__ inline float ggx_distribution(const vec& n, const vec& h, float roughness) {
    roughness = fmaxf(roughness, 0.001f);
    float alpha = roughness * roughness;
    float alpha_sq = alpha * alpha;

    const float cosine = fminf(1.0f, fmaxf(0.0f, dot(n, h)));
    const float sine2 = cross(n, h).length_squared();
    const float denominator = sine2 + alpha_sq * cosine * cosine;
    return denominator > 0 ? alpha_sq / (3.14159265359f * denominator * denominator) : 0.0f;
}

__host__ __device__ inline vec reflect(const vec& v, const vec& n) {
    return v - 2.0f * dot(v, n) * n;
}

__host__ __device__ inline vec refract(const vec& r_in, const vec& n, float refraction_ratio) {
    float cos_theta = fmin(dot(-r_in, n), 1.0f);
    vec r_out_perp = refraction_ratio * (r_in + cos_theta * n);
    vec r_out_parallel = -sqrtf(fmaxf(0.0f, 1.0f - r_out_perp.length_squared())) * n;

    return (r_out_parallel + r_out_perp);
}

// Schlick approximation for the probability of specular reflection.
__host__ __device__ inline float schlick(float cosine, float ref_idx) {
    float r0 = (1 - ref_idx) / (1 + ref_idx);
    r0 = r0 * r0;
    float reflectance = r0 + ((1 - r0) * powf((1.0f - cosine), 5));

    return reflectance;
}

// Component-wise Schlick approximation for colored reflectance.
__device__ inline vec metal_schilick(float cosine, const vec& f0) {
    float power_term = powf((1.0f - cosine), 5);
    return f0 + (vec(1.0f, 1.0f, 1.0f) - f0) * power_term;
}

__device__ inline float smith_ggx(float NdotW, float alpha) {
    NdotW = fmaxf(NdotW, 0.0f);
    float NdotW_sq = NdotW * NdotW;

    float denominator = NdotW + sqrtf(NdotW_sq + alpha * alpha * (1.0f - NdotW_sq));

    return (2.0f * NdotW) / denominator;
}

__device__ inline vec
cook_torrance_brdf(const vec& n, const vec& wi, const vec& wo, const vec& f0, float roughness) {
    float NdotL = fmaxf(dot(n, wi), 0.0f);
    float NdotV = fmaxf(dot(n, wo), 0.0f);

    if (NdotV <= 0.0f || NdotL <= 0.0f)
        return vec(0.0f, 0.0f, 0.0f);

    vec h = unit_vector(wi + wo);

    float VdotH = fmaxf(dot(wo, h), 0.0f);
    roughness = fmaxf(roughness, 0.001f);
    float alpha = roughness * roughness;

    float D = ggx_distribution(n, h, roughness);

    vec F = metal_schilick(VdotH, f0);

    const float l = NdotL + sqrtf(NdotL * NdotL + alpha * alpha * fmaxf(0.0f, 1 - NdotL * NdotL));
    const float v = NdotV + sqrtf(NdotV * NdotV + alpha * alpha * fmaxf(0.0f, 1 - NdotV * NdotV));

    // Cook-Torrance denominator for the incident and outgoing directions.
    return F * (D / (l * v));
}

__device__ inline vec sample_half_vector(const vec& n, float roughness, curandState* local_state) {
    roughness = fmaxf(roughness, 0.001f);
    float alpha = roughness * roughness;

    float r1 = random_float(local_state);
    float r2 = random_float(local_state);

    float phi = 2 * r1 * 3.14159265359f;
    const float radial = alpha * alpha * r2;
    const float denominator = (1 - r2) + radial;
    const float cos_theta = sqrtf((1 - r2) / denominator);
    const float sin_theta = sqrtf(radial / denominator);

    vec h_local(sin_theta * cosf(phi), sin_theta * sinf(phi), cos_theta);

    vec up = (fabsf(n.z()) < 0.999f) ? vec(0.0f, 0.0f, 1.0f) : vec(1.0f, 0.0f, 0.0f);

    vec tangent = unit_vector(cross(up, n));
    vec bitangent = cross(n, tangent);

    return unit_vector(tangent * h_local.x() + bitangent * h_local.y() + n * h_local.z());
}

__device__ inline float ggx_pdf(const vec& n, const vec& h, const vec& wo, float roughness) {
    roughness = fmaxf(roughness, 0.001f);

    float NdotH = fmaxf(0.0f, dot(n, h));
    float VdotH = fmaxf(0.0f, dot(wo, h));

    if (NdotH <= 0.0f || VdotH <= 0.0f)
        return 0.0f;

    float D = ggx_distribution(n, h, roughness);
    // Reflection PDF for a half-vector sampled from the GGX normal distribution.
    return (D * NdotH) / (4 * VdotH);
}

// Heitz, JCGT 7(4), 2018: project the stretched view onto a hemisphere.
__device__ inline vec sample_visible_ggx(const vec& n, const vec& view, float roughness, float u, float v) {
    const float alpha = roughness * roughness;
    const vec up = fabsf(n.z()) < 0.999f ? vec(0, 0, 1) : vec(1, 0, 0);
    const vec x = unit_vector(cross(up, n));
    const vec y = cross(n, x);
    const vec stretched = unit_vector(vec(alpha * dot(view, x), alpha * dot(view, y), dot(view, n)));
    const float length2 = stretched.x() * stretched.x() + stretched.y() * stretched.y();
    const vec t1 = length2 > 0 ? vec(-stretched.y(), stretched.x(), 0) / sqrtf(length2) : vec(1, 0, 0);
    const vec t2 = cross(stretched, t1);
    const float radius = sqrtf(u);
    const float phi = 2.0f * 3.14159265359f * v;
    const float a = radius * cosf(phi);
    const float b_disk = radius * sinf(phi);
    const float s = 0.5f * (1.0f + stretched.z());
    const float b = (1 - s) * sqrtf(fmaxf(0, 1 - a * a)) + s * b_disk;
    const vec h = a * t1 + b * t2 + sqrtf(fmaxf(0, 1 - a * a - b * b)) * stretched;
    return unit_vector(alpha * h.x() * x + alpha * h.y() * y + fmaxf(0, h.z()) * n);
}

__device__ inline float
visible_ggx_reflection_pdf(const vec& n, const vec& h, const vec& view, float roughness) {
    const float cosine = dot(n, view);
    if (!(cosine > 0 && dot(n, h) > 0 && dot(view, h) > 0))
        return 0;
    const float alpha = roughness * roughness;
    // p(h)=D(h) G1(view) (view.h)/(n.view). Reflection divides by 4(view.h).
    const float root = sqrtf(cosine * cosine + alpha * alpha * fmaxf(0, 1 - cosine * cosine));
    return 0.5f * ggx_distribution(n, h, roughness) / (cosine + root);
}

class material {
public:
    __device__ virtual bool
    scatter(const ray& r_in, const hit_record& rec, vec& attenuation, ray& scattered, curandState* local_state)
        const = 0;

    __device__ virtual vec emitted() const { return vec(0.0f, 0.0f, 0.0f); }

    __device__ virtual vec evaluate_brdf(const vec& wi, const vec& wo, const hit_record& rec) const {
        return vec(0.0f, 0.0f, 0.0f);
    }

    __device__ virtual bool uses_pdf_sampling() const { return false; }

    __device__ virtual bool is_volumetric() const { return false; }

    __device__ virtual float directional_pdf(const hit_record&, const vec&, const vec&) const { return 0; }

    __device__ virtual bool is_delta() const { return false; }

    __device__ virtual ~material() {}
};

class lambertian : public material {
public:
    vec albedo;

    __device__ lambertian(const vec& a) : albedo(a) {}

    __device__ virtual bool
    scatter(const ray& r_in, const hit_record& rec, vec& attenuation, ray& scattered, curandState* local_state)
        const override {
        vec scatter_dirn = rec.normal + random_unit_sphere(local_state);

        if (!valid_direction(scatter_dirn))
            return false;
        attenuation = albedo;
        scattered = ray(rec.p, scatter_dirn);

        return true;
    }

    __device__ virtual vec evaluate_brdf(const vec& wi, const vec& wo, const hit_record& rec) const override {
        return albedo / 3.14159265359f;
    }

    __device__ float directional_pdf(const hit_record& rec, const vec&, const vec& wi) const override {
        return fmaxf(0, dot(unit_vector(rec.normal), wi)) / 3.14159265359f;
    }

    __device__ virtual bool uses_pdf_sampling() const override { return true; }
};

class emit_light : public material {
public:
    vec emit_color;

    __device__ emit_light(const vec& e) : emit_color(e) {}

    __device__ bool
    scatter(const ray& r_in, const hit_record& rec, vec& attenuation, ray& scattered, curandState* local_state)
        const override {
        return false;
    }

    __device__ vec emitted() const override { return emit_color; }
};

class metal : public material {
public:
    vec albedo;
    float roughness;

    __device__ metal(const vec& a, float r) : albedo(a), roughness(fminf(fmaxf(r, 0.001f), 1.0f)) {}

    __device__ virtual bool
    scatter(const ray& r_in, const hit_record& rec, vec& attenuation, ray& scattered, curandState* local_state)
        const override {
        // Direction from the hit back toward the previous bounce.
        vec wi = -unit_vector(r_in.direction());

        const float u = random_float(local_state);
        const float v = random_float(local_state);
        if (!(dot(rec.normal, wi) > 0))
            return false;
        const vec h = sample_visible_ggx(rec.normal, wi, roughness, u, v);

        vec wo = unit_vector(reflect(-wi, h));

        float NdotV = fmaxf(0.0f, dot(rec.normal, wo));
        if (NdotV <= 0.0f)
            return false;

        float pdf = directional_pdf(rec, wi, wo);
        if (!(pdf > 0 && pdf <= FLT_MAX))
            return false;

        vec brdf = cook_torrance_brdf(rec.normal, wi, wo, albedo, roughness);

        // Monte Carlo throughput weight: BRDF times cosine divided by the sampling PDF.
        attenuation = brdf * (NdotV / pdf);
        scattered = ray(rec.p, wo);
        return true;
    }

    __device__ float directional_pdf(const hit_record& rec, const vec& view, const vec& wi) const override {
        if (!(dot(rec.normal, wi) > 0 && dot(rec.normal, view) > 0))
            return 0;
        return visible_ggx_reflection_pdf(rec.normal, unit_vector(view + wi), view, roughness);
    }

    __device__ virtual vec evaluate_brdf(const vec& wi, const vec& wo, const hit_record& rec) const override {
        return cook_torrance_brdf(rec.normal, wi, wo, albedo, roughness);
    }
};

class dielectric : public material {
public:
    float ir;

    __device__ dielectric(float refractive_idx) : ir(refractive_idx) {}

    __device__ virtual bool
    scatter(const ray& r_in, const hit_record& rec, vec& attenuation, ray& scattered, curandState* local_state)
        const override {
        const vec incoming = unit_vector(r_in.direction());
        if (!(ir > 0 && ir <= FLT_MAX) || !valid_direction(incoming))
            return false;
        const double eta = rec.front_face ? 1.0 / ir : double(ir);
        const double cosine = fmin(1.0, fmax(0.0, double(dot(-incoming, rec.normal))));
        const vec tangent = incoming + float(cosine) * rec.normal;
        const double radicand = 1 - eta * eta * fmax(0.0, 1 - cosine * cosine);
        vec direction;
        attenuation = vec(1, 1, 1);
        if (radicand < 0 || (ir != 1 && schlick(float(cosine), ir) >= random_float(local_state))) {
            direction = reflect(incoming, rec.normal);
        } else {
            const double weight = eta * eta;
            if (!(weight <= FLT_MAX && float(weight) > 0))
                return false;
            attenuation = vec(float(weight), float(weight), float(weight));
            direction = unit_vector(float(eta) * tangent - float(sqrt(radicand)) * rec.normal);
        }
        if (!valid_direction(direction))
            return false;
        scattered = ray(rec.p, direction);
        return true;
    }

    __device__ bool is_delta() const override { return true; }
};

class isotropic : public material {
public:
    vec albedo;

    __device__ isotropic(vec a) : albedo(a) {}

    __device__ virtual bool
    scatter(const ray& r_in, const hit_record& rec, vec& attenuation, ray& scattered, curandState* local_state)
        const override {

        vec random_direction = random_unit_sphere(local_state);

        // Start the scattered ray at the medium interaction point.

        scattered = ray(rec.p, random_direction);

        attenuation = albedo;
        return true;
    }

    __device__ virtual vec evaluate_brdf(const vec& wi, const vec& wo, const hit_record& rec) const override {
        return albedo / (4.0f * 3.14159265359f); // isotropic phase function
    }

    __device__ float directional_pdf(const hit_record&, const vec&, const vec& wi) const override {
        return valid_direction(wi) ? 1.0f / (4.0f * 3.14159265359f) : 0;
    }

    __device__ virtual bool is_volumetric() const override { return true; }
};
#endif