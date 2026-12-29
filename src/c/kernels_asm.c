/* Micro-kernel 4x8 en ensamblador para x86_64, x86, ARM64 y ARMv7.
 * tile[r*8+c] = sum_k pa[k*4+r] * pb[k*8+c]      (kc >= 1)
 */
#include "kernels.h"

#if !defined(ST_NO_ASM) && (defined(__GNUC__) || defined(__clang__))
#if defined(__x86_64__)
#define ST_ASM_X64 1
#elif defined(__i386__)
#define ST_ASM_X86 1
#elif defined(__aarch64__)
#define ST_ASM_A64 1
#elif defined(__arm__) && defined(__ARM_NEON)
#define ST_ASM_A32 1
#endif
#endif

#if defined(ST_ASM_X64)
static void uk_sse2(size_t kc, const float *pa, const float *pb, float *tile) {
    __asm__ volatile(
      "xorps %%xmm0, %%xmm0\n\t"
      "xorps %%xmm1, %%xmm1\n\t"
      "xorps %%xmm2, %%xmm2\n\t"
      "xorps %%xmm3, %%xmm3\n\t"
      "xorps %%xmm4, %%xmm4\n\t"
      "xorps %%xmm5, %%xmm5\n\t"
      "xorps %%xmm6, %%xmm6\n\t"
      "xorps %%xmm7, %%xmm7\n\t"
      "1:\n\t"
      "movups (%[b]), %%xmm8\n\t" "movups 16(%[b]), %%xmm9\n\t"
      "movss 0(%[a]), %%xmm10\n\t" "shufps $0, %%xmm10, %%xmm10\n\t" "movaps %%xmm10, %%xmm11\n\t"
      "mulps %%xmm8, %%xmm10\n\t"  "addps %%xmm10, %%xmm0\n\t"
      "mulps %%xmm9, %%xmm11\n\t"  "addps %%xmm11, %%xmm1\n\t"
      "movss 4(%[a]), %%xmm10\n\t" "shufps $0, %%xmm10, %%xmm10\n\t" "movaps %%xmm10, %%xmm11\n\t"
      "mulps %%xmm8, %%xmm10\n\t"  "addps %%xmm10, %%xmm2\n\t"
      "mulps %%xmm9, %%xmm11\n\t"  "addps %%xmm11, %%xmm3\n\t"
      "movss 8(%[a]), %%xmm10\n\t" "shufps $0, %%xmm10, %%xmm10\n\t" "movaps %%xmm10, %%xmm11\n\t"
      "mulps %%xmm8, %%xmm10\n\t"  "addps %%xmm10, %%xmm4\n\t"
      "mulps %%xmm9, %%xmm11\n\t"  "addps %%xmm11, %%xmm5\n\t"
      "movss 12(%[a]), %%xmm10\n\t" "shufps $0, %%xmm10, %%xmm10\n\t" "movaps %%xmm10, %%xmm11\n\t"
      "mulps %%xmm8, %%xmm10\n\t"  "addps %%xmm10, %%xmm6\n\t"
      "mulps %%xmm9, %%xmm11\n\t"  "addps %%xmm11, %%xmm7\n\t"
      "add $16, %[a]\n\t" "add $32, %[b]\n\t"
      "dec %[k]\n\t" "jnz 1b\n\t"
      "movups %%xmm0, 0(%[t])\n\t"
      "movups %%xmm1, 16(%[t])\n\t"
      "movups %%xmm2, 32(%[t])\n\t"
      "movups %%xmm3, 48(%[t])\n\t"
      "movups %%xmm4, 64(%[t])\n\t"
      "movups %%xmm5, 80(%[t])\n\t"
      "movups %%xmm6, 96(%[t])\n\t"
      "movups %%xmm7, 112(%[t])\n\t"
      : [a] "+r"(pa), [b] "+r"(pb), [k] "+r"(kc)
      : [t] "r"(tile)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
}

__attribute__((target("avx2,fma")))
static void uk_avx2(size_t kc, const float *pa, const float *pb, float *tile) {
    __asm__ volatile(
      "vxorps %%ymm0, %%ymm0, %%ymm0\n\t" "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
      "vxorps %%ymm2, %%ymm2, %%ymm2\n\t" "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
      "1:\n\t"
      "vmovups (%[b]), %%ymm4\n\t"
      "vbroadcastss 0(%[a]), %%ymm5\n\t" "vfmadd231ps %%ymm4, %%ymm5, %%ymm0\n\t"
      "vbroadcastss 4(%[a]), %%ymm5\n\t" "vfmadd231ps %%ymm4, %%ymm5, %%ymm1\n\t"
      "vbroadcastss 8(%[a]), %%ymm5\n\t" "vfmadd231ps %%ymm4, %%ymm5, %%ymm2\n\t"
      "vbroadcastss 12(%[a]), %%ymm5\n\t" "vfmadd231ps %%ymm4, %%ymm5, %%ymm3\n\t"
      "add $16, %[a]\n\t" "add $32, %[b]\n\t"
      "dec %[k]\n\t" "jnz 1b\n\t"
      "vmovups %%ymm0, (%[t])\n\t"   "vmovups %%ymm1, 32(%[t])\n\t"
      "vmovups %%ymm2, 64(%[t])\n\t" "vmovups %%ymm3, 96(%[t])\n\t"
      "vzeroupper\n\t"
      : [a] "+r"(pa), [b] "+r"(pb), [k] "+r"(kc)
      : [t] "r"(tile)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5");
}

static int has_avx2(void) {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#elif defined(ST_ASM_X86)
/* x86 de 32 bits solo tiene 8 registros SSE: dos pasadas de 4 columnas. */
__attribute__((target("sse2")))
static void uk_half(size_t kc, const float *pa, const float *pb, float *tile) {
    __asm__ volatile(
      "xorps %%xmm0, %%xmm0\n\t" "xorps %%xmm1, %%xmm1\n\t"
      "xorps %%xmm2, %%xmm2\n\t" "xorps %%xmm3, %%xmm3\n\t"
      "1:\n\t"
      "movups (%[b]), %%xmm4\n\t"
      "movss 0(%[a]), %%xmm5\n\t" "shufps $0, %%xmm5, %%xmm5\n\t" "mulps %%xmm4, %%xmm5\n\t" "addps %%xmm5, %%xmm0\n\t"
      "movss 4(%[a]), %%xmm5\n\t" "shufps $0, %%xmm5, %%xmm5\n\t" "mulps %%xmm4, %%xmm5\n\t" "addps %%xmm5, %%xmm1\n\t"
      "movss 8(%[a]), %%xmm5\n\t" "shufps $0, %%xmm5, %%xmm5\n\t" "mulps %%xmm4, %%xmm5\n\t" "addps %%xmm5, %%xmm2\n\t"
      "movss 12(%[a]), %%xmm5\n\t" "shufps $0, %%xmm5, %%xmm5\n\t" "mulps %%xmm4, %%xmm5\n\t" "addps %%xmm5, %%xmm3\n\t"
      "add $16, %[a]\n\t" "add $32, %[b]\n\t"
      "dec %[k]\n\t" "jnz 1b\n\t"
      "movups %%xmm0, (%[t])\n\t"   "movups %%xmm1, 32(%[t])\n\t"
      "movups %%xmm2, 64(%[t])\n\t" "movups %%xmm3, 96(%[t])\n\t"
      : [a] "+r"(pa), [b] "+r"(pb), [k] "+r"(kc)
      : [t] "r"(tile)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5");
}
#elif defined(ST_ASM_A64)
static void uk_a64(size_t kc, const float *pa, const float *pb, float *tile) {
    __asm__ volatile(
      "movi v0.4s, #0\n\t" "movi v1.4s, #0\n\t" "movi v2.4s, #0\n\t" "movi v3.4s, #0\n\t"
      "movi v4.4s, #0\n\t" "movi v5.4s, #0\n\t" "movi v6.4s, #0\n\t" "movi v7.4s, #0\n\t"
      "1:\n\t"
      "ld1 {v18.4s}, [%[a]], #16\n\t"
      "ld1 {v16.4s, v17.4s}, [%[b]], #32\n\t"
      "fmla v0.4s, v16.4s, v18.s[0]\n\t" "fmla v1.4s, v17.4s, v18.s[0]\n\t"
      "fmla v2.4s, v16.4s, v18.s[1]\n\t" "fmla v3.4s, v17.4s, v18.s[1]\n\t"
      "fmla v4.4s, v16.4s, v18.s[2]\n\t" "fmla v5.4s, v17.4s, v18.s[2]\n\t"
      "fmla v6.4s, v16.4s, v18.s[3]\n\t" "fmla v7.4s, v17.4s, v18.s[3]\n\t"
      "subs %[k], %[k], #1\n\t" "b.ne 1b\n\t"
      "st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [%[t]], #64\n\t"
      "st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [%[t]]\n\t"
      : [a] "+r"(pa), [b] "+r"(pb), [k] "+r"(kc), [t] "+r"(tile)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "v16", "v17", "v18");
}
#elif defined(ST_ASM_A32)
static void uk_a32(size_t kc, const float *pa, const float *pb, float *tile) {
    __asm__ volatile(
      "vmov.i32 q8, #0\n\t"  "vmov.i32 q9, #0\n\t"  "vmov.i32 q10, #0\n\t" "vmov.i32 q11, #0\n\t"
      "vmov.i32 q12, #0\n\t" "vmov.i32 q13, #0\n\t" "vmov.i32 q14, #0\n\t" "vmov.i32 q15, #0\n\t"
      "1:\n\t"
      "vld1.32 {d4, d5}, [%[a]]!\n\t"
      "vld1.32 {d0, d1, d2, d3}, [%[b]]!\n\t"
      "vmla.f32 q8, q0, d4[0]\n\t" "vmla.f32 q9, q1, d4[0]\n\t"
      "vmla.f32 q10, q0, d4[1]\n\t" "vmla.f32 q11, q1, d4[1]\n\t"
      "vmla.f32 q12, q0, d5[0]\n\t" "vmla.f32 q13, q1, d5[0]\n\t"
      "vmla.f32 q14, q0, d5[1]\n\t" "vmla.f32 q15, q1, d5[1]\n\t"
      "subs %[k], %[k], #1\n\t" "bne 1b\n\t"
      "vst1.32 {d16, d17, d18, d19}, [%[t]]!\n\t"
      "vst1.32 {d20, d21, d22, d23}, [%[t]]!\n\t"
      "vst1.32 {d24, d25, d26, d27}, [%[t]]!\n\t"
      "vst1.32 {d28, d29, d30, d31}, [%[t]]\n\t"
      : [a] "+r"(pa), [b] "+r"(pb), [k] "+r"(kc), [t] "+r"(tile)
      :
      : "memory", "cc", "q0", "q1", "q2", "q8", "q9", "q10", "q11", "q12",
        "q13", "q14", "q15");
}
#endif

void st_ukernel_4x8(size_t kc, const float *pa, const float *pb, float *tile) {
#if defined(ST_ASM_X64)
    if (has_avx2()) uk_avx2(kc, pa, pb, tile);
    else uk_sse2(kc, pa, pb, tile);
#elif defined(ST_ASM_X86)
    uk_half(kc, pa, pb, tile);
    uk_half(kc, pa, pb + 4, tile + 4);
#elif defined(ST_ASM_A64)
    uk_a64(kc, pa, pb, tile);
#elif defined(ST_ASM_A32)
    uk_a32(kc, pa, pb, tile);
#else
    for (int i = 0; i < 32; i++) tile[i] = 0.0f;
    for (size_t k = 0; k < kc; k++, pa += 4, pb += 8)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 8; c++) tile[r * 8 + c] += pa[r] * pb[c];
#endif
}

const char *st_backend_name(void) {
#if defined(ST_ASM_X64)
    return has_avx2() ? "ASM x86_64 AVX2+FMA" : "ASM x86_64 SSE2";
#elif defined(ST_ASM_X86)
    return "ASM x86 SSE2";
#elif defined(ST_ASM_A64)
    return "ASM ARM64 NEON";
#elif defined(ST_ASM_A32)
    return "ASM ARMv7 NEON";
#else
    return "C11 portable";
#endif
}
