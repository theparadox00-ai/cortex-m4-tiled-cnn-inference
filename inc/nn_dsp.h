#ifndef NN_DSP_H
#define NN_DSP_H

#include <stdint.h>
#include <string.h>

#define NN_AI static inline __attribute__((always_inline))

#if defined(__ARM_FEATURE_DSP)

NN_AI uint32_t d_sxtb16(uint32_t x) { uint32_t r; __asm("sxtb16 %0, %1" : "=r"(r) : "r"(x)); return r; }
NN_AI uint32_t d_sxtb16_ror8(uint32_t x) { uint32_t r; __asm("sxtb16 %0, %1, ror #8" : "=r"(r) : "r"(x)); return r; }
NN_AI uint32_t d_sxtab16(uint32_t a, uint32_t x) { uint32_t r; __asm("sxtab16 %0, %1, %2" : "=r"(r) : "r"(a), "r"(x)); return r; }
NN_AI uint32_t d_sxtab16_ror8(uint32_t a, uint32_t x) { uint32_t r; __asm("sxtab16 %0, %1, %2, ror #8" : "=r"(r) : "r"(a), "r"(x)); return r; }
NN_AI int32_t d_smlad(uint32_t a, uint32_t b, int32_t acc) { int32_t r; __asm("smlad %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r; }
NN_AI int32_t d_smlabb(uint32_t a, uint32_t b, int32_t acc) { int32_t r; __asm("smlabb %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r; }
NN_AI int32_t d_smlatt(uint32_t a, uint32_t b, int32_t acc) { int32_t r; __asm("smlatt %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r; }
NN_AI int32_t d_smlabt(uint32_t a, uint32_t b, int32_t acc) { int32_t r; __asm("smlabt %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r; }
NN_AI int32_t d_smlatb(uint32_t a, uint32_t b, int32_t acc) { int32_t r; __asm("smlatb %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r; }
NN_AI uint32_t d_sadd16(uint32_t a, uint32_t b) { uint32_t r; __asm("sadd16 %0, %1, %2" : "=r"(r) : "r"(a), "r"(b)); return r; }
NN_AI uint32_t d_pkhbt16(uint32_t a, uint32_t b) { uint32_t r; __asm("pkhbt %0, %1, %2, lsl #16" : "=r"(r) : "r"(a), "r"(b)); return r; }
NN_AI uint32_t d_pkhtb16(uint32_t a, uint32_t b) { uint32_t r; __asm("pkhtb %0, %1, %2, asr #16" : "=r"(r) : "r"(a), "r"(b)); return r; }
NN_AI int32_t d_smmulr(int32_t a, int32_t b) { int32_t r; __asm("smmulr %0, %1, %2" : "=r"(r) : "r"(a), "r"(b)); return r; }
NN_AI int32_t d_ssat8(int32_t x) { int32_t r; __asm("ssat %0, #8, %1" : "=r"(r) : "r"(x)); return r; }

#else

NN_AI uint32_t d_pack(int32_t lo, int32_t hi) { return ((uint32_t)lo & 0xFFFFu) | ((uint32_t)hi << 16); }
NN_AI uint32_t d_sxtb16(uint32_t x) { return d_pack((int8_t)(x & 0xFF), (int8_t)((x >> 16) & 0xFF)); }
NN_AI uint32_t d_sxtb16_ror8(uint32_t x) { return d_sxtb16((x >> 8) | (x << 24)); }
NN_AI uint32_t d_sxtab16(uint32_t a, uint32_t x)
{
    uint32_t b = d_sxtb16(x);
    return d_pack((int16_t)(a & 0xFFFF) + (int16_t)(b & 0xFFFF), (int16_t)(a >> 16) + (int16_t)(b >> 16));
}
NN_AI uint32_t d_sxtab16_ror8(uint32_t a, uint32_t x) { return d_sxtab16(a, (x >> 8) | (x << 24)); }
NN_AI int32_t d_smlad(uint32_t a, uint32_t b, int32_t acc)
{
    return acc + (int16_t)(a & 0xFFFF) * (int16_t)(b & 0xFFFF) + (int16_t)(a >> 16) * (int16_t)(b >> 16);
}
NN_AI int32_t d_smlabb(uint32_t a, uint32_t b, int32_t acc) { return acc + (int16_t)(a & 0xFFFF) * (int16_t)(b & 0xFFFF); }
NN_AI int32_t d_smlatt(uint32_t a, uint32_t b, int32_t acc) { return acc + (int16_t)(a >> 16) * (int16_t)(b >> 16); }
NN_AI int32_t d_smlabt(uint32_t a, uint32_t b, int32_t acc) { return acc + (int16_t)(a & 0xFFFF) * (int16_t)(b >> 16); }
NN_AI int32_t d_smlatb(uint32_t a, uint32_t b, int32_t acc) { return acc + (int16_t)(a >> 16) * (int16_t)(b & 0xFFFF); }
NN_AI uint32_t d_sadd16(uint32_t a, uint32_t b) { return ((a + b) & 0xFFFFu) | (((a >> 16) + (b >> 16)) << 16); }
NN_AI uint32_t d_pkhbt16(uint32_t a, uint32_t b) { return (a & 0xFFFFu) | (b << 16); }
NN_AI uint32_t d_pkhtb16(uint32_t a, uint32_t b) { return (a & 0xFFFF0000u) | ((uint32_t)((int32_t)b >> 16) & 0xFFFFu); }
NN_AI int32_t d_smmulr(int32_t a, int32_t b) { return (int32_t)(((int64_t)a * b + 0x80000000ll) >> 32); }
NN_AI int32_t d_ssat8(int32_t x) { return x < -128 ? -128 : (x > 127 ? 127 : x); }

#endif

#if defined(__ARM_FEATURE_DSP)
#define D_DW4(a0, a1, a2, a3, off, xv, wv)                                                         \
    do {                                                                                          \
        uint32_t t0_, t1_, t2_, t3_;                                                              \
        __asm("sxtab16 %[t0], %[o], %[x]\n\t"                                                      \
              "sxtab16 %[t1], %[o], %[x], ror #8\n\t"                                              \
              "sxtb16 %[t2], %[w]\n\t"                                                             \
              "sxtb16 %[t3], %[w], ror #8\n\t"                                                     \
              "smlabb %[A0], %[t0], %[t2], %[A0]\n\t"                                              \
              "smlatt %[A2], %[t0], %[t2], %[A2]\n\t"                                              \
              "smlabb %[A1], %[t1], %[t3], %[A1]\n\t"                                              \
              "smlatt %[A3], %[t1], %[t3], %[A3]"                                                  \
              : [t0] "=&r"(t0_), [t1] "=&r"(t1_), [t2] "=&r"(t2_), [t3] "=&r"(t3_),                \
                [A0] "+r"(a0), [A1] "+r"(a1), [A2] "+r"(a2), [A3] "+r"(a3)                          \
              : [o] "r"(off), [x] "r"(xv), [w] "r"(wv));                                          \
    } while (0)
#else
#define D_DW4(a0, a1, a2, a3, off, xv, wv)                                                         \
    do {                                                                                          \
        uint32_t xe_ = d_sxtab16(off, xv), xo_ = d_sxtab16_ror8(off, xv);                         \
        uint32_t we_ = d_sxtb16(wv), wo_ = d_sxtb16_ror8(wv);                                     \
        a0 = d_smlabb(xe_, we_, a0);                                                              \
        a2 = d_smlatt(xe_, we_, a2);                                                              \
        a1 = d_smlabb(xo_, wo_, a1);                                                              \
        a3 = d_smlatt(xo_, wo_, a3);                                                              \
    } while (0)
#endif

NN_AI uint32_t d_rd32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }

#endif
