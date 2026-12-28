#include "kernels.h"
#include "nn_dsp.h"
#include "model_plan.h"

extern uint8_t nn_fast_tab[];
extern const int16_t *nn_w16_tab[];
#define L_FAST(L) (nn_fast_tab[(L) - nn_layers] == 1)
#define L_FAST2(L) (nn_fast_tab[(L) - nn_layers] == 2)
#define L_FAST3(L) (nn_fast_tab[(L) - nn_layers] == 3)
extern const uint8_t *nn_chm_tab[];
extern const int8_t *nn_chc_tab[];
extern uint8_t nn_var[];
#define L_VAR(L) (nn_var[(L) - nn_layers])
#define L_W16(L) (nn_w16_tab[(L) - nn_layers])

#define PW_MAX_CIN 256
#define SCR_HW 4352
#ifndef PWS_CRS_MAX
#define PWS_CRS_MAX 22
#endif
#ifndef PWS_QUAD_NW
#define PWS_QUAD_NW 8
#endif
#ifndef PWS_MID_A
#define PWS_MID_A 24
#endif
#ifndef PWS_MID_B
#define PWS_MID_B 32
#endif

static uint32_t pw_x[2][PW_MAX_CIN / 2];
static int16_t scr[SCR_HW] __attribute__((aligned(8)));

NN_AI int32_t srdhm(int32_t a, int32_t b)
{
    if (a == b && a == INT32_MIN) return INT32_MAX;
    int64_t ab = (int64_t)a * (int64_t)b;
    int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    return (int32_t)((ab + nudge) / (1ll << 31));
}

NN_AI int32_t rdpot(int32_t x, int e)
{
    int32_t mask = (int32_t)((1u << e) - 1u);
    int32_t rem = x & mask;
    int32_t th = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> e) + (rem > th ? 1 : 0);
}

NN_AI int32_t mbqm(int32_t x, int32_t m, int s)
{
    int ls = s > 0 ? s : 0;
    int rs = s > 0 ? 0 : -s;
    return rdpot(srdhm((int32_t)((uint32_t)x << ls), m), rs);
}

NN_AI int32_t rq_fast(int32_t acc, int32_t m, int rs)
{
    int32_t x = d_smmulr(acc * 2, m);
    x = x + (int32_t)((1u << rs) >> 1) - (int32_t)((uint32_t)x >> 31);
    return x >> rs;
}

NN_AI int8_t clampq(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return (int8_t)v;
}

NN_AI int8_t req2(int32_t acc, int32_t m, int sh, int32_t ozp, int lo, int hi, const int fast, const int full)
{
    int32_t v;
    if (fast) {
        const int rs = -sh;
        const int32_t k = (int32_t)((1u << rs) >> 1) + (int32_t)((uint32_t)ozp << rs);
        int32_t x = d_smmulr(acc * 2, m);
        v = (x + k - (int32_t)((uint32_t)x >> 31)) >> rs;
    } else {
        v = mbqm(acc, m, sh) + ozp;
    }
    return full ? (int8_t)d_ssat8(v) : clampq(v, lo, hi);
}

NN_AI int32_t rq_gen(int32_t acc2, int32_t m, int sh)
{
    const int ls = sh > 0 ? sh : 0, rs = sh < 0 ? -sh : 0;
    const int32_t h = (int32_t)((1u << rs) >> 1);
    const uint32_t e = rs != 0;
    int32_t x = d_smmulr((int32_t)((uint32_t)acc2 << ls), m);
    return (x + h - (int32_t)(((uint32_t)x >> 31) & e)) >> rs;
}

NN_AI int8_t req2d(int32_t acc2, int32_t m, int sh, int32_t ozp, int lo, int hi, const int fast, const int full)
{
    int32_t v;
    if (fast == 2 || fast == 3) {
        v = rq_gen(acc2, m, sh) + ozp;
    } else if (fast) {
        const int rs = -sh;
        const int32_t k = (int32_t)((1u << rs) >> 1) + (int32_t)((uint32_t)ozp << rs);
        int32_t x = d_smmulr(acc2, m);
        v = (x + k - (int32_t)((uint32_t)x >> 31)) >> rs;
    } else {
        v = mbqm(acc2 >> 1, m, sh) + ozp;
    }
    return full ? (int8_t)d_ssat8(v) : clampq(v, lo, hi);
}

NN_AI int8_t reqd(const nn_layer_t *L, int32_t acc2, int c, int32_t ozp, const int fast, const int full)
{
    return req2d(acc2, L->mult[c], L->shift[c], ozp, L->act_min, L->act_max, fast, full);
}

NN_AI int8_t req(const nn_layer_t *L, int32_t acc, int c, int32_t ozp, const int fast, const int full)
{
    int32_t v = fast ? rq_fast(acc, L->mult[c], -L->shift[c]) : mbqm(acc, L->mult[c], L->shift[c]);
    v += ozp;
    return full ? (int8_t)d_ssat8(v) : clampq(v, L->act_min, L->act_max);
}

void k_conv_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out)
{
    const int cin = ti->c, cout = to->c, iw = ti->w, ow = to->w;
    const int kh = L->k_h, kw = L->k_w;
    const int32_t zp = ti->zp, ozp = to->zp;
    for (int ox = 0; ox < ow; ox++) {
        const int ix0 = ox * L->s_w - L->pad_l;
        for (int co = 0; co < cout; co++) {
            int32_t acc = L->b[co];
            const int8_t *wc = L->w + co * kh * kw * cin;
            for (int ky = 0; ky < kh; ky++) {
                const int8_t *r = rows[ky];
                if (!r) continue;
                for (int kx = 0; kx < kw; kx++) {
                    const int ix = ix0 + kx;
                    if (ix < 0 || ix >= iw) continue;
                    const int8_t *px = r + ix * cin;
                    const int8_t *wp = wc + (ky * kw + kx) * cin;
                    for (int ci = 0; ci < cin; ci++) acc += (px[ci] - zp) * wp[ci];
                }
            }
            out[ox * cout + co] = clampq(mbqm(acc, L->mult[co], L->shift[co]) + ozp, L->act_min, L->act_max);
        }
    }
}

NN_AI void pw_px(const nn_layer_t *L, int cin, int cout, const uint32_t *xa, int8_t *po, int32_t ozp, const int fast, const int full)
{
    const int nw = cin >> 2;
    for (int co = 0; co < cout; co += 2) {
        const int8_t *w0 = L->w + co * cin;
        const int8_t *w1 = w0 + cin;
        int32_t a0 = 2 * L->b[co], a1 = 2 * L->b[co + 1];
        for (int i = 0; i < nw; i++) {
            uint32_t v0 = d_rd32(w0 + 4 * i), v1 = d_rd32(w1 + 4 * i);
            uint32_t xe = xa[2 * i], xo = xa[2 * i + 1];
            a0 = d_smlad(xe, d_sxtb16(v0), a0);
            a0 = d_smlad(xo, d_sxtb16_ror8(v0), a0);
            a1 = d_smlad(xe, d_sxtb16(v1), a1);
            a1 = d_smlad(xo, d_sxtb16_ror8(v1), a1);
        }
        po[co] = reqd(L, a0, co, ozp, fast, full);
        po[co + 1] = reqd(L, a1, co + 1, ozp, fast, full);
    }
}

NN_AI void pw_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out, const int fast, const int full)
{
    const int cin = ti->c, cout = to->c, w = to->w;
    const int32_t ozp = to->zp;
    const uint32_t off = ((uint32_t)(uint16_t)(-ti->zp)) * 0x00010001u;
    const int nw = cin >> 2;
    uint32_t *xa = pw_x[0], *xb = pw_x[1];
    int x = 0;
    for (; x + 1 < w; x += 2) {
        const int8_t *p0 = in + x * cin;
        const int8_t *p1 = p0 + cin;
        for (int i = 0; i < nw; i++) {
            uint32_t v0 = d_rd32(p0 + 4 * i), v1 = d_rd32(p1 + 4 * i);
            uint32_t t;
            t = d_sxtab16(off, v0); xa[2 * i] = d_sadd16(t, t);
            t = d_sxtab16_ror8(off, v0); xa[2 * i + 1] = d_sadd16(t, t);
            t = d_sxtab16(off, v1); xb[2 * i] = d_sadd16(t, t);
            t = d_sxtab16_ror8(off, v1); xb[2 * i + 1] = d_sadd16(t, t);
        }
        int8_t *q0 = out + x * cout;
        int8_t *q1 = q0 + cout;
        for (int co = 0; co < cout; co += 2) {
            const int8_t *w0 = L->w + co * cin;
            const int8_t *w1 = w0 + cin;
            int32_t b0 = 2 * L->b[co], b1 = 2 * L->b[co + 1];
            int32_t a00 = b0, a01 = b1, a10 = b0, a11 = b1;
            for (int i = 0; i < nw; i++) {
                uint32_t v0 = d_rd32(w0 + 4 * i), v1 = d_rd32(w1 + 4 * i);
                uint32_t we0 = d_sxtb16(v0), wo0 = d_sxtb16_ror8(v0);
                uint32_t we1 = d_sxtb16(v1), wo1 = d_sxtb16_ror8(v1);
                uint32_t xe0 = xa[2 * i], xo0 = xa[2 * i + 1];
                uint32_t xe1 = xb[2 * i], xo1 = xb[2 * i + 1];
                a00 = d_smlad(xe0, we0, a00);
                a00 = d_smlad(xo0, wo0, a00);
                a01 = d_smlad(xe0, we1, a01);
                a01 = d_smlad(xo0, wo1, a01);
                a10 = d_smlad(xe1, we0, a10);
                a10 = d_smlad(xo1, wo0, a10);
                a11 = d_smlad(xe1, we1, a11);
                a11 = d_smlad(xo1, wo1, a11);
            }
            q0[co] = reqd(L, a00, co, ozp, fast, full);
            q0[co + 1] = reqd(L, a01, co + 1, ozp, fast, full);
            q1[co] = reqd(L, a10, co, ozp, fast, full);
            q1[co + 1] = reqd(L, a11, co + 1, ozp, fast, full);
        }
    }
    if (x < w) {
        const int8_t *p0 = in + x * cin;
        for (int i = 0; i < nw; i++) {
            uint32_t v0 = d_rd32(p0 + 4 * i);
            uint32_t t;
            t = d_sxtab16(off, v0); xa[2 * i] = d_sadd16(t, t);
            t = d_sxtab16_ror8(off, v0); xa[2 * i + 1] = d_sadd16(t, t);
        }
        pw_px(L, cin, cout, xa, out + x * cout, ozp, fast, full);
    }
}

int k_pw_ok(const nn_tensor_t *ti, const nn_tensor_t *to)
{
    return (ti->c & 3) == 0 && (to->c & 1) == 0 && ti->c <= PW_MAX_CIN;
}

NN_AI int8_t rq_cs(int32_t acc2, int32_t m, int32_t K, const int RS)
{
    int32_t x = d_smmulr(acc2, m);
    int32_t t = x + K - (int32_t)((uint32_t)x >> 31);
#if defined(__ARM_FEATURE_DSP)
    int32_t r;
    __asm("ssat %0, #8, %1, asr %2" : "=r"(r) : "r"(t), "n"(RS));
    return (int8_t)r;
#else
    return (int8_t)d_ssat8(t >> RS);
#endif
}

NN_AI void pws_co(const uint32_t *xs, int8_t *out, int co, int w, int cout, const uint32_t *we, const uint32_t *wo, int32_t b, int32_t m, int sh, int32_t ozp, int lo, int hi, const int NW, const int fast, const int full, const int RS)
{
    const int32_t K = RS ? (int32_t)(1u << (RS > 0 ? RS - 1 : 0)) + (int32_t)((uint32_t)ozp << RS) : 0;
#define RQ(v) (RS ? rq_cs((v), m, K, RS) : req2d((v), m, sh, ozp, lo, hi, fast, full))
    const uint32_t *xp = xs;
    int8_t *po = out + co;
    int x = 0;
#ifndef PWS_NO_QUAD
    if (NW >= 3 && NW <= PWS_QUAD_NW) {
        for (; x + 3 < w; x += 4) {
            int32_t a = b, c = b, d = b, e = b;
            for (int i = 0; i < NW; i++) {
                uint32_t we_ = we[i], wo_ = wo[i];
                a = d_smlad(xp[2 * i], we_, a);
                c = d_smlad(xp[2 * NW + 2 * i], we_, c);
                d = d_smlad(xp[4 * NW + 2 * i], we_, d);
                e = d_smlad(xp[6 * NW + 2 * i], we_, e);
                a = d_smlad(xp[2 * i + 1], wo_, a);
                c = d_smlad(xp[2 * NW + 2 * i + 1], wo_, c);
                d = d_smlad(xp[4 * NW + 2 * i + 1], wo_, d);
                e = d_smlad(xp[6 * NW + 2 * i + 1], wo_, e);
            }
            xp += 8 * NW;
            po[0] = RQ(a);
            po[cout] = RQ(c);
            po[2 * cout] = RQ(d);
            po[3 * cout] = RQ(e);
            po += 4 * cout;
        }
    }
#endif
#ifndef PWS_NO_PAIR
    for (; x + 1 < w; x += 2) {
        int32_t a = b, c = b;
        for (int i = 0; i < NW; i++) {
            uint32_t e = we[i], o = wo[i];
            a = d_smlad(xp[2 * i], e, a);
            c = d_smlad(xp[2 * NW + 2 * i], e, c);
            a = d_smlad(xp[2 * i + 1], o, a);
            c = d_smlad(xp[2 * NW + 2 * i + 1], o, c);
        }
        xp += 4 * NW;
        po[0] = RQ(a);
        po[cout] = RQ(c);
        po += 2 * cout;
    }
#endif
    for (; x < w; x++) {
        int32_t a = b;
        for (int i = 0; i < NW; i++) {
            a = d_smlad(xp[2 * i], we[i], a);
            a = d_smlad(xp[2 * i + 1], wo[i], a);
        }
        xp += 2 * NW;
        *po = RQ(a);
        po += cout;
    }
#undef RQ
}

NN_AI void pws_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out, const int NW, const int fast, const int full)
{
    const int cin = 4 * NW, cout = to->c, w = to->w;
    const int32_t ozp = to->zp;
    const int lo = L->act_min, hi = L->act_max;
    const uint32_t off = ((uint32_t)(uint16_t)(-ti->zp)) * 0x00010001u;
    uint32_t *xs = (uint32_t *)scr;
    for (int x = 0; x < w; x++) {
        const int8_t *p = in + x * cin;
        uint32_t *q = xs + x * 2 * NW;
        for (int i = 0; i < NW; i++) {
            uint32_t v = d_rd32(p + 4 * i);
            uint32_t t;
            t = d_sxtab16(off, v); q[2 * i] = d_sadd16(t, t);
            t = d_sxtab16_ror8(off, v); q[2 * i + 1] = d_sadd16(t, t);
        }
    }
    for (int co = 0; co < cout; co++) {
        uint32_t we[8], wo[8];
        const int8_t *wr = L->w + co * cin;
        for (int i = 0; i < NW; i++) {
            uint32_t v = d_rd32(wr + 4 * i);
            we[i] = d_sxtb16(v);
            wo[i] = d_sxtb16_ror8(v);
        }
        const int32_t b = 2 * L->b[co], m = L->mult[co];
        const int sh = L->shift[co];
#ifndef PWS_NO_CRS
        if (NW <= 2 && fast == 1 && full && sh <= -1 && sh >= -PWS_CRS_MAX && L_VAR(L) == 1) {
            switch (-sh) {
#define CRS(k) case k: pws_co(xs, out, co, w, cout, we, wo, b, m, sh, ozp, lo, hi, NW, fast, full, k); break;
                CRS(1) CRS(2) CRS(3) CRS(4) CRS(5) CRS(6) CRS(7) CRS(8) CRS(9) CRS(10) CRS(11)
                CRS(12) CRS(13) CRS(14) CRS(15) CRS(16) CRS(17) CRS(18) CRS(19) CRS(20) CRS(21) CRS(22)
#undef CRS
            }
            continue;
        }
#endif
        pws_co(xs, out, co, w, cout, we, wo, b, m, sh, ozp, lo, hi, NW, fast, full, 0);
    }
}

static void pws_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out)
{
    const int full = L->act_min == -128 && L->act_max == 127;
    const int NW = ti->c >> 2;
#define PWS_CASE(n)                                                \
    case n:                                                        \
        if (L_FAST(L) && full) pws_body(L, ti, to, in, out, n, 1, 1); \
        else if (L_FAST(L)) pws_body(L, ti, to, in, out, n, 1, 0);    \
        else if (full) pws_body(L, ti, to, in, out, n, 0, 1);          \
        else pws_body(L, ti, to, in, out, n, 0, 0);                    \
        break;
    switch (NW) {
        PWS_CASE(1)
        PWS_CASE(2)
        PWS_CASE(3)
        PWS_CASE(4)
        PWS_CASE(6)
        PWS_CASE(8)
    }
#undef PWS_CASE
}

int k_pws_ok(const nn_tensor_t *ti, const nn_tensor_t *to)
{
    return (ti->c <= 16 || ti->c == PWS_MID_A || ti->c == PWS_MID_B) && (uint32_t)to->w * ti->c <= SCR_HW;
}

NN_AI void pwc_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out, const int NW, const int fast, const int full)
{
    const int cin = 4 * NW, cout = to->c, w = to->w;
    const int32_t ozp = to->zp;
    const int lo = L->act_min, hi = L->act_max;
    const uint32_t off = ((uint32_t)(uint16_t)(-ti->zp)) * 0x00010001u;
    const int CHP = (SCR_HW / cin) & ~3;
    uint32_t *xs = (uint32_t *)scr;
    uint32_t wx[2 * 12];
    for (int x0 = 0; x0 < w; x0 += CHP) {
        const int cw = w - x0 < CHP ? w - x0 : CHP;
        for (int x = 0; x < cw; x++) {
            const int8_t *p = in + (x0 + x) * cin;
            uint32_t *q = xs + x * 2 * NW;
            for (int i = 0; i < NW; i++) {
                uint32_t v = d_rd32(p + 4 * i);
                uint32_t t;
                t = d_sxtab16(off, v); q[2 * i] = d_sadd16(t, t);
                t = d_sxtab16_ror8(off, v); q[2 * i + 1] = d_sadd16(t, t);
            }
        }
        for (int co = 0; co < cout; co++) {
            const int8_t *wr = L->w + co * cin;
            for (int i = 0; i < NW; i++) {
                uint32_t v = d_rd32(wr + 4 * i);
                wx[2 * i] = d_sxtb16(v);
                wx[2 * i + 1] = d_sxtb16_ror8(v);
            }
            const int32_t b = 2 * L->b[co], m = L->mult[co];
            const int sh = L->shift[co];
            const uint32_t *xp = xs;
            int8_t *po = out + x0 * cout + co;
            int x = 0;
            for (; x + 3 < cw; x += 4) {
                int32_t a0 = b, a1 = b, a2 = b, a3 = b;
                const uint32_t *x1 = xp + 2 * NW, *x2 = x1 + 2 * NW, *x3 = x2 + 2 * NW;
                for (int i = 0; i < 2 * NW; i++) {
                    const uint32_t W = wx[i];
                    a0 = d_smlad(xp[i], W, a0);
                    a1 = d_smlad(x1[i], W, a1);
                    a2 = d_smlad(x2[i], W, a2);
                    a3 = d_smlad(x3[i], W, a3);
                }
                xp += 8 * NW;
                po[0] = req2d(a0, m, sh, ozp, lo, hi, fast, full);
                po[cout] = req2d(a1, m, sh, ozp, lo, hi, fast, full);
                po[2 * cout] = req2d(a2, m, sh, ozp, lo, hi, fast, full);
                po[3 * cout] = req2d(a3, m, sh, ozp, lo, hi, fast, full);
                po += 4 * cout;
            }
            for (; x < cw; x++) {
                int32_t a0 = b;
                for (int i = 0; i < 2 * NW; i++) a0 = d_smlad(xp[i], wx[i], a0);
                xp += 2 * NW;
                *po = req2d(a0, m, sh, ozp, lo, hi, fast, full);
                po += cout;
            }
        }
    }
}

NN_AI void pwd_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out, const int NW, const int fast, const int full)
{
    const int cin = 4 * NW, cout = to->c, w = to->w;
    const int32_t ozp = to->zp;
    const int lo = L->act_min, hi = L->act_max;
    const uint32_t off = ((uint32_t)(uint16_t)(-ti->zp)) * 0x00010001u;
    const int CHP = ((SCR_HW - 384) / cin) & ~3;
    uint32_t *xs = (uint32_t *)scr;
    uint32_t *wx = (uint32_t *)(scr + SCR_HW - 384);
    for (int x0 = 0; x0 < w; x0 += CHP) {
        const int cw = w - x0 < CHP ? w - x0 : CHP;
        for (int x = 0; x < cw; x++) {
            const int8_t *p = in + (x0 + x) * cin;
            uint32_t *q = xs + x * 2 * NW;
            for (int i = 0; i < NW; i++) {
                uint32_t v = d_rd32(p + 4 * i);
                uint32_t t;
                t = d_sxtab16(off, v); q[2 * i] = d_sadd16(t, t);
                t = d_sxtab16_ror8(off, v); q[2 * i + 1] = d_sadd16(t, t);
            }
        }
        for (int co = 0; co < cout; co += 2) {
            const int8_t *wa = L->w + co * cin, *wb = wa + cin;
            for (int i = 0; i < NW; i++) {
                uint32_t v = d_rd32(wa + 4 * i), u = d_rd32(wb + 4 * i);
                wx[4 * i] = d_sxtb16(v);
                wx[4 * i + 1] = d_sxtb16(u);
                wx[4 * i + 2] = d_sxtb16_ror8(v);
                wx[4 * i + 3] = d_sxtb16_ror8(u);
            }
            const int32_t ba = 2 * L->b[co], bb = 2 * L->b[co + 1];
            const int32_t ma = L->mult[co], mb = L->mult[co + 1];
            const int sa = L->shift[co], sb = L->shift[co + 1];
            const uint32_t *xp = xs;
            int8_t *po = out + x0 * cout + co;
            int x = 0;
            for (; x + 3 < cw; x += 4) {
                int32_t a0 = ba, a1 = ba, a2 = ba, a3 = ba, c0 = bb, c1 = bb, c2 = bb, c3 = bb;
                const uint32_t *wp = wx;
                for (int i = 0; i < 2 * NW; i++) {
                    const uint32_t A = wp[0], B = wp[1];
                    wp += 2;
                    uint32_t X;
                    X = xp[i]; a0 = d_smlad(X, A, a0); c0 = d_smlad(X, B, c0);
                    X = xp[i + 2 * NW]; a1 = d_smlad(X, A, a1); c1 = d_smlad(X, B, c1);
                    X = xp[i + 4 * NW]; a2 = d_smlad(X, A, a2); c2 = d_smlad(X, B, c2);
                    X = xp[i + 6 * NW]; a3 = d_smlad(X, A, a3); c3 = d_smlad(X, B, c3);
                }
                xp += 8 * NW;
                po[0] = req2d(a0, ma, sa, ozp, lo, hi, fast, full);
                po[1] = req2d(c0, mb, sb, ozp, lo, hi, fast, full);
                po[cout] = req2d(a1, ma, sa, ozp, lo, hi, fast, full);
                po[cout + 1] = req2d(c1, mb, sb, ozp, lo, hi, fast, full);
                po[2 * cout] = req2d(a2, ma, sa, ozp, lo, hi, fast, full);
                po[2 * cout + 1] = req2d(c2, mb, sb, ozp, lo, hi, fast, full);
                po[3 * cout] = req2d(a3, ma, sa, ozp, lo, hi, fast, full);
                po[3 * cout + 1] = req2d(c3, mb, sb, ozp, lo, hi, fast, full);
                po += 4 * cout;
            }
            for (; x < cw; x++) {
                int32_t a0 = ba, c0 = bb;
                const uint32_t *wp = wx;
                for (int i = 0; i < 2 * NW; i++) {
                    a0 = d_smlad(xp[i], wp[0], a0);
                    c0 = d_smlad(xp[i], wp[1], c0);
                    wp += 2;
                }
                xp += 2 * NW;
                po[0] = req2d(a0, ma, sa, ozp, lo, hi, fast, full);
                po[1] = req2d(c0, mb, sb, ozp, lo, hi, fast, full);
                po += cout;
            }
        }
    }
}

#ifndef PWD_SET
#define PWD_SET(c) ((c) == 48 || (c) == 96 || (c) == 144 || (c) == 192)
#endif

static int pwd_ok(const nn_tensor_t *ti, const nn_tensor_t *to)
{
#ifdef PWD_OFF
    (void)ti; (void)to;
    return 0;
#else
    return PWD_SET(ti->c) && (to->c & 1) == 0;
#endif
}

__attribute__((noinline)) static void pwd_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out)
{
    const int full = L->act_min == -128 && L->act_max == 127;
    const int NW = ti->c >> 2;
#define PWD_CASE(n)                                                   \
    case n:                                                           \
        if (L_FAST(L) && full) pwd_body(L, ti, to, in, out, n, 1, 1); \
        else if (L_FAST(L)) pwd_body(L, ti, to, in, out, n, 1, 0);    \
        else if (full) pwd_body(L, ti, to, in, out, n, 0, 1);         \
        else pwd_body(L, ti, to, in, out, n, 0, 0);                   \
        break;
    switch (NW) {
        PWD_CASE(2)
        PWD_CASE(4)
        PWD_CASE(6)
        PWD_CASE(8)
        PWD_CASE(12)
        PWD_CASE(24)
        PWD_CASE(36)
        PWD_CASE(48)
    }
#undef PWD_CASE
}

static int pwc_ok(const nn_tensor_t *ti)
{
#ifdef PWC_OFF
    (void)ti;
    return 0;
#else
    const int c = ti->c;
    return c == 48;
#endif
}

__attribute__((noinline)) static void pwc_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out)
{
    const int full = L->act_min == -128 && L->act_max == 127;
    const int NW = ti->c >> 2;
#define PWC_CASE(n)                                                   \
    case n:                                                           \
        if (L_FAST(L) && full) pwc_body(L, ti, to, in, out, n, 1, 1); \
        else if (L_FAST(L)) pwc_body(L, ti, to, in, out, n, 1, 0);    \
        else if (full) pwc_body(L, ti, to, in, out, n, 0, 1);         \
        else pwc_body(L, ti, to, in, out, n, 0, 0);                   \
        break;
    switch (NW) {
        PWC_CASE(12)
    }
#undef PWC_CASE
}

static int pwd_any_ok(const nn_tensor_t *ti, const nn_tensor_t *to)
{
    const int c = ti->c;
    return (to->c & 1) == 0 && (c == 8 || c == 16 || c == 24 || c == 32 || c == 48 || c == 96 || c == 144 || c == 192);
}

int k_pw_variant(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to)
{
    const int v = L_VAR(L);
    if (v == 2 && pwd_any_ok(ti, to)) return 2;
    if (v == 3) return 3;
    if (k_pws_ok(ti, to)) return v == 1 && (ti->c >> 2) <= 2 ? 1 : 0;
    if (pwd_ok(ti, to)) return 2;
    if (pwc_ok(ti)) return 4;
    return 3;
}

void k_pw_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out)
{
    const int full = L->act_min == -128 && L->act_max == 127;
    const int v = L_VAR(L);
    if (v == 2 && pwd_any_ok(ti, to)) {
        pwd_row(L, ti, to, in, out);
        return;
    }
    if (v == 3) {
        if (L_FAST(L)) {
            if (full) pw_body(L, ti, to, in, out, 1, 1);
            else pw_body(L, ti, to, in, out, 1, 0);
        } else {
            if (full) pw_body(L, ti, to, in, out, 0, 1);
            else pw_body(L, ti, to, in, out, 0, 0);
        }
        return;
    }
    if (k_pws_ok(ti, to)) {
        pws_row(L, ti, to, in, out);
        return;
    }
    if (pwd_ok(ti, to)) {
        pwd_row(L, ti, to, in, out);
        return;
    }
    if (pwc_ok(ti)) {
        pwc_row(L, ti, to, in, out);
        return;
    }
    if (L_FAST(L)) {
        if (full) pw_body(L, ti, to, in, out, 1, 1);
        else pw_body(L, ti, to, in, out, 1, 0);
    } else {
        if (full) pw_body(L, ti, to, in, out, 0, 1);
        else pw_body(L, ti, to, in, out, 0, 0);
    }
}

NN_AI void dw_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, const int fast, const int full)
{
    const int C = to->c, iw = ti->w, ow = to->w;
    const int kh = L->k_h, kw = L->k_w;
    const int32_t ozp = to->zp;
    const uint32_t off = ((uint32_t)(uint16_t)(-ti->zp)) * 0x00010001u;
    for (int ox = 0; ox < ow; ox++) {
        const int ix0 = ox * L->s_w - L->pad_l;
        const int kx0 = ix0 < 0 ? -ix0 : 0;
        const int kx1 = ix0 + kw > iw ? iw - ix0 : kw;
        int8_t *po = out + ox * C;
        if (kw == 3 && kh == 3 && kx0 == 0 && kx1 == 3 && rows[0] && rows[1] && rows[2]) {
            const int8_t *r0 = rows[0] + ix0 * C, *r1 = rows[1] + ix0 * C, *r2 = rows[2] + ix0 * C;
            const int8_t *wq = L->w;
            const int C2 = 2 * C;
            for (int c = 0; c < C; c += 4) {
                int32_t a0 = L->b[c], a1 = L->b[c + 1], a2 = L->b[c + 2], a3 = L->b[c + 3];
#define DW_TAP(P, W) D_DW4(a0, a1, a2, a3, off, d_rd32(P), d_rd32(W))
                const int8_t *w0 = wq + c;
                DW_TAP(r0 + c, w0);
                DW_TAP(r0 + c + C, w0 + C);
                DW_TAP(r0 + c + C2, w0 + C2);
                DW_TAP(r1 + c, w0 + 3 * C);
                DW_TAP(r1 + c + C, w0 + 4 * C);
                DW_TAP(r1 + c + C2, w0 + 5 * C);
                DW_TAP(r2 + c, w0 + 6 * C);
                DW_TAP(r2 + c + C, w0 + 7 * C);
                DW_TAP(r2 + c + C2, w0 + 8 * C);
#undef DW_TAP
                po[c] = req(L, a0, c, ozp, fast, full);
                po[c + 1] = req(L, a1, c + 1, ozp, fast, full);
                po[c + 2] = req(L, a2, c + 2, ozp, fast, full);
                po[c + 3] = req(L, a3, c + 3, ozp, fast, full);
            }
            continue;
        }
        for (int c = 0; c < C; c += 4) {
            int32_t a0 = L->b[c], a1 = L->b[c + 1], a2 = L->b[c + 2], a3 = L->b[c + 3];
            for (int ky = 0; ky < kh; ky++) {
                const int8_t *r = rows[ky];
                if (!r) continue;
                const int8_t *px = r + (ix0 + kx0) * C + c;
                const int8_t *wp = L->w + (ky * kw + kx0) * C + c;
                for (int k = kx0; k < kx1; k++) {
                    D_DW4(a0, a1, a2, a3, off, d_rd32(px), d_rd32(wp));
                    px += C;
                    wp += C;
                }
            }
            po[c] = req(L, a0, c, ozp, fast, full);
            po[c + 1] = req(L, a1, c + 1, ozp, fast, full);
            po[c + 2] = req(L, a2, c + 2, ozp, fast, full);
            po[c + 3] = req(L, a3, c + 3, ozp, fast, full);
        }
    }
}

static void dw_ref(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out)
{
    const int C = to->c, iw = ti->w, ow = to->w;
    const int kh = L->k_h, kw = L->k_w;
    const int32_t zp = ti->zp, ozp = to->zp;
    for (int ox = 0; ox < ow; ox++) {
        const int ix0 = ox * L->s_w - L->pad_l;
        const int kx0 = ix0 < 0 ? -ix0 : 0;
        const int kx1 = ix0 + kw > iw ? iw - ix0 : kw;
        for (int c = 0; c < C; c++) {
            int32_t acc = L->b[c];
            for (int ky = 0; ky < kh; ky++) {
                const int8_t *r = rows[ky];
                if (!r) continue;
                const int8_t *wp = L->w + (ky * kw + kx0) * C + c;
                const int8_t *px = r + (ix0 + kx0) * C + c;
                for (int k = 0; k < kx1 - kx0; k++) acc += (px[k * C] - zp) * wp[k * C];
            }
            out[ox * C + c] = clampq(mbqm(acc, L->mult[c], L->shift[c]) + ozp, L->act_min, L->act_max);
        }
    }
}

NN_AI int8_t dw_const_val(const nn_layer_t *L, const nn_tensor_t *to, const int8_t *const *rows, int cc, int32_t xv, int mask)
{
    const int C = to->c;
    int32_t sw = 0;
    for (int ky = 0; ky < 3; ky++) {
        if (!rows[ky]) continue;
        for (int kx = 0; kx < 3; kx++)
            if (mask & (1 << kx)) sw += L->w[(ky * 3 + kx) * C + cc];
    }
    int32_t acc = L->b[cc] + xv * sw;
    return clampq(mbqm(acc, L->mult[cc], L->shift[cc]) + to->zp, L->act_min, L->act_max);
}

__attribute__((noinline)) static void dw_const_ch(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, int cc, int8_t v)
{
    const int C = to->c, iw = ti->w, ow = to->w, S = L->s_w, pl = L->pad_l;
    const int32_t xv = (int32_t)v - ti->zp;
    const int8_t vmid = dw_const_val(L, to, rows, cc, xv, 7);
    for (int x = 0; x < ow; x++) {
        const int ix0 = x * S - pl;
        if (ix0 >= 0 && ix0 + 2 < iw) {
            int xe = (iw - 3 + pl) / S;
            if (xe > ow - 1) xe = ow - 1;
            int8_t *q = out + x * C + cc;
            for (; x <= xe; x++, q += C) *q = vmid;
            x--;
            continue;
        }
        int mask = 0;
        for (int kx = 0; kx < 3; kx++)
            if (ix0 + kx >= 0 && ix0 + kx < iw) mask |= 1 << kx;
        out[x * C + cc] = dw_const_val(L, to, rows, cc, xv, mask);
    }
}

NN_AI uint32_t pk16(int32_t lo, int32_t hi) { return ((uint32_t)lo & 0xFFFFu) | ((uint32_t)hi << 16); }

NN_AI void dwp_ch(const uint32_t *P, int8_t *po, int C, int ow, uint32_t W01a, uint32_t W12a, uint32_t W01b, uint32_t W12b, uint32_t W01c, uint32_t W12c, int32_t b, int32_t m, int sh, int32_t ozp, int lo, int hi, const int S, const int fast, const int full, const int RS)
{
    const int32_t K = RS ? (int32_t)(1u << (RS > 0 ? RS - 1 : 0)) + (int32_t)((uint32_t)ozp << RS) : 0;
#define RQ(v) (RS ? rq_cs((v), m, K, RS) : req2d((v), m, sh, ozp, lo, hi, fast, full))
    if (S == 1) {
        int k = 0;
        for (; 2 * k + 1 < ow; k++) {
            int32_t a0 = b, a1 = b;
            a0 = d_smlatb(P[0], W01a, a0); a0 = d_smlad(P[3], W12a, a0);
            a1 = d_smlad(P[3], W01a, a1); a1 = d_smlabt(P[6], W12a, a1);
            a0 = d_smlatb(P[1], W01b, a0); a0 = d_smlad(P[4], W12b, a0);
            a1 = d_smlad(P[4], W01b, a1); a1 = d_smlabt(P[7], W12b, a1);
            a0 = d_smlatb(P[2], W01c, a0); a0 = d_smlad(P[5], W12c, a0);
            a1 = d_smlad(P[5], W01c, a1); a1 = d_smlabt(P[8], W12c, a1);
            P += 3;
            po[0] = RQ(a0);
            po[C] = RQ(a1);
            po += 2 * C;
        }
        if (2 * k < ow) {
            int32_t a0 = b;
            a0 = d_smlatb(P[0], W01a, a0); a0 = d_smlad(P[3], W12a, a0);
            a0 = d_smlatb(P[1], W01b, a0); a0 = d_smlad(P[4], W12b, a0);
            a0 = d_smlatb(P[2], W01c, a0); a0 = d_smlad(P[5], W12c, a0);
            po[0] = RQ(a0);
        }
    } else {
        int p = 0;
#ifndef DW_NO2S2
        for (; p + 1 < ow; p += 2) {
            int32_t a = b, c2 = b;
            uint32_t q3, q6, q9;
            q3 = P[3]; q6 = P[6]; q9 = P[9];
            a = d_smlad(q3, W01a, a); a = d_smlabt(q6, W12a, a);
            c2 = d_smlad(q6, W01a, c2); c2 = d_smlabt(q9, W12a, c2);
            q3 = P[4]; q6 = P[7]; q9 = P[10];
            a = d_smlad(q3, W01b, a); a = d_smlabt(q6, W12b, a);
            c2 = d_smlad(q6, W01b, c2); c2 = d_smlabt(q9, W12b, c2);
            q3 = P[5]; q6 = P[8]; q9 = P[11];
            a = d_smlad(q3, W01c, a); a = d_smlabt(q6, W12c, a);
            c2 = d_smlad(q6, W01c, c2); c2 = d_smlabt(q9, W12c, c2);
            P += 6;
            po[0] = RQ(a);
            po[C] = RQ(c2);
            po += 2 * C;
        }
#endif
        for (; p < ow; p++) {
            int32_t a = b;
            a = d_smlad(P[3], W01a, a); a = d_smlabt(P[6], W12a, a);
            a = d_smlad(P[4], W01b, a); a = d_smlabt(P[7], W12b, a);
            a = d_smlad(P[5], W01c, a); a = d_smlabt(P[8], W12c, a);
            P += 3;
            *po = RQ(a);
            po += C;
        }
    }
#undef RQ
}

NN_AI void dwp_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, const int S, const int fast, const int full, const int CK)
{
    const int C = to->c, iw = ti->w, ow = to->w;
    const int32_t ozp = to->zp;
    const int lo = L->act_min, hi = L->act_max;
    const uint32_t off = ((uint32_t)(uint16_t)(-ti->zp)) * 0x00010001u;
    const int LBW = ((iw + 1) >> 1) + 2;
    const int npair = iw >> 1;
    uint32_t *buf = (uint32_t *)scr;
    const int CH = 3 * LBW;
    const int pl_ = ti->prod_layer;
    const uint8_t *icm = (CK && pl_ >= 0 && nn_fast_tab[pl_] == 3) ? nn_chm_tab[pl_] : 0;
    const int8_t *icv = icm ? nn_chc_tab[pl_] : 0;
    for (int c = 0; c < C; c += 4) {
        for (int ky = 0; ky < 3; ky++) {
            uint32_t *B0 = buf + ky, *B1 = B0 + CH, *B2 = B1 + CH, *B3 = B2 + CH;
            const int8_t *r = rows[ky];
            if (!r) {
                for (int k = 0; k < LBW; k++) B0[3 * k] = B1[3 * k] = B2[3 * k] = B3[3 * k] = 0;
                continue;
            }
            B0[0] = B1[0] = B2[0] = B3[0] = 0;
            const int8_t *pr = r + c;
            const int C2 = 2 * C;
            int k = 0;
#if defined(__ARM_FEATURE_DSP) && !defined(DW_NO_ASM_BUILD)
            if (npair > 0) {
                uint32_t *q0 = B0 + 3, *q1 = B1 + 3, *q2 = B2 + 3, *q3 = B3 + 3;
                int n = npair;
                uint32_t t0, t1, t2, t3, t4;
                __asm volatile(
                    "1:\n\t"
                    "ldr %[t0], [%[pr]]\n\t"
                    "ldr %[t1], [%[pr], %[C]]\n\t"
                    "add %[pr], %[pr], %[C], lsl #1\n\t"
                    "sxtab16 %[t2], %[off], %[t0]\n\t"
                    "sxtab16 %[t3], %[off], %[t1]\n\t"
                    "pkhbt %[t4], %[t2], %[t3], lsl #16\n\t"
                    "str %[t4], [%[q0]], #12\n\t"
                    "pkhtb %[t4], %[t3], %[t2], asr #16\n\t"
                    "str %[t4], [%[q2]], #12\n\t"
                    "sxtab16 %[t2], %[off], %[t0], ror #8\n\t"
                    "sxtab16 %[t3], %[off], %[t1], ror #8\n\t"
                    "pkhbt %[t4], %[t2], %[t3], lsl #16\n\t"
                    "str %[t4], [%[q1]], #12\n\t"
                    "pkhtb %[t4], %[t3], %[t2], asr #16\n\t"
                    "str %[t4], [%[q3]], #12\n\t"
                    "subs %[n], %[n], #1\n\t"
                    "bne 1b\n\t"
                    : [pr] "+r"(pr), [q0] "+r"(q0), [q1] "+r"(q1), [q2] "+r"(q2), [q3] "+r"(q3), [n] "+r"(n),
                      [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3), [t4] "=&r"(t4)
                    : [C] "r"(C), [off] "r"(off)
                    : "cc", "memory");
                k = npair;
            }
#endif
            for (; k < npair; k++) {
                uint32_t v0 = d_rd32(pr), v1 = d_rd32(pr + C);
                pr += C2;
                uint32_t e0 = d_sxtab16(off, v0), o0 = d_sxtab16_ror8(off, v0);
                uint32_t e1 = d_sxtab16(off, v1), o1 = d_sxtab16_ror8(off, v1);
                const int q = 3 * (k + 1);
                B0[q] = d_pkhbt16(e0, e1);
                B2[q] = d_pkhtb16(e1, e0);
                B1[q] = d_pkhbt16(o0, o1);
                B3[q] = d_pkhtb16(o1, o0);
            }
            k = npair + 1;
            if (iw & 1) {
                uint32_t v0 = d_rd32(pr);
                uint32_t e0 = d_sxtab16(off, v0), o0 = d_sxtab16_ror8(off, v0);
                const int q = 3 * k;
                B0[q] = e0 & 0xFFFFu;
                B2[q] = e0 >> 16;
                B1[q] = o0 & 0xFFFFu;
                B3[q] = o0 >> 16;
                k++;
            }
            for (; k < LBW; k++) B0[3 * k] = B1[3 * k] = B2[3 * k] = B3[3 * k] = 0;
        }
        for (int j = 0; j < 4; j++) {
            const int cc = c + j;
            if (icm && icm[cc] == 2) {
                dw_const_ch(L, ti, to, rows, out, cc, icv[cc]);
                continue;
            }
            const int8_t *wq = L->w + cc;
            const uint32_t W01a = pk16(2 * wq[0], 2 * wq[C]), W12a = pk16(2 * wq[C], 2 * wq[2 * C]);
            const uint32_t W01b = pk16(2 * wq[3 * C], 2 * wq[4 * C]), W12b = pk16(2 * wq[4 * C], 2 * wq[5 * C]);
            const uint32_t W01c = pk16(2 * wq[6 * C], 2 * wq[7 * C]), W12c = pk16(2 * wq[7 * C], 2 * wq[8 * C]);
            const int32_t b = 2 * L->b[cc], m = L->mult[cc];
            const int sh = L->shift[cc];
            const uint32_t *P = buf + j * CH;
            int8_t *po = out + cc;
#ifndef DW_NO_CRS
            if (fast == 1 && full && sh <= -1 && sh >= -22 && L_VAR(L)) {
                switch (-sh) {
#define CRS(k) case k: dwp_ch(P, po, C, ow, W01a, W12a, W01b, W12b, W01c, W12c, b, m, sh, ozp, lo, hi, S, fast, full, k); break;
                    CRS(1) CRS(2) CRS(3) CRS(4) CRS(5) CRS(6) CRS(7) CRS(8) CRS(9) CRS(10) CRS(11)
                    CRS(12) CRS(13) CRS(14) CRS(15) CRS(16) CRS(17) CRS(18) CRS(19) CRS(20) CRS(21) CRS(22)
#undef CRS
                }
                continue;
            }
#endif
            dwp_ch(P, po, C, ow, W01a, W12a, W01b, W12b, W01c, W12c, b, m, sh, ozp, lo, hi, S, fast, full, 0);
        }
    }
}

__attribute__((noinline)) static void dwp_ck(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out)
{
    dwp_body(L, ti, to, rows, out, 1, 1, 1, 1);
}

int k_dwp_ok(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to)
{
    if (L->k_h != 3 || L->k_w != 3 || L->s_w != L->s_h || (to->c & 3)) return 0;
    if (L->s_w == 1) {
        if (L->pad_l != 1 || to->w != ti->w) return 0;
    } else if (L->s_w == 2) {
        if (L->pad_l != 0 || 2 * to->w + 1 < ti->w || 2 * to->w > ti->w + 1) return 0;
    } else {
        return 0;
    }
    const int LBW = ((ti->w + 1) >> 1) + 2;
    if (L->s_w == 2 && to->w + 2 > LBW) return 0;
    return 12 * LBW * 2 <= SCR_HW;
}

void k_dw_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out)
{
    const int full = L->act_min == -128 && L->act_max == 127;
    if (k_dwp_ok(L, ti, to)) {
        const int S = L->s_w;
        const int pl_ = ti->prod_layer;
        if (pl_ >= 0 && nn_fast_tab[pl_] == 3 && S == 1 && L_FAST(L) && full) {
            dwp_ck(L, ti, to, rows, out);
            return;
        }
        if (S == 1) {
            if (L_FAST(L) && full) dwp_body(L, ti, to, rows, out, 1, 1, 1, 0);
            else if (L_FAST(L)) dwp_body(L, ti, to, rows, out, 1, 1, 0, 0);
            else if (full) dwp_body(L, ti, to, rows, out, 1, 0, 1, 0);
            else dwp_body(L, ti, to, rows, out, 1, 0, 0, 0);
        } else {
            if (L_FAST(L) && full) dwp_body(L, ti, to, rows, out, 2, 1, 1, 0);
            else if (L_FAST(L)) dwp_body(L, ti, to, rows, out, 2, 1, 0, 0);
            else if (full) dwp_body(L, ti, to, rows, out, 2, 0, 1, 0);
            else dwp_body(L, ti, to, rows, out, 2, 0, 0, 0);
        }
        return;
    }
    if (to->c & 3) {
        dw_ref(L, ti, to, rows, out);
        return;
    }
    if (L_FAST(L)) {
        if (full) dw_body(L, ti, to, rows, out, 1, 1);
        else dw_body(L, ti, to, rows, out, 1, 0);
    } else {
        if (full) dw_body(L, ti, to, rows, out, 0, 1);
        else dw_body(L, ti, to, rows, out, 0, 0);
    }
}

NN_AI void cc_ch353(const uint32_t *const *R, int stepw, const uint32_t *wc, int8_t *po, int ow, int cout, int32_t b, int32_t m, int32_t ozp, const int RS)
{
    const int32_t K = (int32_t)(1u << (RS - 1)) + (int32_t)((uint32_t)ozp << RS);
    int ox = 0;
    for (; ox + 3 < ow; ox += 4) {
        int32_t a0 = b, a1 = b, a2 = b, a3 = b;
        const uint32_t *wp = wc;
        for (int ky = 0; ky < 3; ky++) {
            const uint32_t *x0 = R[ky] + ox * stepw;
            const uint32_t *x1 = x0 + stepw, *x2 = x1 + stepw, *x3 = x2 + stepw;
            for (int k = 0; k < 5; k++) {
                uint32_t W_ = wp[k];
                a0 = d_smlad(x0[k], W_, a0);
                a1 = d_smlad(x1[k], W_, a1);
                a2 = d_smlad(x2[k], W_, a2);
                a3 = d_smlad(x3[k], W_, a3);
            }
            wp += 5;
        }
        po[0] = rq_cs(a0, m, K, RS);
        po[cout] = rq_cs(a1, m, K, RS);
        po[2 * cout] = rq_cs(a2, m, K, RS);
        po[3 * cout] = rq_cs(a3, m, K, RS);
        po += 4 * cout;
    }
    for (; ox < ow; ox++) {
        int32_t a0 = b;
        const uint32_t *wp = wc;
        for (int ky = 0; ky < 3; ky++) {
            const uint32_t *x = R[ky] + ox * stepw;
            for (int i = 0; i < 5; i++) a0 = d_smlad(x[i], wp[i], a0);
            wp += 5;
        }
        *po = rq_cs(a0, m, K, RS);
        po += cout;
    }
}

NN_AI void cc_body(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, const int KH_, const int NWK_, const int SW_, const int fast, const int full)
{
    const int cin = ti->c, iw = ti->w, kw = L->k_w, sw = L->s_w, pl = L->pad_l;
    const int kh = KH_ ? KH_ : L->k_h;
    const int cout = to->c, ow = to->w;
    const int32_t zp = ti->zp, ozp = to->zp;
    const int K1 = kw * cin, nwk = NWK_ ? NWK_ : ((K1 + 1) >> 1), KP = 2 * nwk;
    const int RB = (((ow - 1) * sw + kw + 2) * cin + 3) & ~1;
    const int valid = iw * cin;
    const uint32_t off = ((uint32_t)(uint16_t)(-zp)) * 0x00010001u;
    for (int ky = 0; ky < kh; ky++) {
        int16_t *bb = scr + ky * RB;
        const int8_t *r = rows[ky];
        int i = 0;
        const int lead = pl * cin;
        for (; i < lead && i < RB; i++) bb[i] = 0;
        if (r) {
            int n = RB - lead < valid ? RB - lead : valid;
            int j = 0;
            if ((lead & 1) == 0) {
                uint32_t *wd = (uint32_t *)(bb + lead);
                for (; j + 3 < n; j += 4) {
                    uint32_t v = d_rd32(r + j);
                    uint32_t e = d_sxtab16(off, v), o = d_sxtab16_ror8(off, v);
                    wd[j >> 1] = d_pkhbt16(e, o);
                    wd[(j >> 1) + 1] = d_pkhtb16(o, e);
                }
            }
            for (; j < n; j++) bb[lead + j] = (int16_t)(r[j] - zp);
            i = lead + n;
        }
        for (; i < RB; i++) bb[i] = 0;
    }
    const int stepw = SW_ ? SW_ : ((sw * cin) >> 1);
    const int lo = L->act_min, hi = L->act_max;
    const uint32_t *R[4];
    for (int ky = 0; ky < kh; ky++) R[ky] = (const uint32_t *)(scr + ky * RB);
    const uint8_t *chm = fast == 3 ? nn_chm_tab[L - nn_layers] : 0;
    const int8_t *chc = fast == 3 ? nn_chc_tab[L - nn_layers] : 0;
    for (int co = 0; co < cout; co++) {
        const uint32_t *wc = (const uint32_t *)(L_W16(L) + co * kh * KP);
        const int32_t b = 2 * L->b[co], m = L->mult[co];
        const int sh = L->shift[co];
        int8_t *po = out + co;
        int ox = 0;
        if (fast == 3 && chm[co] == 2) {
            const int8_t cv = chc[co];
            for (int x = 0; x < ow; x++) po[x * cout] = cv;
            continue;
        }
#ifndef CC_NO_CRS
        if ((fast == 1 || (fast == 3 && chm[co] == 1)) && KH_ == 3 && NWK_ == 5 && SW_ == 3 && full && sh <= -1 && sh >= -22 && L_VAR(L)) {
            switch (-sh) {
#define CRS(k) case k: cc_ch353(R, stepw, wc, po, ow, cout, b, m, ozp, k); break;
                CRS(1) CRS(2) CRS(3) CRS(4) CRS(5) CRS(6) CRS(7) CRS(8) CRS(9) CRS(10) CRS(11)
                CRS(12) CRS(13) CRS(14) CRS(15) CRS(16) CRS(17) CRS(18) CRS(19) CRS(20) CRS(21) CRS(22)
#undef CRS
            }
            continue;
        }
#endif
        if (fast == 3 && chm[co] == 0) {
            for (; ox < ow; ox++) {
                int32_t a0 = 0;
                const uint32_t *wp = wc;
                for (int ky = 0; ky < kh; ky++) {
                    const uint32_t *x = R[ky] + ox * stepw;
                    for (int i = 0; i < nwk; i++) a0 = d_smlad(x[i], wp[i], a0);
                    wp += nwk;
                }
                const int32_t acc = (int32_t)((uint32_t)(a0 >> 1) + (uint32_t)L->b[co]);
                *po = req2(acc, m, sh, ozp, lo, hi, 0, full);
                po += cout;
            }
            continue;
        }
        if (KH_ == 3 && NWK_ == 5) {
            for (; ox + 3 < ow; ox += 4) {
                int32_t a0 = b, a1 = b, a2 = b, a3 = b;
                const uint32_t *wp = wc;
#define CC4(k)                                \
    do {                                      \
        uint32_t W_ = wp[k];                  \
        a0 = d_smlad(x0[k], W_, a0);          \
        a1 = d_smlad(x1[k], W_, a1);          \
        a2 = d_smlad(x2[k], W_, a2);          \
        a3 = d_smlad(x3[k], W_, a3);          \
    } while (0)
#define CCROW(ky)                                              \
    do {                                                       \
        const uint32_t *x0 = R[ky] + ox * stepw;               \
        const uint32_t *x1 = x0 + stepw;                       \
        const uint32_t *x2 = x1 + stepw;                       \
        const uint32_t *x3 = x2 + stepw;                       \
        CC4(0); CC4(1); CC4(2); CC4(3); CC4(4);                \
        wp += 5;                                               \
    } while (0)
                CCROW(0);
                CCROW(1);
                CCROW(2);
#undef CCROW
#undef CC4
                po[0] = req2d(a0, m, sh, ozp, lo, hi, fast, full);
                po[cout] = req2d(a1, m, sh, ozp, lo, hi, fast, full);
                po[2 * cout] = req2d(a2, m, sh, ozp, lo, hi, fast, full);
                po[3 * cout] = req2d(a3, m, sh, ozp, lo, hi, fast, full);
                po += 4 * cout;
            }
        }
        for (; ox + 3 < ow; ox += 4) {
            int32_t a0 = b, a1 = b, a2 = b, a3 = b;
            const uint32_t *wp = wc;
            for (int ky = 0; ky < kh; ky++) {
                const uint32_t *x = R[ky] + ox * stepw;
                for (int i = 0; i < nwk; i++) {
                    uint32_t W = wp[i];
                    a0 = d_smlad(x[i], W, a0);
                    a1 = d_smlad(x[i + stepw], W, a1);
                    a2 = d_smlad(x[i + 2 * stepw], W, a2);
                    a3 = d_smlad(x[i + 3 * stepw], W, a3);
                }
                wp += nwk;
            }
            po[0] = req2d(a0, m, sh, ozp, lo, hi, fast, full);
            po[cout] = req2d(a1, m, sh, ozp, lo, hi, fast, full);
            po[2 * cout] = req2d(a2, m, sh, ozp, lo, hi, fast, full);
            po[3 * cout] = req2d(a3, m, sh, ozp, lo, hi, fast, full);
            po += 4 * cout;
        }
        for (; ox < ow; ox++) {
            int32_t a0 = b;
            const uint32_t *wp = wc;
            for (int ky = 0; ky < kh; ky++) {
                const uint32_t *x = R[ky] + ox * stepw;
                for (int i = 0; i < nwk; i++) a0 = d_smlad(x[i], wp[i], a0);
                wp += nwk;
            }
            *po = req2d(a0, m, sh, ozp, lo, hi, fast, full);
            po += cout;
        }
    }
}

__attribute__((noinline)) static void cc_gen3_s(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, int full)
{
    if (full) cc_body(L, ti, to, rows, out, 3, 5, 3, 3, 1);
    else cc_body(L, ti, to, rows, out, 3, 5, 3, 3, 0);
}
__attribute__((noinline)) static void cc_gen3_g(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, int full)
{
    if (full) cc_body(L, ti, to, rows, out, 0, 0, 0, 3, 1);
    else cc_body(L, ti, to, rows, out, 0, 0, 0, 3, 0);
}
__attribute__((noinline)) static void cc_gen2_s(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, int full)
{
    if (full) cc_body(L, ti, to, rows, out, 3, 5, 3, 2, 1);
    else cc_body(L, ti, to, rows, out, 3, 5, 3, 2, 0);
}
__attribute__((noinline)) static void cc_gen2_g(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, int full)
{
    if (full) cc_body(L, ti, to, rows, out, 0, 0, 0, 2, 1);
    else cc_body(L, ti, to, rows, out, 0, 0, 0, 2, 0);
}
static void cc_row_gen(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out, int mode, int full, int spec)
{
    if (mode == 3) {
        if (spec) cc_gen3_s(L, ti, to, rows, out, full);
        else cc_gen3_g(L, ti, to, rows, out, full);
    } else {
        if (spec) cc_gen2_s(L, ti, to, rows, out, full);
        else cc_gen2_g(L, ti, to, rows, out, full);
    }
}

int k_cc_ok(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to)
{
    if (L_W16(L) == 0 || L->k_h > 4 || ((L->s_w * ti->c) & 1)) return 0;
    const int RB = (((to->w - 1) * L->s_w + L->k_w + 2) * ti->c + 3) & ~1;
    return L->k_h * RB <= SCR_HW;
}

void k_cc_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out)
{
    const int full = L->act_min == -128 && L->act_max == 127;
    const int nwk = (L->k_w * ti->c + 1) >> 1;
    const int stepw = (L->s_w * ti->c) >> 1;
    if (L->k_h == 3 && nwk == 5 && stepw == 3 && L_FAST(L) && full) {
        cc_body(L, ti, to, rows, out, 3, 5, 3, 1, 1);
        return;
    }
    if (L_FAST3(L) || L_FAST2(L)) {
        cc_row_gen(L, ti, to, rows, out, L_FAST3(L) ? 3 : 2, full, L->k_h == 3 && nwk == 5 && stepw == 3);
        return;
    }
    if (L_FAST(L)) {
        if (full) cc_body(L, ti, to, rows, out, 0, 0, 0, 1, 1);
        else cc_body(L, ti, to, rows, out, 0, 0, 0, 1, 0);
    } else {
        if (full) cc_body(L, ti, to, rows, out, 0, 0, 0, 0, 1);
        else cc_body(L, ti, to, rows, out, 0, 0, 0, 0, 0);
    }
}

void k_avgpool_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out)
{
    const int C = to->c, iw = ti->w, ow = to->w;
    const int kh = L->k_h, kw = L->k_w;
    for (int ox = 0; ox < ow; ox++) {
        const int ix0 = ox * L->s_w - L->pad_l;
        for (int c = 0; c < C; c++) {
            int32_t acc = 0, n = 0;
            for (int ky = 0; ky < kh; ky++) {
                const int8_t *r = rows[ky];
                if (!r) continue;
                for (int kx = 0; kx < kw; kx++) {
                    const int ix = ix0 + kx;
                    if (ix < 0 || ix >= iw) continue;
                    acc += r[ix * C + c];
                    n++;
                }
            }
            if (n == 0) { out[ox * C + c] = 0; continue; }
            acc = acc > 0 ? (acc + n / 2) / n : (acc - n / 2) / n;
            out[ox * C + c] = clampq(acc, L->act_min, L->act_max);
        }
    }
}

NN_AI int32_t srdhm_b(int32_t a, int32_t b)
{
    return d_smmulr(a * 2, b);
}

#ifndef ADD_NO_CACHE
static int32_t add_cache[512];
static int add_cache_layer = -1;
#endif

void k_add_row(const nn_layer_t *L, const nn_tensor_t *t1, const nn_tensor_t *t2, const nn_tensor_t *to, const int8_t *a, const int8_t *b, int8_t *out)
{
    const uint32_t n = to->row_bytes;
    const int32_t z1 = t1->zp, z2 = t2->zp, ozp = to->zp, ls = L->left_shift;
    const int32_t m1 = L->m1, m2 = L->m2, mo = L->mo;
    const int e1 = -L->s1, e2 = -L->s2, eo = -L->so;
    const int sub = L->op == OP_SUB;
    const int lo = L->act_min, hi = L->act_max;
    const int bounded = ls <= 21;
    if (bounded && n >= 128) {
#ifndef ADD_NO_CACHE
        int32_t *l1 = add_cache, *l2 = l1 + 256;
        const int li = (int)(L - nn_layers);
        if (add_cache_layer != li) {
            for (int v = -128; v < 128; v++) {
                l1[(uint8_t)v] = rdpot(srdhm_b((v - z1) * (1 << ls), m1), e1);
                l2[(uint8_t)v] = rdpot(srdhm_b((v - z2) * (1 << ls), m2), e2);
            }
            add_cache_layer = li;
        }
#else
        int32_t *l1 = (int32_t *)scr, *l2 = l1 + 256;
        for (int v = -128; v < 128; v++) {
            l1[(uint8_t)v] = rdpot(srdhm_b((v - z1) * (1 << ls), m1), e1);
            l2[(uint8_t)v] = rdpot(srdhm_b((v - z2) * (1 << ls), m2), e2);
        }
#endif
        const int sg = sub ? -1 : 1;
        uint32_t i = 0;
#ifndef ADD_NO_FASTRQ
        if (eo >= 1 && eo <= 22 && lo == -128 && hi == 127) {
            const int32_t K = (int32_t)(1u << (eo - 1)) + (int32_t)((uint32_t)ozp << eo);
#define ADD_LOOP(OPR)                                                                    \
    for (; i + 3 < n; i += 4) {                                                          \
        uint32_t va = d_rd32(a + i), vb = d_rd32(b + i);                                 \
        uint32_t o = 0;                                                                  \
        for (int k = 0; k < 4; k++) {                                                    \
            int32_t r = l1[(va >> (8 * k)) & 0xFF] OPR l2[(vb >> (8 * k)) & 0xFF];       \
            int32_t x = d_smmulr(r * 2, mo);                                             \
            int32_t v = (x + K - (int32_t)((uint32_t)x >> 31)) >> eo;                    \
            o |= (uint32_t)(uint8_t)d_ssat8(v) << (8 * k);                               \
        }                                                                                \
        memcpy(out + i, &o, 4);                                                          \
    }
            if (sub) {
                ADD_LOOP(-)
            } else {
                ADD_LOOP(+)
            }
#undef ADD_LOOP
        }
#endif
        for (; i + 3 < n; i += 4) {
            uint32_t va = d_rd32(a + i), vb = d_rd32(b + i);
            uint32_t o = 0;
            for (int k = 0; k < 4; k++) {
                int32_t r = l1[(va >> (8 * k)) & 0xFF] + sg * l2[(vb >> (8 * k)) & 0xFF];
                o |= (uint32_t)(uint8_t)clampq(rdpot(srdhm_b(r, mo), eo) + ozp, lo, hi) << (8 * k);
            }
            memcpy(out + i, &o, 4);
        }
        for (; i < n; i++) {
            int32_t r = l1[(uint8_t)a[i]] + sg * l2[(uint8_t)b[i]];
            out[i] = clampq(rdpot(srdhm_b(r, mo), eo) + ozp, lo, hi);
        }
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        int32_t x1 = (a[i] - z1) * (1 << ls);
        int32_t x2 = (b[i] - z2) * (1 << ls);
        int32_t s1, s2, r;
        if (bounded) {
            s1 = rdpot(srdhm_b(x1, m1), e1);
            s2 = rdpot(srdhm_b(x2, m2), e2);
            r = sub ? s1 - s2 : s1 + s2;
            r = rdpot(srdhm(r, mo), eo) + ozp;
        } else {
            s1 = rdpot(srdhm(x1, m1), e1);
            s2 = rdpot(srdhm(x2, m2), e2);
            r = sub ? s1 - s2 : s1 + s2;
            r = rdpot(srdhm(r, mo), eo) + ozp;
        }
        out[i] = clampq(r, lo, hi);
    }
}

int8_t k_cst_val(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, int8_t in, int c)
{
    const int32_t zi = ti->zp, zc = L->cst_zp, ozp = to->zp, ls = L->left_shift;
    int32_t xv = in - zi;
    int32_t cv = L->cst[c] - zc;
    int32_t v1 = L->cst_first ? cv : xv;
    int32_t v2 = L->cst_first ? xv : cv;
    int32_t r;
    if (L->op == OP_MUL) {
        r = mbqm(v1 * v2, L->mo, L->so) + ozp;
    } else {
        int32_t s1 = rdpot(srdhm(v1 * (1 << ls), L->m1), -L->s1);
        int32_t s2 = rdpot(srdhm(v2 * (1 << ls), L->m2), -L->s2);
        r = L->op == OP_SUB ? s1 - s2 : s1 + s2;
        r = rdpot(srdhm(r, L->mo), -L->so) + ozp;
    }
    return clampq(r, L->act_min, L->act_max);
}

void k_cst_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out)
{
    const int C = to->c, w = to->w;
    for (int x = 0; x < w; x++)
        for (int c = 0; c < C; c++) out[x * C + c] = k_cst_val(L, ti, to, in[x * C + c], c);
}

void k_lut_row(const int8_t *lut, int C, int w, const int8_t *in, int8_t *out)
{
    const int n = C * w;
    const uint8_t *u = (const uint8_t *)lut;
    if (C == 1) {
        int i = 0;
        for (; i + 3 < n; i += 4) {
            uint32_t v = d_rd32(in + i);
            uint32_t o = (uint32_t)u[v & 0xFF] | ((uint32_t)u[(v >> 8) & 0xFF] << 8) | ((uint32_t)u[(v >> 16) & 0xFF] << 16) | ((uint32_t)u[v >> 24] << 24);
            memcpy(out + i, &o, 4);
        }
        for (; i < n; i++) out[i] = lut[(uint8_t)in[i]];
        return;
    }
    if (C == 3) {
        const uint8_t *l0 = u, *l1 = u + 256, *l2 = u + 512;
        int i = 0;
        for (; i + 11 < n; i += 12) {
            uint32_t v0 = d_rd32(in + i), v1 = d_rd32(in + i + 4), v2 = d_rd32(in + i + 8);
            uint32_t o0 = (uint32_t)l0[v0 & 0xFF] | ((uint32_t)l1[(v0 >> 8) & 0xFF] << 8) | ((uint32_t)l2[(v0 >> 16) & 0xFF] << 16) | ((uint32_t)l0[v0 >> 24] << 24);
            uint32_t o1 = (uint32_t)l1[v1 & 0xFF] | ((uint32_t)l2[(v1 >> 8) & 0xFF] << 8) | ((uint32_t)l0[(v1 >> 16) & 0xFF] << 16) | ((uint32_t)l1[v1 >> 24] << 24);
            uint32_t o2 = (uint32_t)l2[v2 & 0xFF] | ((uint32_t)l0[(v2 >> 8) & 0xFF] << 8) | ((uint32_t)l1[(v2 >> 16) & 0xFF] << 16) | ((uint32_t)l2[v2 >> 24] << 24);
            memcpy(out + i, &o0, 4);
            memcpy(out + i + 4, &o1, 4);
            memcpy(out + i + 8, &o2, 4);
        }
        for (; i < n; i += 3) {
            out[i] = (int8_t)l0[(uint8_t)in[i]];
            out[i + 1] = (int8_t)l1[(uint8_t)in[i + 1]];
            out[i + 2] = (int8_t)l2[(uint8_t)in[i + 2]];
        }
        return;
    }
    for (int x = 0; x < w; x++)
        for (int c = 0; c < C; c++) out[x * C + c] = lut[c * 256 + (uint8_t)in[x * C + c]];
}

void k_concat_row(const nn_layer_t *L, const nn_tensor_t *const *ti, const int8_t *const *in, const nn_tensor_t *to, int8_t *out)
{
    const int w = to->w;
    if (L->n_in == 3 && ti[0]->c == 1 && ti[1]->c == 1 && ti[2]->c == 1) {
        const int8_t *a = in[0], *b = in[1], *c = in[2];
        int x = 0;
        if (a == b && b == c) {
            for (; x + 3 < w; x += 4) {
                uint32_t v = d_rd32(a + x);
                uint32_t p0 = v & 0xFF, p1 = (v >> 8) & 0xFF, p2 = (v >> 16) & 0xFF, p3 = v >> 24;
                uint32_t o0 = p0 | (p0 << 8) | (p0 << 16) | (p1 << 24);
                uint32_t o1 = p1 | (p1 << 8) | (p2 << 16) | (p2 << 24);
                uint32_t o2 = p2 | (p3 << 8) | (p3 << 16) | (p3 << 24);
                memcpy(out + 3 * x, &o0, 4);
                memcpy(out + 3 * x + 4, &o1, 4);
                memcpy(out + 3 * x + 8, &o2, 4);
            }
        }
        for (; x < w; x++) {
            out[3 * x] = a[x];
            out[3 * x + 1] = b[x];
            out[3 * x + 2] = c[x];
        }
        return;
    }
    for (int x = 0; x < w; x++) {
        int8_t *po = out + x * to->c;
        for (int k = 0; k < L->n_in; k++) {
            const int c = ti[k]->c;
            const int8_t *pi = in[k] + x * c;
            for (int j = 0; j < c; j++) *po++ = pi[j];
        }
    }
}

void k_fc(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out)
{
    const int n = ti->h * ti->row_bytes, m = to->c;
    const int32_t zp = ti->zp, ozp = to->zp;
    for (int o = 0; o < m; o++) {
        const int8_t *w = L->w + o * n;
        int32_t acc = L->b[o];
        for (int i = 0; i < n; i++) acc += (in[i] - zp) * w[i];
        out[o] = clampq(mbqm(acc, L->mult[o], L->shift[o]) + ozp, L->act_min, L->act_max);
    }
}

void k_logistic(const nn_layer_t *L, const int8_t *in, int8_t *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) out[i] = L->lut[(uint8_t)in[i]];
}

int8_t k_req_const(const nn_layer_t *L, int c, int32_t ozp)
{
    int32_t v = mbqm(L->b[c], L->mult[c], L->shift[c]) + ozp;
    return clampq(v, L->act_min, L->act_max);
}

int k_ch_gen_ok(int sh, int64_t bound)
{
    if (sh > 7 || sh < -31) return 0;
    const int ls = sh > 0 ? sh : 0;
    return (bound << ls) < (1ll << 30);
}

int k_selftest_rq(uint32_t seed)
{
    uint32_t s = seed;
    for (int i = 0; i < 2000000; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t acc = (int32_t)(s % 0x7FFFFFFEu) - 0x3FFFFFFF;
        s = s * 1664525u + 1013904223u;
        int32_t m = (int32_t)(0x40000000u + (s & 0x3FFFFFFFu));
        s = s * 1664525u + 1013904223u;
        int rs = 1 + (int)(s % 31u);
        if (rq_fast(acc, m, rs) != mbqm(acc, m, -rs)) return i + 1;
        s = s * 1664525u + 1013904223u;
        int sh = (int)(s % 39u) - 31;
        int ls = sh > 0 ? sh : 0;
        int32_t a1 = acc >> (1 + ls);
        if (rq_gen(2 * a1, m, sh) != mbqm(a1, m, sh)) return -(i + 1);
    }
    return 0;
}
