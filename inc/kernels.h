#ifndef KERNELS_H
#define KERNELS_H

#include "nn_types.h"

void k_conv_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out);
int k_pw_ok(const nn_tensor_t *ti, const nn_tensor_t *to);
int k_pw_variant(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to);
int k_pws_ok(const nn_tensor_t *ti, const nn_tensor_t *to);
void k_pw_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out);
int k_cc_ok(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to);
void k_cc_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out);
int k_dwp_ok(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to);
void k_dw_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out);
void k_avgpool_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *const *rows, int8_t *out);
void k_add_row(const nn_layer_t *L, const nn_tensor_t *t1, const nn_tensor_t *t2, const nn_tensor_t *to, const int8_t *a, const int8_t *b, int8_t *out);
int8_t k_cst_val(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, int8_t in, int c);
void k_cst_row(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out);
void k_lut_row(const int8_t *lut, int C, int w, const int8_t *in, int8_t *out);
void k_concat_row(const nn_layer_t *L, const nn_tensor_t *const *ti, const int8_t *const *in, const nn_tensor_t *to, int8_t *out);
void k_fc(const nn_layer_t *L, const nn_tensor_t *ti, const nn_tensor_t *to, const int8_t *in, int8_t *out);
void k_logistic(const nn_layer_t *L, const int8_t *in, int8_t *out, uint32_t n);
int8_t k_req_const(const nn_layer_t *L, int c, int32_t ozp);
int k_ch_gen_ok(int sh, int64_t bound);
int k_selftest_rq(uint32_t seed);

#endif
