#define _POSIX_C_SOURCE 199309L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifndef SOFTMAX_ITERS
#define SOFTMAX_ITERS 10000u
#endif

#define MAX_N 256u
#define ROUTINE_TAYLOR_SHIFT 0u
#define ROUTINE_PWL_RECIP 1u
#define CLOCK_HZ_PL 84210526.0

static const uint32_t n_points[] = {2u, 8u, 32u, 64u, 128u, 256u};
static const uint32_t pl_cycles[] = {229u, 232u, 250u, 274u, 322u, 418u};
static const double pl_sums[] = {
    1.007415771484375,
    1.002990722656250,
    0.999816894531250,
    0.999542236328125,
    0.9990997314453125,
    0.998077392578125
};

static int32_t input_q16[MAX_N];
static int32_t prob_q16[MAX_N];
static volatile uint32_t sink_checksum;

static inline int32_t qmul_q16_round(int32_t a, int32_t b) {
    int64_t p = (int64_t)a * (int64_t)b;
    p += (int64_t)1 << 15;
    return (int32_t)(uint32_t)(p >> 16);
}

static inline int32_t add_wrap_i32(int32_t a, int32_t b) {
    return (int32_t)((uint32_t)a + (uint32_t)b);
}

static const uint32_t exp2_pts_q16[17] = {
    65536u,  68450u,  71495u,  74716u,
    78085u,  81633u,  85355u,  89284u,
    93423u,  97786u, 102391u, 107255u,
   112401u, 117854u, 123642u, 129794u,
   136350u
};

static const int32_t recip_m_q30[16] = {
    -1010580540,  -898293814,  -803736570,  -722936151,
     -653277082,  -592834072,  -540096489,  -493846624,
     -453083640,  -416972960,  -384811362,  -356001297,
     -330030611,  -306457464,  -284899613,  -277094664
};

static const int32_t recip_b_q30[16] = {
     2084322364,  1965017717,  1858640818,  1763238700,
     1677175463,  1599074407,  1527760126,  1462211896,
     1401533158,  1344924449,  1291668851,  1241119251,
     1192687225,  1145832795,  1100053996,  1091060241
};

static uint32_t exp_pwl_q16(int32_t x_q16) {
    const int32_t inv_ln2_q16 = 94548;
    const int32_t x_min = -(8 << 16);
    if (x_q16 < x_min) {
        x_q16 = x_min;
    }

    int64_t t64 = (int64_t)x_q16 * (int64_t)inv_ln2_q16;
    int32_t t_q16 = (int32_t)(t64 >> 16);
    int16_t k = (int16_t)(t_q16 >> 16);
    uint16_t frac = (uint16_t)(t_q16 - ((int32_t)k << 16));
    uint32_t idx = (uint32_t)(frac >> 12) & 0xFu;
    uint32_t rem = (uint32_t)(frac & 0x0FFFu);
    uint32_t y0 = exp2_pts_q16[idx];
    uint32_t y1 = exp2_pts_q16[idx + 1u];
    int64_t interp = (int64_t)((int32_t)y1 - (int32_t)y0) * (int64_t)rem;
    uint32_t y_frac = (uint32_t)((int64_t)y0 + (interp >> 12));

    if (k >= 0) {
        int sh = (int)k;
        if (sh > 15) {
            sh = 15;
        }
        return y_frac << sh;
    }

    int sh = (int)(-k);
    if (sh > 31) {
        return 0;
    }
    return y_frac >> sh;
}

static uint32_t recip_sum_q2_30(uint32_t sum_q16) {
    if (sum_q16 == 0u) {
        return 0x7FFFFFFFu;
    }

    int msb = 31;
    for (int b = 31; b >= 0; --b) {
        if (sum_q16 & (1u << b)) {
            msb = b;
            break;
        }
    }

    uint32_t x_q1_15_u;
    if (msb <= 15) {
        x_q1_15_u = sum_q16 << (15 - msb);
    } else {
        x_q1_15_u = sum_q16 >> (msb - 15);
    }

    uint16_t x_q1_15 = (uint16_t)x_q1_15_u;
    int32_t seg = (int32_t)((x_q1_15 - 0x8000u) >> 11);
    if (seg > 15) {
        seg = 15;
    }
    if (seg < 0) {
        seg = 0;
    }

    int64_t mx = (int64_t)recip_m_q30[seg] * (int64_t)x_q1_15;
    int32_t inv_x_q30 = (int32_t)((mx >> 15) + (int64_t)recip_b_q30[seg]);
    int e = msb - 16;
    int64_t inv_sum = inv_x_q30;
    if (e >= 0) {
        inv_sum >>= e;
    } else {
        inv_sum <<= -e;
    }

    if (inv_sum < 0) {
        inv_sum = 0;
    }
    if (inv_sum > 0x7FFFFFFFLL) {
        inv_sum = 0x7FFFFFFFLL;
    }
    return (uint32_t)inv_sum;
}

static int32_t derive_shift_dbg(uint32_t sum_q16) {
    int msb = 31;
    for (int b = 31; b >= 0; --b) {
        if (sum_q16 & (1u << b)) {
            msb = b;
            break;
        }
    }
    return (int32_t)(msb - 16);
}

static inline int32_t exp_taylor7_q16(int32_t x) {
    const int32_t one = 1 << 16;
    const int32_t c2 = 32768;
    const int32_t c3 = 10923;
    const int32_t c4 = 2731;
    const int32_t c5 = 546;
    const int32_t c6 = 91;
    const int32_t c7 = 13;

    int32_t x2 = qmul_q16_round(x, x);
    int32_t x3 = qmul_q16_round(x2, x);
    int32_t x4 = qmul_q16_round(x3, x);
    int32_t x5 = qmul_q16_round(x4, x);
    int32_t x6 = qmul_q16_round(x5, x);
    int32_t x7 = qmul_q16_round(x6, x);

    int32_t y = 0;
    y = add_wrap_i32(y, one);
    y = add_wrap_i32(y, x);
    y = add_wrap_i32(y, qmul_q16_round(x2, c2));
    y = add_wrap_i32(y, qmul_q16_round(x3, c3));
    y = add_wrap_i32(y, qmul_q16_round(x4, c4));
    y = add_wrap_i32(y, qmul_q16_round(x5, c5));
    y = add_wrap_i32(y, qmul_q16_round(x6, c6));
    y = add_wrap_i32(y, qmul_q16_round(x7, c7));

    return (y < 0) ? 0 : y;
}

static int32_t input_value_q16(uint32_t i) {
    uint32_t num = 196608u * (i + 1u);
    return (int32_t)((num + 5u) / 10u);
}

static void init_input(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        input_q16[i] = input_value_q16(i);
        prob_q16[i] = 0;
    }
}

static uint32_t checksum_probs(uint32_t n) {
    uint32_t acc = 0x9E3779B9u ^ n;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t v = (uint32_t)prob_q16[i];
        acc ^= v + 0x9E3779B9u + (acc << 6) + (acc >> 2);
    }
    return acc;
}

static void softmax_q16_taylor_shift(uint32_t n,
                                      int32_t *max_x_out,
                                      int32_t *exp_sum_out,
                                      int32_t *prob_sum_out,
                                      int32_t *shift_out) {
    const int32_t x_min = -(8 << 16);
    int32_t max_x = input_q16[0];

    for (uint32_t i = 1; i < n; ++i) {
        if (input_q16[i] > max_x) {
            max_x = input_q16[i];
        }
    }

    int32_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        int32_t x = input_q16[i] - max_x;
        if (x < x_min) {
            x = x_min;
        }
        int32_t e = exp_taylor7_q16(x);
        prob_q16[i] = e;
        sum = add_wrap_i32(sum, e);
    }

    if (sum <= 0) {
        sum = 1;
    }

    int32_t tmp = sum;
    int32_t shift = 0;
    while (tmp > (1 << 16)) {
        tmp >>= 1;
        shift++;
    }

    int32_t prob_sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        prob_q16[i] >>= shift;
        prob_sum = add_wrap_i32(prob_sum, prob_q16[i]);
    }

    *max_x_out = max_x;
    *exp_sum_out = sum;
    *prob_sum_out = prob_sum;
    *shift_out = shift;
}

static void softmax_q16_pwl_recip(uint32_t n,
                                  int32_t *max_x_out,
                                  int32_t *exp_sum_out,
                                  int32_t *prob_sum_out,
                                  int32_t *shift_out) {
    uint32_t exp_buf[MAX_N];
    int32_t max_x = input_q16[0];

    for (uint32_t i = 1; i < n; ++i) {
        if (input_q16[i] > max_x) {
            max_x = input_q16[i];
        }
    }

    uint64_t sum64 = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t e = exp_pwl_q16(input_q16[i] - max_x);
        exp_buf[i] = e;
        sum64 += (uint64_t)e;
    }

    uint32_t sum_q16 = (sum64 == 0u) ? 1u : (uint32_t)sum64;
    uint32_t inv_sum_q30 = recip_sum_q2_30(sum_q16);

    int32_t prob_sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t prod = (uint64_t)exp_buf[i] * (uint64_t)inv_sum_q30;
        prob_q16[i] = (int32_t)(uint32_t)(prod >> 30);
        prob_sum = add_wrap_i32(prob_sum, prob_q16[i]);
    }

    *max_x_out = max_x;
    *exp_sum_out = (int32_t)sum_q16;
    *prob_sum_out = prob_sum;
    *shift_out = derive_shift_dbg(sum_q16);
}

static void run_selected(uint32_t routine,
                         uint32_t n,
                         int32_t *max_x_out,
                         int32_t *exp_sum_out,
                         int32_t *prob_sum_out,
                         int32_t *shift_out) {
    if (routine == ROUTINE_PWL_RECIP) {
        softmax_q16_pwl_recip(n, max_x_out, exp_sum_out, prob_sum_out, shift_out);
    } else {
        softmax_q16_taylor_shift(n, max_x_out, exp_sum_out, prob_sum_out, shift_out);
    }
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((uint64_t)ts.tv_sec * 1000000000ull) + (uint64_t)ts.tv_nsec;
}

static void bench_one(uint32_t routine, uint32_t point_index, uint32_t iterations) {
    uint32_t n = n_points[point_index];
    int32_t max_x = 0;
    int32_t exp_sum = 0;
    int32_t prob_sum = 0;
    int32_t shift = 0;
    uint32_t local_sink = sink_checksum;

    init_input(n);
    for (uint32_t i = 0; i < 32u; ++i) {
        run_selected(routine, n, &max_x, &exp_sum, &prob_sum, &shift);
        local_sink ^= (uint32_t)prob_q16[(i + n) % n];
    }

    uint64_t start = now_ns();
    for (uint32_t iter = 0; iter < iterations; ++iter) {
        __asm__ volatile("" ::: "memory");
        run_selected(routine, n, &max_x, &exp_sum, &prob_sum, &shift);
        __asm__ volatile("" ::: "memory");
        local_sink ^= (uint32_t)prob_q16[(iter + n) % n];
    }
    uint64_t end = now_ns();
    sink_checksum = local_sink;

    double total_us = (double)(end - start) / 1000.0;
    double avg_us = total_us / (double)iterations;
    double prob_sum_f = (double)prob_sum / 65536.0;
    double pl_latency_us = ((double)pl_cycles[point_index] * 1000000.0) / CLOCK_HZ_PL;
    double speedup = avg_us / pl_latency_us;

    printf("%s,%u,%u,%.6f,%.9f,%.9f,%.9f,%d,%.9f,0x%08x,%d,%d,%d,%d,%d,%u,%.9f,%.15f,%.9f,%.9f\n",
           routine == ROUTINE_PWL_RECIP ? "pwl_recip" : "taylor_shift",
           n,
           iterations,
           total_us,
           avg_us,
           prob_sum_f,
           prob_sum_f > 1.0 ? prob_sum_f - 1.0 : 1.0 - prob_sum_f,
           shift,
           (double)exp_sum / 65536.0,
           checksum_probs(n) ^ local_sink,
           prob_q16[0],
           prob_q16[n / 2u],
           prob_q16[n - 1u],
           input_q16[0],
           input_q16[n - 1u],
           pl_cycles[point_index],
           pl_latency_us,
           pl_sums[point_index],
           speedup,
           pl_latency_us / avg_us);
}

int main(int argc, char **argv) {
    uint32_t iterations = SOFTMAX_ITERS;
    if (argc > 1) {
        unsigned long parsed = strtoul(argv[1], NULL, 10);
        if (parsed >= 1000ul) {
            iterations = (uint32_t)parsed;
        }
    }

    printf("routine,n,iterations,wall_us_total,wall_us_avg,arm_sum,arm_sum_error,arm_shift,arm_exp_sum,arm_checksum,arm_p_first_q16,arm_p_mid_q16,arm_p_last_q16,input_first_q16,input_last_q16,coprocessor_cycles,coprocessor_latency_us,coprocessor_sum,coprocessor_over_arm_speedup,coprocessor_latency_div_arm_latency\n");
    for (uint32_t r = 0; r < 2u; ++r) {
        for (uint32_t i = 0; i < sizeof(n_points) / sizeof(n_points[0]); ++i) {
            bench_one(r, i, iterations);
        }
    }
    return (int)(sink_checksum == 0xFFFFFFFFu);
}
