#include <stdint.h>

#ifndef N_START
#define N_START 2u
#endif

#ifndef N_END
#define N_END 256u
#endif

#ifndef N_STEP
#define N_STEP 2u
#endif

#ifndef SOFTMAX_ITERS
#define SOFTMAX_ITERS 1000u
#endif

#ifndef ARM_CPU_HZ
#define ARM_CPU_HZ 666666667u
#endif

#ifndef RESULT_BASE
#define RESULT_BASE 0x00020000u
#endif

#ifndef INPUT_MODE
#define INPUT_MODE 0u
#endif

#ifndef SOFTMAX_ROUTINE
#define SOFTMAX_ROUTINE 0u
#endif

#ifndef ARM_ENABLE_ICACHE_BPU
#define ARM_ENABLE_ICACHE_BPU 0u
#endif

#ifndef ARM_ENABLE_MMU_DCACHE
#define ARM_ENABLE_MMU_DCACHE 0u
#endif

#define MAX_N 256u
#define MAX_ROWS (((N_END - N_START) / N_STEP) + 1u)
#define PROBE_COUNT 4u
#define PROBE_MAX_N 16u
#define RESULT_MAGIC 0x41524D42u
#define RESULT_VERSION 2u
#define SOFTMAX_ROUTINE_TAYLOR_SHIFT 0u
#define SOFTMAX_ROUTINE_PWL_RECIP 1u
#define RESULT_STATUS_RUNNING 1u
#define RESULT_STATUS_DONE 2u
#define ROUTINE_TAYLOR7_SHIFT_Q16 0x54534846u
#define ROUTINE_PWL_RECIP_Q16 0x50575243u
#define TIMER_ARM_PMU_CCNT 0x504D5543u

typedef struct {
    uint32_t n;
    uint32_t iterations;
    uint32_t cycles_total;
    uint32_t cycles_avg_q16;
    int32_t max_x_q16;
    int32_t exp_sum_q16;
    int32_t prob_sum_q16;
    int32_t shift;
    uint32_t checksum;
    int32_t p_first_q16;
    int32_t p_mid_q16;
    int32_t p_last_q16;
    int32_t input_first_q16;
    int32_t input_last_q16;
    uint32_t reserved0;
    uint32_t reserved1;
} bench_row_t;

typedef struct {
    uint32_t n;
    uint32_t prob_count;
    uint32_t checksum;
    int32_t prob_sum_q16;
    int32_t probs_q16[PROBE_MAX_N];
} probe_row_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t status;
    uint32_t row_count;
    uint32_t n_start;
    uint32_t n_end;
    uint32_t n_step;
    uint32_t iterations;
    uint32_t cpu_hz;
    uint32_t input_mode;
    uint32_t routine_id;
    uint32_t timer_id;
    uint32_t total_checksum;
    uint32_t probe_count;
    uint32_t probe_max_n;
    uint32_t reserved2;
    bench_row_t rows[MAX_ROWS];
    probe_row_t probes[PROBE_COUNT];
} bench_result_t;

static int32_t input_q16[MAX_N];
static int32_t prob_q16[MAX_N];
static volatile uint32_t sink_checksum;

#if ARM_ENABLE_MMU_DCACHE
static uint32_t translation_table[4096] __attribute__((aligned(16384)));
#endif

static inline uint32_t arm_read_sctlr(void) {
    uint32_t value;
    __asm__ volatile("mrc p15, 0, %0, c1, c0, 0" : "=r"(value));
    return value;
}

static inline void arm_write_sctlr(uint32_t value) {
    __asm__ volatile("mcr p15, 0, %0, c1, c0, 0" :: "r"(value) : "memory");
    __asm__ volatile("isb" ::: "memory");
}

static inline void arm_enable_icache_bpu_if_requested(void) {
#if ARM_ENABLE_ICACHE_BPU || ARM_ENABLE_MMU_DCACHE
    uint32_t zero = 0;
    __asm__ volatile("mcr p15, 0, %0, c7, c5, 0" :: "r"(zero) : "memory");
    __asm__ volatile("mcr p15, 0, %0, c7, c5, 6" :: "r"(zero) : "memory");
    __asm__ volatile("dsb" ::: "memory");
    __asm__ volatile("isb" ::: "memory");

    uint32_t sctlr = arm_read_sctlr();
    sctlr |= (1u << 12); /* I-cache enable. */
    sctlr |= (1u << 11); /* Branch prediction enable. */
    arm_write_sctlr(sctlr);
#endif
}

static inline void arm_clean_dcache_range(uintptr_t start, uintptr_t size) {
#if ARM_ENABLE_MMU_DCACHE
    uintptr_t addr = start & ~(uintptr_t)31u;
    uintptr_t end = (start + size + 31u) & ~(uintptr_t)31u;
    for (; addr < end; addr += 32u) {
        __asm__ volatile("mcr p15, 0, %0, c7, c10, 1" :: "r"(addr) : "memory");
    }
    __asm__ volatile("dsb" ::: "memory");
#else
    (void)start;
    (void)size;
#endif
}

static void arm_enable_mmu_dcache_if_requested(void) {
#if ARM_ENABLE_MMU_DCACHE
    const uint32_t ddr_wb = 0x15de6u;
    const uint32_t pl_strong = 0x0c02u;
    const uint32_t device = 0x0c06u;
    const uint32_t sram_wb = 0x0c0eu;
    const uint32_t qspi_wt = 0x0c0au;
    const uint32_t ocm_high_wb = 0x4c0eu;

    for (uint32_t i = 0; i < 4096u; ++i) {
        uint32_t attr = 0u;

        if (i < 0x400u) {
            attr = ddr_wb;
        } else if (i < 0xC00u) {
            attr = pl_strong;
        } else if (i >= 0xE00u && i < 0xE03u) {
            attr = device;
        } else if (i >= 0xE10u && i < 0xE40u) {
            attr = device;
        } else if (i >= 0xE40u && i < 0xE60u) {
            attr = sram_wb;
        } else if (i >= 0xF80u && i < 0xF90u) {
            attr = device;
        } else if (i >= 0xFC0u && i < 0xFE0u) {
            attr = qspi_wt;
        } else if (i == 0xFFFu) {
            attr = ocm_high_wb;
        }

        translation_table[i] = attr ? ((i << 20) | attr) : 0u;
    }

    if ((RESULT_BASE >> 20) != 0u) {
        uint32_t result_section = RESULT_BASE >> 20;
        translation_table[result_section] = (result_section << 20) | device;
    }

    uint32_t zero = 0;
    __asm__ volatile("dsb" ::: "memory");
    __asm__ volatile("mcr p15, 0, %0, c7, c5, 0" :: "r"(zero) : "memory");
    __asm__ volatile("mcr p15, 0, %0, c7, c5, 6" :: "r"(zero) : "memory");
    __asm__ volatile("mcr p15, 0, %0, c8, c7, 0" :: "r"(zero) : "memory");

    uint32_t ttbcr = 0;
    __asm__ volatile("mcr p15, 0, %0, c2, c0, 2" :: "r"(ttbcr) : "memory");

    uint32_t ttbr0 = ((uint32_t)(uintptr_t)translation_table) | 0x5Bu;
    __asm__ volatile("mcr p15, 0, %0, c2, c0, 0" :: "r"(ttbr0) : "memory");

    uint32_t dacr = 0xFFFFFFFFu;
    __asm__ volatile("mcr p15, 0, %0, c3, c0, 0" :: "r"(dacr) : "memory");

    __asm__ volatile("dsb" ::: "memory");
    __asm__ volatile("isb" ::: "memory");

    uint32_t sctlr = arm_read_sctlr();
    sctlr |= (1u << 0);  /* MMU enable. */
    sctlr |= (1u << 2);  /* D-cache enable. */
    sctlr |= (1u << 11); /* Branch prediction enable. */
    sctlr |= (1u << 12); /* I-cache enable. */
    arm_write_sctlr(sctlr);

    uint32_t actlr;
    __asm__ volatile("mrc p15, 0, %0, c1, c0, 1" : "=r"(actlr));
    actlr |= (1u << 0); /* Cache/TLB maintenance broadcast. */
    actlr |= (1u << 1); /* L2 prefetch hint. */
    actlr |= (1u << 2); /* D-side prefetch. */
    actlr |= (1u << 6); /* SMP/coherency bit. */
    __asm__ volatile("mcr p15, 0, %0, c1, c0, 1" :: "r"(actlr) : "memory");
    __asm__ volatile("dsb" ::: "memory");
    __asm__ volatile("isb" ::: "memory");
#endif
}

static inline uint32_t pmu_read_ccnt(void) {
    uint32_t value;
    __asm__ volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(value));
    return value;
}

static inline void pmu_write_ccnt(uint32_t value) {
    __asm__ volatile("mcr p15, 0, %0, c9, c13, 0" :: "r"(value));
}

static inline void pmu_enable_cycle_counter(void) {
    uint32_t value;

    value = 0x7u;
    __asm__ volatile("mcr p15, 0, %0, c9, c12, 0" :: "r"(value));

    value = 0x80000000u;
    __asm__ volatile("mcr p15, 0, %0, c9, c12, 1" :: "r"(value));

    value = 0x80000000u;
    __asm__ volatile("mcr p15, 0, %0, c9, c14, 2" :: "r"(value));
}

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
#if INPUT_MODE == 1
    return (int32_t)(-65536 + (int32_t)(16384u * i));
#else
    uint32_t num = 196608u * (i + 1u);
    return (int32_t)((num + 5u) / 10u);
#endif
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

static int is_probe_n(uint32_t n) {
    return n == 2u || n == 4u || n == 8u || n == 16u;
}

static void write_probe(volatile probe_row_t *probe, uint32_t n, int32_t prob_sum) {
    probe->n = n;
    probe->prob_count = n;
    probe->checksum = checksum_probs(n);
    probe->prob_sum_q16 = prob_sum;

    for (uint32_t i = 0; i < PROBE_MAX_N; ++i) {
        probe->probs_q16[i] = (i < n) ? prob_q16[i] : 0;
    }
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

static void softmax_q16_selected(uint32_t n,
                                 int32_t *max_x_out,
                                 int32_t *exp_sum_out,
                                 int32_t *prob_sum_out,
                                 int32_t *shift_out) {
#if SOFTMAX_ROUTINE == SOFTMAX_ROUTINE_PWL_RECIP
    softmax_q16_pwl_recip(n, max_x_out, exp_sum_out, prob_sum_out, shift_out);
#else
    softmax_q16_taylor_shift(n, max_x_out, exp_sum_out, prob_sum_out, shift_out);
#endif
}

static void run_one_n(uint32_t n, bench_row_t *row) {
    int32_t max_x = 0;
    int32_t exp_sum = 0;
    int32_t prob_sum = 0;
    int32_t shift = 0;
    uint32_t local_sink = sink_checksum;

    init_input(n);

    for (uint32_t i = 0; i < 16u; ++i) {
        softmax_q16_selected(n, &max_x, &exp_sum, &prob_sum, &shift);
        local_sink ^= (uint32_t)prob_q16[(i + n) % n];
    }

    pmu_write_ccnt(0);
    uint32_t start = pmu_read_ccnt();
    for (uint32_t iter = 0; iter < SOFTMAX_ITERS; ++iter) {
        softmax_q16_selected(n, &max_x, &exp_sum, &prob_sum, &shift);
        local_sink ^= (uint32_t)prob_q16[(iter + n) % n];
    }
    uint32_t end = pmu_read_ccnt();
    sink_checksum = local_sink;

    uint32_t cycles = end - start;
    uint64_t avg_q16 = ((uint64_t)cycles << 16) / SOFTMAX_ITERS;

    row->n = n;
    row->iterations = SOFTMAX_ITERS;
    row->cycles_total = cycles;
    row->cycles_avg_q16 = (uint32_t)avg_q16;
    row->max_x_q16 = max_x;
    row->exp_sum_q16 = exp_sum;
    row->prob_sum_q16 = prob_sum;
    row->shift = shift;
    row->checksum = checksum_probs(n) ^ local_sink;
    row->p_first_q16 = prob_q16[0];
    row->p_mid_q16 = prob_q16[n / 2u];
    row->p_last_q16 = prob_q16[n - 1u];
    row->input_first_q16 = input_q16[0];
    row->input_last_q16 = input_q16[n - 1u];
    row->reserved0 = 0;
    row->reserved1 = 0;
}

int main(void) {
    volatile bench_result_t *result = (volatile bench_result_t *)RESULT_BASE;

    arm_enable_icache_bpu_if_requested();
    arm_enable_mmu_dcache_if_requested();
    uint32_t sctlr = arm_read_sctlr();

    result->magic = 0;
    result->version = RESULT_VERSION;
    result->status = RESULT_STATUS_RUNNING;
    result->row_count = 0;
    result->n_start = N_START;
    result->n_end = N_END;
    result->n_step = N_STEP;
    result->iterations = SOFTMAX_ITERS;
    result->cpu_hz = ARM_CPU_HZ;
    result->input_mode = INPUT_MODE;
#if SOFTMAX_ROUTINE == SOFTMAX_ROUTINE_PWL_RECIP
    result->routine_id = ROUTINE_PWL_RECIP_Q16;
#else
    result->routine_id = ROUTINE_TAYLOR7_SHIFT_Q16;
#endif
    result->timer_id = TIMER_ARM_PMU_CCNT;
    result->total_checksum = 0;
    result->probe_count = 0;
    result->probe_max_n = PROBE_MAX_N;
    result->reserved2 = sctlr;

    pmu_enable_cycle_counter();

    uint32_t row_idx = 0;
    uint32_t probe_idx = 0;
    uint32_t total_checksum = 0xA5A50000u;
    for (uint32_t n = N_START; n <= N_END; n += N_STEP) {
        if (row_idx >= MAX_ROWS) {
            break;
        }

        bench_row_t row;
        run_one_n(n, &row);
        result->rows[row_idx] = row;
        if (is_probe_n(n) && probe_idx < PROBE_COUNT) {
            write_probe(&result->probes[probe_idx], n, row.prob_sum_q16);
            probe_idx++;
            result->probe_count = probe_idx;
        }
        total_checksum ^= row.checksum + 0x9E3779B9u + (total_checksum << 6) + (total_checksum >> 2);
        row_idx++;
        result->row_count = row_idx;
    }

    result->total_checksum = total_checksum ^ sink_checksum;
    result->status = RESULT_STATUS_DONE;
    result->magic = RESULT_MAGIC;
    arm_clean_dcache_range((uintptr_t)result, sizeof(bench_result_t));

    while (1) {
        __asm__ volatile("wfe");
    }

    return 0;
}
