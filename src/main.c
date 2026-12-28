#include "stm32f4xx.h"
#include "usart.h"
#include "sd.h"
#include "sd_stream.h"
#include "engine.h"
#include <string.h>

#define WAIT_BUTTON 0
#define GROUP_TABLE_EVERY_SAMPLE 0
#define CLASS_THRESHOLD 0.2031f

uint32_t nn_now(void) { return DWT->CYCCNT; }

__attribute__((constructor)) static void fpu_on(void)
{
    SCB->CPACR |= (0xFu << 20);
    __DSB();
    __ISB();
}

__attribute__((noinline)) static int32_t prob_permille(int8_t q)
{
    return (int32_t)(((float)q - (float)nn_out_zp) * nn_out_scale * 1000.0f + 0.5f);
}

__attribute__((noinline)) static int is_class1(int8_t q)
{
    return ((float)q - (float)nn_out_zp) * nn_out_scale >= CLASS_THRESHOLD;
}

static void clock_84mhz(void)
{
    SCB->CPACR |= (0xFu << 20);
    __DSB();
    __ISB();
    RCC->CR |= RCC_CR_HSION;
    while (!(RCC->CR & RCC_CR_HSIRDY)) {}
    RCC->APB1ENR |= RCC_APB1ENR_PWREN;
    (void)RCC->APB1ENR;
    PWR->CR = (PWR->CR & ~PWR_CR_VOS) | PWR_CR_VOS_1;
    FLASH->ACR = FLASH_ACR_ICEN | FLASH_ACR_DCEN | FLASH_ACR_PRFTEN | FLASH_ACR_LATENCY_2WS;
    RCC->PLLCFGR = (16u << RCC_PLLCFGR_PLLM_Pos) | (336u << RCC_PLLCFGR_PLLN_Pos) | (1u << RCC_PLLCFGR_PLLP_Pos) | (7u << RCC_PLLCFGR_PLLQ_Pos);
    RCC->CR |= RCC_CR_PLLON;
    while (!(RCC->CR & RCC_CR_PLLRDY)) {}
    RCC->CFGR = RCC_CFGR_PPRE1_DIV2 | RCC_CFGR_SW_PLL;
    while ((RCC->CFGR & RCC_CFGR_SWS) != RCC_CFGR_SWS_PLL) {}
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static void button_init(void)
{
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOCEN;
    (void)RCC->AHB1ENR;
    GPIOC->MODER &= ~(3u << 26);
}

static void wait_button(void)
{
    while (GPIOC->IDR & (1u << 13)) {}
    for (volatile uint32_t i = 0; i < 400000u; i++) {}
    while (!(GPIOC->IDR & (1u << 13))) {}
}

static void halt(const char *msg)
{
    uart_puts(msg);
    uart_puts("\n");
    for (;;) {}
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static void pad(uint32_t v, int w)
{
    uint32_t d = 1;
    for (uint32_t x = v; x >= 10; x /= 10) d++;
    for (int i = (int)d; i < w; i++) uart_putc(' ');
    uart_putu(v);
}

static void pad_ms(uint32_t cycles, int w)
{
    uint32_t ms = cycles / 84000u;
    uint32_t d = 1;
    for (uint32_t x = ms; x >= 10; x /= 10) d++;
    for (int i = (int)d + 3; i < w; i++) uart_putc(' ');
    uart_ms(cycles);
}

static void ms64(uint64_t cycles)
{
    uint64_t us = cycles / 84u;
    uart_putu((uint32_t)(us / 1000u));
    uart_putc('.');
    uint32_t f = (uint32_t)((us % 1000u) / 10u);
    if (f < 10) uart_putc('0');
    uart_putu(f);
}

static void hex8(uint8_t v)
{
    const char *h = "0123456789ABCDEF";
    uart_puts("0x");
    uart_putc(h[v >> 4]);
    uart_putc(h[v & 15]);
}

static void sd_report(void)
{
    static const char *const why[] = {
        "none", "start while busy", "zero blocks", "CMD18 rejected", "CMD25 rejected",
        "bad read token", "read token timeout", "DMA error", "write rejected by card",
        "write busy timeout", "stop busy timeout", "bad state"};
    uint8_t code, b, stt, dir;
    uint32_t sec, nb;
    sd_err_info(&code, &b, &stt);
    sio_err_info(&dir, &sec, &nb);
    uart_puts("SD error during inference\n");
    uart_puts("  group     : ");
    uart_putu((uint32_t)(nn_fail_group() + 1));
    uart_puts("\n  reason    : ");
    uart_putu(code);
    uart_puts(" ");
    uart_puts(code < 12 ? why[code] : "init/other");
    uart_puts("\n  card byte : ");
    hex8(b);
    uart_puts("\n  state     : ");
    uart_putu(stt);
    uart_puts("\n  last cmd  : ");
    uart_puts(dir ? "write" : "read");
    uart_puts(" sector ");
    uart_putu(sec);
    uart_puts(" blocks ");
    uart_putu(nb);
    uart_puts("\n");
}

#ifdef NN_PROFILE
static uint32_t layer_macs(int l)
{
    const nn_layer_t *L = &nn_layers[l];
    const nn_tensor_t *ti = &nn_tensors[L->in[0]], *to = &nn_tensors[L->out];
    uint32_t outs = (uint32_t)to->h * to->w * to->c;
    if (L->op == OP_CONV) return outs * L->k_h * L->k_w * ti->c;
    if (L->op == OP_DW) return outs * L->k_h * L->k_w;
    if (L->op == OP_FC) return (uint32_t)ti->h * ti->row_bytes * to->c;
    return 0;
}
#endif

static void put_i(int32_t v)
{
    if (v < 0) {
        uart_putc('-');
        v = -v;
    }
    uart_putu((uint32_t)v);
}

static void print_fast_reason(int l)
{
    const nn_layer_t *L = &nn_layers[l];
    const nn_tensor_t *ti = &nn_tensors[L->in[0]], *to = &nn_tensors[L->out];
    const int oc = to->c;
    const int K = L->op == OP_CONV ? L->k_h * L->k_w * ti->c : L->k_h * L->k_w;
    int smin = 99, smax = -99, nbad_s = 0, nbad_b = 0;
    uint32_t worst = 0;
    for (int c = 0; c < oc; c++) {
        int sh = L->shift[c];
        if (sh < smin) smin = sh;
        if (sh > smax) smax = sh;
        if (sh > -1 || sh < -22) nbad_s++;
        uint32_t sum = 0;
        for (int k = 0; k < K; k++) {
            int w = L->op == OP_CONV ? L->w[c * K + k] : L->w[k * oc + c];
            sum += (uint32_t)(w < 0 ? -w : w);
        }
        uint32_t bb = (uint32_t)(L->b[c] < 0 ? -L->b[c] : L->b[c]);
        uint64_t t = (uint64_t)sum * 255u + bb;
        if (t >= (1ull << 30)) nbad_b++;
        if (t > worst) worst = t > 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)t;
    }
    uart_puts("  shift ");
    put_i(smin);
    uart_puts("..");
    put_i(smax);
    uart_puts(" (bad ch ");
    uart_putu((uint32_t)nbad_s);
    uart_puts(")  bound ");
    uart_putu(worst);
    uart_puts(" / 1073741824 (bad ch ");
    uart_putu((uint32_t)nbad_b);
    uart_puts(")");
}

static void print_kernels(void)
{
    uart_puts("layer  op        kernel                 fast-rq\n");
    static const char *const opn[] = {"CONCAT", "MUL", "SUB", "ADD", "CONV", "DW", "AVGPOOL", "RESHAPE", "FC", "LOGISTIC"};
    for (int l = 0; l < NN_N_LAYERS; l++) {
        uart_puts("  #");
        if (l < 10) uart_putc('0');
        uart_putu((uint32_t)l);
        uart_puts("  ");
        const char *nm = opn[nn_layers[l].op];
        uart_puts(nm);
        for (int k = (int)strlen(nm); k < 10; k++) uart_putc(' ');
        const char *kn = nn_kernel_name(l);
        uart_puts(kn);
        for (int k = (int)strlen(kn); k < 23; k++) uart_putc(' ');
        if (nn_layers[l].op == OP_CONV || nn_layers[l].op == OP_DW) uart_puts(nn_layer_fast(l) == 1 ? "yes" : nn_layer_fast(l) == 2 ? "yes (any shift)" : nn_layer_fast(l) == 3 ? "per channel" : "NO");
        {
            int nf, nc, ns;
            if (nn_layer_chan_counts(l, &nf, &nc, &ns)) {
                uart_puts(" fast ");
                uart_putu((uint32_t)nf);
                uart_puts(" const ");
                uart_putu((uint32_t)nc);
                uart_puts(" slow ");
                uart_putu((uint32_t)ns);
            }
        }
        if ((nn_layers[l].op == OP_CONV || nn_layers[l].op == OP_DW) && nn_layer_fast(l) != 1) print_fast_reason(l);
        uart_puts("\n");
    }
    uart_puts("\n");
}

static void print_method(void)
{
    uart_puts("\nHow latency is measured\n");
    uart_puts("  clock      : 84 MHz, DWT->CYCCNT counts every CPU cycle\n");
    uart_puts("  latency    : sum over groups of (CYCCNT at group end - CYCCNT at group start),\n");
    uart_puts("               added in 64 bit so the 51.1 s CYCCNT wrap does not matter, / 84000 = ms\n");
    uart_puts("               covers all 54 layers + every SD load/store of the plan\n");
    uart_puts("               input copy B -> A+0 is done before and is NOT included\n");
    uart_puts("  SD wait    : cycles the CPU sat inside sd_stream waiting for a DMA buffer\n");
    uart_puts("               (input chunk not ready, write buffer still busy, final flush)\n");
    uart_puts("  compute    : latency - SD wait\n");
    uart_puts("               DMA transfers that finish while layers compute cost 0 wait\n");
    uart_puts("  group time : CYCCNT around each group, sums to the latency\n");
    uart_puts("  loads/stores: SD commands issued by the plan's streams (CMD18 / CMD25),\n");
    uart_puts("               one per DMA tile, sectors = 512 B blocks moved\n\n");
}

int main(void)
{
    clock_84mhz();
    uart_init();
    button_init();
    uart_puts("\n==== Tiling-plan engine, final_model_int8, NUCLEO-F401RE ====\n");
    uart_puts("arena ");
    uart_putu(NN_ARENA_BYTES);
    uart_puts(" B  layers ");
    uart_putu(NN_N_LAYERS);
    uart_puts("  groups ");
    uart_putu(NN_N_GROUPS);
    uart_puts("  plan: ");
    uart_putu(NN_PLAN_LOADS);
    uart_puts(" loads, ");
    uart_putu(NN_PLAN_STORES);
    uart_puts(" stores\n");
    print_method();
    print_kernels();

    uart_puts("SD init ... ");
    if (sd_init() != SD_OK) {
        uart_puts("FAIL\n");
        sd_report();
        halt("SD init FAIL: unplug the USB cable for 5 s (power-cycles the SD card) and try again");
    }
    uart_puts("ok\n");
    uint8_t *hdr = nn_scratch();
    if (sd_read(NN_SD_BASE_SECTOR, hdr, 1) != SD_OK || memcmp(hdr, "TLIN", 4) != 0) halt("SD header FAIL");
    uint32_t n = rd32(hdr + 4), nbytes = rd32(hdr + 8), first = rd32(hdr + 12), spb = rd32(hdr + 16);
    if (nbytes != NN_INPUT_BYTES) halt("input size mismatch");
    if (first * 512u < NN_SPILL_END_BYTE) halt("samples overlap the spill area, rebuild the SD image");
    uart_puts("samples on SD: ");
    uart_putu(n);
    uart_puts("\n");

    const uint32_t in_sector = NN_SD_BASE_SECTOR + NN_INPUT_PART_OFFSET / 512u;
    uint32_t pass = 0, refs = 0, sum_ms = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (WAIT_BUTTON) wait_button();
        if (sd_read(NN_SD_BASE_SECTOR, hdr, 1) != SD_OK) halt("SD header FAIL");
        uint8_t label = hdr[32 + i];
        int8_t exp = (int8_t)hdr[256 + i];
        int has_ref = hdr[20] == 0xA5;

        uint32_t c0 = DWT->CYCCNT;
        uint32_t src = NN_SD_BASE_SECTOR + first + i * spb;
        for (uint32_t k = 0; k < spb; k += 8) {
            uint32_t m = spb - k < 8 ? spb - k : 8;
            if (sd_read(src + k, hdr, m) != SD_OK || sd_write(in_sector + k, hdr, m) != SD_OK) halt("input copy FAIL");
        }
        uint32_t copy_cyc = DWT->CYCCNT - c0;
        if (i == 0) {
            uint32_t sv = 0;
            uart_puts("auto-tune: 4 calibration runs on this sample (not in latency)\n");
            int tr = nn_autotune(in_sector, &sv);
            if (tr == NN_OK) {
                uart_puts("layer  default ms  tuned ms   pick\n");
                for (int l = 0; l < NN_N_LAYERS; l++) {
                    uint32_t a = nn_layer_tune_cycles(l, 0), b = nn_layer_tune_cycles(l, 1);
                    if (a == b || (a > b ? a - b : b - a) < 8400u) continue;
                    uart_puts("  #");
                    if (l < 10) uart_putc('0');
                    uart_putu((uint32_t)l);
                    pad_ms(a, 11);
                    pad_ms(b, 11);
                    uart_puts("   ");
                    uart_puts(nn_variant_name(l));
                    uart_puts("\n");
                }
                uart_puts("auto-tune saves ");
                uart_ms(sv);
                uart_puts(" ms\n\n");
            } else {
                uart_puts("auto-tune skipped\n");
            }
        }

        int8_t out = 0;
        uint32_t t0 = DWT->CYCCNT;
        int r = nn_run(in_sector, &out, 1);
        uint32_t cyc = DWT->CYCCNT - t0;
        if (r == NN_ERR_SD) {
            sd_report();
            halt("");
        }
        if (r != NN_OK) {
            uart_puts("deadlock at layer ");
            uart_puti(nn_fail_layer());
            halt("");
        }
        uint32_t wait = nn_io_stall_cycles();
        uint64_t total = 0;
        for (int g = 0; g < NN_N_GROUPS; g++) total += nn_group_cycles(g);
        (void)cyc;
        sio_stats_t st;
        sio_get_stats(&st);
        int32_t pm = prob_permille(out);

        uart_puts("---- sample ");
        uart_putu(i);
        if (has_ref) {
            uart_puts("  label ");
            uart_putu(label);
        }
        uart_puts(" ----\n");
        uart_puts("input copy B -> A+0 : ");
        uart_ms(copy_cyc);
        uart_puts(" ms (not in latency)\n");
        uart_puts("result      : q ");
        uart_puti(out);
        uart_puts("  p 0.");
        if (pm < 100) uart_putc('0');
        if (pm < 10) uart_putc('0');
        uart_putu((uint32_t)pm);
        if (has_ref) {
            uart_puts("  tflite ");
            uart_puti(exp);
            uart_puts(out == exp ? "  PASS\n" : "  FAIL\n");
        } else {
            uart_puts(is_class1(out) ? "  -> class 1 (pollinator)\n" : "  -> class 0 (no pollinator)\n");
        }
        uart_puts("latency     : ");
        ms64(total);
        uart_puts(" ms = compute ");
        ms64(total - wait);
        uart_puts(" ms + SD wait ");
        uart_ms(wait);
        uart_puts(" ms   (sum of group cycles / 84000)\n");
        uart_puts("SD loads    : ");
        uart_putu(st.rd_cmds);
        uart_puts(" (plan ");
        uart_putu(NN_PLAN_LOADS);
        uart_puts(")  sectors ");
        uart_putu(st.rd_sectors);
        uart_puts("  bytes ");
        uart_putu(st.rd_sectors * 512u);
        uart_puts(" (plan ");
        uart_putu(NN_PLAN_RD_BYTES);
        uart_puts(")\n");
        uart_puts("SD stores   : ");
        uart_putu(st.wr_cmds);
        uart_puts(" (plan ");
        uart_putu(NN_PLAN_STORES);
        uart_puts(")  sectors ");
        uart_putu(st.wr_sectors);
        uart_puts("  bytes ");
        uart_putu(st.wr_sectors * 512u);
        uart_puts(" (plan ");
        uart_putu(NN_PLAN_WR_BYTES);
        uart_puts(")\n");

        if (i == 0 || GROUP_TABLE_EVERY_SAMPLE) {
            uart_puts("group  layers      total ms   SD wait ms\n");
            for (int g = 0; g < NN_N_GROUPS; g++) {
                pad((uint32_t)g + 1u, 5);
                uart_puts("  #");
                uart_putu(nn_groups[g].first);
                uart_puts("-#");
                uart_putu(nn_groups[g].last);
                uart_puts(nn_groups[g].first < 10 && nn_groups[g].last < 10 ? "   " : (nn_groups[g].first < 10 || nn_groups[g].last < 10 ? "  " : " "));
                pad_ms(nn_group_cycles(g), 11);
                pad_ms(nn_group_wait(g), 13);
                uart_puts("\n");
            }
        }
#ifdef NN_PROFILE
        if (i == 0) {
            static const char *const opn[] = {"CONCAT", "MUL", "SUB", "ADD", "CONV", "DW", "AVGPOOL", "RESHAPE", "FC", "LOGISTIC"};
            uart_puts("layer  op        out (HxWxC)      ms        MACs   cyc/MAC x100\n");
            for (int l = 0; l < NN_N_LAYERS; l++) {
                const nn_tensor_t *T = &nn_tensors[nn_layers[l].out];
                uart_puts("  #");
                if (l < 10) uart_putc('0');
                uart_putu((uint32_t)l);
                uart_puts("  ");
                const char *nm = opn[nn_layers[l].op];
                uart_puts(nm);
                for (int k = (int)strlen(nm); k < 9; k++) uart_putc(' ');
                pad(T->h, 4);
                uart_putc('x');
                pad(T->w, 3);
                uart_putc('x');
                pad(T->c, 3);
                pad_ms(nn_prof[l], 12);
                uint32_t mm = layer_macs(l);
                pad(mm, 12);
                if (mm) pad((uint32_t)((uint64_t)nn_prof[l] * 100u / mm), 10);
                uart_puts("\n");
            }
        }
#endif
        pass += has_ref && out == exp;
        refs += has_ref;
        sum_ms += (uint32_t)(total / 84000u);
    }
    uart_puts("\n==== done: ");
    if (refs) {
        uart_puts("match ");
        uart_putu(pass);
        uart_puts("/");
        uart_putu(refs);
        uart_puts("  ");
    }
    uart_puts("average latency ");
    uart_putu(n ? sum_ms / n : 0);
    uart_puts(" ms ====\n");
    for (;;) {}
}
