# cortex-m4-tiled-cnn-inference

Bare-metal tiled int8 CNN inference on STM32F401RE (Cortex-M4, 84 MHz, 96 KB RAM):
a MobileNetV2-style pollinator classifier run row by row with SD-card spilling,
following an offline tiling plan.

## Model
- MobileNetV2-style int8 classifier, 54 TFLite ops
- Input: 224x448x1 greyscale spectrogram
- Output: 1 sigmoid value (pollinator / no pollinator)

## How it fits in 96 KB
- Offline tiling plan: 15 layer groups, layers run row by row through small
  ring buffers inside a fixed arena
- Input and one spilled tensor (t94) are streamed to/from the SD card by DMA:
  62 SD loads and 13 SD stores per inference

## Build
- STM32CubeIDE, NUCLEO-F401RE
- Optimization: -O3
- Flags: -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
- Copy src/ to Core/Src and inc/ to Core/Inc
- Generate model_data.c/h and model_plan.c/h with tools/extract_model.py

## How latency is measured
- The Cortex-M4 DWT cycle counter (DWT->CYCCNT) increases by 1 every CPU clock.
- At 84 MHz: 84,000,000 cycles per second = 84,000 cycles per millisecond.
- Each of the 15 layer groups is timed separately:

      group_cycles = CYCCNT_end - CYCCNT_start

- The group times are added in 64 bit:

      total_cycles = group_cycles(0) + group_cycles(1) + ... + group_cycles(14)
      latency_ms   = total_cycles / 84000

- Included: all 54 layers and every SD load/store of the plan.
- Not included: copying the input image into place before the run.
- SD wait is counted separately (cycles the CPU spent waiting for a DMA buffer):

      compute_ms = latency_ms - sd_wait_ms

## Progress log

### v0 - first working version
- Plain C int8 kernels following TFLite reference requantisation
- Built at -O0 (CubeIDE Debug default)
- Measured latency: 27,603.23 ms per inference

### v0.1 - build fix
- Mistake: -O0 means no compiler optimisation (every value goes back to the
  stack after each statement, no inlining, no loop optimisation), so the v0
  timing measured unoptimised code
- Learned: -O0 is for debugging; performance must be measured on an optimised build
- Change: build at -O3 (the compiler produces fewer and better-ordered instructions)

### v0.2 - latency measurement fix
- Mistake: v0 timed the whole inference as one 32-bit DWT->CYCCNT difference.
  At 84 MHz the counter wraps every 2^32 / 84,000,000 = 51.1 s, so a longer
  run prints a wrapped, wrong time. The 27,603.23 ms from the -O0 build
  cannot be trusted.
- Learned: a 32-bit cycle counter can only time intervals shorter than its
  wrap period; time smaller pieces and add them in 64 bit.
- Change: each of the 15 layer groups is timed separately and the group times
  are added in a 64-bit variable (src/main.c). Also removed the undefined
  SystemCoreClock line.
- Result (-O3): 13,527.51 ms per inference, 62 SD loads / 13 SD stores as planned.
  This is the baseline for the next optimisation steps.

### v1 - kernel rewrite
- Mistake: v0 used plain scalar C kernels. Every MAC was one 8-bit multiply,
  and every output went through the slow 64-bit TFLite requantization.
- Learned: on Cortex-M4 the DSP instructions do two 16-bit MACs per cycle,
  and most layers can requantize with a 32-bit rounding multiply.
- Changes (src/kernels.c, inc/nn_dsp.h):
  - Fast requantization with SMMULR when the layer's shift allows it
    (flag `fast_rq`); the slow exact path is kept for the other layers.
  - Pointwise conv: 2 pixels x 2 output channels at once with SMLAD.
  - A separate path for small pointwise layers.
  - Depthwise conv: two channels at a time.
  - First conv: weights pre-widened to int16 (`w16`) so SMLAD can be used.
  - ADD / MUL / SUB use lookup tables.
  - `inc/nn_types.h` now has the `w16` and `fast_rq` fields that the
    generated `src/model_plan.c` already writes.
- Check: host build against TFLite BUILTIN_REF, 2 samples: the final output
  matches on both, 54 of 55 tensors bit-exact. Layer 3, channel 7 is off by
  up to 7: it is a dead channel whose bias is near 2^30, and the slow path's
  accumulator overflows. Later layers and the output are not affected. This
  is fixed in a later version.
- ARM build (-O3): 0 warnings.
- Result (-O3, on the board): 3,628.49 ms per inference, 3.73x faster than
  v0.2 (13,527.51 ms). Output q = -13, p = 0.449.

### v2 - word-wide lookup tables, ADD and CONCAT, kernel table at boot
- Mistake: the lookup-table layers (MUL/SUB/ADD with a constant), the ADD
  between two tensors and the 3-way CONCAT of the input moved one byte at a
  time: one 8-bit load and one 8-bit store per value.
- Learned: on Cortex-M4 one 32-bit load/store moves 4 bytes in the same time
  as one byte, so reading and writing whole words cuts the memory traffic of
  these byte-wise layers.
- Changes (src/kernels.c):
  - Lookup tables (1 and 3 channels): read 4 (or 12) input bytes as words,
    look each byte up, write the results back as words.
  - ADD/SUB between two tensors: read 4 bytes of each input per step, build
    the 4 output bytes in one word, one 32-bit store; one loop for ADD and SUB.
  - CONCAT of the same 1-channel row three times: 4 input pixels become
    3 output words.
- Changes (src/engine.c, src/main.c):
  - At boot the firmware prints which kernel each layer uses and whether the
    fast requantization is on (`nn_kernel_name`, `nn_layer_fast`), so a layer
    that falls back to a slow path is visible before the run.
  - With NN_PROFILE, the per-layer table also prints MACs and cycles per MAC.
- Check: host build on the real model and input (ssss.bin): all 55 tensors
  identical to v1, output -108 = TFLite BUILTIN_REF. Same result for the
  Cortex-M4 build (real DSP instructions) run under QEMU. 80,000 random rows
  (odd lengths, ADD and SUB, 1 and 3 channel tables, CONCAT) give the same
  bytes as v1.
- ARM build (-O3): 0 warnings. Flash text 212,249 -> 215,493 B, RAM unchanged.
- Result (-O3, on the board): 3,651.77 ms per inference. This run used a
  different input image (q = -42, p = 0.336), so the total is not directly
  comparable with v1's 3,628.49 ms. The same group is faster: group 1
  1,673.66 -> 1,660.92 ms.

### v3 - small pointwise 2 pixels per pass, any-shift fast path
- Mistake 1: the small pointwise kernel (8 to 32 inputs) computed one pixel per
  pass, so the weights of a channel were read from registers once for every
  single output.
- Mistake 2: the fast requantization only worked for shifts from -1 to -22.
  Any conv layer outside that range fell back to the slow exact path, even
  when its accumulator was small enough for a faster exact one.
- Learned: give every weight more than one use per load, and check whether a
  slow layer is slow because of its shift or because of its values.
- Changes (src/kernels.c):
  - Small pointwise: 2 pixels per pass. Each weight word now feeds two
    SMLADs (one per pixel); the odd last pixel uses the old loop.
  - New exact requantization `rq_gen` for any shift from +7 to -31, used by
    the row-buffer conv when the layer qualifies (mode 2).
  - `k_selftest_rq` now also checks `rq_gen` against the TFLite formula.
- Changes (src/engine.c, src/main.c):
  - At boot each conv layer gets mode 1 (fast), mode 2 (any shift) or 0 (slow).
  - The kernel table prints "yes (any shift)", and for every layer that is not
    mode 1 it prints the shift range and the accumulator bound, so the reason
    for a slow layer is visible.
- Finding: on the real model #03 still prints NO. Its shift range is fine for
  mode 2, but some channels have a bias near 2^30, so no fast path is exact
  there. That is the next thing to fix.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v2, output -108 = TFLite BUILTIN_REF. Cortex-M4 build under QEMU: same.
  `rq_gen` equals the TFLite formula on 2,000,000 random cases. With the huge
  #03 biases made small in a test copy of the model, #03 runs in mode 2 and
  every tensor equals the exact path.
- ARM build (-O3): 0 warnings. Flash text 215,493 -> 232,345 B, RAM unchanged.
- Result (-O3, on the board): 3,646 ms per inference, same input image as the
  v2 run (3,651.77 ms).

### v4 - first conv (#03) per channel: fast, constant or slow
- Mistake 1: #03 picked one requantization mode for the whole layer. Five of
  its 16 channels are dead (all weights zero, bias near 2^30), and they
  forced all 16 channels onto the slow exact path.
- Mistake 2 (bug): the slow path doubled the bias like the fast path does. For
  a bias near 2^30 the doubled value overflows int32, so one dead channel of
  #03 came out -128 instead of -121 on every pixel. The final output did not
  change on our inputs, but #03 was not bit-exact.
- Learned: decide per channel, not per layer. A channel with all-zero weights
  is a constant: its output is the requantized bias, the same for every pixel.
- Changes (src/kernels.c, src/engine.c):
  - New mode 3 for spatial conv layers: at boot every channel is marked
    fast (exact `rq_gen` fits), constant (all weights zero, value computed
    once with the TFLite formula) or slow.
  - Constant channels just write their value; fast channels use `rq_gen`;
    slow channels add the bias once, without doubling, then requantize
    exactly. This fixes the overflow.
  - The mode 2 and mode 3 row-buffer kernels are separate non-inlined
    functions so each gets its own compiled loop.
- Changes (src/main.c): the kernel table prints "per channel" with the
  number of fast, constant and slow channels. On the real model #03 shows
  fast 11, const 5, slow 0.
- Check: host build on the real model and ssss.bin: all 55 tensors now equal
  TFLite BUILTIN_REF (v1 to v3: 54 of 55, #03 was the one), output -108.
  Cortex-M4 build under QEMU: same tensors. Test copy of the model with
  biases changed so #03 has fast, constant and slow channels at once: every
  tensor equals the plain reference conv.
- ARM build (-O3): 0 warnings. Flash text 232,345 -> 242,041 B,
  RAM +948 B (channel tables).
- Result (-O3, on the board): 3,278.86 ms per inference, same output as v3
  (q = -42, p = 0.336). Group 1 (with #03): 1,660.92 -> 1,311.27 ms.
  SD wait 5.32 ms.

### v5 - depthwise stride 2 pairs, small pointwise in fours
- Mistake 1: the depthwise stride 2 kernel made one output per pass. Two
  neighbouring outputs share one input column, so that column and all six
  weight registers were loaded twice.
- Mistake 2: small pointwise layers (3 to 8 input words) made only 2 pixels
  per pass, so each weight register was reused only twice before the next load.
- Mistake 3: the depthwise kernel kept 9 packed weight registers (W01, W12,
  W02 per row). That is more than the core has free, so they spilled to the
  stack inside the inner loop.
- Learned: on the M4, register pressure matters as much as instruction count.
  Reuse a loaded value as many times as the free registers allow, and no more.
- Changes (src/kernels.c only):
  - Depthwise stride 2: 2 outputs per pass, sharing the middle column and the
    weights. The odd last output uses the old single loop. Turn off with
    `DW_NO2S2`.
  - Small pointwise with 3 to 8 input words: 4 pixels per pass, then pairs,
    then a single pixel for the rest. Limit set by `PWS_QUAD_NW` (default 8),
    turn off with `PWS_NO_QUAD`.
  - Depthwise: W02 dropped. The edge taps use the top or bottom half of W01
    or W12 with SMLATB/SMLABT, so 6 weight registers instead of 9.
  - Tried and dropped (slower on the board): depthwise stride 1 with 4 outputs
    per pass, first conv 2 channels x 2 pixels, 4 pixels per pass for 2-word
    pointwise.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v4 and equal to TFLite BUILTIN_REF, output -108. Cortex-M4 build under
  QEMU: same tensors. 3,570 random rows (random widths, input zero points,
  missing top/bottom rows) through the v4 and v5 depthwise and pointwise
  kernels: 0 mismatches. Requant self-test 0.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). kernels.c text
  78,688 -> 94,300 B, RAM unchanged.
- Result (-O3, on the board): 3,183.59 ms per inference (v4: 3,278.86 ms),
  same output (q = -42, p = 0.336). Group 1: 1,275.04 ms. #03 still shows
  fast 11, const 5, slow 0.

### v6 - depthwise #04 skips the 5 dead channels from #03
- Mistake: v4 found that 5 of the 16 channels of #03 are constant (all
  weights zero), but the next layer, depthwise #04, still did the full 3x3
  multiply-accumulate on them for every pixel. A constant input gives a
  constant output, apart from the border pixels.
- Learned: once a channel is known to be constant, carry that fact into the
  next layer instead of recomputing it.
- Changes (src/kernels.c):
  - New `dw_const_ch`: for a constant input channel it computes the output
    once for the middle pixels and once for each border case (missing left or
    right tap, missing top or bottom row), then just fills the row. No
    multiplies per pixel.
  - The depthwise pair kernel checks the producer layer's per-channel table
    and calls `dw_const_ch` for constant channels. This version is a separate
    non-inlined function (`dwp_ck`), so other depthwise layers keep their old
    code unchanged.
- Changes (src/engine.c): a first conv layer with any constant channel now
  always uses per-channel mode 3, even if all its channels would pass the fast
  check, so the next layer can see the table. The kernel table prints
  "dw pair s1 +const" for #04.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v5 and equal to TFLite BUILTIN_REF, output -108. Cortex-M4 build under
  QEMU: same tensors. Test copy of the model with changed #03 biases (fast 10,
  const 5, slow 1): all 55 tensors equal a reference build with #03 on the
  plain scalar conv and no constant skip. Requant self-test 0.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). kernels.c text
  94,300 -> 96,612 B, engine.c 6,165 -> 6,317 B, RAM unchanged.
- Result (-O3, on the board): 3,154.84 ms per inference (v5: 3,183.59 ms),
  same output (q = -42, p = 0.336). Group 1: 1,275.04 -> 1,252.50 ms.
  SD wait 5.33 ms.

### v7 - faster ADD, hand-written depthwise row build, 48-channel pointwise
- Mistake 1: every ADD row rebuilt both 256-entry input lookup tables, even
  when the previous row was from the same layer with the same tables.
- Mistake 2: the ADD output step used the slow exact rounding (two-step
  shift with a remainder check) for every element.
- Mistake 3: the depthwise row build (int8 -> packed int16 pairs) was spilling
  pointers to the stack and reloading them every pair.
- Mistake 4: pointwise layers with 48 input channels (#08, #11, #15) used the
  generic 2x2 kernel, which reloads the same weights for every pixel pair.
- Learned: cache what does not change between rows, and when the compiler
  keeps spilling in a tiny hot loop, write that loop by hand.
- Changes (src/kernels.c only):
  - ADD: the two input tables live in a 2 KB static cache and are rebuilt
    only when the layer changes (`ADD_NO_CACHE` turns it off).
  - ADD: output rounding uses SMMULR with the zero point folded into the
    rounding constant and SSAT, which gives exactly the same result as the
    TFLite formula (`ADD_NO_FASTRQ` turns it off).
  - Depthwise row build: a small inline-asm loop (SXTAB16 + PKHBT/PKHTB,
    post-increment stores) with no stack reloads (`DW_NO_ASM_BUILD` turns it
    off).
  - New chunked pointwise kernel for 48 input channels: converts a chunk of
    pixels once, keeps one output channel's 24 weight words in a local array
    and computes 4 pixels per pass (`PWC_OFF` turns it off).
  - Tried and dropped (slower on the board): the same chunked kernel for
    96/144/192 inputs, and a pointer-stepped C version of the row build.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v6 and equal to TFLite BUILTIN_REF, output -108. Cortex-M4 build under
  QEMU: same tensors (this runs the asm loop). Test copy of the model with
  changed #03 biases: identical to v6. Random rows, on host and under QEMU:
  2,561 ADD/SUB rows (random zero points, multipliers, shifts, clamps) and
  1,142 48-channel pointwise rows vs the old code, 3,570 depthwise and small
  pointwise rows vs the C build loop: 0 mismatches. Requant self-test 0.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). kernels.c text
  96,612 -> 102,756 B, RAM +2 KB (ADD cache).
- Result (-O3, on the board): 3,015.22 ms per inference (v6: 3,154.84 ms),
  same output (q = -42, p = 0.336).

### v8 - 4 pixels x 2 channels for wide pointwise layers
- Mistake: the 12 pointwise layers with 48, 96, 144 or 192 input channels
  (#08, #11, #15, #18, #22, #26, #29, #33, #37, #41, #44, #48) are the
  biggest part of the work. The 2x2 kernel re-expanded the int8 weights to
  int16 for every pixel pair, and v7's chunked kernel did only one output
  channel per pass, so every loaded pixel word was used once.
- Learned: with 8 accumulators the M4 still has enough registers. Each loaded
  pixel word can then feed 2 output channels, and each weight pair can feed 4
  pixels.
- Changes (src/kernels.c only):
  - New kernel `pwd_body`: the row is expanded to int16 in chunks in the
    scratch buffer; the weights of 2 output channels are expanded once per
    chunk; then 4 pixels x 2 channels are computed per pass. Leftover pixels
    use a 1 pixel x 2 channel loop.
  - The expanded weights live at the end of the scratch buffer, so there is
    no extra RAM and no big stack frame.
  - Used for 48/96/144/192 inputs with an even output count (`PWD_SET`,
    `PWD_OFF` turns it off). It takes over the 48-channel case from v7.
  - Tried and dropped (slower on the board): the same kernel for 8 to 32
    inputs, where the small pointwise kernel stays faster.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v7 and equal to TFLite BUILTIN_REF, output -108. Cortex-M4 build under
  QEMU: same tensors. Test copy of the model with changed #03 biases:
  identical to v7. 8,783 random rows (random widths, input zero points, 2,205
  of them on the exact rounding path) through the old and new pointwise
  code, on host and under QEMU: 0 mismatches. Requant self-test 0.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). kernels.c text
  102,756 -> 129,948 B (one copy per channel count and mode), RAM unchanged.
- Result (-O3, on the board): 2,907.61 ms per inference (v7: 3,015.22 ms),
  same output (q = -42, p = 0.336).

### v9 - constant-shift requantization in the hot loops
- Mistake: every output value went through the general fast requantization,
  where the right shift is a variable. On the M4 that costs a separate
  rounding add, a variable shift and a saturate per output.
- Learned: each output channel's shift never changes (1 to 22 on this model).
  If the per-channel loop is compiled once per shift value, the shift is a
  constant: the rounding constant and the zero point fold into one add, and
  the shift merges into the saturate instruction (`SSAT #8, Rn, ASR #n`).
  Same arithmetic, bit-exact.
- Changes (src/kernels.c only):
  - New `rq_cs`: requantize with a compile-time shift (SMMULR, one add,
    SSAT with ASR).
  - Small pointwise with 8 inputs (#06, #09, #13): the per-channel loop is
    split out (`pws_co`) and called through a 22-way switch on the shift
    (`PWS_NO_CRS` turns it off, `PWS_CRS_MAX` sets the range).
  - Depthwise stride 1 and 2 (all depthwise layers): same, per channel
    (`dwp_ch`, `DW_NO_CRS`).
  - First conv #03: the fast channels of the per-channel mode use a
    constant-shift 3x3 kernel (`cc_ch353`, `CC_NO_CRS`).
  - Tried and dropped (slower on the board): the same for small pointwise
    with 12 to 32 inputs.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v8 and equal to TFLite BUILTIN_REF, output -108. Cortex-M4 build under
  QEMU (runs the SSAT asm): same tensors. Test copy of the model with changed
  #03 biases: identical to v8, on host and under QEMU. `rq_cs` against the
  existing fast and general requantization for 3,000,000 random cases (all
  22 shifts, random multipliers and zero points), under QEMU: 0 mismatches.
  3,570 random depthwise and small pointwise rows vs the build with the
  constant-shift paths turned off, under QEMU: 0 mismatches.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). kernels.c text
  129,948 -> 204,128 B (22 copies of each hot loop; still fits the 512 KB
  flash), RAM unchanged, largest stack frame 248 B.
- Result (-O3, on the board): 2,888.97 ms per inference (v8: 2,907.61 ms),
  same output (q = -42, p = 0.336).

### v10 - on-board auto-tune: each layer keeps whichever loop is faster
- Mistake: v9's constant-shift loops were turned on for every layer they fit,
  because fewer instructions looked like a sure win. On the board the gain was
  only 0.6%: group 1 got faster but groups 2 and 6 got slower. The extra code
  (22 copies of each loop) costs flash wait states and prefetch misses, and
  that depends on the layer.
- Learned: only the real chip can say which layers gain. Measure each layer
  both ways on the board and pick per layer.
- Changes:
  - src/engine.c: new `nn_autotune()`. It runs 2 calibration inferences on
    the first sample, one with the plain loops and one with the
    constant-shift loops, and times every layer with the cycle counter. Each
    layer then keeps the faster variant (`nn_var[]`). Per-layer timing is only
    on during these 2 runs.
  - src/kernels.c: the constant-shift paths for small pointwise, depthwise and
    #03 are used only when the layer's `nn_var` says so.
  - src/main.c: before sample 0, runs the auto-tune (not counted in the
    latency) and prints the layers where the two variants differ by more
    than 0.1 ms, which variant was picked, and the total saved.
  - inc/engine.h: `nn_autotune`, `nn_layer_var`, `nn_layer_tune_cycles`.
- Both variants compute exactly the same values, so the pick only changes
  speed, never the output.
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v9 and equal to TFLite BUILTIN_REF, output -108, with all layers plain,
  all layers constant-shift, and a mixed pick from the auto-tune (driven by a
  fake random clock). Same three runs under QEMU (runs the SSAT asm), and the
  same for the test copy of the model with changed #03 biases: all identical.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). Code +536 B, RAM
  +492 B (per-layer tables).
- Result (-O3, on the board): 2,879.41 ms per inference (v9: 2,888.97 ms),
  same output (q = -42, p = 0.336). The auto-tune kept the constant-shift
  loops for #03 and all depthwise layers, and the plain loops for #06, #09
  and #13.

### v11 - final: auto-tune over 4 kernel variants per layer, safer SD start-up
- Mistake: v10 only chose between 2 versions of the same kernel. For the
  pointwise layers there are other kernels that also compute the same
  values (4 px x 2 ch, 2 px x 2 ch) and might be faster on the real chip for
  some shapes, but the fixed rules never tried them.
- Learned: give the auto-tune every bit-exact option and let the board pick.
- Changes:
  - src/kernels.c: every layer has a variant number 0 to 3.
    - Pointwise: 0 = small kernel plain, 1 = small kernel with constant
      shift (8 inputs), 2 = 4 px x 2 ch kernel (now also for 8/16/24/32
      inputs), 3 = 2 px x 2 ch kernel.
    - Depthwise and first conv: 0 = plain, 1 to 3 = constant shift.
    - New `k_pw_variant()` says which pointwise kernel a layer really uses.
  - src/engine.c: `nn_autotune()` now does 4 calibration runs (one per
    variant, not in the latency) and each layer keeps its fastest one.
    `nn_variant_name()` names the pick. `NN_FORCE_VAR` forces one variant on
    all layers, for tests.
  - src/main.c: prints each layer whose pick saves more than 0.1 ms over the
    default, with the kernel picked, and prints "SD init ... ok/FAIL".
  - src/sd.c: the first v11 boot stopped after the kernel table, because the
    board had been reset in the middle of an SD transfer and the card was
    still in it. `sd_init` now first ends any open transfer (stop token 0xFD
    and CMD12), and the ACMD41 wait is bounded to about 2 s instead of over a
    minute.
  - Boot takes about 12 s longer (4 calibration inferences).
- Check: host build on the real model and ssss.bin: all 55 tensors identical
  to v10 and equal to TFLite BUILTIN_REF, output -108. Each of the 4
  variants forced on all layers, on host and under QEMU: identical. A mixed
  pick from the auto-tune (fake random clock) under QEMU: identical. Same
  for the test copy of the model with changed #03 biases.
- ARM build (-O3): 0 warnings (also with `NN_PROFILE`). kernels.c text
  204,220 -> 255,392 B, RAM +216 B, largest stack frame 392 B (`pwd_row`).
- Result (-O3, on the board): 2,851.81 ms per inference (v10: 2,879.41 ms),
  same output (q = -42, p = 0.336). The auto-tune saved 101.76 ms against
  all layers on the default kernel.

### Summary v1 -> v11 (board results, same output every version)
| version | change | ms |
|---|---|---|
| v2 | first conv row buffer | 3,651.77 |
| v3 | requant for any shift | 3,646 |
| v4 | #03 per-channel modes | 3,278.86 |
| v5 | depthwise s2 pairs, pointwise quads | 3,183.59 |
| v6 | skip constant channels in #04 | 3,154.84 |
| v7 | ADD cache, asm depthwise build, 48-ch pointwise | 3,015.22 |
| v8 | 4 px x 2 ch pointwise | 2,907.61 |
| v9 | constant-shift requant | 2,888.97 |
| v10 | on-board auto-tune (2 variants) | 2,879.41 |
| v11 | on-board auto-tune (4 variants) | 2,851.81 |
