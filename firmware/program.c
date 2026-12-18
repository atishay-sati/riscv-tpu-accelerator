#include <stdint.h>

/* ============================================================
 * File: program.c
 *
 * Unified RV32I C Firmware for the Basys 3 TPU Accelerator:
 *   - 8-Slot Ping-Pong Input Ring Buffer DMA
 *   - Single-Forward Fast Bulk Training (0xAB / 0xBD)
 *   - Full 8-Preset Learning-Rate Ladder (presets 0..7:
 *     shifts 10/11 down to 17/18) + Hardware Stochastic L2
 *     Weight Regularization (TRAIN_CONFIG bit 26)
 * ============================================================ */

#define TPU_PIXEL_BASE      0x10000000u

#define TPU_CONTROL         0x10000400u
#define TPU_STATUS          0x10000404u
#define TPU_PREDICTION      0x10000408u
#define TPU_CYCLES          0x1000040Cu
#define TPU_TARGET_CLASS    0x10000410u
#define TPU_TRAIN_CONFIG    0x10000414u
#define TPU_TRAIN_CYCLES    0x10000418u
#define TPU_PACKET_INFO     0x1000041Cu

/* CONTROL register command bits */
#define CTRL_START_INFER    0x01u
#define CTRL_START_TRAIN    0x02u
#define CTRL_INIT_RANDOM    0x04u

/* STATUS register completion bits */
#define STATUS_INFER_DONE   0x02u
#define STATUS_TRAIN_DONE   0x08u

/* Packet modes from uart_tpu_controller */
#define PKT_MODE_PREDICT    0u
#define PKT_MODE_TRAIN      1u
#define PKT_MODE_RAND_INIT  2u
#define PKT_MODE_FAST_TRAIN 3u

/* Config flags: bit 24 = LFSR stochastic rounding, bit 26 = L2 decay */
#define CFG_FLAG_STOCH      0x01000000u
#define CFG_FLAG_L2_DECAY   0x04000000u

#define IMAGE_SIZE          784u

static inline void copy_image_to_tpu(uint32_t src_base)
{
    volatile const uint8_t *src = (volatile const uint8_t *)src_base;
    volatile uint8_t       *dst = (volatile uint8_t *)TPU_PIXEL_BASE;

    for (uint32_t i = 0; i < IMAGE_SIZE; i += 4u)
    {
        uint8_t b0 = src[i];
        uint8_t b1 = src[i + 1u];
        uint8_t b2 = src[i + 2u];
        uint8_t b3 = src[i + 3u];
        dst[i]      = b0;
        dst[i + 1u] = b1;
        dst[i + 2u] = b2;
        dst[i + 3u] = b3;
    }
}

static inline void run_tpu_inference(volatile uint32_t *control,
                                     volatile uint32_t *status)
{
    *control = CTRL_START_INFER;
    while ((*status & STATUS_INFER_DONE) == 0u)
    {
    }
}

int main(void)
{
    volatile uint32_t *control     = (volatile uint32_t *)TPU_CONTROL;
    volatile uint32_t *status      = (volatile uint32_t *)TPU_STATUS;
    volatile uint32_t *prediction  = (volatile uint32_t *)TPU_PREDICTION;
    volatile uint32_t *cycles      = (volatile uint32_t *)TPU_CYCLES;
    volatile uint32_t *target_reg  = (volatile uint32_t *)TPU_TARGET_CLASS;
    volatile uint32_t *config_reg  = (volatile uint32_t *)TPU_TRAIN_CONFIG;
    volatile uint32_t *packet_info = (volatile uint32_t *)TPU_PACKET_INFO;

    uint32_t info     = *packet_info;
    uint32_t mode     = (info >> 8) & 0x07u;
    uint32_t src_base = info >> 16;

    if (mode == PKT_MODE_RAND_INIT)
    {
        *control = CTRL_INIT_RANDOM;
        while ((*status & STATUS_TRAIN_DONE) == 0u)
        {
        }
        return 0;
    }

    copy_image_to_tpu(src_base);
    run_tpu_inference(control, status);

    if ((mode == PKT_MODE_TRAIN) || (mode == PKT_MODE_FAST_TRAIN))
    {
        uint32_t target_cls = info & 0x1Fu;
        uint32_t lr_preset  = (info >> 5) & 0x07u;

        /* 8-Preset LR Ladder:
         *   1 -> out=10, hid=11, err=6  (Fastest scratch warmup)
         *   2 -> out=11, hid=12, err=6  (Medium scratch)
         *   0 -> out=12, hid=13, err=7  (Default fine-tune)
         *   3..7 -> out=10+p, hid=11+p, err=7 (13/14 down to 17/18!) */
        uint32_t out_sh = 12u;
        uint32_t hid_sh = 13u;
        uint32_t err_sh = 7u;

        if (lr_preset == 1u)
        {
            out_sh = 10u;
            hid_sh = 11u;
            err_sh = 6u;
        }
        else if (lr_preset == 2u)
        {
            out_sh = 11u;
            hid_sh = 12u;
            err_sh = 6u;
        }
        else if (lr_preset >= 3u)
        {
            out_sh = 10u + lr_preset;
            hid_sh = 11u + lr_preset;
        }

        uint32_t flags = CFG_FLAG_STOCH;
        if (mode == PKT_MODE_FAST_TRAIN)
        {
            flags |= CFG_FLAG_L2_DECAY;
        }

        uint32_t cfg = flags | (err_sh << 16) | (hid_sh << 8) | out_sh;

        *target_reg = target_cls;
        *config_reg = cfg;

        *control = CTRL_START_TRAIN;
        while ((*status & STATUS_TRAIN_DONE) == 0u)
        {
        }

        if (mode == PKT_MODE_TRAIN)
        {
            run_tpu_inference(control, status);
        }
    }

    uint32_t pred_val = *prediction;
    uint32_t cyc_val  = *cycles;
    (void)pred_val;
    (void)cyc_val;

    return 0;
}
