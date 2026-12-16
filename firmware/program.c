#include <stdint.h>

/* ============================================================
 * File: program.c
 *
 * Unified RV32I C Firmware for the Basys 3 TPU Accelerator.
 * Compiled with riscv64-unknown-elf-gcc (-march=rv32i -mabi=ilp32).
 *
 * Handles all three UART packet commands automatically:
 *   - Mode 0 (0xAA + 784 pixels):
 *       Standard INT8 forward inference -> returns predicted_class.
 *   - Mode 1 (0xBB + param_byte + 784 pixels):
 *       On-chip SGD training step (Forward -> Hardware Backprop
 *       toward target_class with selectable LR preset -> Re-infer
 *       so UART returns the updated post-training prediction).
 *   - Mode 2 (0xCC):
 *       Hardware zero-mean random weight & zero-bias initialization
 *       (wipes pre-trained weights in 1.05 ms to train from scratch!).
 * ============================================================ */

/* Memory-Mapped TPU Addresses */
#define CPU_IMAGE_BASE      0x00000000u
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

/* Learning-rate presets (bit 24 = 24-bit LFSR stochastic rounding ON) */
#define CFG_LR_DEFAULT_FT   0x01070D0Cu  /* out_sh=12, hid_sh=13, err_sh=7 */
#define CFG_LR_FAST_SCRATCH 0x01060B0Au  /* out_sh=10, hid_sh=11, err_sh=6 */
#define CFG_LR_MED_SCRATCH  0x01060C0Bu  /* out_sh=11, hid_sh=12, err_sh=6 */
#define CFG_LR_GENTLE_FT    0x01070E0Du  /* out_sh=13, hid_sh=14, err_sh=7 */

#define IMAGE_SIZE          784u

static inline void copy_image_to_tpu(void)
{
    volatile const uint8_t *src = (volatile const uint8_t *)CPU_IMAGE_BASE;
    volatile uint8_t       *dst = (volatile uint8_t *)TPU_PIXEL_BASE;

    for (uint32_t i = 0; i < IMAGE_SIZE; i++)
    {
        dst[i] = src[i];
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
    volatile uint32_t *control      = (volatile uint32_t *)TPU_CONTROL;
    volatile uint32_t *status       = (volatile uint32_t *)TPU_STATUS;
    volatile uint32_t *prediction   = (volatile uint32_t *)TPU_PREDICTION;
    volatile uint32_t *cycles       = (volatile uint32_t *)TPU_CYCLES;
    volatile uint32_t *target_reg   = (volatile uint32_t *)TPU_TARGET_CLASS;
    volatile uint32_t *config_reg   = (volatile uint32_t *)TPU_TRAIN_CONFIG;
    volatile uint32_t *packet_info  = (volatile uint32_t *)TPU_PACKET_INFO;

    uint32_t info = *packet_info;
    uint32_t mode = (info >> 8) & 0x03u;

    if (mode == PKT_MODE_RAND_INIT)
    {
        /* 0xCC: Wipe & randomize all 104,448 weights + zero 160 biases */
        *control = CTRL_INIT_RANDOM;
        while ((*status & STATUS_TRAIN_DONE) == 0u)
        {
        }
        return 0;
    }

    /* Modes 0 (Predict) and 1 (Train) both transfer the 784-byte image */
    copy_image_to_tpu();
    run_tpu_inference(control, status);

    if (mode == PKT_MODE_TRAIN)
    {
        uint32_t target_cls = info & 0x1Fu;
        uint32_t lr_preset  = (info >> 5) & 0x07u;
        uint32_t cfg        = CFG_LR_DEFAULT_FT;

        if (lr_preset == 1u)
            cfg = CFG_LR_FAST_SCRATCH;
        else if (lr_preset == 2u)
            cfg = CFG_LR_MED_SCRATCH;
        else if (lr_preset == 3u)
            cfg = CFG_LR_GENTLE_FT;

        *target_reg = target_cls;
        *config_reg = cfg;

        /* Trigger hardware backpropagation & in-place weight update */
        *control = CTRL_START_TRAIN;
        while ((*status & STATUS_TRAIN_DONE) == 0u)
        {
        }

        /* Re-run forward inference so UART returns updated prediction */
        run_tpu_inference(control, status);
    }

    /* Read prediction & cycles before halting via crt0.S (jal x0, _halt) */
    uint32_t pred_val = *prediction;
    uint32_t cyc_val  = *cycles;
    (void)pred_val;
    (void)cyc_val;

    return 0;
}
