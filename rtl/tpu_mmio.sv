
`timescale 1ns / 1ps

//============================================================
// Module: tpu_mmio
//
// Description:
// Memory-mapped interface between the RV32I CPU and TPU.
//
// The CPU communicates with the TPU using ordinary
// load and store instructions.
//
// Memory map:
//
//   0x10000000 - 0x1000030F : 784 pixel bytes
//   0x10000400              : CONTROL
//   0x10000404              : STATUS
//   0x10000408              : PREDICTION
//   0x1000040C              : INFERENCE CYCLES
//
// CPU software sequence:
//
//   1. Write 784 pixels using SB.
//   2. Write 1 to CONTROL using SW.
//   3. Read STATUS until DONE is set.
//   4. Read PREDICTION.
//   5. Optionally read INFERENCE CYCLES.
//
// MMIO register accesses use aligned LW and SW.
//============================================================

module tpu_mmio (

    input logic clk,
    input logic reset,

    // CPU memory interface.
    input logic [31:0] address,
    input logic [31:0] write_data,

    input logic read_enable,
    input logic write_enable,

    // 00 = byte
    // 01 = halfword
    // 10 = word
    input logic [1:0] access_size,

    output logic [31:0] read_data,

    // Indicates that the CPU address belongs to
    // the TPU memory-mapped address region.
    output logic mmio_select,

    // TPU control interface.
    output logic tpu_start,

    // TPU pixel input interface.
    output logic tpu_input_write_enable,
    output logic [9:0] tpu_input_write_address,
    output logic [7:0] tpu_input_write_data,

    // TPU status and result inputs.
    input logic tpu_busy,
    input logic tpu_done,
    input logic [4:0] tpu_predicted_class,
    input logic [31:0] tpu_inference_cycles

);

    //========================================================
    // MEMORY-MAPPED ADDRESSES
    //========================================================

    localparam logic [31:0] INPUT_BASE =
        32'h10000000;

    localparam logic [31:0] INPUT_LAST =
        32'h1000030F;

    localparam logic [31:0] CONTROL_REG =
        32'h10000400;

    localparam logic [31:0] STATUS_REG =
        32'h10000404;

    localparam logic [31:0] PREDICTION_REG =
        32'h10000408;

    localparam logic [31:0] CYCLES_REG =
        32'h1000040C;

    localparam logic [31:0] MMIO_LAST =
        32'h1000040F;


    //========================================================
    // INTERNAL STATUS
    //========================================================

    // Sticky completion flag.
    //
    // The TPU's done signal is only asserted while its
    // internal FSM is in FINISHED.
    //
    // This register remembers that completion occurred,
    // allowing the CPU to read DONE even after the TPU
    // returns to IDLE.

    logic done_seen;


    //========================================================
    // MMIO ADDRESS DETECTION
    //========================================================

    // This signal depends only on the address.
    //
    // It must remain valid during the CPU's memory wait
    // and writeback states.

    always_comb begin

        mmio_select = 1'b0;

        if ((address >= INPUT_BASE) &&
            (address <= MMIO_LAST)) begin

            mmio_select = 1'b1;

        end

    end


    //========================================================
    // TPU PIXEL WRITE INTERFACE
    //========================================================

    always_comb begin

        tpu_input_write_enable = 1'b0;

        tpu_input_write_address = 10'd0;

        tpu_input_write_data = write_data[7:0];

        // Pixel buffer writes must use SB.
        //
        // The TPU accepts input pixels only while IDLE.
        // tpu_done is also checked to avoid writes during
        // the TPU's FINISHED state.

        if (write_enable &&
            (access_size == 2'b00) &&
            (address >= INPUT_BASE) &&
            (address <= INPUT_LAST) &&
            !tpu_busy &&
            !tpu_done) begin

            tpu_input_write_enable = 1'b1;

            // Convert the CPU address into pixel index.
            //
            // 0x10000000 -> pixel 0
            // 0x10000001 -> pixel 1
            // ...
            // 0x1000030F -> pixel 783

            tpu_input_write_address =
                address[9:0] - INPUT_BASE[9:0];

        end

    end


    //========================================================
    // TPU START COMMAND
    //========================================================

    // Writing bit 0 = 1 to CONTROL starts inference.
    //
    // The start signal is combinationally asserted during
    // the CPU's store operation. The TPU samples it at
    // the next rising clock edge.

    always_comb begin

        tpu_start = 1'b0;

        if (write_enable &&
            (address == CONTROL_REG) &&
            (access_size == 2'b10) &&
            (write_data[0] == 1'b1) &&
            !tpu_busy &&
            !tpu_done) begin

            tpu_start = 1'b1;

        end

    end


    //========================================================
    // STICKY DONE FLAG
    //========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            done_seen <= 1'b0;

        end

        else if (tpu_start) begin

            // Clear completion when a new inference starts.
            done_seen <= 1'b0;

        end

        else if (tpu_done) begin

            // Remember completion after the TPU's
            // one-state FINISHED indication.
            done_seen <= 1'b1;

        end

    end


    //========================================================
    // CPU READ DATA
    //========================================================

    // MMIO reads return a complete 32-bit register.
    //
    // The CPU software should use LW for these registers.
    //
    // We do not gate this mux with read_enable because the
    // CPU's synchronous memory controller uses the address
    // through its MEMORY_WAIT and WRITEBACK states.

    always_comb begin

        read_data = 32'd0;

        if (mmio_select &&
            (access_size == 2'b10) &&
            (address[1:0] == 2'b00)) begin

            case (address)

                CONTROL_REG: begin

                    read_data = 32'd0;

                end

                STATUS_REG: begin

                    // Bit 0: TPU busy
                    // Bit 1: TPU completion seen

                    read_data = {
                        30'd0,
                        done_seen,
                        tpu_busy
                    };

                end

                PREDICTION_REG: begin

                    // Bits [4:0] contain predicted class.

                    read_data = {
                        27'd0,
                        tpu_predicted_class
                    };

                end

                CYCLES_REG: begin

                    // Full 32-bit inference cycle count.

                    read_data = tpu_inference_cycles;

                end

                default: begin

                    read_data = 32'd0;

                end

            endcase

        end

    end

endmodule
