
`timescale 1ns / 1ps

// ============================================================
// Module: systolic_pe
//
// Purpose:
//   Configurable processing element for the 8x8 systolic array,
//   supporting both forward inference and backpropagation.
//
// Operating Modes (selected by b_signed):
//   b_signed = 1'b0 (Default - Inference & Outer Products):
//     A = signed INT8   (-128 to +127)
//     B = unsigned INT8 (   0 to  255)
//     Product = signed A * unsigned B
//
//   b_signed = 1'b1 (Backprop Transposed Weight Multiply):
//     A = signed INT8   (-128 to +127)
//     B = signed INT8   (-128 to +127)
//     Product = signed A * signed B
//
// Parameters:
//   DATA_WIDTH = Width of operands A and B (8 bits).
//   ACC_WIDTH  = Width of the running accumulator (32 bits).
//
// Data movement:
//   A moves horizontally (left to right).
//   B moves vertically   (top to bottom).
//
// Resource Note (DSP48E1):
//   A Xilinx DSP48E1 slice natively contains a signed 25x18
//   multiplier. Extending 8-bit B to 9-bit signed (with either
//   0 or b_in[7] as the sign bit) reuses the exact same DSP48E1
//   slice for both unsigned and signed B operands (0 extra DSPs).
// ============================================================
module systolic_pe #(

    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32

)(

    // --------------------------------------------------------
    // Clock and control
    // --------------------------------------------------------

    input logic clk,
    input logic reset,
    input logic enable,
    input logic clear_acc = 1'b0,

    // Selects whether b_in is interpreted as unsigned (0) or
    // two's-complement signed (1). Defaults to 0 so existing
    // inference modules and testbenches behave identically.
    input logic b_signed = 1'b0,

    // --------------------------------------------------------
    // Data inputs
    // --------------------------------------------------------

    input logic signed [DATA_WIDTH-1:0] a_in,
    // Signed INT8 input (weight or error gradient).

    input logic [DATA_WIDTH-1:0] b_in,
    // 8-bit input (unsigned activation when b_signed=0,
    // or signed error gradient when b_signed=1).

    // --------------------------------------------------------
    // Data outputs
    // --------------------------------------------------------

    output logic signed [DATA_WIDTH-1:0] a_out,
    // Forwarded A operand to the right neighbor PE.

    output logic [DATA_WIDTH-1:0] b_out,
    // Forwarded B operand to the bottom neighbor PE.

    output logic signed [ACC_WIDTH-1:0] acc_out
    // Current 32-bit signed accumulated sum.

);

    // ========================================================
    // 1. Internal signals
    // ========================================================

    // 9-bit signed representation of b_in:
    //   - When b_signed = 0: {1'b0, b_in}       ->    0 to +255
    //   - When b_signed = 1: {b_in[MSB], b_in}  -> -128 to +127

    logic signed [DATA_WIDTH:0] activation_extended;

    // Full multiplication result.
    // Signed 8-bit * signed 9-bit fits without overflow in a
    // signed 17-bit product (-32,640 to +32,385).
    //
    // IMPORTANT:
    // Encourage Vivado to map this multiplication into
    // a single DSP48E1 slice rather than LUT logic.

    (* use_dsp = "yes" *)
    logic signed [(2*DATA_WIDTH):0] product;

    // Sign-extended multiplication result matching ACC_WIDTH.

    logic signed [ACC_WIDTH-1:0] product_extended;

    // Internal running accumulator register.

    logic signed [ACC_WIDTH-1:0] accumulator;


    // ========================================================
    // 2. Combinational arithmetic
    // ========================================================

    // Extend b_in by 1 bit according to the selected sign mode.

    assign activation_extended = {
        (b_signed ? b_in[DATA_WIDTH-1] : 1'b0),
        b_in
    };

    // Signed multiplication mapped into the PE's DSP48E1 slice.

    assign product = a_in * activation_extended;

    // Sign-extend the 17-bit product to 32 bits before adding.

    assign product_extended = {
        {(ACC_WIDTH-(2*DATA_WIDTH+1)){product[(2*DATA_WIDTH)]}},
        product
    };

    // Expose the internal accumulator continuously.

    assign acc_out = accumulator;


    // ========================================================
    // 3. Sequential operation
    // ========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            // Reset the accumulated result.

            accumulator <= '0;

            // Clear forwarded systolic data.

            a_out <= '0;
            b_out <= '0;

        end

        else begin

            // ------------------------------------------------
            // Clear accumulator before a new tile run
            // ------------------------------------------------

            if (clear_acc) begin

                accumulator <= '0;

            end

            // ------------------------------------------------
            // Multiply and accumulate during systolic streaming
            // ------------------------------------------------

            else if (enable) begin

                accumulator <= accumulator
                             + product_extended;

            end

            // ------------------------------------------------
            // Forward operands to neighbor PEs
            // ------------------------------------------------

            if (enable) begin

                a_out <= a_in;
                b_out <= b_in;

            end

        end

    end

endmodule
