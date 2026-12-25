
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
    // 1. 3-Stage DSP48E1 Pipeline Registers (AREG/BREG -> MREG -> PREG)
    // ========================================================

    // S1: Registered inputs for DSP48E1 A/B registers
    logic signed [DATA_WIDTH-1:0] a_s1;
    logic signed [DATA_WIDTH:0]   b_ext_s1;
    logic                         en_s1;
    logic                         clr_s1;

    // S2: Registered product for DSP48E1 M register
    (* use_dsp = "yes" *)
    logic signed [(2*DATA_WIDTH):0] prod_s2;
    logic                           en_s2;
    logic                           clr_s2;

    // S3: Running accumulator mapped to DSP48E1 P register
    logic signed [ACC_WIDTH-1:0] accumulator;

    // 9-bit signed extension of b_in
    logic signed [DATA_WIDTH:0] activation_extended;
    logic signed [ACC_WIDTH-1:0] prod_ext_s2;

    assign activation_extended = {
        (b_signed ? b_in[DATA_WIDTH-1] : 1'b0),
        b_in
    };

    assign prod_ext_s2 = {
        {(ACC_WIDTH-(2*DATA_WIDTH+1)){prod_s2[(2*DATA_WIDTH)]}},
        prod_s2
    };

    assign acc_out = accumulator;


    // ========================================================
    // 2. Sequential 3-stage multiply-accumulate + wavefront forwarding
    // ========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            a_s1        <= '0;
            b_ext_s1    <= '0;
            en_s1       <= 1'b0;
            clr_s1      <= 1'b0;

            prod_s2     <= '0;
            en_s2       <= 1'b0;
            clr_s2      <= 1'b0;

            accumulator <= '0;

            a_out       <= '0;
            b_out       <= '0;

        end

        else begin

            // Stage 1: Capture DSP A/B operands & control
            a_s1     <= a_in;
            b_ext_s1 <= activation_extended;
            en_s1    <= enable;
            clr_s1   <= clear_acc;

            // Stage 2: Registered signed multiply (MREG)
            prod_s2  <= a_s1 * b_ext_s1;
            en_s2    <= en_s1;
            clr_s2   <= clr_s1;

            // Stage 3: Accumulate / clear (PREG)
            if (clr_s2) begin
                accumulator <= '0;
            end else if (en_s2) begin
                accumulator <= accumulator + prod_ext_s2;
            end

            // Preserve exact 1-cycle PE-to-PE systolic wavefront
            if (enable) begin
                a_out <= a_in;
                b_out <= b_in;
            end

        end

    end

endmodule
