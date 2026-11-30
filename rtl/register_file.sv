
`timescale 1ns / 1ps

//============================================================
// Module: register_file
//
// Description:
// Implements the 32 general-purpose registers used by the
// TPU-oriented RV32I processor.
//
// Register organization:
//   x0  = Always zero
//   x1  = Return address
//   x2  = Stack pointer
//   x3  = Global pointer
//   x4  = Thread pointer
//   x5-x31 = General-purpose registers
//
// Features:
//   - 32 registers
//   - 32 bits per register
//   - Two asynchronous read ports
//   - One synchronous write port
//   - Register x0 is permanently zero
//============================================================

module register_file (

    input  logic        clk,
    input  logic        reset,

    //========================================================
    // Read port 1
    //========================================================

    // Address of the first source register.
    input  logic [4:0]  read_addr_1,

    // Data stored in the first source register.
    output logic [31:0] read_data_1,

    //========================================================
    // Read port 2
    //========================================================

    // Address of the second source register.
    input  logic [4:0]  read_addr_2,

    // Data stored in the second source register.
    output logic [31:0] read_data_2,

    //========================================================
    // Write port
    //========================================================

    // Enables a register write.
    input  logic        reg_write,

    // Destination register address.
    input  logic [4:0]  write_addr,

    // Value to write into the destination register.
    input  logic [31:0] write_data

);

    //========================================================
    // Register storage
    //========================================================

    // 32 registers, each 32 bits wide.
    logic [31:0] registers [0:31];

    integer i;

    //========================================================
    // Synchronous reset and write logic
    //========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            // Initialize all registers to zero.
            for (i = 0; i < 32; i = i + 1) begin
                registers[i] <= 32'h00000000;
            end

        end

        else if (reg_write && (write_addr != 5'd0)) begin

            // Write data into the selected destination
            // register, except x0.
            registers[write_addr] <= write_data;

        end

    end

    //========================================================
    // Asynchronous read logic
    //========================================================

    // First read port.
    always_comb begin

        if (read_addr_1 == 5'd0) begin
            read_data_1 = 32'h00000000;
        end
        else begin
            read_data_1 = registers[read_addr_1];
        end

    end

    // Second read port.
    always_comb begin

        if (read_addr_2 == 5'd0) begin
            read_data_2 = 32'h00000000;
        end
        else begin
            read_data_2 = registers[read_addr_2];
        end

    end

endmodule
