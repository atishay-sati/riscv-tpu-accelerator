`timescale 1ns / 1ps

//============================================================
// Module: data_memory
//
// True Dual-Port Synchronous Block RAM (BRAM) data memory
// for the custom RV32I CPU:
//   - Port A: CPU synchronous 32-bit read + byte-write-enable
//   - Port B: External UART synchronous byte-write port
//
// Structured to match Vivado UG901's exact True Dual-Port
// Block RAM template (pre-decoded per-lane WE/DIN, clean
// `always @(posedge clk)` per port, and separate metadata FFs)
// so Vivado reliably infers RAMB18E1/RAMB36E1 without
// [Synth 8-2913].
//============================================================
module data_memory #(
    parameter integer DEPTH = 1024,
    parameter MEM_FILE = ""
)(
    input  logic        clk,

    // Port A: CPU address and write data
    input  logic [31:0] address,
    input  logic [31:0] write_data,

    // Port A: CPU memory controls
    input  logic        read_enable,
    input  logic        write_enable,

    // 00 = Byte, 01 = Halfword, 10 = Word
    input  logic [1:0]  access_size,

    // 0 = Sign extension, 1 = Zero extension
    input  logic        load_unsigned,

    // Port B: UART external byte-write interface
    input  logic        external_write_enable,
    input  logic [31:0] external_write_address,
    input  logic [7:0]  external_write_data,

    // Port A: Registered read result (1-cycle BRAM latency)
    output logic [31:0] read_data
);

    localparam logic [1:0] SIZE_BYTE = 2'b00;
    localparam logic [1:0] SIZE_HALF = 2'b01;
    localparam logic [1:0] SIZE_WORD = 2'b10;

    localparam integer BYTE_ADDR_BITS = $clog2(DEPTH * 4);
    localparam integer WORD_ADDR_BITS = $clog2(DEPTH);

    // Four independent 8-bit True Dual-Port BRAM lanes
    (* ram_style = "block" *) logic [7:0] memory_byte0 [0:DEPTH-1];
    (* ram_style = "block" *) logic [7:0] memory_byte1 [0:DEPTH-1];
    (* ram_style = "block" *) logic [7:0] memory_byte2 [0:DEPTH-1];
    (* ram_style = "block" *) logic [7:0] memory_byte3 [0:DEPTH-1];

    // Port A address decode
    logic [WORD_ADDR_BITS-1:0] cpu_word_addr;
    logic [1:0]                cpu_byte_off;
    logic                      cpu_addr_valid;

    assign cpu_word_addr  = address[BYTE_ADDR_BITS-1:2];
    assign cpu_byte_off   = address[1:0];
    assign cpu_addr_valid = (address[31:BYTE_ADDR_BITS] == '0);

    // Port B address decode
    logic [WORD_ADDR_BITS-1:0] ext_word_addr;
    logic [1:0]                ext_byte_off;
    logic                      ext_addr_valid;

    assign ext_word_addr  = external_write_address[BYTE_ADDR_BITS-1:2];
    assign ext_byte_off   = external_write_address[1:0];
    assign ext_addr_valid = (external_write_address[31:BYTE_ADDR_BITS] == '0);

    // Optional initialization from hex file (synthesis/sim init only)
    integer init_i;
    logic [31:0] init_word;

    initial begin
        for (init_i = 0; init_i < DEPTH; init_i = init_i + 1) begin
            memory_byte0[init_i] = 8'b0;
            memory_byte1[init_i] = 8'b0;
            memory_byte2[init_i] = 8'b0;
            memory_byte3[init_i] = 8'b0;
        end
        if (MEM_FILE != "") begin
            logic [31:0] init_mem [0:DEPTH-1];
            $readmemh(MEM_FILE, init_mem);
            for (init_i = 0; init_i < DEPTH; init_i = init_i + 1) begin
                init_word = init_mem[init_i];
                memory_byte0[init_i] = init_word[7:0];
                memory_byte1[init_i] = init_word[15:8];
                memory_byte2[init_i] = init_word[23:16];
                memory_byte3[init_i] = init_word[31:24];
            end
        end
    end

    // --------------------------------------------------------
    // Pre-decode per-lane write enables and write data
    // (keeps BRAM inference blocks strictly canonical for UG901)
    // --------------------------------------------------------
    logic [3:0] we_a;
    logic [7:0] din_a0, din_a1, din_a2, din_a3;
    logic [3:0] en_a;

    always_comb begin
        we_a   = 4'b0000;
        din_a0 = write_data[7:0];
        din_a1 = write_data[15:8];
        din_a2 = write_data[23:16];
        din_a3 = write_data[31:24];

        if (write_enable && cpu_addr_valid) begin
            case (access_size)
                SIZE_BYTE: begin
                    case (cpu_byte_off)
                        2'b00: begin we_a[0] = 1'b1; din_a0 = write_data[7:0]; end
                        2'b01: begin we_a[1] = 1'b1; din_a1 = write_data[7:0]; end
                        2'b10: begin we_a[2] = 1'b1; din_a2 = write_data[7:0]; end
                        2'b11: begin we_a[3] = 1'b1; din_a3 = write_data[7:0]; end
                    endcase
                end
                SIZE_HALF: begin
                    if (cpu_byte_off == 2'b00) begin
                        we_a[0] = 1'b1; din_a0 = write_data[7:0];
                        we_a[1] = 1'b1; din_a1 = write_data[15:8];
                    end else if (cpu_byte_off == 2'b10) begin
                        we_a[2] = 1'b1; din_a2 = write_data[7:0];
                        we_a[3] = 1'b1; din_a3 = write_data[15:8];
                    end
                end
                SIZE_WORD: begin
                    if (cpu_byte_off == 2'b00) begin
                        we_a = 4'b1111;
                    end
                end
                default: we_a = 4'b0000;
            endcase
        end
    end

    assign en_a = {4{read_enable}} | we_a;

    logic [3:0] we_b;
    assign we_b[0] = external_write_enable && ext_addr_valid && (ext_byte_off == 2'b00);
    assign we_b[1] = external_write_enable && ext_addr_valid && (ext_byte_off == 2'b01);
    assign we_b[2] = external_write_enable && ext_addr_valid && (ext_byte_off == 2'b10);
    assign we_b[3] = external_write_enable && ext_addr_valid && (ext_byte_off == 2'b11);

    // Registered Port A read outputs
    logic [7:0] q_b0, q_b1, q_b2, q_b3;

    // --------------------------------------------------------
    // BRAM Port A (CPU Read/Write) — UG901 TDP Read-First
    // --------------------------------------------------------
    always @(posedge clk) begin
        if (en_a[0]) begin
            if (we_a[0])
                memory_byte0[cpu_word_addr] <= din_a0;
            q_b0 <= memory_byte0[cpu_word_addr];
        end
    end

    always @(posedge clk) begin
        if (en_a[1]) begin
            if (we_a[1])
                memory_byte1[cpu_word_addr] <= din_a1;
            q_b1 <= memory_byte1[cpu_word_addr];
        end
    end

    always @(posedge clk) begin
        if (en_a[2]) begin
            if (we_a[2])
                memory_byte2[cpu_word_addr] <= din_a2;
            q_b2 <= memory_byte2[cpu_word_addr];
        end
    end

    always @(posedge clk) begin
        if (en_a[3]) begin
            if (we_a[3])
                memory_byte3[cpu_word_addr] <= din_a3;
            q_b3 <= memory_byte3[cpu_word_addr];
        end
    end

    // --------------------------------------------------------
    // BRAM Port B (External UART Byte Write) — UG901 TDP
    // --------------------------------------------------------
    always @(posedge clk) begin
        if (we_b[0])
            memory_byte0[ext_word_addr] <= external_write_data;
    end

    always @(posedge clk) begin
        if (we_b[1])
            memory_byte1[ext_word_addr] <= external_write_data;
    end

    always @(posedge clk) begin
        if (we_b[2])
            memory_byte2[ext_word_addr] <= external_write_data;
    end

    always @(posedge clk) begin
        if (we_b[3])
            memory_byte3[ext_word_addr] <= external_write_data;
    end

    // --------------------------------------------------------
    // Separate Read-Metadata Pipeline Registers
    // --------------------------------------------------------
    logic [1:0] read_byte_offset;
    logic [1:0] read_access_size;
    logic       read_load_unsigned;
    logic       read_address_valid;

    always_ff @(posedge clk) begin
        if (read_enable) begin
            read_byte_offset   <= cpu_byte_off;
            read_access_size   <= access_size;
            read_load_unsigned <= load_unsigned;
            read_address_valid <= cpu_addr_valid;
        end
    end

    // --------------------------------------------------------
    // Load Alignment & Sign/Zero Extension
    // --------------------------------------------------------
    logic [7:0]  selected_byte;
    logic [15:0] selected_halfword;

    always_comb begin
        case (read_byte_offset)
            2'b00:   selected_byte = q_b0;
            2'b01:   selected_byte = q_b1;
            2'b10:   selected_byte = q_b2;
            default: selected_byte = q_b3;
        endcase
        selected_halfword = (read_byte_offset[1] == 1'b0) ? {q_b1, q_b0} : {q_b3, q_b2};
    end

    always_comb begin
        read_data = 32'b0;
        if (read_address_valid) begin
            case (read_access_size)
                SIZE_BYTE: read_data = read_load_unsigned ? {24'b0, selected_byte}
                                                          : {{24{selected_byte[7]}}, selected_byte};
                SIZE_HALF: begin
                    if (read_byte_offset[0] == 1'b0)
                        read_data = read_load_unsigned ? {16'b0, selected_halfword}
                                                       : {{16{selected_halfword[15]}}, selected_halfword};
                end
                SIZE_WORD: begin
                    if (read_byte_offset == 2'b00)
                        read_data = {q_b3, q_b2, q_b1, q_b0};
                end
                default: read_data = 32'b0;
            endcase
        end
    end

endmodule
