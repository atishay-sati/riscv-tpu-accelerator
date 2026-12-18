
`timescale 1ns / 1ps

//============================================================
// Module: data_memory
//
// Description:
// Byte-addressable, 32-bit data memory for the custom RV32I CPU.
//
// INTERNAL MEMORY ORGANIZATION:
//
// Four independent 8-bit memory lanes:
//
//   memory_byte0: bits [7:0]
//   memory_byte1: bits [15:8]
//   memory_byte2: bits [23:16]
//   memory_byte3: bits [31:24]
//
// Supported loads:
//   LB, LBU, LH, LHU, LW
//
// Supported stores:
//   SB, SH, SW
//
// External writes:
//   UART can write individual pixel bytes.
//   UART writes have priority over CPU writes.
//
// Access size:
//   00 = Byte
//   01 = Halfword
//   10 = Word
//
// Read timing:
//   Synchronous read.
//
// Alignment:
//   Byte: any address.
//   Halfword: address[0] must be zero.
//   Word: address[1:0] must be zero.
//
// IMPORTANT:
//   The address-validity optimization below assumes DEPTH=1024.
//   Valid byte addresses are 0x00000000 through 0x00000FFF.
//
//============================================================

module data_memory #(

    parameter integer DEPTH = 1024,
    parameter MEM_FILE = ""

)(

    input  logic        clk,

    // CPU address and write data
    input  logic [31:0] address,
    input  logic [31:0] write_data,

    // CPU memory controls
    input  logic        read_enable,
    input  logic        write_enable,

    // 00 = Byte, 01 = Halfword, 10 = Word
    input  logic [1:0]  access_size,

    // 0 = Sign extension, 1 = Zero extension
    input  logic        load_unsigned,

    // UART external byte-write interface
    input  logic        external_write_enable,
    input  logic [31:0] external_write_address,
    input  logic [7:0]  external_write_data,

    // Read result
    output logic [31:0] read_data

);

    //========================================================
    // 1. ACCESS SIZE DEFINITIONS
    //========================================================

    localparam logic [1:0] SIZE_BYTE = 2'b00;
    localparam logic [1:0] SIZE_HALF = 2'b01;
    localparam logic [1:0] SIZE_WORD = 2'b10;


    //========================================================
    // 2. FOUR 8-BIT MEMORY LANES
    //========================================================

    logic [7:0] memory_byte0 [0:DEPTH-1];
    logic [7:0] memory_byte1 [0:DEPTH-1];
    logic [7:0] memory_byte2 [0:DEPTH-1];
    logic [7:0] memory_byte3 [0:DEPTH-1];


    //========================================================
    // 3. CPU ADDRESS SIGNALS
    //========================================================

    logic [29:0] word_address;
    logic [1:0]  byte_offset;

    assign word_address = address[31:2];
    assign byte_offset  = address[1:0];

    // Parameterized byte-address range check for DEPTH 32-bit words
    // (e.g., DEPTH=1024 -> 4096B [11:0], DEPTH=2048 -> 8192B [12:0]).
    localparam integer BYTE_ADDR_BITS = $clog2(DEPTH * 4);

    logic cpu_address_valid;

    assign cpu_address_valid = (address[31:BYTE_ADDR_BITS] == '0);


    //========================================================
    // 4. UART EXTERNAL ADDRESS SIGNALS
    //========================================================

    logic [29:0] external_word_address;
    logic [1:0]  external_byte_offset;

    assign external_word_address =
        external_write_address[31:2];

    assign external_byte_offset =
        external_write_address[1:0];

    // UART byte addresses must also be within the parameterized
    // memory byte-address range.
    logic external_address_valid;

    assign external_address_valid =
        (external_write_address[31:BYTE_ADDR_BITS] == '0);


    //========================================================
    // 5. REGISTERED READ SIGNALS
    //========================================================

    logic [31:0] read_word_register;

    logic [1:0] read_byte_offset;
    logic [1:0] read_access_size;
    logic       read_load_unsigned;
    logic       read_address_valid;


    //========================================================
    // 6. MEMORY INITIALIZATION
    //========================================================

    logic [31:0] initialization_memory [0:DEPTH-1];

    integer i;

    initial begin

        for (i = 0; i < DEPTH; i = i + 1) begin

            memory_byte0[i] = 8'b0;
            memory_byte1[i] = 8'b0;
            memory_byte2[i] = 8'b0;
            memory_byte3[i] = 8'b0;

            initialization_memory[i] = 32'b0;

        end

        if (MEM_FILE != "") begin

            $readmemh(MEM_FILE, initialization_memory);

            for (i = 0; i < DEPTH; i = i + 1) begin

                memory_byte0[i] =
                    initialization_memory[i][7:0];

                memory_byte1[i] =
                    initialization_memory[i][15:8];

                memory_byte2[i] =
                    initialization_memory[i][23:16];

                memory_byte3[i] =
                    initialization_memory[i][31:24];

            end

        end

    end


    //========================================================
    // 7. MEMORY WRITE LOGIC
    //========================================================

    // UART writes have priority over CPU writes.

    always_ff @(posedge clk) begin

        //====================================================
        // PRIORITY 1: UART EXTERNAL BYTE WRITE
        //====================================================

        if (external_write_enable && external_address_valid) begin

            case (external_byte_offset)

                2'b00: begin
                    memory_byte0[external_word_address]
                        <= external_write_data;
                end

                2'b01: begin
                    memory_byte1[external_word_address]
                        <= external_write_data;
                end

                2'b10: begin
                    memory_byte2[external_word_address]
                        <= external_write_data;
                end

                2'b11: begin
                    memory_byte3[external_word_address]
                        <= external_write_data;
                end

            endcase

        end


        //====================================================
        // PRIORITY 2: CPU MEMORY WRITE
        //====================================================

        else if (write_enable && cpu_address_valid) begin

            case (access_size)

                //============================================
                // SB: STORE BYTE
                //============================================

                SIZE_BYTE: begin

                    case (byte_offset)

                        2'b00: begin
                            memory_byte0[word_address]
                                <= write_data[7:0];
                        end

                        2'b01: begin
                            memory_byte1[word_address]
                                <= write_data[7:0];
                        end

                        2'b10: begin
                            memory_byte2[word_address]
                                <= write_data[7:0];
                        end

                        2'b11: begin
                            memory_byte3[word_address]
                                <= write_data[7:0];
                        end

                    endcase

                end


                //============================================
                // SH: STORE HALFWORD
                //============================================

                SIZE_HALF: begin

                    case (byte_offset)

                        2'b00: begin

                            memory_byte0[word_address]
                                <= write_data[7:0];

                            memory_byte1[word_address]
                                <= write_data[15:8];

                        end

                        2'b10: begin

                            memory_byte2[word_address]
                                <= write_data[7:0];

                            memory_byte3[word_address]
                                <= write_data[15:8];

                        end

                        default: begin
                            // Ignore misaligned stores.
                        end

                    endcase

                end


                //============================================
                // SW: STORE WORD
                //============================================

                SIZE_WORD: begin

                    if (byte_offset == 2'b00) begin

                        memory_byte0[word_address]
                            <= write_data[7:0];

                        memory_byte1[word_address]
                            <= write_data[15:8];

                        memory_byte2[word_address]
                            <= write_data[23:16];

                        memory_byte3[word_address]
                            <= write_data[31:24];

                    end

                end


                default: begin
                    // Unsupported access size.
                end

            endcase

        end

    end


    //========================================================
    // 8. SYNCHRONOUS MEMORY READ
    //========================================================

    always_ff @(posedge clk) begin

        if (read_enable) begin

            read_byte_offset   <= byte_offset;
            read_access_size   <= access_size;
            read_load_unsigned <= load_unsigned;

            if (cpu_address_valid) begin

                read_word_register <= {
                    memory_byte3[word_address],
                    memory_byte2[word_address],
                    memory_byte1[word_address],
                    memory_byte0[word_address]
                };

                read_address_valid <= 1'b1;

            end

            else begin

                read_address_valid <= 1'b0;

            end

        end

    end


    //========================================================
    // 9. LOAD DATA SELECTION
    //========================================================

    logic [7:0]  selected_byte;
    logic [15:0] selected_halfword;

    always_comb begin

        // Select byte.

        case (read_byte_offset)

            2'b00: selected_byte = read_word_register[7:0];
            2'b01: selected_byte = read_word_register[15:8];
            2'b10: selected_byte = read_word_register[23:16];
            2'b11: selected_byte = read_word_register[31:24];

            default: selected_byte = 8'b0;

        endcase


        // Select halfword.

        if (read_byte_offset[1] == 1'b0) begin

            selected_halfword = read_word_register[15:0];

        end

        else begin

            selected_halfword = read_word_register[31:16];

        end

    end


    //========================================================
    // 10. LOAD SIGN EXTENSION AND RESULT FORMATTING
    //========================================================

    always_comb begin

        read_data = 32'b0;

        if (read_address_valid) begin

            case (read_access_size)

                //============================================
                // LB / LBU: LOAD BYTE
                //============================================

                SIZE_BYTE: begin

                    if (read_load_unsigned) begin

                        read_data = {
                            24'b0,
                            selected_byte
                        };

                    end

                    else begin

                        read_data = {
                            {24{selected_byte[7]}},
                            selected_byte
                        };

                    end

                end


                //============================================
                // LH / LHU: LOAD HALFWORD
                //============================================

                SIZE_HALF: begin

                    if (read_byte_offset[0] == 1'b0) begin

                        if (read_load_unsigned) begin

                            read_data = {
                                16'b0,
                                selected_halfword
                            };

                        end

                        else begin

                            read_data = {
                                {16{selected_halfword[15]}},
                                selected_halfword
                            };

                        end

                    end

                    else begin

                        read_data = 32'b0;

                    end

                end


                //============================================
                // LW: LOAD WORD
                //============================================

                SIZE_WORD: begin

                    if (read_byte_offset == 2'b00) begin

                        read_data = read_word_register;

                    end

                    else begin

                        read_data = 32'b0;

                    end

                end


                default: begin
                    read_data = 32'b0;
                end

            endcase

        end

    end

endmodule
