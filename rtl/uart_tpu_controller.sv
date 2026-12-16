`timescale 1ns / 1ps

// ============================================================
// Module: uart_tpu_controller
//
// Supported UART Packet Formats:
//   1. 0xAA + 784 pixel bytes (Predict Mode):
//        - Writes 784 pixels to CPU RAM [0..783]
//        - Sets packet_mode = 2'd0 (Predict)
//
//   2. 0xBB + 1 param byte + 784 pixel bytes (Train Sample Mode):
//        - Captures param byte into packet_param:
//            bits [4:0] = target_class (0..31)
//            bits [7:5] = lr_preset    (0..7)
//        - Writes 784 pixels to CPU RAM [0..783]
//        - Sets packet_mode = 2'd1 (Train)
//
//   3. 0xCC (1-byte command - Randomize All Weights / Scratch Init):
//        - No pixel payload required
//        - Sets packet_mode = 2'd2 (Random Init)
//        - Immediately finalizes packet so CPU runs CONTROL = 0x04
// ============================================================
module uart_tpu_controller (

    input  logic        clk,
    input  logic        reset,

    // UART receiver interface
    input  logic [7:0]  rx_data,
    input  logic        rx_data_valid,
    input  logic        rx_framing_error,

    // CPU data memory external write interface
    output logic        external_write_enable,
    output logic [31:0] external_write_address,
    output logic [7:0]  external_write_data,

    // Packet handshake
    input  logic        packet_ack,

    // Packet metadata exposed to CPU via TPU MMIO (0x1000041C)
    output logic [1:0]  packet_mode,
    output logic [7:0]  packet_param,

    // Packet status
    output logic        packet_received,
    output logic        controller_busy,
    output logic        packet_error

);

    // ========================================================
    // PACKET HEADERS & CONSTANTS
    // ========================================================

    localparam logic [7:0] HEADER_PREDICT   = 8'hAA;
    localparam logic [7:0] HEADER_TRAIN     = 8'hBB;
    localparam logic [7:0] HEADER_RAND_INIT = 8'hCC;

    localparam integer IMAGE_SIZE = 784;

    typedef enum logic [2:0] {
        IDLE            = 3'd0,
        RECEIVE_PARAM   = 3'd1,
        RECEIVE_PIXELS  = 3'd2,
        FINALIZE_PACKET = 3'd3,
        COMPLETE        = 3'd4
    } state_t;

    state_t state;

    logic [9:0] pixel_count;

    always_ff @(posedge clk) begin

        if (reset) begin
            state                  <= IDLE;
            pixel_count            <= 10'd0;
            external_write_enable  <= 1'b0;
            external_write_address <= 32'd0;
            external_write_data    <= 8'd0;
            packet_mode            <= 2'd0;
            packet_param           <= 8'd0;
            packet_received        <= 1'b0;
            packet_error           <= 1'b0;
        end else begin

            external_write_enable <= 1'b0;
            packet_error          <= 1'b0;

            if (rx_framing_error) begin
                packet_error <= 1'b1;

                if (state == RECEIVE_PARAM || state == RECEIVE_PIXELS) begin
                    state       <= IDLE;
                    pixel_count <= 10'd0;
                end
            end else begin

                case (state)

                    // ========================================
                    // IDLE: Wait for 0xAA, 0xBB, or 0xCC header
                    // ========================================
                    IDLE: begin
                        pixel_count <= 10'd0;

                        if (rx_data_valid) begin
                            if (rx_data == HEADER_PREDICT) begin
                                packet_mode  <= 2'd0;
                                packet_param <= 8'd0;
                                state        <= RECEIVE_PIXELS;
                            end else if (rx_data == HEADER_TRAIN) begin
                                packet_mode <= 2'd1;
                                state       <= RECEIVE_PARAM;
                            end else if (rx_data == HEADER_RAND_INIT) begin
                                packet_mode  <= 2'd2;
                                packet_param <= 8'd0;
                                state        <= FINALIZE_PACKET;
                            end
                        end
                    end

                    // ========================================
                    // RECEIVE_PARAM: Capture target/LR byte (0xBB)
                    // ========================================
                    RECEIVE_PARAM: begin
                        if (rx_data_valid) begin
                            packet_param <= rx_data;
                            pixel_count  <= 10'd0;
                            state        <= RECEIVE_PIXELS;
                        end
                    end

                    // ========================================
                    // RECEIVE_PIXELS: Write 784 image bytes
                    // ========================================
                    RECEIVE_PIXELS: begin
                        if (rx_data_valid) begin
                            external_write_enable  <= 1'b1;
                            external_write_address <= {22'd0, pixel_count};
                            external_write_data    <= rx_data;

                            if (pixel_count == IMAGE_SIZE - 1) begin
                                state <= FINALIZE_PACKET;
                            end else begin
                                pixel_count <= pixel_count + 1'b1;
                            end
                        end
                    end

                    // ========================================
                    // FINALIZE_PACKET: Allow final RAM write
                    // ========================================
                    FINALIZE_PACKET: begin
                        packet_received <= 1'b1;
                        state           <= COMPLETE;
                    end

                    // ========================================
                    // COMPLETE: Wait for CPU + UART TX ack
                    // ========================================
                    COMPLETE: begin
                        if (packet_ack) begin
                            packet_received <= 1'b0;
                            pixel_count     <= 10'd0;
                            state           <= IDLE;
                        end
                    end

                    default: begin
                        state           <= IDLE;
                        pixel_count     <= 10'd0;
                        packet_received <= 1'b0;
                    end

                endcase

            end

        end

    end

    assign controller_busy =
        (state == RECEIVE_PARAM) ||
        (state == RECEIVE_PIXELS) ||
        (state == FINALIZE_PACKET);

endmodule
