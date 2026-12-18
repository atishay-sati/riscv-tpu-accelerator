`timescale 1ns / 1ps

// ============================================================
// Module: uart_tpu_controller
//
// CNN- & MLP-Compatible High-Speed UART Tensor DMA Controller
// with Hardware 8-Byte Bitmask Decompression & Ping-Pong Slot
// Base Addressing.
//
// Supported UART Packet Formats (parameterized PAYLOAD_BYTES,
// default 784 = 28x28x1; supports any multiple of 8 such as
// 1024 = 32x32x1 or 3072 = 32x32x3 RGB CNN inputs):
//
//   1. 0xAA + PAYLOAD_BYTES raw bytes:
//        Predict (Dense) -> packet_mode = 3'd0
//
//   2. 0xAD + (PAYLOAD_BYTES/8) bitmask blocks:
//        Predict (8-Byte Bitmask Sparse) -> packet_mode = 3'd0
//        Each 8-element block begins with 1 bitmask byte:
//          bit k == 0 -> hardware writes 8'h00 in 1 clock (10 ns)
//          bit k == 1 -> hardware writes next UART non-zero byte
//
//   3. 0xBB + param_byte + PAYLOAD_BYTES raw bytes:
//        Interactive Train + Re-Infer -> packet_mode = 3'd1
//          param_byte[4:0] = target_class (0..31)
//          param_byte[7:5] = lr_preset    (0..7)
//
//   4. 0xAB + param_byte + PAYLOAD_BYTES raw bytes:
//        Fast Bulk Train (Dense, Single-Forward) -> packet_mode = 3'd3
//
//   5. 0xBD + param_byte + (PAYLOAD_BYTES/8) bitmask blocks:
//        Fast Bulk Train (8-Byte Bitmask Sparse, Single-Forward)
//          -> packet_mode = 3'd3
//
//   6. 0xCC (1-byte command):
//        Hardware Blank-Slate Randomize -> packet_mode = 3'd2
// ============================================================
module uart_tpu_controller #(
    parameter integer PAYLOAD_BYTES = 784
)(
    input  logic        clk,
    input  logic        reset,

    // UART receiver interface
    input  logic [7:0]  rx_data,
    input  logic        rx_data_valid,
    input  logic        rx_framing_error,

    // Ping-pong ring-buffer slot base address (default 0)
    input  logic [31:0] slot_base_address = 32'd0,

    // CPU data memory external write interface
    output logic        external_write_enable,
    output logic [31:0] external_write_address,
    output logic [7:0]  external_write_data,

    // Packet handshake (asserted when slot descriptor FIFO has space)
    input  logic        packet_ack,

    // Packet metadata exposed to descriptor FIFO / CPU MMIO
    output logic [2:0]  packet_mode,
    output logic [7:0]  packet_param,

    // Packet status
    output logic        packet_received,
    output logic        controller_busy,
    output logic        packet_error
);

    // ========================================================
    // PACKET HEADERS & CONSTANTS
    // ========================================================

    localparam logic [7:0] HEADER_PREDICT_RAW       = 8'hAA;
    localparam logic [7:0] HEADER_PREDICT_SPARSE    = 8'hAD;
    localparam logic [7:0] HEADER_TRAIN_RAW         = 8'hBB;
    localparam logic [7:0] HEADER_FAST_TRAIN_RAW    = 8'hAB;
    localparam logic [7:0] HEADER_FAST_TRAIN_SPARSE = 8'hBD;
    localparam logic [7:0] HEADER_RAND_INIT         = 8'hCC;

    typedef enum logic [2:0] {
        IDLE             = 3'd0,
        RECEIVE_PARAM    = 3'd1,
        RECEIVE_PIXELS   = 3'd2,
        SPARSE_WAIT_MASK = 3'd3,
        SPARSE_STEP_BIT  = 3'd4,
        FINALIZE_PACKET  = 3'd5,
        COMPLETE         = 3'd6
    } state_t;

    state_t state;

    // 16-bit byte counter supports CNN feature maps up to 65,535 bytes
    logic [15:0] pixel_count;
    logic        is_sparse_pkt;
    logic [31:0] active_base_reg;

    // 8-Byte Bitmask Decompressor registers + 1-byte skid latch
    logic [7:0]  sparse_mask_reg;
    logic [2:0]  sparse_bit_idx;
    logic        rx_skid_valid;
    logic [7:0]  rx_skid_data;

    always_ff @(posedge clk) begin
        if (reset) begin
            state                  <= IDLE;
            pixel_count            <= 16'd0;
            is_sparse_pkt          <= 1'b0;
            active_base_reg        <= 32'd0;
            sparse_mask_reg        <= 8'd0;
            sparse_bit_idx         <= 3'd0;
            rx_skid_valid          <= 1'b0;
            rx_skid_data           <= 8'd0;

            external_write_enable  <= 1'b0;
            external_write_address <= 32'd0;
            external_write_data    <= 8'd0;
            packet_mode            <= 3'd0;
            packet_param           <= 8'd0;
            packet_received        <= 1'b0;
            packet_error           <= 1'b0;
        end else begin

            external_write_enable <= 1'b0;
            packet_error          <= 1'b0;

            if (rx_framing_error) begin
                packet_error <= 1'b1;

                if (state == RECEIVE_PARAM    ||
                    state == RECEIVE_PIXELS   ||
                    state == SPARSE_WAIT_MASK ||
                    state == SPARSE_STEP_BIT) begin
                    state         <= IDLE;
                    pixel_count   <= 16'd0;
                    rx_skid_valid <= 1'b0;
                end
            end else begin

                case (state)

                    // ========================================
                    // IDLE: Wait for dense, sparse, or init header
                    // ========================================
                    IDLE: begin
                        pixel_count   <= 16'd0;
                        rx_skid_valid <= 1'b0;

                        if (rx_data_valid) begin
                            active_base_reg <= slot_base_address;

                            case (rx_data)
                                HEADER_PREDICT_RAW: begin
                                    packet_mode   <= 3'd0;
                                    packet_param  <= 8'd0;
                                    is_sparse_pkt <= 1'b0;
                                    state         <= RECEIVE_PIXELS;
                                end

                                HEADER_PREDICT_SPARSE: begin
                                    packet_mode   <= 3'd0;
                                    packet_param  <= 8'd0;
                                    is_sparse_pkt <= 1'b1;
                                    state         <= SPARSE_WAIT_MASK;
                                end

                                HEADER_TRAIN_RAW: begin
                                    packet_mode   <= 3'd1;
                                    is_sparse_pkt <= 1'b0;
                                    state         <= RECEIVE_PARAM;
                                end

                                HEADER_FAST_TRAIN_RAW: begin
                                    packet_mode   <= 3'd3;
                                    is_sparse_pkt <= 1'b0;
                                    state         <= RECEIVE_PARAM;
                                end

                                HEADER_FAST_TRAIN_SPARSE: begin
                                    packet_mode   <= 3'd3;
                                    is_sparse_pkt <= 1'b1;
                                    state         <= RECEIVE_PARAM;
                                end

                                HEADER_RAND_INIT: begin
                                    packet_mode   <= 3'd2;
                                    packet_param  <= 8'd0;
                                    is_sparse_pkt <= 1'b0;
                                    state         <= FINALIZE_PACKET;
                                end

                                default: begin
                                    // Ignore stray non-header bytes
                                end
                            endcase
                        end
                    end

                    // ========================================
                    // RECEIVE_PARAM: Capture target/LR byte
                    // ========================================
                    RECEIVE_PARAM: begin
                        if (rx_data_valid) begin
                            packet_param <= rx_data;
                            pixel_count  <= 16'd0;
                            state        <= is_sparse_pkt ? SPARSE_WAIT_MASK
                                                          : RECEIVE_PIXELS;
                        end
                    end

                    // ========================================
                    // RECEIVE_PIXELS: Raw dense tensor stream
                    // ========================================
                    RECEIVE_PIXELS: begin
                        if (rx_data_valid) begin
                            external_write_enable  <= 1'b1;
                            external_write_address <= active_base_reg + {16'd0, pixel_count};
                            external_write_data    <= rx_data;

                            if (pixel_count == PAYLOAD_BYTES - 1) begin
                                state <= FINALIZE_PACKET;
                            end else begin
                                pixel_count <= pixel_count + 16'd1;
                            end
                        end
                    end

                    // ========================================
                    // SPARSE_WAIT_MASK: Latch 8-element bitmask
                    // ========================================
                    SPARSE_WAIT_MASK: begin
                        if (rx_skid_valid || rx_data_valid) begin
                            sparse_mask_reg <= rx_skid_valid ? rx_skid_data : rx_data;
                            sparse_bit_idx  <= 3'd0;

                            if (rx_skid_valid && rx_data_valid) begin
                                rx_skid_valid <= 1'b1;
                                rx_skid_data  <= rx_data;
                            end else begin
                                rx_skid_valid <= 1'b0;
                            end

                            state <= SPARSE_STEP_BIT;
                        end
                    end

                    // ========================================
                    // SPARSE_STEP_BIT: Write 0 in 1 clk or wait
                    //                  for non-zero byte
                    // ========================================
                    SPARSE_STEP_BIT: begin
                        if (sparse_mask_reg[0] == 1'b0) begin
                            // Capture any concurrent incoming UART byte into skid latch
                            if (rx_data_valid) begin
                                rx_skid_valid <= 1'b1;
                                rx_skid_data  <= rx_data;
                            end

                            // Write zero immediately in 1 clock cycle (10 ns)!
                            external_write_enable  <= 1'b1;
                            external_write_address <= active_base_reg + {16'd0, pixel_count};
                            external_write_data    <= 8'h00;

                            if (pixel_count == PAYLOAD_BYTES - 1) begin
                                state <= FINALIZE_PACKET;
                            end else begin
                                pixel_count <= pixel_count + 16'd1;
                                if (sparse_bit_idx == 3'd7) begin
                                    state <= SPARSE_WAIT_MASK;
                                end else begin
                                    sparse_bit_idx  <= sparse_bit_idx + 3'd1;
                                    sparse_mask_reg <= {1'b0, sparse_mask_reg[7:1]};
                                end
                            end
                        end else begin
                            // Non-zero element: consume skid byte or live rx_data_valid
                            if (rx_skid_valid || rx_data_valid) begin
                                external_write_enable  <= 1'b1;
                                external_write_address <= active_base_reg + {16'd0, pixel_count};
                                external_write_data    <= rx_skid_valid ? rx_skid_data : rx_data;

                                if (rx_skid_valid && rx_data_valid) begin
                                    rx_skid_valid <= 1'b1;
                                    rx_skid_data  <= rx_data;
                                end else begin
                                    rx_skid_valid <= 1'b0;
                                end

                                if (pixel_count == PAYLOAD_BYTES - 1) begin
                                    state <= FINALIZE_PACKET;
                                end else begin
                                    pixel_count <= pixel_count + 16'd1;
                                    if (sparse_bit_idx == 3'd7) begin
                                        state <= SPARSE_WAIT_MASK;
                                    end else begin
                                        sparse_bit_idx  <= sparse_bit_idx + 3'd1;
                                        sparse_mask_reg <= {1'b0, sparse_mask_reg[7:1]};
                                    end
                                end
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
                    // COMPLETE: Push to descriptor FIFO & rearm
                    // ========================================
                    COMPLETE: begin
                        if (packet_ack) begin
                            packet_received <= 1'b0;
                            pixel_count     <= 16'd0;
                            state           <= IDLE;
                        end
                    end

                    default: begin
                        state           <= IDLE;
                        pixel_count     <= 16'd0;
                        packet_received <= 1'b0;
                    end

                endcase

            end

        end
    end

    assign controller_busy =
        (state == RECEIVE_PARAM)    ||
        (state == RECEIVE_PIXELS)   ||
        (state == SPARSE_WAIT_MASK) ||
        (state == SPARSE_STEP_BIT)  ||
        (state == FINALIZE_PACKET);

endmodule
