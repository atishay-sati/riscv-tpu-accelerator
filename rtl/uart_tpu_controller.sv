
`timescale 1ns / 1ps

module uart_tpu_controller (

    // ========================================================
    // CLOCK AND RESET
    // ========================================================

    input logic clk,
    input logic reset,

    // ========================================================
    // UART RECEIVER INTERFACE
    // ========================================================

    input logic [7:0] rx_data,
    input logic rx_data_valid,
    input logic rx_framing_error,

    // ========================================================
    // CPU DATA MEMORY EXTERNAL WRITE INTERFACE
    // ========================================================

    output logic external_write_enable,
    output logic [31:0] external_write_address,
    output logic [7:0] external_write_data,

    // ========================================================
    // PACKET HANDSHAKE
    // ========================================================

    // Asserted after the system has transmitted the prediction.
    // Allows the controller to accept another image packet.
    input logic packet_ack,

    // ========================================================
    // PACKET STATUS
    // ========================================================

    output logic packet_received,
    output logic controller_busy,
    output logic packet_error

);

    // ========================================================
    // PACKET CONFIGURATION
    // ========================================================

    localparam logic [7:0] PACKET_HEADER = 8'hAA;
    localparam integer IMAGE_SIZE = 784;

    // ========================================================
    // CONTROLLER STATES
    // ========================================================

    typedef enum logic [1:0] {
        IDLE,
        RECEIVE_PIXELS,
        FINALIZE_PACKET,
        COMPLETE
    } state_t;

    state_t state;

    // ========================================================
    // PIXEL COUNTER
    // ========================================================

    // Counts pixel addresses from 0 through 783.
    logic [9:0] pixel_count;

    // ========================================================
    // CONTROLLER FSM
    // ========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            // Reset the FSM.
            state <= IDLE;

            // Reset the pixel counter.
            pixel_count <= 10'd0;

            // Disable external memory writes.
            external_write_enable <= 1'b0;
            external_write_address <= 32'd0;
            external_write_data <= 8'd0;

            // Clear packet status.
            packet_received <= 1'b0;
            packet_error <= 1'b0;

        end

        else begin

            // ------------------------------------------------
            // DEFAULT OUTPUT VALUES
            // ------------------------------------------------

            // External writes are one-cycle pulses.
            external_write_enable <= 1'b0;

            // Packet errors are one-cycle pulses.
            packet_error <= 1'b0;

            // ------------------------------------------------
            // UART FRAMING ERROR HANDLING
            // ------------------------------------------------

            if (rx_framing_error) begin

                packet_error <= 1'b1;

                // Abandon an incomplete packet.
                if (state == RECEIVE_PIXELS) begin

                    state <= IDLE;
                    pixel_count <= 10'd0;

                end

            end

            else begin

                case (state)

                    // ========================================
                    // IDLE: WAIT FOR HEADER
                    // ========================================

                    IDLE: begin

                        pixel_count <= 10'd0;

                        if (rx_data_valid &&
                            (rx_data == PACKET_HEADER)) begin

                            state <= RECEIVE_PIXELS;

                        end

                    end


                    // ========================================
                    // RECEIVE_PIXELS: RECEIVE 784 BYTES
                    // ========================================

                    RECEIVE_PIXELS: begin

                        if (rx_data_valid) begin

                            // Write the received pixel into CPU RAM.
                            external_write_enable <= 1'b1;

                            // Pixel addresses are byte addresses.
                            external_write_address <=
                                {22'd0, pixel_count};

                            external_write_data <= rx_data;

                            // Check for the final pixel.
                            if (pixel_count == IMAGE_SIZE - 1) begin

                                // Allow the final registered write
                                // to reach data_memory before
                                // releasing the CPU from reset.
                                state <= FINALIZE_PACKET;

                            end

                            else begin

                                pixel_count <= pixel_count + 1'b1;

                            end

                        end

                    end


                    // ========================================
                    // FINALIZE_PACKET
                    // ========================================

                    FINALIZE_PACKET: begin

                        // The final external write is sampled by
                        // data_memory on this clock edge.

                        packet_received <= 1'b1;

                        state <= COMPLETE;

                    end


                    // ========================================
                    // COMPLETE: WAIT FOR SYSTEM ACKNOWLEDGMENT
                    // ========================================

                    COMPLETE: begin

                        // Keep packet_received HIGH while the CPU
                        // processes the image and the UART sends
                        // the prediction.

                        if (packet_ack) begin

                            // The previous transaction is finished.
                            packet_received <= 1'b0;

                            // Prepare to receive another image.
                            pixel_count <= 10'd0;

                            state <= IDLE;

                        end

                    end


                    // ========================================
                    // DEFAULT STATE RECOVERY
                    // ========================================

                    default: begin

                        state <= IDLE;
                        pixel_count <= 10'd0;
                        packet_received <= 1'b0;

                    end

                endcase

            end

        end

    end

    // ========================================================
    // STATUS OUTPUTS
    // ========================================================

    // Busy while receiving or finalizing the image.
    // COMPLETE is not considered receiver-busy because the
    // controller is waiting for the CPU and UART transaction.
    assign controller_busy =
        (state == RECEIVE_PIXELS) ||
        (state == FINALIZE_PACKET);

endmodule
