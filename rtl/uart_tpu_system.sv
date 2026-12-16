
`timescale 1ns / 1ps

//============================================================
// Module: uart_tpu_system
//
// Description:
// Complete UART + RV32I CPU + TPU system.
//
// MULTIPLE-IMAGE OPERATION:
//
// 1. PC sends packet header 0xAA.
// 2. PC sends 784 image pixel bytes.
// 3. UART packet controller writes pixels into CPU data RAM.
// 4. CPU is released from reset.
// 5. CPU executes programs/program.mem.
// 6. CPU transfers pixels to the TPU using MMIO.
// 7. TPU performs inference.
// 8. CPU retrieves the prediction and asserts program_done.
// 9. UART transmitter sends the predicted class to the PC.
// 10. System resets the CPU and acknowledges the packet.
// 11. UART packet controller returns to IDLE.
// 12. System waits for the next image.
//
// IMPORTANT:
// - The UART receiver is not reset between images.
// - The UART transmitter is not reset between images.
// - The packet controller is not reset between images.
// - Only the CPU is reset between inference transactions.
// - TPU model memories retain their initialized weights.
//============================================================

module uart_tpu_system #(

    //========================================================
    // UART CONFIGURATION
    //========================================================

    parameter integer CLOCK_FREQ_HZ = 100_000_000,
    parameter integer BAUD_RATE = 921600,

    //========================================================
    // CPU CONFIGURATION
    //========================================================

    parameter integer INSTRUCTION_DEPTH = 1024,
    parameter integer DATA_DEPTH = 1024,

    parameter INSTRUCTION_FILE = "programs/program.mem",
    parameter DATA_FILE = "",

    //========================================================
    // TPU CONFIGURATION
    //========================================================

    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 32,

    //========================================================
    // TPU MODEL MEMORY FILE LOCATIONS
    //========================================================

    parameter HIDDEN_WEIGHTS_FILE =
        "mem_files/dense_layer_test/hidden_weights.mem",

    parameter HIDDEN_BIASES_FILE =
        "mem_files/dense_layer_test/hidden_biases.mem",

    parameter HIDDEN_MULTIPLIERS_FILE =
        "mem_files/dense_layer_test/hidden_multipliers.mem",

    parameter HIDDEN_SHIFTS_FILE =
        "mem_files/dense_layer_test/hidden_shifts.mem",

    parameter INPUT_PIXELS_FILE =
        "mem_files/dense_layer_test/input_pixels.mem",

    parameter OUTPUT_WEIGHTS_FILE =
        "mem_files/output_layer_test/output_weights.mem",

    parameter OUTPUT_BIASES_FILE =
        "mem_files/output_layer_test/output_biases.mem",

    parameter OUTPUT_MULTIPLIERS_FILE =
        "mem_files/output_layer_test/output_multipliers.mem",

    parameter OUTPUT_SHIFTS_FILE =
        "mem_files/output_layer_test/output_shifts.mem"

)(

    //========================================================
    // PHYSICAL FPGA INTERFACE
    //========================================================

    input logic clk,
    input logic reset,

    // Basys 3 USB-UART receive pin.
    input logic uart_rx_pin,

    // Basys 3 USB-UART transmit pin.
    output logic uart_tx_pin,

    //========================================================
    // SYSTEM STATUS
    //========================================================

    // High while receiving an image, running the CPU/TPU,
    // or transmitting the prediction.
    output logic controller_busy,

    // High while the TPU performs inference.
    output logic tpu_busy,

    // One-cycle pulse after the prediction is transmitted.
    output logic packet_done,

    // One-cycle pulse when a UART framing error occurs.
    output logic packet_error,

    // TPU predicted class, from 0 through 31.
    output logic [4:0] predicted_class

);

    //========================================================
    // 1. UART RECEIVER SIGNALS
    //========================================================

    logic [7:0] rx_data;
    logic rx_data_valid;
    logic rx_framing_error;
    logic rx_sync;


    //========================================================
    // 2. UART PACKET CONTROLLER SIGNALS
    //========================================================

    // External write interface connected to CPU data memory.
    logic external_write_enable;
    logic [31:0] external_write_address;
    logic [7:0] external_write_data;

    // High after all 784 pixels have been received and
    // the final memory write has completed.
    logic packet_received;

    // High while the packet controller receives/finalizes
    // an image.
    logic receiver_busy;

    // Acknowledges completion of the previous transaction.
    // This allows the packet controller to return to IDLE.
    logic packet_ack;

    // Packet command metadata (mode & target/LR byte).
    logic [1:0] packet_mode;
    logic [7:0] packet_param;


    //========================================================
    // 3. CPU CONTROL AND DEBUG SIGNALS
    //========================================================

    logic cpu_reset;

    logic [31:0] cpu_pc;
    logic [31:0] cpu_instruction;
    logic [2:0] cpu_state;

    logic cpu_instruction_done;
    logic cpu_illegal_instruction;

    // High when the CPU reaches its final JAL x0, 0.
    logic program_done;


    //========================================================
    // 4. TPU STATUS SIGNALS
    //========================================================

    logic [31:0] tpu_inference_cycles;


    //========================================================
    // 5. UART TRANSMITTER SIGNALS
    //========================================================

    logic [7:0] tx_data;
    logic tx_start;
    logic tx_done;


    //========================================================
    // 6. SYSTEM TRANSACTION CONTROLLER
    //========================================================

    // The system FSM coordinates:
    //
    // 1. Waiting for an image.
    // 2. Waiting for CPU/TPU inference.
    // 3. Transmitting the prediction.
    // 4. Resetting the CPU and rearming the receiver.
    //
    // SYSTEM_REARM acknowledges the previous packet.
    // The FSM then returns to SYSTEM_WAIT_PACKET.

    typedef enum logic [2:0] {

        SYSTEM_WAIT_PACKET = 3'd0,
        SYSTEM_WAIT_CPU    = 3'd1,
        SYSTEM_WAIT_TX     = 3'd2,
        SYSTEM_REARM       = 3'd3

    } system_state_t;

    system_state_t system_state;


    //========================================================
    // 7. CPU RESET GENERATION
    //========================================================

    // The CPU is held in reset:
    //
    // 1. During system reset.
    // 2. While waiting for a complete image.
    // 3. During the rearm phase between images.
    //
    // Once a complete image arrives, packet_received becomes
    // HIGH and the CPU begins executing program.mem.
    //
    // During SYSTEM_REARM, the CPU is reset even before
    // packet_received is cleared by the packet controller.

    assign cpu_reset =
        reset ||
        ~packet_received ||
        (system_state == SYSTEM_REARM);


    //========================================================
    // 8. PACKET ACKNOWLEDGMENT
    //========================================================

    // Assert packet_ack throughout SYSTEM_REARM.
    //
    // The packet controller sees this signal on the next
    // rising clock edge, clears packet_received, and returns
    // to IDLE.
    //
    // The system FSM also returns to SYSTEM_WAIT_PACKET.

    assign packet_ack = (system_state == SYSTEM_REARM);


    //========================================================
    // 9. SYSTEM BUSY GENERATION
    //========================================================

    // The system is busy while:
    //
    // 1. The receiver is receiving/finalizing an image.
    // 2. A complete image is being processed.
    // 3. The prediction is being transmitted.
    // 4. The system is rearming for the next image.

    assign controller_busy =
        receiver_busy ||
        packet_received ||
        (system_state == SYSTEM_REARM);


    //========================================================
    // 10. UART RECEIVER
    //========================================================

    // Receives serial data from the PC.
    //
    // Each successfully received byte produces rx_data_valid.
    // Invalid stop bits produce rx_framing_error.
    //
    // The receiver uses only the global system reset.
    // It is NOT reset between image transactions.

    uart_rx #(

        .CLOCK_FREQ_HZ(CLOCK_FREQ_HZ),
        .BAUD_RATE(BAUD_RATE)

    ) uart_receiver (

        .clk(clk),
        .reset(reset),

        .rx(uart_rx_pin),

        .data_out(rx_data),
        .data_valid(rx_data_valid),
        .framing_error(rx_framing_error),

        .rx_sync(rx_sync)

    );


    //========================================================
    // 11. UART PACKET RECEIVER CONTROLLER
    //========================================================

    // Responsibilities:
    //
    // 1. Wait for packet header 0xAA.
    // 2. Receive exactly 784 pixel bytes.
    // 3. Generate byte addresses 0 through 783.
    // 4. Write pixels into CPU data memory.
    // 5. Assert packet_received after the final write.
    // 6. Wait for packet_ack after prediction transmission.
    // 7. Return to IDLE for the next image.

    uart_tpu_controller packet_controller (

        .clk(clk),
        .reset(reset),

        // UART receiver interface.
        .rx_data(rx_data),
        .rx_data_valid(rx_data_valid),
        .rx_framing_error(rx_framing_error),

        // External CPU data-memory write interface.
        .external_write_enable(external_write_enable),
        .external_write_address(external_write_address),
        .external_write_data(external_write_data),

        // Packet acknowledgment handshake.
        .packet_ack(packet_ack),

        // Packet metadata for CPU firmware.
        .packet_mode(packet_mode),
        .packet_param(packet_param),

        // Packet completion.
        .packet_received(packet_received),

        // Receiver status.
        .controller_busy(receiver_busy),
        .packet_error(packet_error)

    );


    //========================================================
    // 12. RV32I CPU + TPU
    //========================================================

    // The CPU executes the inference program.
    //
    // The CPU's ordinary data memory receives image pixels
    // directly from the UART packet controller.
    //
    // The CPU then:
    //
    // 1. Reads all 784 pixel bytes from ordinary RAM.
    // 2. Writes them into the TPU input buffer using MMIO.
    // 3. Starts TPU inference.
    // 4. Polls the TPU status register.
    // 5. Reads the prediction and inference cycle count.
    // 6. Reaches its final JAL x0, 0 instruction.
    // 7. Asserts program_done.
    //
    // The CPU and TPU are reset between image transactions.
    // The model weight memories remain initialized.

    rv32i_cpu #(

        // CPU memories.
        .INSTRUCTION_DEPTH(INSTRUCTION_DEPTH),
        .DATA_DEPTH(DATA_DEPTH),

        .INSTRUCTION_FILE(INSTRUCTION_FILE),
        .DATA_FILE(DATA_FILE),

        // TPU configuration.
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .ADDR_WIDTH(ADDR_WIDTH),

        // Hidden layer model memories.
        .HIDDEN_WEIGHTS_FILE(HIDDEN_WEIGHTS_FILE),
        .HIDDEN_BIASES_FILE(HIDDEN_BIASES_FILE),
        .HIDDEN_MULTIPLIERS_FILE(HIDDEN_MULTIPLIERS_FILE),
        .HIDDEN_SHIFTS_FILE(HIDDEN_SHIFTS_FILE),

        // Input memory file.
        .INPUT_PIXELS_FILE(INPUT_PIXELS_FILE),

        // Output layer model memories.
        .OUTPUT_WEIGHTS_FILE(OUTPUT_WEIGHTS_FILE),
        .OUTPUT_BIASES_FILE(OUTPUT_BIASES_FILE),
        .OUTPUT_MULTIPLIERS_FILE(OUTPUT_MULTIPLIERS_FILE),
        .OUTPUT_SHIFTS_FILE(OUTPUT_SHIFTS_FILE)

    ) cpu (

        .clk(clk),
        .reset(cpu_reset),

        // UART writes image bytes into ordinary CPU RAM.
        .external_write_enable(external_write_enable),
        .external_write_address(external_write_address),
        .external_write_data(external_write_data),

        // Pass UART packet mode/param and keep TPU state persistent across packets!
        .uart_packet_mode(packet_mode),
        .uart_packet_param(packet_param),
        .tpu_reset_override_enable(1'b1),
        .tpu_reset_override(reset),

        // CPU debug signals.
        .pc(cpu_pc),
        .current_instruction(cpu_instruction),
        .current_state(cpu_state),
        .instruction_done(cpu_instruction_done),
        .illegal_instruction(cpu_illegal_instruction),

        // TPU result and status.
        .predicted_class(predicted_class),
        .tpu_busy(tpu_busy),
        .tpu_inference_cycles(tpu_inference_cycles),

        // CPU program completion.
        .program_done(program_done)

    );


    //========================================================
    // 13. SYSTEM TRANSACTION CONTROLLER
    //========================================================

    // Transaction sequence:
    //
    // WAIT_PACKET:
    //     Wait for all 784 image pixels.
    //
    // WAIT_CPU:
    //     Wait for the CPU to finish TPU inference.
    //
    // WAIT_TX:
    //     Wait for the prediction byte to finish transmitting.
    //
    // REARM:
    //     Reset the CPU and acknowledge the completed packet.
    //
    // Then return to WAIT_PACKET for the next image.

    always_ff @(posedge clk) begin

        if (reset) begin

            system_state <= SYSTEM_WAIT_PACKET;

            tx_data <= 8'h00;
            tx_start <= 1'b0;
            packet_done <= 1'b0;

        end

        else begin

            // Default values.
            // tx_start and packet_done are one-cycle pulses.

            tx_start <= 1'b0;
            packet_done <= 1'b0;


            case (system_state)


                //================================================
                // WAIT FOR THE COMPLETE IMAGE PACKET
                //================================================

                SYSTEM_WAIT_PACKET: begin

                    if (packet_received) begin

                        system_state <= SYSTEM_WAIT_CPU;

                    end

                end


                //================================================
                // WAIT FOR CPU INFERENCE COMPLETION
                //================================================

                SYSTEM_WAIT_CPU: begin

                    if (program_done) begin

                        // The prediction is a 5-bit value.
                        // The upper three bits are always zero.

                        tx_data <= {3'b000, predicted_class};

                        // Request one UART transmission.
                        tx_start <= 1'b1;

                        system_state <= SYSTEM_WAIT_TX;

                    end

                end


                //================================================
                // WAIT FOR UART TRANSMISSION TO COMPLETE
                //================================================

                SYSTEM_WAIT_TX: begin

                    if (tx_done) begin

                        // Report successful transmission.
                        packet_done <= 1'b1;

                        // Begin the CPU reset and packet rearm.
                        system_state <= SYSTEM_REARM;

                    end

                end


                //================================================
                // RESET CPU AND REARM PACKET RECEIVER
                //================================================

                SYSTEM_REARM: begin

                    // packet_ack is HIGH during this state.
                    //
                    // The packet controller clears
                    // packet_received on this clock edge.
                    //
                    // cpu_reset is also HIGH during this state.
                    //
                    // After this transition, the CPU remains
                    // reset because packet_received is LOW.

                    system_state <= SYSTEM_WAIT_PACKET;

                end


                //================================================
                // DEFAULT STATE RECOVERY
                //================================================

                default: begin

                    system_state <= SYSTEM_WAIT_PACKET;

                end

            endcase

        end

    end


    //========================================================
    // 14. UART TRANSMITTER
    //========================================================

    // Sends the predicted class back to the PC.
    //
    // The transmitter starts when tx_start is asserted.
    //
    // tx_done indicates that the complete UART byte has
    // finished transmitting.
    //
    // The transmitter uses only the global system reset.
    // It is NOT reset between image transactions.

    uart_tx #(

        .CLOCK_FREQ_HZ(CLOCK_FREQ_HZ),
        .BAUD_RATE(BAUD_RATE)

    ) uart_transmitter (

        .clk(clk),
        .reset(reset),

        .data_in(tx_data),
        .tx_start(tx_start),

        .tx(uart_tx_pin),

        .tx_busy(),
        .tx_done(tx_done)

    );


    //============================================================
    // 15. ILA DEBUG
    //
    // Purpose:
    // Monitor CPU instruction fetching, execution state,
    // program completion, and illegal instruction detection.
    //============================================================

    //ila_tpu_debug ila_debug (

        //.clk(clk),

        //// Probe 0: CPU program counter (32 bits).
        //.probe0(cpu_pc),

        //// Probe 1: Current instruction (32 bits).
        //.probe1(cpu_instruction),

        //// Probe 2: CPU control unit state (3 bits).
        //.probe2(cpu_state),

        //// Probe 3: CPU program completion (1 bit).
        //.probe3(program_done),

        //// Probe 4: Illegal instruction detection (1 bit).
        //.probe4(cpu_illegal_instruction)

    //);


endmodule
