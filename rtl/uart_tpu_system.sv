`timescale 1ns / 1ps

//============================================================
// Module: uart_tpu_system
//
// High-Speed Pipelined UART + RV32I CPU + INT8 TPU System
// with:
//   - 2,000,000 Baud UART default (exact 50 clks/bit @ 100 MHz,
//     0.00% baud error; overridden by existing 921.6k testbenches).
//   - 8-Slot Ping-Pong Input Ring Buffer in CPU Data RAM
//     (DATA_DEPTH = 2048 -> +1 BRAM tile total: 42/50 = 84%, 0 DSPs)
//     so incoming UART packets (raw dense or 8-byte bitmask sparse)
//     stream into free slots concurrently while the CPU + TPU
//     execute forward/backward passes on the active slot.
//   - Auto-reset to Slot 0 (0x0000) when idle so sequential
//     legacy testbenches (tb_uart_tpu_system.sv) behave identically.
//============================================================

module uart_tpu_system #(

    //========================================================
    // UART & PAYLOAD CONFIGURATION
    //========================================================

    parameter integer CLOCK_FREQ_HZ = 144_000_000,
    parameter integer BAUD_RATE     = 3_000_000,
    parameter integer PAYLOAD_BYTES = 784,
    parameter bit     USE_MMCM      = 1'b1,

    //========================================================
    // CPU CONFIGURATION (DATA_DEPTH=2048 -> 8 KiB, 8 slots)
    //========================================================

    parameter integer INSTRUCTION_DEPTH = 1024,
    parameter integer DATA_DEPTH        = 2048,

    parameter INSTRUCTION_FILE = "programs/program.mem",
    parameter DATA_FILE        = "",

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
    input  logic       clk,
    input  logic       reset,

    input  logic       uart_rx_pin,
    output logic       uart_tx_pin,

    output logic       controller_busy,
    output logic       tpu_busy,
    output logic       packet_done,
    output logic       packet_error,
    output logic [4:0] predicted_class
);

    //========================================================
    // 0. 144 MHz SINGLE-CLOCK DOMAIN (MMCME2_BASE + BUFG)
    //    Input  : clk (W5, 100.000 MHz, CLKIN1_PERIOD = 10.0)
    //    VCO    : 100 / 5 * 36.0 = 720.000 MHz
    //    Output : 720 / 5.0      = 144.000 MHz (sys_clk)
    //    Set USE_MMCM = 0 in simulation to bypass UNISIM.
    //========================================================

    localparam integer EFFECTIVE_CLOCK_FREQ_HZ = USE_MMCM ? 144_000_000 : CLOCK_FREQ_HZ;

    logic sys_clk;
    logic sys_reset;

    generate
        if (USE_MMCM) begin : gen_mmcm
            logic clkfb_unbuf;
            logic clkfb_buf;
            logic sys_clk_unbuf;
            logic mmcm_locked;

            MMCME2_BASE #(
                .BANDWIDTH          ("OPTIMIZED"),
                .CLKFBOUT_MULT_F    (36.0),
                .CLKFBOUT_PHASE     (0.0),
                .CLKIN1_PERIOD      (10.0),
                .CLKOUT0_DIVIDE_F   (5.0),
                .CLKOUT0_DUTY_CYCLE (0.5),
                .CLKOUT0_PHASE      (0.0),
                .DIVCLK_DIVIDE      (5),
                .REF_JITTER1        (0.010),
                .STARTUP_WAIT       ("FALSE")
            ) mmcm_inst (
                .CLKIN1   (clk),
                .CLKFBIN  (clkfb_buf),
                .CLKFBOUT (clkfb_unbuf),
                .CLKFBOUTB(),
                .CLKOUT0  (sys_clk_unbuf),
                .CLKOUT0B (),
                .CLKOUT1  (),
                .CLKOUT1B (),
                .CLKOUT2  (),
                .CLKOUT2B (),
                .CLKOUT3  (),
                .CLKOUT3B (),
                .CLKOUT4  (),
                .CLKOUT5  (),
                .CLKOUT6  (),
                .LOCKED   (mmcm_locked),
                .PWRDWN   (1'b0),
                .RST      (reset)
            );

            BUFG bufg_clkfb (
                .I (clkfb_unbuf),
                .O (clkfb_buf)
            );

            BUFG bufg_sys_clk (
                .I (sys_clk_unbuf),
                .O (sys_clk)
            );

            // 2-FF reset synchronizer: hold sys_reset asserted until
            // external reset is deasserted AND mmcm_locked == 1.
            wire async_rst = reset || !mmcm_locked;

            (* ASYNC_REG = "TRUE" *) logic rst_sync_ff1;
            (* ASYNC_REG = "TRUE" *) logic rst_sync_ff2;

            // Balanced 3-stage post-ASYNC_REG reset pipeline with tighter leaf fanout:
            //   rst_sync_ff2 (ASYNC_REG) -> rst_sync_s1 (1 FF local to MMCM)
            //   -> rst_sync_s2 (max_fanout=8) -> rst_sync_ff3 (max_fanout=32) -> sys_reset
            (* dont_touch = "true" *) logic rst_sync_s1;
            (* max_fanout = 4, keep = "true" *) logic rst_sync_s2;
            (* max_fanout = 24 *) logic rst_sync_ff3;

            always_ff @(posedge sys_clk or posedge async_rst) begin
                if (async_rst) begin
                    rst_sync_ff1 <= 1'b1;
                    rst_sync_ff2 <= 1'b1;
                end else begin
                    rst_sync_ff1 <= 1'b0;
                    rst_sync_ff2 <= rst_sync_ff1;
                end
            end

            always_ff @(posedge sys_clk) begin
                rst_sync_s1  <= rst_sync_ff2;
                rst_sync_s2  <= rst_sync_s1;
                rst_sync_ff3 <= rst_sync_s2;
            end

            assign sys_reset = rst_sync_ff3;
        end else begin : gen_no_mmcm
            assign sys_clk   = clk;
            assign sys_reset = reset;
        end
    endgenerate


    //========================================================
    // 1. PING-PONG SLOT CONFIGURATION
    //    Slots 0..3 : 0x0000, 0x0320, 0x0640, 0x0960
    //    Stack Zone : 0x0C80 .. 0x0FFF (896 B untouched!)
    //    Slots 4..7 : 0x1000, 0x1320, 0x1640, 0x1960 (when DATA_DEPTH >= 2048)
    //========================================================

    localparam integer NUM_SLOTS = (DATA_DEPTH >= 2048) ? 8 : 4;

    function automatic logic [15:0] slot_base_for_index(input logic [2:0] idx);
        case (idx)
            3'd0: slot_base_for_index = 16'h0000;
            3'd1: slot_base_for_index = 16'h0320;
            3'd2: slot_base_for_index = 16'h0640;
            3'd3: slot_base_for_index = 16'h0960;
            3'd4: slot_base_for_index = 16'h1000;
            3'd5: slot_base_for_index = 16'h1320;
            3'd6: slot_base_for_index = 16'h1640;
            3'd7: slot_base_for_index = 16'h1960;
        endcase
    endfunction


    //========================================================
    // 2. UART RECEIVER & PACKET CONTROLLER SIGNALS
    //========================================================

    logic [7:0]  rx_data;
    logic        rx_data_valid;
    logic        rx_framing_error;
    logic        rx_sync;

    logic        external_write_enable;
    logic [31:0] external_write_address;
    logic [7:0]  external_write_data;

    logic        rx_packet_ready;
    logic        rx_packet_ack;
    logic        receiver_busy;

    logic [2:0]  rx_packet_mode;
    logic [7:0]  rx_packet_param;
    logic [15:0] rx_slot_base;

    // Preserved internal signal name for tb_uart_tpu_system.sv:
    // high whenever >= 1 complete packet is queued or executing.
    logic        packet_received;


    //========================================================
    // 3. PING-PONG DESCRIPTOR FIFO (DISTRIBUTED FFs, 0 BRAM)
    //========================================================

    logic [2:0]  fifo_mode  [0:7];
    logic [7:0]  fifo_param [0:7];
    logic [15:0] fifo_base  [0:7];

    logic [2:0]  wr_ptr;
    logic [2:0]  rd_ptr;
    logic [3:0]  fifo_count;

    logic        fifo_push;
    logic        fifo_pop;

    // Latched metadata for the packet currently executing on the CPU
    logic [2:0]  active_packet_mode;
    logic [7:0]  active_packet_param;
    logic [15:0] active_slot_base;


    //========================================================
    // 4. CPU, TPU & UART TX SIGNALS
    //========================================================

    logic        cpu_reset;
    logic [31:0] cpu_pc;
    logic [31:0] cpu_instruction;
    logic [2:0]  cpu_state;
    logic        cpu_instruction_done;
    logic        cpu_illegal_instruction;
    logic        program_done;
    logic [31:0] tpu_inference_cycles;

    logic [7:0]  tx_data;
    logic        tx_start;
    logic        tx_done;

    typedef enum logic [2:0] {
        SYSTEM_WAIT_PACKET = 3'd0,
        SYSTEM_WAIT_CPU    = 3'd1,
        SYSTEM_WAIT_TX     = 3'd2,
        SYSTEM_REARM       = 3'd3
    } system_state_t;

    system_state_t system_state;


    //========================================================
    // 5. HANDSHAKE, CPU RESET & BUSY GENERATION
    //========================================================

    assign rx_slot_base    = slot_base_for_index(wr_ptr);
    assign rx_packet_ack   = (fifo_count < NUM_SLOTS[3:0]);
    assign fifo_push       = rx_packet_ready && rx_packet_ack;
    assign fifo_pop        = (system_state == SYSTEM_REARM) && (fifo_count > 4'd0);
    assign packet_received = (fifo_count > 4'd0);

    // Hold CPU in reset until SYSTEM_WAIT_CPU has latched the active slot
    assign cpu_reset =
        sys_reset ||
        ~packet_received ||
        (system_state == SYSTEM_WAIT_PACKET) ||
        (system_state == SYSTEM_REARM);

    assign controller_busy =
        receiver_busy ||
        packet_received ||
        (system_state != SYSTEM_WAIT_PACKET);


    //========================================================
    // 6. PING-PONG DESCRIPTOR FIFO MANAGEMENT
    //========================================================

    integer s;

    always_ff @(posedge sys_clk) begin
        if (sys_reset) begin
            wr_ptr     <= 3'd0;
            rd_ptr     <= 3'd0;
            fifo_count <= 4'd0;
            for (s = 0; s < 8; s = s + 1) begin
                fifo_mode[s]  <= 3'd0;
                fifo_param[s] <= 8'd0;
                fifo_base[s]  <= 16'h0000;
            end
        end else begin
            // When completely idle between bursts, park at Slot 0 (0x0000)
            if ((fifo_count == 4'd0) &&
                (system_state == SYSTEM_WAIT_PACKET) &&
                !receiver_busy &&
                !rx_packet_ready &&
                !rx_data_valid) begin
                wr_ptr <= 3'd0;
                rd_ptr <= 3'd0;
            end else begin
                if (fifo_push) begin
                    fifo_mode[wr_ptr]  <= rx_packet_mode;
                    fifo_param[wr_ptr] <= rx_packet_param;
                    fifo_base[wr_ptr]  <= rx_slot_base;
                    if (NUM_SLOTS == 8)
                        wr_ptr <= wr_ptr + 3'd1;
                    else
                        wr_ptr <= {1'b0, wr_ptr[1:0] + 2'd1};
                end

                if (fifo_pop) begin
                    if (NUM_SLOTS == 8)
                        rd_ptr <= rd_ptr + 3'd1;
                    else
                        rd_ptr <= {1'b0, rd_ptr[1:0] + 2'd1};
                end

                case ({fifo_push, fifo_pop})
                    2'b10:   fifo_count <= fifo_count + 4'd1;
                    2'b01:   fifo_count <= fifo_count - 4'd1;
                    default: fifo_count <= fifo_count;
                endcase
            end
        end
    end


    //========================================================
    // 7. UART RECEIVER
    //========================================================

    uart_rx #(
        .CLOCK_FREQ_HZ(EFFECTIVE_CLOCK_FREQ_HZ),
        .BAUD_RATE    (BAUD_RATE)
    ) uart_receiver (
        .clk          (sys_clk),
        .reset        (sys_reset),
        .rx           (uart_rx_pin),
        .data_out     (rx_data),
        .data_valid   (rx_data_valid),
        .framing_error(rx_framing_error),
        .rx_sync      (rx_sync)
    );


    //========================================================
    // 8. UART PACKET & BITMASK DECOMPRESSION CONTROLLER
    //========================================================

    uart_tpu_controller #(
        .PAYLOAD_BYTES(PAYLOAD_BYTES)
    ) packet_controller (
        .clk                   (sys_clk),
        .reset                 (sys_reset),
        .rx_data               (rx_data),
        .rx_data_valid         (rx_data_valid),
        .rx_framing_error      (rx_framing_error),
        .slot_base_address     ({16'h0000, rx_slot_base}),
        .external_write_enable (external_write_enable),
        .external_write_address(external_write_address),
        .external_write_data   (external_write_data),
        .packet_ack            (rx_packet_ack),
        .packet_mode           (rx_packet_mode),
        .packet_param          (rx_packet_param),
        .packet_received       (rx_packet_ready),
        .controller_busy       (receiver_busy),
        .packet_error          (packet_error)
    );


    //========================================================
    // 9. RV32I CPU + TPU ACCELERATOR
    //========================================================

    rv32i_cpu #(
        .INSTRUCTION_DEPTH      (INSTRUCTION_DEPTH),
        .DATA_DEPTH             (DATA_DEPTH),
        .INSTRUCTION_FILE       (INSTRUCTION_FILE),
        .DATA_FILE              (DATA_FILE),
        .DATA_WIDTH             (DATA_WIDTH),
        .ACC_WIDTH              (ACC_WIDTH),
        .ADDR_WIDTH             (ADDR_WIDTH),
        .HIDDEN_WEIGHTS_FILE    (HIDDEN_WEIGHTS_FILE),
        .HIDDEN_BIASES_FILE     (HIDDEN_BIASES_FILE),
        .HIDDEN_MULTIPLIERS_FILE(HIDDEN_MULTIPLIERS_FILE),
        .HIDDEN_SHIFTS_FILE     (HIDDEN_SHIFTS_FILE),
        .INPUT_PIXELS_FILE      (INPUT_PIXELS_FILE),
        .OUTPUT_WEIGHTS_FILE    (OUTPUT_WEIGHTS_FILE),
        .OUTPUT_BIASES_FILE     (OUTPUT_BIASES_FILE),
        .OUTPUT_MULTIPLIERS_FILE(OUTPUT_MULTIPLIERS_FILE),
        .OUTPUT_SHIFTS_FILE     (OUTPUT_SHIFTS_FILE)
    ) cpu (
        .clk                      (sys_clk),
        .reset                    (cpu_reset),
        .external_write_enable    (external_write_enable),
        .external_write_address   (external_write_address),
        .external_write_data      (external_write_data),
        .uart_packet_mode         (active_packet_mode),
        .uart_packet_param        (active_packet_param),
        .uart_slot_base           (active_slot_base),
        .tpu_reset_override_enable(1'b1),
        .tpu_reset_override       (sys_reset),
        .pc                       (cpu_pc),
        .current_instruction      (cpu_instruction),
        .current_state            (cpu_state),
        .instruction_done         (cpu_instruction_done),
        .illegal_instruction      (cpu_illegal_instruction),
        .predicted_class          (predicted_class),
        .tpu_busy                 (tpu_busy),
        .tpu_inference_cycles     (tpu_inference_cycles),
        .program_done             (program_done)
    );


    //========================================================
    // 10. CONSUMER TRANSACTION CONTROLLER
    //========================================================

    always_ff @(posedge sys_clk) begin
        if (sys_reset) begin
            system_state        <= SYSTEM_WAIT_PACKET;
            active_packet_mode  <= 3'd0;
            active_packet_param <= 8'd0;
            active_slot_base    <= 16'h0000;
            tx_data             <= 8'h00;
            tx_start            <= 1'b0;
            packet_done         <= 1'b0;
        end else begin
            tx_start    <= 1'b0;
            packet_done <= 1'b0;

            case (system_state)

                SYSTEM_WAIT_PACKET: begin
                    if (fifo_count > 4'd0) begin
                        active_packet_mode  <= fifo_mode[rd_ptr];
                        active_packet_param <= fifo_param[rd_ptr];
                        active_slot_base    <= fifo_base[rd_ptr];
                        system_state        <= SYSTEM_WAIT_CPU;
                    end
                end

                SYSTEM_WAIT_CPU: begin
                    if (program_done) begin
                        tx_data      <= {3'b000, predicted_class};
                        tx_start     <= 1'b1;
                        system_state <= SYSTEM_WAIT_TX;
                    end
                end

                SYSTEM_WAIT_TX: begin
                    if (tx_done) begin
                        packet_done  <= 1'b1;
                        system_state <= SYSTEM_REARM;
                    end
                end

                SYSTEM_REARM: begin
                    // fifo_pop pulses here; next queued slot starts immediately!
                    system_state <= SYSTEM_WAIT_PACKET;
                end

                default: begin
                    system_state <= SYSTEM_WAIT_PACKET;
                end

            endcase
        end
    end


    //========================================================
    // 11. UART TRANSMITTER
    //========================================================

    uart_tx #(
        .CLOCK_FREQ_HZ(EFFECTIVE_CLOCK_FREQ_HZ),
        .BAUD_RATE    (BAUD_RATE)
    ) uart_transmitter (
        .clk     (sys_clk),
        .reset   (sys_reset),
        .data_in (tx_data),
        .tx_start(tx_start),
        .tx      (uart_tx_pin),
        .tx_busy (),
        .tx_done (tx_done)
    );

endmodule
