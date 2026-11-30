
`timescale 1ns / 1ps

//============================================================
// Testbench: tb_uart_tpu_system
//
// Description:
// Tests two consecutive UART image transactions through:
//
//   1. UART receiver
//   2. RV32I CPU
//   3. TPU accelerator
//   4. UART transmitter
//
// The system is reset ONLY ONCE.
//
// Each image contains:
//   - 1 header byte (0xAA)
//   - 784 pixel bytes
//
// The FPGA returns:
//   - 1 prediction byte
//
// The testbench verifies:
//   - All 784 pixel writes per image
//   - Correct pixel addresses and data
//   - CPU execution
//   - No illegal instructions
//   - TPU inference completion
//   - TPU inference-cycle count
//   - UART prediction transmission
//   - Packet completion and system rearming
//
// Clock: 100 MHz
// UART: 921600 baud
//============================================================

module tb_uart_tpu_system;

    //========================================================
    // CLOCK AND UART CONFIGURATION
    //========================================================

    localparam integer CLOCK_FREQ_HZ = 100_000_000;
    localparam integer BAUD_RATE     = 921600;

    localparam integer CLOCK_PERIOD_NS = 10;
    localparam integer BIT_PERIOD_NS =
        1_000_000_000 / BAUD_RATE;

    localparam integer IMAGE_SIZE = 784;
    localparam integer NUM_IMAGES = 2;

    localparam logic [7:0] PACKET_HEADER = 8'hAA;

    //========================================================
    // TESTBENCH SIGNALS
    //========================================================

    logic clk;
    logic reset;

    logic uart_rx_pin;
    wire uart_tx_pin;

    wire controller_busy;
    wire tpu_busy;

    wire packet_done;
    wire packet_error;

    wire [4:0] predicted_class;

    //========================================================
    // EXPECTED PIXEL DATA
    //========================================================

    logic [7:0] expected_pixels [0:IMAGE_SIZE-1];

    //========================================================
    // TEST MONITOR SIGNALS
    //========================================================

    integer write_count;
    integer received_byte_count;

    integer pixel_errors;
    integer errors;

    integer active_image;

    logic packet_received_seen;
    logic cpu_started_seen;
    logic program_done_seen;
    logic illegal_instruction_seen;

    logic packet_done_seen;
    logic packet_error_seen;

    logic rx_capture_complete;

    logic [7:0] received_prediction;
    logic [7:0] transmitted_prediction;

    logic tx_prediction_captured;

    // Captures the maximum TPU inference-cycle count
    // observed while the TPU is busy.
    logic [31:0] captured_inference_cycles;

    // Indicates that the counter was observed while
    // TPU inference was active.
    logic inference_cycles_captured;

    logic test_finished;

    integer i;

    //========================================================
    // DUT INSTANTIATION
    //========================================================

    uart_tpu_system #(

        .CLOCK_FREQ_HZ(CLOCK_FREQ_HZ),
        .BAUD_RATE(BAUD_RATE),

        .INSTRUCTION_DEPTH(1024),
        .DATA_DEPTH(1024),

        .INSTRUCTION_FILE("programs/program.mem")

    ) dut (

        .clk(clk),
        .reset(reset),

        .uart_rx_pin(uart_rx_pin),
        .uart_tx_pin(uart_tx_pin),

        .controller_busy(controller_busy),
        .tpu_busy(tpu_busy),

        .packet_done(packet_done),
        .packet_error(packet_error),

        .predicted_class(predicted_class)

    );

    //========================================================
    // CLOCK GENERATION
    //========================================================

    initial begin

        clk = 1'b0;

        forever #(CLOCK_PERIOD_NS / 2)
            clk = ~clk;

    end

    //========================================================
    // TASK: SEND UART BYTE
    //
    // UART format:
    //   Start bit = 0
    //   8 data bits, LSB first
    //   Stop bit = 1
    //========================================================

    task automatic send_uart_byte(
        input logic [7:0] data
    );

        integer bit_index;

        begin

            uart_rx_pin = 1'b0;
            #(BIT_PERIOD_NS);

            for (bit_index = 0;
                 bit_index < 8;
                 bit_index = bit_index + 1) begin

                uart_rx_pin = data[bit_index];

                #(BIT_PERIOD_NS);

            end

            uart_rx_pin = 1'b1;

            #(BIT_PERIOD_NS);

        end

    endtask

    //========================================================
    // TASK: RECEIVE UART BYTE
    //
    // Samples each data bit near its center.
    //========================================================

    task automatic receive_uart_byte(
        output logic [7:0] data
    );

        integer bit_index;

        begin

            data = 8'h00;

            // Wait for start bit.
            @(negedge uart_tx_pin);

            // Move to the center of data bit 0.
            #(BIT_PERIOD_NS * 3 / 2);

            // Receive 8 data bits.
            for (bit_index = 0;
                 bit_index < 8;
                 bit_index = bit_index + 1) begin

                data[bit_index] = uart_tx_pin;

                #(BIT_PERIOD_NS);

            end

            // Check stop bit.
            if (uart_tx_pin !== 1'b1) begin

                $display(
                    "WARNING: UART stop bit was not high."
                );

            end

        end

    endtask

    //========================================================
    // MONITOR: EXTERNAL PIXEL MEMORY WRITES
    //
    // Checks every pixel write made by the UART controller
    // into CPU data memory.
    //========================================================

    always @(posedge clk) begin

        if (!reset && dut.external_write_enable) begin

            if (write_count < IMAGE_SIZE) begin

                // Verify pixel address.
                if (dut.external_write_address !== write_count) begin

                    $display(
                        "ERROR: Image %0d address mismatch. Expected %0d, got %0d",
                        active_image,
                        write_count,
                        dut.external_write_address
                    );

                    pixel_errors = pixel_errors + 1;

                end

                // Verify pixel data.
                if (dut.external_write_data !==
                    expected_pixels[write_count]) begin

                    $display(
                        "ERROR: Image %0d data mismatch at address %0d. Expected %02h, got %02h",
                        active_image,
                        write_count,
                        expected_pixels[write_count],
                        dut.external_write_data
                    );

                    pixel_errors = pixel_errors + 1;

                end

            end

            else begin

                $display(
                    "ERROR: Image %0d had more than 784 pixel writes.",
                    active_image
                );

                pixel_errors = pixel_errors + 1;

            end

            write_count = write_count + 1;

        end

    end

    //========================================================
    // MONITOR: STICKY STATUS FLAGS AND TPU COUNTER
    //
    // IMPORTANT:
    //
    // The inference-cycle count is captured WHILE tpu_busy
    // is asserted. It is not read after program_done because
    // the CPU/TPU reset sequence may already have cleared it.
    //
    // The maximum observed count is retained until the next
    // image transaction.
    //========================================================

    always @(posedge clk) begin

        if (reset) begin

            packet_received_seen <= 1'b0;
            cpu_started_seen <= 1'b0;
            program_done_seen <= 1'b0;
            illegal_instruction_seen <= 1'b0;

            packet_done_seen <= 1'b0;
            packet_error_seen <= 1'b0;

            transmitted_prediction <= 8'h00;
            tx_prediction_captured <= 1'b0;

            captured_inference_cycles <= 32'd0;
            inference_cycles_captured <= 1'b0;

        end

        else begin

            // Remember packet reception.
            if (dut.packet_received)
                packet_received_seen <= 1'b1;

            // Remember CPU startup.
            if (dut.packet_received && !dut.cpu_reset)
                cpu_started_seen <= 1'b1;

            // Track the maximum inference-cycle count
            // while the TPU is actively running.
            if (dut.tpu_busy) begin

                if (dut.tpu_inference_cycles >
                    captured_inference_cycles) begin

                    captured_inference_cycles <=
                        dut.tpu_inference_cycles;

                end

                inference_cycles_captured <= 1'b1;

            end

            // Remember CPU program completion.
            if (dut.program_done)
                program_done_seen <= 1'b1;

            // Remember illegal instructions.
            if (dut.cpu_illegal_instruction)
                illegal_instruction_seen <= 1'b1;

            // Remember packet completion.
            if (packet_done)
                packet_done_seen <= 1'b1;

            // Remember packet errors.
            if (packet_error)
                packet_error_seen <= 1'b1;

            // Capture the prediction byte requested by
            // the system FSM for UART transmission.
            if (dut.tx_start) begin

                transmitted_prediction <= dut.tx_data;

                tx_prediction_captured <= 1'b1;

            end

        end

    end

    //========================================================
    // SIMULATION TIMEOUT
    //
    // 5,000,000 cycles at 100 MHz = 50 ms.
    //========================================================

    initial begin

        repeat (5_000_000)
            @(posedge clk);

        if (!test_finished) begin

            $display("");
            $display("========================================");
            $display("ERROR: SIMULATION TIMEOUT");
            $display("System did not complete both images.");
            $display("========================================");

            $fatal(
                1,
                "Multiple-image UART + CPU + TPU integration timeout."
            );

        end

    end

    //========================================================
    // TASK: RUN ONE IMAGE TRANSACTION
    //========================================================

    task automatic run_image(
        input integer image_number
    );

        integer pixel_index;

        begin

            $display("");
            $display("");
            $display("========================================");
            $display("STARTING IMAGE TRANSACTION %0d", image_number);
            $display("========================================");

            //================================================
            // PREPARE TRANSACTION
            //================================================

            @(negedge clk);

            active_image = image_number;

            write_count = 0;
            received_byte_count = 0;

            pixel_errors = 0;

            packet_received_seen = 1'b0;
            cpu_started_seen = 1'b0;
            program_done_seen = 1'b0;
            illegal_instruction_seen = 1'b0;

            packet_done_seen = 1'b0;
            packet_error_seen = 1'b0;

            rx_capture_complete = 1'b0;

            received_prediction = 8'h00;
            transmitted_prediction = 8'h00;

            tx_prediction_captured = 1'b0;

            // Clear the inference counter capture for this image.
            captured_inference_cycles = 32'd0;
            inference_cycles_captured = 1'b0;

            //================================================
            // GENERATE EXPECTED IMAGE
            //
            // Image 1:
            // (pixel_index * 37 + 13) modulo 256
            //
            // Image 2:
            // (pixel_index * 37 + 66) modulo 256
            //================================================

            for (pixel_index = 0;
                 pixel_index < IMAGE_SIZE;
                 pixel_index = pixel_index + 1) begin

                expected_pixels[pixel_index] =
                    (pixel_index * 37 + 13 +
                    ((image_number - 1) * 53)) & 8'hFF;

            end

            //================================================
            // VERIFY CPU IS RESET
            //================================================

            if (dut.cpu_reset !== 1'b1) begin

                $display(
                    "ERROR: CPU was not reset before image %0d.",
                    image_number
                );

                errors = errors + 1;

            end

            else begin

                $display(
                    "PASS: CPU is reset before image %0d.",
                    image_number
                );

            end

            //================================================
            // SEND IMAGE AND RECEIVE PREDICTION
            //================================================

            fork

                //============================================
                // SEND IMAGE OVER UART
                //============================================

                begin

                    $display(
                        "Sending image %0d header: 0x%02h",
                        image_number,
                        PACKET_HEADER
                    );

                    send_uart_byte(PACKET_HEADER);

                    for (pixel_index = 0;
                         pixel_index < IMAGE_SIZE;
                         pixel_index = pixel_index + 1) begin

                        send_uart_byte(
                            expected_pixels[pixel_index]
                        );

                    end

                    $display(
                        "Image %0d: Sent %0d pixel bytes.",
                        image_number,
                        IMAGE_SIZE
                    );

                    $display(
                        "Image %0d: UART transmission complete.",
                        image_number
                    );

                end

                //============================================
                // RECEIVE PREDICTION OVER UART
                //============================================

                begin

                    receive_uart_byte(received_prediction);

                    received_byte_count =
                        received_byte_count + 1;

                    rx_capture_complete = 1'b1;

                    $display("");

                    $display(
                        "Image %0d: Received prediction byte 0x%02h",
                        image_number,
                        received_prediction
                    );

                end

            join

            //================================================
            // WAIT FOR SYSTEM COMPLETION
            //================================================

            wait(packet_done_seen === 1'b1);

            repeat (5)
                @(posedge clk);

            //================================================
            // PACKET RECEIVER CHECK
            //================================================

            $display("");
            $display("----------------------------------------");
            $display("IMAGE %0d: PACKET RECEIVER CHECK", image_number);
            $display("----------------------------------------");

            if (packet_received_seen) begin

                $display("PASS: Complete packet received.");

            end

            else begin

                $display("FAIL: Packet reception was not detected.");

                errors = errors + 1;

            end

            if (write_count == IMAGE_SIZE) begin

                $display(
                    "PASS: Exactly 784 memory writes detected."
                );

            end

            else begin

                $display(
                    "FAIL: Expected 784 memory writes, detected %0d.",
                    write_count
                );

                errors = errors + 1;

            end

            if (pixel_errors == 0) begin

                $display(
                    "PASS: All pixel addresses and data verified."
                );

            end

            else begin

                $display(
                    "FAIL: %0d pixel write errors detected.",
                    pixel_errors
                );

                errors = errors + pixel_errors;

            end

            if (!packet_error_seen) begin

                $display("PASS: No UART packet error.");

            end

            else begin

                $display("FAIL: UART packet error detected.");

                errors = errors + 1;

            end

            //================================================
            // CPU EXECUTION CHECK
            //================================================

            $display("");
            $display("----------------------------------------");
            $display("IMAGE %0d: CPU EXECUTION CHECK", image_number);
            $display("----------------------------------------");

            if (cpu_started_seen) begin

                $display(
                    "PASS: CPU started after packet reception."
                );

            end

            else begin

                $display("FAIL: CPU did not start.");

                errors = errors + 1;

            end

            if (program_done_seen) begin

                $display(
                    "PASS: CPU inference program completed."
                );

            end

            else begin

                $display("FAIL: CPU program did not complete.");

                errors = errors + 1;

            end

            if (!illegal_instruction_seen) begin

                $display(
                    "PASS: No illegal instruction detected."
                );

            end

            else begin

                $display(
                    "FAIL: Illegal instruction detected."
                );

                errors = errors + 1;

            end

            //================================================
            // TPU INFERENCE CHECK
            //================================================

            $display("");
            $display("----------------------------------------");
            $display("IMAGE %0d: TPU INFERENCE CHECK", image_number);
            $display("----------------------------------------");

            $display(
                "Predicted class  : %0d",
                transmitted_prediction[4:0]
            );

            $display(
                "TPU busy         : %0b",
                tpu_busy
            );

            $display(
                "Inference cycles : %0d",
                captured_inference_cycles
            );

            if (!tpu_busy &&
                program_done_seen &&
                inference_cycles_captured &&
                captured_inference_cycles > 0) begin

                $display(
                    "PASS: TPU inference completed."
                );

            end

            else begin

                $display(
                    "FAIL: TPU inference did not complete correctly."
                );

                if (!inference_cycles_captured)
                    $display(
                        "ERROR: TPU busy was never observed."
                    );

                if (captured_inference_cycles == 0)
                    $display(
                        "ERROR: Captured inference cycle count is zero."
                    );

                errors = errors + 1;

            end

            //================================================
            // UART TRANSMISSION CHECK
            //================================================

            $display("");
            $display("----------------------------------------");
            $display("IMAGE %0d: UART TRANSMISSION CHECK", image_number);
            $display("----------------------------------------");

            if (rx_capture_complete) begin

                $display(
                    "PASS: UART prediction byte received."
                );

            end

            else begin

                $display(
                    "FAIL: UART prediction byte was not received."
                );

                errors = errors + 1;

            end

            if (received_byte_count == 1) begin

                $display(
                    "PASS: Exactly one prediction byte received."
                );

            end

            else begin

                $display(
                    "FAIL: Expected one prediction byte, received %0d.",
                    received_byte_count
                );

                errors = errors + 1;

            end

            if (tx_prediction_captured &&
                received_prediction === transmitted_prediction) begin

                $display(
                    "PASS: UART transmitted the correct prediction."
                );

            end

            else begin

                $display(
                    "FAIL: UART result mismatch. Expected 0x%02h, received 0x%02h.",
                    transmitted_prediction,
                    received_prediction
                );

                errors = errors + 1;

            end

            //================================================
            // COMPLETION CHECK
            //================================================

            $display("");
            $display("----------------------------------------");
            $display("IMAGE %0d: COMPLETION CHECK", image_number);
            $display("----------------------------------------");

            if (packet_done_seen) begin

                $display(
                    "PASS: packet_done was asserted."
                );

            end

            else begin

                $display(
                    "FAIL: packet_done was never asserted."
                );

                errors = errors + 1;

            end

            //================================================
            // WAIT FOR SYSTEM REARM
            //================================================

            wait(dut.packet_received === 1'b0);

            repeat (5)
                @(posedge clk);

            //================================================
            // REARM CHECK
            //================================================

            $display("");
            $display("----------------------------------------");
            $display("IMAGE %0d: REARM CHECK", image_number);
            $display("----------------------------------------");

            if (dut.cpu_reset === 1'b1) begin

                $display(
                    "PASS: CPU returned to reset."
                );

            end

            else begin

                $display(
                    "FAIL: CPU was not reset after inference."
                );

                errors = errors + 1;

            end

            if (dut.packet_received === 1'b0) begin

                $display(
                    "PASS: packet_received was cleared."
                );

            end

            else begin

                $display(
                    "FAIL: packet_received remained asserted."
                );

                errors = errors + 1;

            end

            if (!controller_busy) begin

                $display(
                    "PASS: controller_busy returned low."
                );

            end

            else begin

                $display(
                    "FAIL: controller_busy remained high."
                );

                errors = errors + 1;

            end

            $display("");

            $display(
                "IMAGE %0d TRANSACTION FINISHED.",
                image_number
            );

            $display(
                "Cumulative test errors: %0d",
                errors
            );

            $display("========================================");

        end

    endtask

    //========================================================
    // MAIN TEST SEQUENCE
    //========================================================

    initial begin

        //====================================================
        // INITIALIZE TESTBENCH SIGNALS
        //====================================================

        reset = 1'b1;

        uart_rx_pin = 1'b1;

        write_count = 0;
        received_byte_count = 0;

        pixel_errors = 0;
        errors = 0;

        active_image = 0;

        packet_received_seen = 1'b0;
        cpu_started_seen = 1'b0;
        program_done_seen = 1'b0;
        illegal_instruction_seen = 1'b0;

        packet_done_seen = 1'b0;
        packet_error_seen = 1'b0;

        rx_capture_complete = 1'b0;

        received_prediction = 8'h00;
        transmitted_prediction = 8'h00;

        tx_prediction_captured = 1'b0;

        captured_inference_cycles = 32'd0;
        inference_cycles_captured = 1'b0;

        test_finished = 1'b0;

        //====================================================
        // DISPLAY TEST CONFIGURATION
        //====================================================

        $display("");
        $display("========================================");
        $display("MULTIPLE-IMAGE UART + CPU + TPU TEST");
        $display("========================================");

        $display(
            "Clock frequency : %0d Hz",
            CLOCK_FREQ_HZ
        );

        $display(
            "UART baud rate  : %0d",
            BAUD_RATE
        );

        $display(
            "Image size      : %0d bytes",
            IMAGE_SIZE
        );

        $display(
            "Number of images: %0d",
            NUM_IMAGES
        );

        $display(
            "UART header     : 0x%02h",
            PACKET_HEADER
        );

        //====================================================
        // APPLY GLOBAL RESET ONCE
        //====================================================

        $display("");
        $display("Applying system reset...");

        repeat (10)
            @(posedge clk);

        reset = 1'b0;

        repeat (5)
            @(posedge clk);

        $display("System reset released.");

        if (dut.cpu_reset !== 1'b1) begin

            $display(
                "FAIL: CPU was not held in reset."
            );

            errors = errors + 1;

        end

        else begin

            $display(
                "PASS: CPU is held in reset while waiting for UART."
            );

        end

        //====================================================
        // IMAGE 1
        //====================================================

        run_image(1);

        //====================================================
        // IMAGE 2
        //
        // No global reset between images.
        //====================================================

        $display("");
        $display("");
        $display("========================================");
        $display("STARTING SECOND IMAGE WITHOUT RESET");
        $display("========================================");

        run_image(2);

        //====================================================
        // FINAL TEST SUMMARY
        //====================================================

        $display("");
        $display("");
        $display("========================================");
        $display("MULTIPLE-IMAGE TEST SUMMARY");
        $display("========================================");

        $display(
            "Images tested      : %0d",
            NUM_IMAGES
        );

        $display(
            "Final pixel writes : %0d",
            write_count
        );

        $display(
            "Final prediction   : 0x%02h",
            received_prediction
        );

        $display(
            "Pixel errors       : %0d",
            pixel_errors
        );

        $display(
            "Total errors       : %0d",
            errors
        );

        if (errors == 0) begin

            $display("");
            $display("========================================");
            $display("MULTIPLE-IMAGE TEST PASSED");
            $display("========================================");

        end

        else begin

            $display("");
            $display("========================================");
            $display("MULTIPLE-IMAGE TEST FAILED");
            $display("========================================");

        end

        test_finished = 1'b1;

        #100;

        $finish;

    end

endmodule
