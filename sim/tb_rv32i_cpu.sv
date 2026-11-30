
`timescale 1ns / 1ps

//============================================================
// Testbench: tb_rv32i_cpu
//
// Description:
// Integration testbench for the custom RV32I CPU.
//
// Tests:
//   1. Arithmetic instructions
//   2. Logical instructions
//   3. Loads and stores
//   4. Signed loads
//   5. Unsigned loads
//   6. Conditional branches
//   7. JAL
//   8. JALR
//   9. LUI
//  10. AUIPC
//  11. Loop execution
//  12. Data memory
//
// The test program signals completion by placing
// decimal 123 into register x24.
//
// Expected completion:
//   x24 = 123
//
//============================================================

module tb_rv32i_cpu;

    //========================================================
    // 1. TESTBENCH SIGNALS
    //========================================================

    logic clk;
    logic reset;

    logic instruction_done;
    logic illegal_instruction;

    integer cycle_count;
    integer errors;
    integer i;


    //========================================================
    // 2. CLOCK GENERATION
    //========================================================

    // 100 MHz clock.
    // Period = 10 ns.

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end


    //========================================================
    // 3. CPU INSTANTIATION
    //========================================================

    rv32i_cpu uut (

        .clk(clk),
        .reset(reset),

        .instruction_done(instruction_done),
        .illegal_instruction(illegal_instruction)

    );


    //========================================================
    // 4. REGISTER CHECK TASK
    //========================================================

    // Checks the contents of one CPU register.

    task automatic check_register(
        input integer register_number,
        input logic [31:0] expected_value
    );

        begin

            if (
                uut.datapath.registers.registers[register_number]
                !== expected_value
            ) begin

                $display(
                    "FAIL: x%0d expected %h, got %h",
                    register_number,
                    expected_value,
                    uut.datapath.registers.registers[register_number]
                );

                errors = errors + 1;

            end

            else begin

                $display(
                    "PASS: x%0d = %h",
                    register_number,
                    expected_value
                );

            end

        end

    endtask


    //========================================================
    // 5. MEMORY CHECK TASK
    //========================================================

    // Checks one 32-bit word in data memory.

    task automatic check_memory(
        input integer word_number,
        input logic [31:0] expected_value
    );

        begin

            if (
                uut.data_mem.memory[word_number]
                !== expected_value
            ) begin

                $display(
                    "FAIL: memory[%0d] expected %h, got %h",
                    word_number,
                    expected_value,
                    uut.data_mem.memory[word_number]
                );

                errors = errors + 1;

            end

            else begin

                $display(
                    "PASS: memory[%0d] = %h",
                    word_number,
                    expected_value
                );

            end

        end

    endtask


    //========================================================
    // 6. MAIN TEST SEQUENCE
    //========================================================

    initial begin

        $display("");
        $display("==========================================");
        $display("       RV32I CPU INTEGRATION TEST");
        $display("==========================================");
        $display("");


        // Initialize testbench variables.

        reset = 1'b1;
        cycle_count = 0;
        errors = 0;


        //====================================================
        // RESET
        //====================================================

        $display("Applying reset...");

        repeat (5) @(posedge clk);

        reset = 1'b0;

        $display("Reset released.");
        $display("Starting program execution.");
        $display("");


        //====================================================
        // WAIT FOR PROGRAM COMPLETION
        //====================================================

        // The program writes decimal 123 into x24
        // when all instructions have completed.

        while (
            (uut.datapath.registers.registers[24] !== 32'd123)
            &&
            (cycle_count < 5000)
        ) begin

            @(posedge clk);

            cycle_count = cycle_count + 1;

            // Detect illegal instructions.

            if (illegal_instruction === 1'b1) begin

                $display("");
                $display("ERROR: Illegal instruction detected.");
                $display(
                    "PC = %h",
                    uut.datapath.instruction_pc
                );

                errors = errors + 1;

                // Stop waiting for the program.

                cycle_count = 5000;

            end

        end


        // Allow final nonblocking assignments to settle.

        #1;


        //====================================================
        // CHECK PROGRAM COMPLETION
        //====================================================

        $display("");
        $display("------------------------------------------");
        $display("PROGRAM EXECUTION");
        $display("------------------------------------------");

        if (
            uut.datapath.registers.registers[24] === 32'd123
        ) begin

            $display("PASS: Program completed successfully.");

        end

        else begin

            $display("FAIL: Program did not complete.");

            $display(
                "x24 = %h",
                uut.datapath.registers.registers[24]
            );

            errors = errors + 1;

        end


        //====================================================
        // CHECK REGISTERS
        //====================================================

        $display("");
        $display("------------------------------------------");
        $display("REGISTER TESTS");
        $display("------------------------------------------");


        check_register(1,  32'd10);
        check_register(2,  32'd20);
        check_register(3,  32'd30);
        check_register(4,  32'd30);
        check_register(5,  32'd30);
        check_register(6,  32'd7);
        check_register(7,  32'd1);
        check_register(8,  32'h00000030);
        check_register(9,  32'd0);
        check_register(10, 32'd5);

        check_register(11, 32'h12345000);
        check_register(12, 32'h0000104C);
        check_register(13, 32'd7);

        check_register(15, 32'd65535);
        check_register(16, 32'h0000006C);

        check_register(18, 32'd42);

        check_register(22, 32'hFFFFFFFF);
        check_register(23, 32'd255);
        check_register(24, 32'd123);
        check_register(25, 32'hFFFFFFFF);


        //====================================================
        // CHECK DATA MEMORY
        //====================================================

        $display("");
        $display("------------------------------------------");
        $display("DATA MEMORY TESTS");
        $display("------------------------------------------");

        check_memory(0, 32'h0000001E);
        check_memory(1, 32'hFFFF0007);
        check_memory(2, 32'h000000FF);


        //====================================================
        // FINAL RESULT
        //====================================================

        $display("");
        $display("==========================================");
        $display("           TEST SUMMARY");
        $display("==========================================");

        $display("Total clock cycles: %0d", cycle_count);
        $display("Total errors: %0d", errors);

        if (errors == 0) begin

            $display("");
            $display("==========================================");
            $display("            ALL TESTS PASSED");
            $display("==========================================");

            $display("Arithmetic operations: PASS");
            $display("Logical operations: PASS");
            $display("Loads and stores: PASS");
            $display("Signed loads: PASS");
            $display("Unsigned loads: PASS");
            $display("Conditional branches: PASS");
            $display("JAL: PASS");
            $display("JALR: PASS");
            $display("LUI: PASS");
            $display("AUIPC: PASS");
            $display("Loop execution: PASS");
            $display("Data memory: PASS");

        end

        else begin

            $display("");
            $display("==========================================");
            $display("             TEST FAILED");
            $display("==========================================");

        end

        $display("");

        $finish;

    end

endmodule
