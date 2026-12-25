
`timescale 1ns / 1ps

//============================================================
// Module: control_unit
//
// Description:
// Multi-cycle controller for the custom RISC-V CPU.
//
// Supports synchronous instruction and data memories.
//
// States:
//
//   FETCH
//   FETCH_WAIT
//   DECODE
//   EXECUTE
//   MEMORY
//   MEMORY_WAIT
//   WRITEBACK
//
//============================================================

module control_unit (

    input  logic       clk,
    input  logic       reset,

    //========================================================
    // Instruction decoder signals
    //========================================================

    input  logic       instruction_valid,

    input  logic       memory_read,
    input  logic       memory_write,

    input  logic       register_write,

    input  logic       branch_instruction,
    input  logic       jump_instruction,

    //========================================================
    // Datapath status
    //========================================================

    // Indicates that a branch condition is satisfied.
    input  logic       branch_taken,

    //========================================================
    // FSM state
    //========================================================

    output logic [2:0] current_state,

    //========================================================
    // Memory control
    //========================================================

    output logic       instruction_read,

    output logic       data_memory_read,
    output logic       data_memory_write,

    //========================================================
    // Datapath control
    //========================================================

    output logic       alu_enable,

    output logic       register_write_enable,

    output logic       pc_commit,

    //========================================================
    // Status
    //========================================================

    output logic       instruction_done,

    output logic       illegal_instruction

);

    //========================================================
    // State definitions
    //========================================================

    localparam logic [2:0] STATE_FETCH       = 3'd0;
    localparam logic [2:0] STATE_FETCH_WAIT  = 3'd1;
    localparam logic [2:0] STATE_DECODE      = 3'd2;
    localparam logic [2:0] STATE_EXECUTE     = 3'd3;
    localparam logic [2:0] STATE_MEMORY      = 3'd4;
    localparam logic [2:0] STATE_MEMORY_WAIT    = 3'd5;
    localparam logic [2:0] STATE_WRITEBACK      = 3'd6;
    localparam logic [2:0] STATE_EXECUTE_COMMIT = 3'd7;

    //========================================================
    // State register
    //========================================================

    always_ff @(posedge clk) begin

        if (reset) begin

            current_state <= STATE_FETCH;

        end

        else begin

            case (current_state)

                //================================================
                // FETCH
                //================================================

                STATE_FETCH: begin

                    current_state <= STATE_FETCH_WAIT;

                end

                //================================================
                // FETCH_WAIT
                //================================================

                STATE_FETCH_WAIT: begin

                    current_state <= STATE_DECODE;

                end

                //================================================
                // DECODE
                //================================================

                STATE_DECODE: begin

                    if (instruction_valid) begin

                        current_state <= STATE_EXECUTE;

                    end

                    else begin

                        // Unsupported instruction.
                        current_state <= STATE_FETCH;

                    end

                end

                //================================================
                // EXECUTE
                //================================================

                STATE_EXECUTE: begin

                    // Loads and stores require memory access.
                    if (memory_read || memory_write) begin

                        current_state <= STATE_MEMORY;

                    end

                    // Branches and jumps register ALU/branch result in EXECUTE,
                    // then commit pc_reg in STATE_EXECUTE_COMMIT (144 MHz path break).
                    else if (branch_instruction || jump_instruction) begin

                        current_state <= STATE_EXECUTE_COMMIT;

                    end

                    // Ordinary arithmetic instructions.
                    else if (register_write) begin

                        current_state <= STATE_WRITEBACK;

                    end

                    // Instructions without register writeback finish here.
                    else begin

                        current_state <= STATE_FETCH;

                    end

                end

                //================================================
                // EXECUTE_COMMIT (registered branch/jump PC update)
                //================================================

                STATE_EXECUTE_COMMIT: begin

                    if (jump_instruction && register_write) begin

                        current_state <= STATE_WRITEBACK;

                    end

                    else begin

                        current_state <= STATE_FETCH;

                    end

                end

                //================================================
                // MEMORY
                //================================================

                STATE_MEMORY: begin

                    if (memory_read) begin

                        current_state <= STATE_MEMORY_WAIT;

                    end

                    else begin

                        // Store completes after this state.
                        current_state <= STATE_FETCH;

                    end

                end

                //================================================
                // MEMORY_WAIT
                //================================================

                STATE_MEMORY_WAIT: begin

                    current_state <= STATE_WRITEBACK;

                end

                //================================================
                // WRITEBACK
                //================================================

                STATE_WRITEBACK: begin

                    current_state <= STATE_FETCH;

                end

                //================================================
                // Invalid state recovery
                //================================================

                default: begin

                    current_state <= STATE_FETCH;

                end

            endcase

        end

    end

    //========================================================
    // Control signal generation
    //========================================================

    always_comb begin

        // Disable every operation by default.
        instruction_read = 1'b0;

        data_memory_read = 1'b0;
        data_memory_write = 1'b0;

        alu_enable = 1'b0;

        register_write_enable = 1'b0;

        pc_commit = 1'b0;

        instruction_done = 1'b0;

        illegal_instruction = 1'b0;

        case (current_state)

            //================================================
            // FETCH
            //================================================

            STATE_FETCH: begin

                instruction_read = 1'b1;

            end

            //================================================
            // FETCH_WAIT
            //================================================

            STATE_FETCH_WAIT: begin

                // Wait for instruction memory output.
            end

            //================================================
            // DECODE
            //================================================

            STATE_DECODE: begin

                if (!instruction_valid) begin

                    illegal_instruction = 1'b1;

                    // Initial policy: skip unsupported
                    // instructions and continue sequentially.
                    pc_commit = 1'b1;

                    instruction_done = 1'b1;

                end

            end

            //================================================
            // EXECUTE
            //================================================

            STATE_EXECUTE: begin

                alu_enable = 1'b1;

                // Branches and jumps commit PC in STATE_EXECUTE_COMMIT
                // so ALU -> branch_taken -> pc_reg is registered.
                if (!branch_instruction &&
                    !jump_instruction &&
                    !memory_read &&
                    !memory_write &&
                    !register_write) begin

                    pc_commit = 1'b1;

                    instruction_done = 1'b1;

                end

            end

            //================================================
            // EXECUTE_COMMIT
            //================================================

            STATE_EXECUTE_COMMIT: begin

                pc_commit = 1'b1;

                if (branch_instruction) begin
                    instruction_done = 1'b1;
                end

            end

            //================================================
            // MEMORY
            //================================================

            STATE_MEMORY: begin

                data_memory_read = memory_read;

                data_memory_write = memory_write;

                // A store commits the sequential PC after
                // its memory write.
                if (memory_write) begin

                    pc_commit = 1'b1;

                    instruction_done = 1'b1;

                end

            end

            //================================================
            // MEMORY_WAIT
            //================================================

            STATE_MEMORY_WAIT: begin

                // Synchronous memory data is now available.
            end

            //================================================
            // WRITEBACK
            //================================================

            STATE_WRITEBACK: begin

                register_write_enable = register_write;

                // Arithmetic instructions update PC here.
                // Jumps already updated PC during EXECUTE.
                if (!jump_instruction) begin
                    pc_commit = 1'b1;
                end

                instruction_done = 1'b1;

            end

            default: begin

                // All outputs remain disabled.
            end

        endcase

    end

endmodule
