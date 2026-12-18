
# ============================================================
# TPU + CPU MEMORY FILE COPY SCRIPT
# Automatically runs before Vivado synthesis.
#
# Copies:
#   1. TPU memory files from mem_files/
#   2. CPU instruction program from programs/program.mem
#
# Destination:
#   TPU_Integration.runs/synth_1/
# ============================================================


# ------------------------------------------------------------
# FIND PROJECT AND SYNTHESIS DIRECTORIES
# ------------------------------------------------------------

# Find the directory containing this Tcl script.
set project_dir [file dirname [file normalize [info script]]]

# Source TPU memory directory.
set source_mem_dir [file join $project_dir "mem_files"]

# Source CPU program file.
set source_program_file [file join $project_dir "programs" "program.mem"]


# ------------------------------------------------------------
# FIND THE ACTUAL VIVADO RUN DIRECTORY
# ------------------------------------------------------------

# Search for the .runs directory.
set run_dirs [glob -nocomplain -directory $project_dir "*.runs"]

# Keep only directories.
set valid_run_dirs {}

foreach directory $run_dirs {
    if {[file isdirectory $directory]} {
        lappend valid_run_dirs $directory
    }
}

# Require exactly one Vivado runs directory.
if {[llength $valid_run_dirs] != 1} {
    error "ERROR: Expected exactly one .runs directory, found [llength $valid_run_dirs]: $valid_run_dirs"
}

# Find the synthesis directory.
set synth_dir [file join [lindex $valid_run_dirs 0] "synth_1"]

# Destination TPU memory directory.
set dest_mem_dir [file join $synth_dir "mem_files"]

# Destination CPU program directory.
set dest_program_dir [file join $synth_dir "programs"]


puts "\n================================================"
puts "TPU + CPU MEMORY FILE SETUP"
puts "================================================"

puts "Project:     $project_dir"
puts "Synthesis:   $synth_dir"


# ------------------------------------------------------------
# CHECK SOURCE DIRECTORIES AND FILES
# ------------------------------------------------------------

if {![file isdirectory $source_mem_dir]} {
    error "ERROR: TPU memory directory does not exist: $source_mem_dir"
}

if {![file exists $source_program_file]} {
    error "ERROR: CPU program file does not exist: $source_program_file"
}

if {![file isfile $source_program_file]} {
    error "ERROR: CPU program path is not a regular file: $source_program_file"
}

if {![file isdirectory $synth_dir]} {
    error "ERROR: Synthesis directory does not exist: $synth_dir"
}


# ------------------------------------------------------------
# RECURSIVELY COLLECT ALL TPU .MEM FILES
# ------------------------------------------------------------

proc find_mem_files {directory} {

    set results {}

    foreach item [glob -nocomplain -directory $directory *] {

        if {[file isdirectory $item]} {

            set nested_results [find_mem_files $item]
            set results [concat $results $nested_results]

        } elseif {[string equal -nocase [file extension $item] ".mem"]} {

            lappend results $item

        }
    }

    return $results
}


# ------------------------------------------------------------
# COPY TPU MEMORY FILES
# ------------------------------------------------------------

set source_files [find_mem_files $source_mem_dir]
set source_count [llength $source_files]

puts "\nTPU source memory files found: $source_count"

if {$source_count == 0} {
    error "ERROR: No .mem files found in TPU memory directory."
}

# Remove old destination to avoid stale files.
if {[file exists $dest_mem_dir]} {
    file delete -force $dest_mem_dir
}

# Copy complete TPU memory directory.
file copy -force $source_mem_dir $synth_dir

# Verify copied files.
set dest_files [find_mem_files $dest_mem_dir]
set dest_count [llength $dest_files]

puts "TPU synthesis memory files found: $dest_count"

if {$source_count != $dest_count} {
    error "ERROR: TPU memory file count mismatch! Source=$source_count Destination=$dest_count"
}

puts "\nCopied TPU memory files:"

foreach mem_file $dest_files {
    puts "  $mem_file"
}


# ------------------------------------------------------------
# COPY CPU INSTRUCTION MEMORY PROGRAM
# ------------------------------------------------------------

puts "\n================================================"
puts "CPU INSTRUCTION MEMORY SETUP"
puts "================================================"

puts "Source:      $source_program_file"
puts "Destination: $dest_program_dir"

# Create destination programs directory.
file mkdir $dest_program_dir

# Copy CPU instruction program (plus any additional .mem programs such as train_program.mem).
foreach prog_mem [glob -nocomplain -directory [file join $project_dir "programs"] *.mem] {
    file copy -force $prog_mem $dest_program_dir
}

# Also keep xsim's simulation programs/ directory in sync if present.
set xsim_prog_dir [file join $project_dir "TPU_Integration.sim" "sim_1" "behav" "xsim" "programs"]
if {[file isdirectory [file dirname $xsim_prog_dir]]} {
    file mkdir $xsim_prog_dir
    foreach prog_mem [glob -nocomplain -directory [file join $project_dir "programs"] *.mem] {
        file copy -force $prog_mem $xsim_prog_dir
    }
}

# Expected destination file.
set dest_program_file [file join $dest_program_dir "program.mem"]

# Verify that the file exists.
if {![file exists $dest_program_file]} {
    error "ERROR: CPU program copy failed!"
}

# Verify that source and destination sizes match.
set source_size [file size $source_program_file]
set dest_size [file size $dest_program_file]

if {$source_size != $dest_size} {
    error "ERROR: CPU program size mismatch! Source=$source_size Destination=$dest_size"
}

puts "CPU program copied successfully."
puts "Source size:      $source_size bytes"
puts "Destination size: $dest_size bytes"


# ------------------------------------------------------------
# FINAL VERIFICATION
# ------------------------------------------------------------

puts "\n================================================"
puts "FINAL MEMORY FILE VERIFICATION"
puts "================================================"

puts "TPU memory files: $dest_count"
puts "CPU program exists: [file exists $dest_program_file]"

if {![file exists $dest_program_file]} {
    error "ERROR: CPU instruction memory initialization file is missing!"
}

if {$source_count != $dest_count} {
    error "ERROR: TPU memory verification failed!"
}

puts "\n================================================"
puts "SUCCESS: TPU AND CPU MEMORY FILES COPIED"
puts "================================================\n"
