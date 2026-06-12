set script_dir [file normalize [file dirname [info script]]]
set release_root [file normalize [file join $script_dir .. ..]]

set BRAM_BASE 0x40000000
set CTRL_GPIO_BASE 0x41200000
set STATUS_GPIO_BASE 0x41210000
set CLOCK_HZ 84210526

set GPIO_DATA_OFFSET 0x0
set GPIO_TRI_OFFSET 0x4

set INPUT_BASE 0x4000
set PROB_BASE 0x5000
set DBG_BASE 0x6000
set N 35
set PS_TARGET_PATTERNS [list "APU*" "ARM Cortex-A9 MPCore*" "*Cortex-A9 MPCore*"]

proc usage {} {
    puts "Usage: xsdb run_workload_a_coprocessor.tcl ?options?"
    puts ""
    puts "Options:"
    puts "  --bit <path>         Path to the PYNQ-Z1 .bit file."
    puts "  --program <path>     Path to the N-specific RISC-V program hex text file."
    puts "  --input-csv <path>   CSV with sample_index,label_id,logit_q16_0..N-1."
    puts "  --output-csv <path>  Raw coprocessor CSV output."
    puts "  --n <count>          Softmax vector length. Default: 35."
    puts "  --clock-hz <hz>      Fabric clock used for latency conversion. Default: 84210526."
    puts "  --timeout-ms <ms>    Poll timeout per sample. Default: 1000."
    puts "  --max-samples <n>    Optional prefix length for smoke tests."
    puts "  --skip-fpga          Do not re-program the PL bitstream."
    puts "  --skip-ps-init       Do not re-run ps7_init/ps7_post_config."
    puts "  --help               Show this message."
}

proc parse_args {argv} {
    set opts(bit) [file join $::release_root bitstream pynq_z1 prometheus_pynq_z1.bit]
    set opts(program) [file join $::script_dir cache workload_a_softmax_n35.txt]
    set opts(input_csv) [file join $::script_dir cache workload_a_coprocessor_inputs.csv]
    set opts(output_csv) [file join $::script_dir results workload_a_coprocessor_raw.csv]
    set opts(timeout_ms) 1000
    set opts(clock_hz) $::CLOCK_HZ
    set opts(skip_fpga) 0
    set opts(skip_ps_init) 0
    set opts(max_samples) 0
    set opts(n) 35

    for {set i 0} {$i < [llength $argv]} {incr i} {
        set arg [lindex $argv $i]
        switch -- $arg {
            --bit {
                incr i
                set opts(bit) [file normalize [lindex $argv $i]]
            }
            --program {
                incr i
                set opts(program) [file normalize [lindex $argv $i]]
            }
            --input-csv {
                incr i
                set opts(input_csv) [file normalize [lindex $argv $i]]
            }
            --output-csv {
                incr i
                set opts(output_csv) [file normalize [lindex $argv $i]]
            }
            --n {
                incr i
                set opts(n) [lindex $argv $i]
            }
            --timeout-ms {
                incr i
                set opts(timeout_ms) [lindex $argv $i]
            }
            --clock-hz {
                incr i
                set opts(clock_hz) [lindex $argv $i]
            }
            --max-samples {
                incr i
                set opts(max_samples) [lindex $argv $i]
            }
            --skip-fpga {
                set opts(skip_fpga) 1
            }
            --skip-ps-init {
                set opts(skip_ps_init) 1
            }
            --help {
                usage
                exit 0
            }
            default {
                error "Unknown option: $arg"
            }
        }
    }
    return [array get opts]
}

proc fmt_u32 {value} {
    return [format 0x%08X [expr {$value & 0xFFFFFFFF}]]
}

proc to_s32 {value} {
    set v [expr {$value & 0xFFFFFFFF}]
    if {$v >= 0x80000000} {
        return [expr {$v - 0x100000000}]
    }
    return $v
}

proc parse_i32_as_u32 {text} {
    set trimmed [string trim $text]
    if {[string match -nocase "0x*" $trimmed]} {
        scan $trimmed %x value
    } else {
        scan $trimmed %d value
    }
    return [expr {$value & 0xFFFFFFFF}]
}

proc read_word {addr} {
    set values [mrd -value $addr 1]
    if {[llength $values] == 0} {
        error "Failed to read address [fmt_u32 $addr]"
    }
    return [expr {[lindex $values 0] & 0xFFFFFFFF}]
}

proc write_word {addr value} {
    mwr $addr [list [fmt_u32 $value]] 1
}

proc write_words {base_addr values} {
    if {[llength $values] == 0} {
        return
    }
    set formatted {}
    foreach value $values {
        lappend formatted [fmt_u32 $value]
    }
    mwr $base_addr $formatted
}

proc zero_words {base_addr count} {
    set zeros {}
    for {set i 0} {$i < $count} {incr i} {
        lappend zeros 0
    }
    write_words $base_addr $zeros
}

proc words_from_hex {path} {
    set handle [open $path r]
    set words {}
    while {[gets $handle line] >= 0} {
        set text [string trim $line]
        if {$text eq ""} {
            continue
        }
        if {[scan $text %x value] != 1} {
            close $handle
            error "Unable to parse hex word '$text' from $path"
        }
        lappend words [expr {$value & 0xFFFFFFFF}]
    }
    close $handle
    return $words
}

proc write_program {path} {
    set program_words [words_from_hex $path]
    write_words $::BRAM_BASE $program_words
    return [llength $program_words]
}

proc configure_gpio {} {
    write_word [expr {$::CTRL_GPIO_BASE + $::GPIO_TRI_OFFSET}] 0x0
    write_word [expr {$::CTRL_GPIO_BASE + $::GPIO_DATA_OFFSET}] 0x0
    write_word [expr {$::STATUS_GPIO_BASE + $::GPIO_TRI_OFFSET}] 0xFFFFFFFF
}

proc pulse_start {} {
    write_word [expr {$::CTRL_GPIO_BASE + $::GPIO_DATA_OFFSET}] 0x0
    write_word [expr {$::CTRL_GPIO_BASE + $::GPIO_DATA_OFFSET}] 0x1
    write_word [expr {$::CTRL_GPIO_BASE + $::GPIO_DATA_OFFSET}] 0x0
}

proc status_word {} {
    return [read_word [expr {$::STATUS_GPIO_BASE + $::GPIO_DATA_OFFSET}]]
}

proc status_flags {status} {
    return [expr {$status & 0xF}]
}

proc status_cycles {status} {
    return [expr {($status >> 4) & 0x0FFFFFFF}]
}

proc wait_for_done {timeout_ms sample_index} {
    set deadline [expr {[clock milliseconds] + $timeout_ms}]
    while {[clock milliseconds] < $deadline} {
        set status [status_word]
        if {[status_flags $status] & 0x1} {
            return $status
        }
        after 1
    }
    error "Prometheus SoC timed out after ${timeout_ms}ms on sample $sample_index"
}

proc read_probabilities_q16 {count} {
    set probs {}
    for {set i 0} {$i < $count} {incr i} {
        set word [read_word [expr {$::BRAM_BASE + $::PROB_BASE + ($i * 4)}]]
        lappend probs [to_s32 $word]
    }
    return $probs
}

proc read_debug_q16 {} {
    set max_x [to_s32 [read_word [expr {$::BRAM_BASE + $::DBG_BASE + 0x0}]]]
    set sum_q16 [to_s32 [read_word [expr {$::BRAM_BASE + $::DBG_BASE + 0x4}]]]
    set shift [to_s32 [read_word [expr {$::BRAM_BASE + $::DBG_BASE + 0x8}]]]
    return [list $max_x $sum_q16 $shift]
}

proc wait_for_debug_targets {timeout_ms} {
    set deadline [expr {[clock milliseconds] + $timeout_ms}]
    while {[clock milliseconds] < $deadline} {
        set target_list [targets -target-properties]
        if {[llength $target_list] > 0} {
            return $target_list
        }
        after 250
    }
    error "No JTAG targets found within ${timeout_ms}ms. Check power, cable, and that JP4 is set to JTAG."
}

proc select_target_by_patterns {patterns} {
    set target_list [targets -target-properties]
    foreach pattern $patterns {
        foreach target $target_list {
            if {![dict exists $target name] || ![dict exists $target target_id]} {
                continue
            }
            set name [dict get $target name]
            if {[string match -nocase $pattern $name]} {
                targets [dict get $target target_id]
                return $name
            }
        }
    }

    set available {}
    foreach target $target_list {
        if {[dict exists $target name]} {
            lappend available [dict get $target name]
        }
    }
    error "Unable to find target matching patterns '$patterns'. Available targets: [join $available {, }]"
}

proc wait_for_target_patterns {patterns timeout_ms} {
    set deadline [expr {[clock milliseconds] + $timeout_ms}]
    while {[clock milliseconds] < $deadline} {
        set target_list [targets -target-properties]
        foreach pattern $patterns {
            foreach target $target_list {
                if {![dict exists $target name]} {
                    continue
                }
                if {[string match -nocase $pattern [dict get $target name]]} {
                    return
                }
            }
        }
        after 250
    }
    error "No target matching patterns '$patterns' appeared within ${timeout_ms}ms."
}

proc write_csv_header {handle} {
    puts $handle "sample_index,label_id,coprocessor_argmax,coprocessor_max_q16,coprocessor_max_prob,coprocessor_sum_q16,coprocessor_sum_prob,cycles,latency_us,debug_max_x_q16,debug_sum_q16,debug_shift"
}

proc run_sample {fields out_handle clock_hz timeout_ms} {
    if {[llength $fields] != [expr {$::N + 2}]} {
        error "Expected [expr {$::N + 2}] CSV fields, got [llength $fields]"
    }
    set sample_index [lindex $fields 0]
    set label_id [lindex $fields 1]
    set words {}
    for {set i 0} {$i < $::N} {incr i} {
        lappend words [parse_i32_as_u32 [lindex $fields [expr {$i + 2}]]]
    }

    zero_words [expr {$::BRAM_BASE + $::PROB_BASE}] $::N
    zero_words [expr {$::BRAM_BASE + $::DBG_BASE}] 4
    write_words [expr {$::BRAM_BASE + $::INPUT_BASE}] $words
    pulse_start
    set status [wait_for_done $timeout_ms $sample_index]
    set probs [read_probabilities_q16 $::N]
    set debug [read_debug_q16]

    set max_q16 -2147483648
    set argmax 0
    set sum_q16 0
    for {set i 0} {$i < $::N} {incr i} {
        set p [lindex $probs $i]
        set sum_q16 [expr {$sum_q16 + $p}]
        if {$p > $max_q16} {
            set max_q16 $p
            set argmax $i
        }
    }
    set max_prob [expr {$max_q16 / 65536.0}]
    set sum_prob [expr {$sum_q16 / 65536.0}]
    set cycles [status_cycles $status]
    set latency_us [expr {($cycles * 1000000.0) / $clock_hz}]

    puts $out_handle "$sample_index,$label_id,$argmax,$max_q16,$max_prob,$sum_q16,$sum_prob,$cycles,$latency_us,[lindex $debug 0],[lindex $debug 1],[lindex $debug 2]"
}

proc main {argv} {
    array set opts [parse_args $argv]
    set ::N $opts(n)
    if {$::N < 1 || $::N > 256} {
        error "N must be in [1, 256], got $::N"
    }

    foreach path_key {bit program input_csv} {
        if {![file exists $opts($path_key)]} {
            error "$path_key not found: $opts($path_key)"
        }
    }

    file mkdir [file dirname $opts(output_csv)]
    set ps7_init_path [file join $::release_root bitstream pynq_z1 ps7_init.tcl]
    if {![file exists $ps7_init_path]} {
        error "ps7_init.tcl not found: $ps7_init_path"
    }

    puts stderr "Connecting to hw_server..."
    connect
    wait_for_debug_targets 5000
    wait_for_target_patterns $::PS_TARGET_PATTERNS 15000

    puts stderr "Selecting PS debug target and resetting system..."
    set apu_name [select_target_by_patterns $::PS_TARGET_PATTERNS]
    puts stderr "Using PS target: $apu_name"
    rst -system
    after 1000

    if {!$opts(skip_fpga)} {
        puts stderr "Programming PL bitstream..."
        wait_for_target_patterns [list "xc7z020*" "*xc7z020*" "*7z020*" "*FPGA*"] 15000
        set fpga_name [select_target_by_patterns [list "xc7z020*" "*xc7z020*" "*7z020*" "*FPGA*"]]
        puts stderr "Using FPGA target: $fpga_name"
        fpga -file $opts(bit)
        after 500
    } else {
        puts stderr "Skipping PL bitstream download."
    }

    select_target_by_patterns $::PS_TARGET_PATTERNS
    if {!$opts(skip_ps_init)} {
        puts stderr "Running ps7_init/ps7_post_config..."
        uplevel #0 [list source $ps7_init_path]
        ps7_init
        ps7_post_config
    } else {
        puts stderr "Skipping ps7_init/ps7_post_config."
    }

    configparams force-mem-accesses 1
    configure_gpio
    puts stderr "Loading N=$::N RISC-V program..."
    set program_words [write_program $opts(program)]
    puts stderr "Loaded $program_words program words."

    set in_handle [open $opts(input_csv) r]
    set out_handle [open $opts(output_csv) w]
    write_csv_header $out_handle

    set header [gets $in_handle]
    set count 0
    set t0 [clock milliseconds]
    while {[gets $in_handle line] >= 0} {
        set text [string trim $line]
        if {$text eq ""} {
            continue
        }
        set fields [split $text ","]
        run_sample $fields $out_handle $opts(clock_hz) $opts(timeout_ms)
        incr count
        if {($count % 500) == 0} {
            flush $out_handle
            set elapsed [expr {([clock milliseconds] - $t0) / 1000.0}]
            puts stderr "workload_a_progress,$count,$elapsed"
        }
        if {$opts(max_samples) > 0 && $count >= $opts(max_samples)} {
            break
        }
    }
    close $in_handle
    flush $out_handle
    close $out_handle
    puts stderr "workload_a_done,$count,$opts(output_csv)"
}

main $argv
