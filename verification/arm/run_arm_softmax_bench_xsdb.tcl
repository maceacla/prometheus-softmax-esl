set script_dir [file normalize [file dirname [info script]]]
set release_root [file normalize [file join $script_dir .. ..]]

set RESULT_MAGIC 0x41524D42
set RESULT_BASE 0x00020000
set ROW_WORDS 16
set HEADER_WORDS 16
set PROBE_WORDS 20
set PS_TARGET_PATTERNS [list "APU*" "ARM Cortex-A9 MPCore*" "*Cortex-A9 MPCore*" "*Cortex-A9*"]
set CORE0_TARGET_PATTERNS [list "ARM Cortex-A9 MPCore #0" "*Cortex-A9*#0" "*cortexa9*#0" "*ARM*#0"]
set FPGA_TARGET_PATTERNS [list "xc7z020*" "*xc7z020*" "*7z020*" "*FPGA*"]

proc usage {} {
    puts "Usage: xsdb run_arm_softmax_bench_xsdb.tcl ?options?"
    puts ""
    puts "Options:"
    puts "  --elf <path>          ARM benchmark ELF."
    puts "  --bit <path>          PYNQ-Z1 bitstream used for board bring-up."
    puts "  --ps7-init <path>     PS7 init script."
    puts "  --result-base <addr>  Result block base. Default: 0x00020000."
    puts "  --timeout-ms <ms>     Poll timeout. Default: 10000."
    puts "  --program-fpga        Program the PL bitstream before running."
    puts "  --run-ps-init         Run ps7_init/ps7_post_config before running."
    puts "  --skip-fpga           Do not re-program the PL bitstream."
    puts "  --skip-ps-init        Do not run ps7_init/ps7_post_config."
    puts "  --skip-system-reset   Do not issue rst -system before running."
    puts "  --stop-before-readback Stop CPU after a fixed wait, then read results."
    puts "  --post-run-wait-ms <ms> Wait time for --stop-before-readback. Default: 15000."
    puts "  --help                Show this message."
}

proc parse_args {argv} {
    set opts(elf) [file join $::script_dir build arm_softmax_bench.elf]
    set opts(bit) [file join $::release_root bitstream pynq_z1 prometheus_pynq_z1.bit]
    set opts(ps7_init) [file join $::release_root bitstream pynq_z1 ps7_init.tcl]
    set opts(result_base) $::RESULT_BASE
    set opts(timeout_ms) 10000
    set opts(skip_fpga) 1
    set opts(skip_ps_init) 1
    set opts(skip_system_reset) 0
    set opts(stop_before_readback) 0
    set opts(post_run_wait_ms) 15000

    for {set i 0} {$i < [llength $argv]} {incr i} {
        set arg [lindex $argv $i]
        switch -- $arg {
            --elf {
                incr i
                set opts(elf) [file normalize [lindex $argv $i]]
            }
            --bit {
                incr i
                set opts(bit) [file normalize [lindex $argv $i]]
            }
            --ps7-init {
                incr i
                set opts(ps7_init) [file normalize [lindex $argv $i]]
            }
            --result-base {
                incr i
                set opts(result_base) [expr {[lindex $argv $i]}]
            }
            --timeout-ms {
                incr i
                set opts(timeout_ms) [lindex $argv $i]
            }
            --program-fpga {
                set opts(skip_fpga) 0
            }
            --run-ps-init {
                set opts(skip_ps_init) 0
            }
            --skip-fpga {
                set opts(skip_fpga) 1
            }
            --skip-ps-init {
                set opts(skip_ps_init) 1
            }
            --skip-system-reset {
                set opts(skip_system_reset) 1
            }
            --stop-before-readback {
                set opts(stop_before_readback) 1
            }
            --post-run-wait-ms {
                incr i
                set opts(post_run_wait_ms) [lindex $argv $i]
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

proc wait_for_debug_targets {timeout_ms} {
    set deadline [expr {[clock milliseconds] + $timeout_ms}]
    while {[clock milliseconds] < $deadline} {
        set target_list [targets -target-properties]
        if {[llength $target_list] > 0} {
            return
        }
        after 250
    }
    error "No JTAG targets found within ${timeout_ms}ms."
}

proc wait_for_target_patterns {patterns timeout_ms} {
    set deadline [expr {[clock milliseconds] + $timeout_ms}]
    while {[clock milliseconds] < $deadline} {
        catch {targets}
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
    error "No target matching '$patterns' appeared within ${timeout_ms}ms."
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
    error "Unable to find target matching '$patterns'. Available targets: [join $available {, }]"
}

proc read_word {addr} {
    set values [mrd -value $addr 1]
    if {[llength $values] == 0} {
        error "Failed to read address [format 0x%08X $addr]"
    }
    return [expr {[lindex $values 0] & 0xFFFFFFFF}]
}

proc write_word {addr value} {
    mwr $addr [list [format 0x%08X [expr {$value & 0xFFFFFFFF}]]] 1
}

proc to_s32 {value} {
    set v [expr {$value & 0xFFFFFFFF}]
    if {$v >= 0x80000000} {
        return [expr {$v - 0x100000000}]
    }
    return $v
}

proc q16_float {value} {
    return [expr {[to_s32 $value] / 65536.0}]
}

proc wait_for_magic {base timeout_ms} {
    set deadline [expr {[clock milliseconds] + $timeout_ms}]
    while {[clock milliseconds] < $deadline} {
        set magic [read_word $base]
        if {$magic == $::RESULT_MAGIC} {
            return
        }
        after 50
    }
    error "Timed out waiting for ARM result magic at [format 0x%08X $base]"
}

proc json_bool {value} {
    return [expr {$value ? "true" : "false"}]
}

proc append_json_row {lines_var row comma} {
    upvar $lines_var lines
    dict with row {
        lappend lines "    {"
        lappend lines "      \"n\": $n,"
        lappend lines "      \"iterations\": $iterations,"
        lappend lines "      \"cycles_total\": $cycles_total,"
        lappend lines "      \"cycles_avg_q16\": $cycles_avg_q16,"
        lappend lines "      \"max_x_q16\": $max_x_q16,"
        lappend lines "      \"max_x\": $max_x,"
        lappend lines "      \"exp_sum_q16\": $exp_sum_q16,"
        lappend lines "      \"exp_sum\": $exp_sum,"
        lappend lines "      \"prob_sum_q16\": $prob_sum_q16,"
        lappend lines "      \"prob_sum\": $prob_sum,"
        lappend lines "      \"shift\": $shift,"
        lappend lines "      \"checksum\": $checksum,"
        lappend lines "      \"p_first_q16\": $p_first_q16,"
        lappend lines "      \"p_mid_q16\": $p_mid_q16,"
        lappend lines "      \"p_last_q16\": $p_last_q16,"
        lappend lines "      \"input_first_q16\": $input_first_q16,"
        lappend lines "      \"input_last_q16\": $input_last_q16"
        lappend lines "    }$comma"
    }
}

proc append_json_probe {lines_var probe comma} {
    upvar $lines_var lines
    dict with probe {
        lappend lines "    {"
        lappend lines "      \"n\": $n,"
        lappend lines "      \"prob_count\": $prob_count,"
        lappend lines "      \"checksum\": $checksum,"
        lappend lines "      \"prob_sum_q16\": $prob_sum_q16,"
        lappend lines "      \"prob_sum\": $prob_sum,"
        lappend lines "      \"probs_q16\": \[$probs_q16\]"
        lappend lines "    }$comma"
    }
}

proc format_result_json {base} {
    set magic [read_word [expr {$base + 0}]]
    set version [read_word [expr {$base + 4}]]
    set status [read_word [expr {$base + 8}]]
    set row_count [read_word [expr {$base + 12}]]
    set n_start [read_word [expr {$base + 16}]]
    set n_end [read_word [expr {$base + 20}]]
    set n_step [read_word [expr {$base + 24}]]
    set iterations [read_word [expr {$base + 28}]]
    set cpu_hz [read_word [expr {$base + 32}]]
    set input_mode [read_word [expr {$base + 36}]]
    set routine_id [read_word [expr {$base + 40}]]
    set timer_id [read_word [expr {$base + 44}]]
    set total_checksum [read_word [expr {$base + 48}]]
    set probe_count [read_word [expr {$base + 52}]]
    set probe_max_n [read_word [expr {$base + 56}]]
    set sctlr [read_word [expr {$base + 60}]]

    set lines {}
    lappend lines "{"
    lappend lines "  \"metadata\": {"
    lappend lines "    \"magic\": $magic,"
    lappend lines "    \"version\": $version,"
    lappend lines "    \"status\": $status,"
    lappend lines "    \"row_count\": $row_count,"
    lappend lines "    \"n_start\": $n_start,"
    lappend lines "    \"n_end\": $n_end,"
    lappend lines "    \"n_step\": $n_step,"
    lappend lines "    \"iterations\": $iterations,"
    lappend lines "    \"cpu_hz\": $cpu_hz,"
    lappend lines "    \"input_mode\": $input_mode,"
    lappend lines "    \"routine_id\": $routine_id,"
    lappend lines "    \"timer_id\": $timer_id,"
    lappend lines "    \"total_checksum\": $total_checksum,"
    lappend lines "    \"probe_count\": $probe_count,"
    lappend lines "    \"probe_max_n\": $probe_max_n,"
    lappend lines "    \"sctlr\": $sctlr,"
    lappend lines "    \"sctlr_mmu\": [json_bool [expr {($sctlr & 0x00000001) != 0}]],"
    lappend lines "    \"sctlr_dcache\": [json_bool [expr {($sctlr & 0x00000004) != 0}]],"
    lappend lines "    \"sctlr_branch_prediction\": [json_bool [expr {($sctlr & 0x00000800) != 0}]],"
    lappend lines "    \"sctlr_icache\": [json_bool [expr {($sctlr & 0x00001000) != 0}]]"
    lappend lines "  },"
    lappend lines "  \"rows\": \["

    set rows_base [expr {$base + ($::HEADER_WORDS * 4)}]
    for {set i 0} {$i < $row_count} {incr i} {
        set row_base [expr {$rows_base + ($i * $::ROW_WORDS * 4)}]
        set row [dict create \
            n [read_word [expr {$row_base + 0}]] \
            iterations [read_word [expr {$row_base + 4}]] \
            cycles_total [read_word [expr {$row_base + 8}]] \
            cycles_avg_q16 [read_word [expr {$row_base + 12}]] \
            max_x_q16 [to_s32 [read_word [expr {$row_base + 16}]]] \
            max_x [q16_float [read_word [expr {$row_base + 16}]]] \
            exp_sum_q16 [to_s32 [read_word [expr {$row_base + 20}]]] \
            exp_sum [q16_float [read_word [expr {$row_base + 20}]]] \
            prob_sum_q16 [to_s32 [read_word [expr {$row_base + 24}]]] \
            prob_sum [q16_float [read_word [expr {$row_base + 24}]]] \
            shift [to_s32 [read_word [expr {$row_base + 28}]]] \
            checksum [read_word [expr {$row_base + 32}]] \
            p_first_q16 [to_s32 [read_word [expr {$row_base + 36}]]] \
            p_mid_q16 [to_s32 [read_word [expr {$row_base + 40}]]] \
            p_last_q16 [to_s32 [read_word [expr {$row_base + 44}]]] \
            input_first_q16 [to_s32 [read_word [expr {$row_base + 48}]]] \
            input_last_q16 [to_s32 [read_word [expr {$row_base + 52}]]] \
        ]
        set comma [expr {$i == ($row_count - 1) ? "" : ","}]
        append_json_row lines $row $comma
    }

    lappend lines "  \],"
    lappend lines "  \"probes\": \["

    set max_rows [expr {(($n_end - $n_start) / $n_step) + 1}]
    set probes_base [expr {$base + ($::HEADER_WORDS * 4) + ($max_rows * $::ROW_WORDS * 4)}]
    for {set i 0} {$i < $probe_count} {incr i} {
        set probe_base [expr {$probes_base + ($i * $::PROBE_WORDS * 4)}]
        set prob_count [read_word [expr {$probe_base + 4}]]
        set probs {}
        for {set j 0} {$j < $probe_max_n} {incr j} {
            lappend probs [to_s32 [read_word [expr {$probe_base + 16 + ($j * 4)}]]]
        }
        set probe [dict create \
            n [read_word [expr {$probe_base + 0}]] \
            prob_count $prob_count \
            checksum [read_word [expr {$probe_base + 8}]] \
            prob_sum_q16 [to_s32 [read_word [expr {$probe_base + 12}]]] \
            prob_sum [q16_float [read_word [expr {$probe_base + 12}]]] \
            probs_q16 [join $probs {, }] \
        ]
        set comma [expr {$i == ($probe_count - 1) ? "" : ","}]
        append_json_probe lines $probe $comma
    }

    lappend lines "  \]"
    lappend lines "}"
    return [join $lines "\n"]
}

proc main {argv} {
    array set opts [parse_args $argv]

    if {![file exists $opts(elf)]} {
        error "ELF not found: $opts(elf)"
    }
    if {!$opts(skip_fpga) && ![file exists $opts(bit)]} {
        error "Bitstream not found: $opts(bit)"
    }
    if {!$opts(skip_ps_init) && ![file exists $opts(ps7_init)]} {
        error "ps7_init.tcl not found: $opts(ps7_init)"
    }

    puts stderr "Connecting to hw_server..."
    connect
    wait_for_debug_targets 5000
    wait_for_target_patterns $::PS_TARGET_PATTERNS 15000

    puts stderr "Selecting PS debug target..."
    set ps_name [select_target_by_patterns $::PS_TARGET_PATTERNS]
    puts stderr "Using PS target: $ps_name"
    if {!$opts(skip_system_reset)} {
        puts stderr "Resetting system..."
        rst -system
        after 1000
    } else {
        puts stderr "Skipping system reset."
    }

    if {!$opts(skip_fpga)} {
        puts stderr "Programming PL bitstream for board bring-up..."
        wait_for_target_patterns $::FPGA_TARGET_PATTERNS 15000
        set fpga_name [select_target_by_patterns $::FPGA_TARGET_PATTERNS]
        puts stderr "Using FPGA target: $fpga_name"
        fpga -file $opts(bit)
        after 500
    } else {
        puts stderr "Skipping PL bitstream download."
    }

    select_target_by_patterns $::PS_TARGET_PATTERNS
    if {!$opts(skip_ps_init)} {
        puts stderr "Running ps7_init/ps7_post_config..."
        uplevel #0 [list source $opts(ps7_init)]
        ps7_init
        ps7_post_config
    } else {
        puts stderr "Skipping ps7_init/ps7_post_config."
    }

    configparams force-mem-accesses 1

    puts stderr "Selecting Cortex-A9 #0 for ELF download..."
    set core_name [select_target_by_patterns $::CORE0_TARGET_PATTERNS]
    puts stderr "Using CPU target: $core_name"
    puts stderr "Stopping CPU before result clear and ELF download..."
    catch {stop}
    catch {rst -processor -stop -clear-registers}
    catch {stop}
    after 100

    write_word $opts(result_base) 0

    puts stderr "Downloading ARM benchmark ELF..."
    dow -bypass-cache-sync $opts(elf)
    puts stderr "Starting ARM benchmark..."
    con

    if {$opts(stop_before_readback)} {
        puts stderr "Waiting $opts(post_run_wait_ms) ms before stopping CPU for readback..."
        after $opts(post_run_wait_ms)
        select_target_by_patterns $::CORE0_TARGET_PATTERNS
        catch {stop}
        after 100
        puts stderr "Selecting PS debug target for stopped readback..."
        select_target_by_patterns $::PS_TARGET_PATTERNS
        set magic [read_word $opts(result_base)]
        if {$magic != $::RESULT_MAGIC} {
            error "ARM result magic not present after stopped readback wait at [format 0x%08X $opts(result_base)]"
        }
    } else {
        puts stderr "Selecting PS debug target for result polling..."
        select_target_by_patterns $::PS_TARGET_PATTERNS
        wait_for_magic $opts(result_base) $opts(timeout_ms)
    }
    puts [format_result_json $opts(result_base)]
}

main $argv
