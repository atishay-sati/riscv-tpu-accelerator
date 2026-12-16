## ============================================================
## BASYS 3 CONSTRAINT FILE
## ============================================================

## 100 MHz onboard clock
set_property PACKAGE_PIN W5 [get_ports clk]
set_property IOSTANDARD LVCMOS33 [get_ports clk]
create_clock -period 10.000 -name sys_clk [get_ports clk]

## Reset button (BTNC, active high)
set_property PACKAGE_PIN U18 [get_ports reset]
set_property IOSTANDARD LVCMOS33 [get_ports reset]

## USB UART
set_property PACKAGE_PIN B18 [get_ports uart_rx_pin]
set_property IOSTANDARD LVCMOS33 [get_ports uart_rx_pin]

set_property PACKAGE_PIN A18 [get_ports uart_tx_pin]
set_property IOSTANDARD LVCMOS33 [get_ports uart_tx_pin]

## Predicted class LEDs
set_property PACKAGE_PIN U16 [get_ports {predicted_class[0]}]
set_property PACKAGE_PIN E19 [get_ports {predicted_class[1]}]
set_property PACKAGE_PIN U19 [get_ports {predicted_class[2]}]
set_property PACKAGE_PIN V19 [get_ports {predicted_class[3]}]
set_property PACKAGE_PIN W18 [get_ports {predicted_class[4]}]

set_property IOSTANDARD LVCMOS33 [get_ports {predicted_class[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {predicted_class[1]}]
set_property IOSTANDARD LVCMOS33 [get_ports {predicted_class[2]}]
set_property IOSTANDARD LVCMOS33 [get_ports {predicted_class[3]}]
set_property IOSTANDARD LVCMOS33 [get_ports {predicted_class[4]}]

## System status LEDs
set_property PACKAGE_PIN U15 [get_ports controller_busy]
set_property PACKAGE_PIN U14 [get_ports tpu_busy]
set_property PACKAGE_PIN V14 [get_ports packet_done]
set_property PACKAGE_PIN V13 [get_ports packet_error]

set_property IOSTANDARD LVCMOS33 [get_ports controller_busy]
set_property IOSTANDARD LVCMOS33 [get_ports tpu_busy]
set_property IOSTANDARD LVCMOS33 [get_ports packet_done]
set_property IOSTANDARD LVCMOS33 [get_ports packet_error]

## Asynchronous external I/O timing exceptions
## (Button, UART serial lines, and indicator LEDs are asynchronous
##  to the 100 MHz internal system clock.)
set_false_path -from [get_ports reset]
set_false_path -from [get_ports uart_rx_pin]
set_false_path -to [get_ports uart_tx_pin]
set_false_path -to [get_ports {predicted_class[*]}]
set_false_path -to [get_ports controller_busy]
set_false_path -to [get_ports tpu_busy]
set_false_path -to [get_ports packet_done]
set_false_path -to [get_ports packet_error]

## FPGA configuration voltage & Quad-SPI flash settings
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
set_property BITSTREAM.CONFIG.SPI_BUSWIDTH 4 [current_design]

## Output loading
set_load 5.000 [all_outputs]
