# ZedBoard run: measured results

Board: ZedBoard (Zynq-7020, xc7z020clg484-1).
- Cortex-A9 runs at 666 MHz, standalone, built with Vitis 2020.2 (Release configuration).
- The LeNet-5 accelerator in the PL runs at 100 MHz (FCLK_CLK0).

Files: `prebuilt/zed_lenet.bit`, `prebuilt/zed_lenet.xsa` and `prebuilt/zed_app.elf`. The program was started with `run_on_board.tcl`.

## Terminal output (UART, 115200 8N1)

```
=== Cortex-A9 software baseline ===
SW LeNet-5 (float): 100/100 correct, 3969.4 us per inference
SW 224x224 3x3 layer: 7813.2 us (checksum -229)
SW 56x56 3x3 64->64 layer: 776996.4 us (checksum -90654)

=== PL accelerator (LeNet-5) ===
PL LeNet-5: 100/100 correct, latency per inference: mean 509.07 us, min 508.92, max 509.27
(includes the AXI read of the 1 KB image; clock 666 MHz)

=== Power measurement ===
Read the 12 V current now for the IDLE value (10 s)...
Accelerator running continuously for 60 s: read the current now.
  117748 inferences (509.56 us each)
Software LeNet-5 running continuously for 60 s: read the current now.
  15126 inferences (3966.68 us each)
Done.
```

The "clock 666 MHz" line is the Cortex-A9 clock used for the timer. The PL runs at 100 MHz.

## Summary

| | Software (Cortex-A9) | PL accelerator |
|---|---|---|
| LeNet-5 accuracy, 100 MNIST test images | 100/100 | 100/100 |
| LeNet-5 latency per image | 3,969.4 µs | 509.07 µs (mean; min 508.92, max 509.27) |
| Continuous run, 60 s | 15,126 images (3,966.68 µs each) | 117,748 images (509.56 µs each) |
| Speed-up | 1× | 7.8× |

The HLS estimate for the ZedBoard LeNet-5 core (`lenet_zed`) is 46,984 to 61,521 cycles at 100 MHz, which is 470 to 615 µs. The range comes from data-dependent AXI and dataflow stalls. The measured 509 µs falls inside it, and includes the AXI transfer of the image and the driver start/stop.

## Board power (12 V input, J21 shunt)

J21 is across the 10 mΩ current-sense resistor in the 12 V input. The readings were taken with a multimeter on the 200 mV DC range.

| Phase | J21 voltage | Current (= mV / 10) | Power (= 12 V × I) |
|---|---|---|---|
| Idle | 2.6 mV | 0.26 A | 3.1 W |
| Accelerator running (60 s) | 2.6 mV | 0.26 A | 3.1 W |
| Software LeNet-5 running (60 s) | 2.6 mV | 0.26 A | 3.1 W |

The three readings are equal at the meter's 0.1 mV resolution, which is about 0.12 W at 12 V. The difference in board power between idle, accelerator and software runs is therefore below 0.12 W.

The Vivado vectorless estimate for the whole Zynq device, PS included, is 2.127 W (`reports/lenet_zed/zedboard_system`). The board figure also includes the DDR3 memory, regulators, USB/UART, Ethernet PHY and LEDs.

Energy per image at 3.12 W board power (2.6 mV / 10 mΩ × 12 V):
- Accelerator: 3.12 W × 509.1 µs ≈ 1.6 mJ
- Software: 3.12 W × 3,969.4 µs ≈ 12.4 mJ
