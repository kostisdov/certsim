#!/bin/sh
# Stage 3 training runs, one after the other (the GPU is the bottleneck: two concurrent runs take
# 2.63 s per step each against 1.32 s alone, so running them in parallel gains nothing).
#
# Pre-registered order was 256, 128, then the capacity variant. As run: 256 finished; 128 was started
# and stopped at block 9 of 140 (coordinator's decision, taken after the test results of N = 64 and
# N = 256 and before any capacity result, see README Stage 3); the capacity variant at N = 256 runs
# next and N = 128 last, if time remains. caffeinate keeps the machine from idle-sleeping (the first
# runs lost most of their wall time to sleep).
set -e
cd "$(dirname "$0")"
# uv run --project ../e3b_fno python train_stage3.py 256 n256 > logs/stage3_train_n256.log 2>&1      # done
caffeinate -i -s uv run --project ../e3b_fno python train_stage3.py 256 n256_modes96 --modes 96,48 > logs/stage3_train_n256_modes96.log 2>&1
caffeinate -i -s uv run --project ../e3b_fno python train_stage3.py 128 n128 > logs/stage3_train_n128.log 2>&1
