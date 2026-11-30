#!/bin/sh
cd "$(dirname "$0")" \&\& clang -O2 -fobjc-arc mma_bench.m -framework Metal -framework Foundation -o mma_bench
