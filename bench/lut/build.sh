#!/bin/sh
cd "$(dirname "$0")" && clang -O2 -fobjc-arc bench.m -framework Metal -framework Foundation -o bench
