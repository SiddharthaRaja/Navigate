#!/bin/sh
# Build the two search libraries (Linux x86-64). engine.py runs this by itself if the ready-made ones don't load.
cd "$(dirname "$0")"
F="-O3 -march=${1:-x86-64-v3} -ffast-math -fno-finite-math-only -fopenmp -std=c++17 -shared -fPIC"
g++ $F rank.cpp dens.cpp qs.cpp -o rank.so && g++ $F topk.cpp -o topk.so
