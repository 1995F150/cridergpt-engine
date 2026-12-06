#!/bin/bash
set -euo pipefail
umask 077
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
toolchain=$(realpath -- "$1")
out=$2
mkdir -p -- "$out"
temp=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -r -- "$temp"' EXIT
"$toolchain/usr/bin/glslangValidator" -V "$source_dir/benchmark.comp" -o "$temp/benchmark.spv"
"$toolchain/usr/bin/glslangValidator" -V "$source_dir/transformer.comp" -o "$temp/transformer.spv"
"$toolchain/usr/bin/glslangValidator" -V "$source_dir/attention_backward.comp" -o "$temp/attention_backward.spv"
c++ -std=c++17 -O2 -I "$toolchain/usr/include" "$source_dir/benchmark.cpp" \
    -Wl,-l:libvulkan.so.1 -o "$temp/benchmark"
install -m 700 "$temp/benchmark" "$out/benchmark"
install -m 600 "$temp/benchmark.spv" "$out/benchmark.spv"
install -m 600 "$temp/transformer.spv" "$out/transformer.spv"
install -m 600 "$temp/attention_backward.spv" "$out/attention_backward.spv"
"$toolchain/usr/bin/glslangValidator" -V "$source_dir/andromeda_layer.comp" -o "$temp/andromeda_layer.spv"
install -m 600 "$temp/andromeda_layer.spv" "$out/andromeda_layer.spv"
"$toolchain/usr/bin/glslangValidator" -V "$source_dir/adapter_step.comp" -o "$temp/adapter_step.spv"
install -m 600 "$temp/adapter_step.spv" "$out/adapter_step.spv"
