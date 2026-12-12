#!/bin/sh
# Installs HaqEngine for the current user. Run on the Steam Deck from the unpacked release folder.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
lib="$HOME/.local/lib"
layers="$HOME/.local/share/vulkan/implicit_layer.d"
mkdir -p "$lib" "$layers"
cp "$here/libhaqengine.so" "$lib/libhaqengine.so.new"
mv -f "$lib/libhaqengine.so.new" "$lib/libhaqengine.so"
json_path="$(printf '%s' "$lib/libhaqengine.so" | sed 's/[\\"]/\\&/g')"
JSON_PATH="$json_path" awk '{ i = index($0, "@LIBRARY_PATH@"); if (i) $0 = substr($0, 1, i - 1) ENVIRON["JSON_PATH"] substr($0, i + 14); print }' \
  "$here/haqengine.json.in" > "$layers/haqengine.json.new"
mv -f "$layers/haqengine.json.new" "$layers/haqengine.json"
echo "HaqEngine installed. Steam launch options: ENABLE_GAMESCOPE_WSI=0 HAQENGINE=1 HAQENGINE_MULTIPLIER=2 %command%"
