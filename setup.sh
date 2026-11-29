#!/usr/bin/env bash
# One-time setup for rendering Shorts in a fresh Linux session (cloud sessions included).
set -e
pip install -q kokoro-onnx soundfile numpy pillow 2>&1 | grep -v -i "warning" || true
command -v ffmpeg >/dev/null || (apt-get install -y -q ffmpeg >/dev/null 2>&1 || (apt-get update -q >/dev/null && apt-get install -y -q ffmpeg >/dev/null))
K=${KOKORO_DIR:-$HOME/.cache/shorts/kokoro}; mkdir -p "$K"
U=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
[ -s "$K/kokoro-v1.0.onnx" ] || curl -sL -o "$K/kokoro-v1.0.onnx" $U/kokoro-v1.0.onnx
[ -s "$K/voices-v1.0.bin" ] || curl -sL -o "$K/voices-v1.0.bin" $U/voices-v1.0.bin
SD=$HOME/.cache/shorts/samples
if [ ! -d "$SD/salamander" ]; then
  mkdir -p "$SD" && cd "$SD"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Tonejs/audio tonejs-audio
  (cd tonejs-audio && git sparse-checkout set salamander) && ln -sfn "$SD/tonejs-audio/salamander" "$SD/salamander"
fi
ls -la "$K" "$SD/salamander/" | head -5
echo "setup ok"
