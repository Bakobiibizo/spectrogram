# Spectrogram Generator

A browser-based offline spectrogram renderer for high-detail audio inspection.

## Features

- Drag-and-drop audio loading through the Web Audio decoder
- Stereo-aware rendering with separate channel lanes when available
- Radix-2 FFT with Hann, Hamming, Blackman-Harris, and flat-top windows
- Adjustable FFT size, overlap, dB range, ceiling, gamma, palette, and log-frequency display
- Canvas rendering with interpolation, playback playhead, zoom controls, and PNG export

## Run

```bash
npm install
npm run dev -- --port 5173
```

Then open `http://localhost:5173/`.

## Build

```bash
npm run build
```
