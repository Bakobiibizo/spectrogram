# Spectrogram Generator

A browser-based offline spectrogram renderer for high-detail audio inspection.

## Features

- Drag-and-drop audio loading through the Web Audio decoder
- Stereo-aware rendering with separate channel lanes when available
- Radix-2 FFT with Hann, Hamming, Blackman-Harris, and flat-top windows
- Adjustable FFT size, overlap, dB range, ceiling, gamma, palette, and log-frequency display
- Canvas rendering with interpolation, playback playhead, zoom controls, and PNG export
- Worker-based analysis so long FFT computations do not block the controls
- Deterministic DSP tests and browser-level canvas validation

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

## Verify

```bash
npm ci
npm test
npm run build
npm audit --audit-level=high
npm run test:browser
AUDIO_SAMPLE=/path/to/audio.wav npm run test:browser
```

All decoding and analysis happens in the browser. Audio is never uploaded.
