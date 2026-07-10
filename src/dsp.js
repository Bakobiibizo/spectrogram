export const FFT_SIZES = [512, 1024, 2048, 4096, 8192, 16384];
export const OVERLAPS = [50, 75, 87.5, 93.75];
export const WINDOWS = ["hann", "blackman-harris", "hamming", "flat-top"];
const MAX_SPECTROGRAM_CELLS = 20_000_000;

export function makeWindow(size, type) {
  if (!Number.isInteger(size) || size < 2) throw new Error("Window size must be at least 2");
  if (!WINDOWS.includes(type)) throw new Error(`Unknown window type: ${type}`);
  const values = new Float32Array(size);
  const n1 = size - 1;
  for (let n = 0; n < size; n++) {
    const a = (2 * Math.PI * n) / n1;
    if (type === "blackman-harris") {
      values[n] = 0.35875 - 0.48829 * Math.cos(a) + 0.14128 * Math.cos(2 * a) - 0.01168 * Math.cos(3 * a);
    } else if (type === "hamming") {
      values[n] = 0.54 - 0.46 * Math.cos(a);
    } else if (type === "flat-top") {
      values[n] = 1 - 1.93 * Math.cos(a) + 1.29 * Math.cos(2 * a) - 0.388 * Math.cos(3 * a) + 0.0322 * Math.cos(4 * a);
    } else {
      values[n] = 0.5 - 0.5 * Math.cos(a);
    }
  }
  return values;
}

function fft(real, imag) {
  const n = real.length;
  let j = 0;
  for (let i = 1; i < n - 1; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const angle = step * k;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const even = start + k;
        const odd = even + half;
        const tr = wr * real[odd] - wi * imag[odd];
        const ti = wr * imag[odd] + wi * real[odd];
        real[odd] = real[even] - tr;
        imag[odd] = imag[even] - ti;
        real[even] += tr;
        imag[even] += ti;
      }
    }
  }
}

export function computeSpectrogram(samples, sampleRate, options, onProgress) {
  if (!(samples instanceof Float32Array) || samples.length === 0) throw new Error("Audio channel is empty");
  if (!(sampleRate > 0)) throw new Error("Sample rate must be positive");
  const fftSize = options.fftSize;
  if (!FFT_SIZES.includes(fftSize)) throw new Error(`Unsupported FFT size: ${fftSize}`);
  if (!(options.overlap >= 0 && options.overlap < 100)) throw new Error("Overlap must be between 0 and 100");
  const hopSize = Math.max(1, Math.round(fftSize * (1 - options.overlap / 100)));
  const frameCount = Math.max(1, Math.floor((samples.length - fftSize) / hopSize) + 1);
  const binCount = fftSize / 2 + 1;
  if (frameCount * binCount > MAX_SPECTROGRAM_CELLS) {
    throw new Error("Analysis is too large for browser memory; increase FFT size, reduce overlap, or use a shorter file");
  }
  const magnitudes = new Float32Array(frameCount * binCount);
  const win = makeWindow(fftSize, options.windowType);
  const real = new Float32Array(fftSize);
  const imag = new Float32Array(fftSize);
  let maxDb = -Infinity;
  let minDb = Infinity;
  for (let frame = 0; frame < frameCount; frame++) {
    real.fill(0);
    imag.fill(0);
    const start = frame * hopSize;
    for (let i = 0; i < fftSize; i++) real[i] = (samples[start + i] || 0) * win[i];
    fft(real, imag);
    const offset = frame * binCount;
    for (let bin = 0; bin < binCount; bin++) {
      const db = 20 * Math.log10(Math.max(Math.hypot(real[bin], imag[bin]) / fftSize, 1e-12));
      magnitudes[offset + bin] = db;
      maxDb = Math.max(maxDb, db);
      minDb = Math.min(minDb, db);
    }
    if (frame % 64 === 0) onProgress?.(frame / frameCount);
  }
  onProgress?.(1);
  return { magnitudes, frameCount, binCount, hopSize, fftSize, sampleRate, duration: samples.length / sampleRate, maxDb, minDb, nyquist: sampleRate / 2 };
}

export function analyzeChannels(source, options, onProgress) {
  if (!source.channels?.length) throw new Error("Audio has no channels");
  const channels = source.channels.map((samples, index) =>
    computeSpectrogram(samples, source.sampleRate, options, (value) => onProgress?.((index + value) / source.channels.length))
  );
  const first = channels[0];
  return {
    channels,
    frameCount: first.frameCount,
    binCount: first.binCount,
    hopSize: first.hopSize,
    fftSize: first.fftSize,
    sampleRate: first.sampleRate,
    duration: first.duration,
    maxDb: Math.max(...channels.map((channel) => channel.maxDb)),
    minDb: Math.min(...channels.map((channel) => channel.minDb)),
    nyquist: first.nyquist
  };
}
