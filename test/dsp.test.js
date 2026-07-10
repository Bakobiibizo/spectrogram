import assert from "node:assert/strict";
import test from "node:test";

import { analyzeChannels, computeSpectrogram, makeWindow } from "../src/dsp.js";

const options = { fftSize: 512, overlap: 50, windowType: "hann" };

test("window functions validate their inputs", () => {
  assert.equal(makeWindow(512, "hann").length, 512);
  assert.throws(() => makeWindow(1, "hann"), /at least 2/);
  assert.throws(() => makeWindow(512, "unknown"), /Unknown window/);
});

test("a sine wave peaks near its source frequency", () => {
  const sampleRate = 8192;
  const frequency = 1024;
  const samples = Float32Array.from(
    { length: sampleRate },
    (_, index) => Math.sin((2 * Math.PI * frequency * index) / sampleRate)
  );
  const result = computeSpectrogram(samples, sampleRate, options);
  const firstFrame = result.magnitudes.subarray(0, result.binCount);
  let peakBin = 0;
  for (let bin = 1; bin < firstFrame.length; bin++) {
    if (firstFrame[bin] > firstFrame[peakBin]) peakBin = bin;
  }
  assert.ok(Math.abs((peakBin * sampleRate) / options.fftSize - frequency) <= sampleRate / options.fftSize);
  assert.equal(result.frameCount, 31);
  assert.equal(result.binCount, 257);
});

test("channel analysis preserves stereo lanes and reports completion", () => {
  const samples = new Float32Array(1024);
  const progress = [];
  const result = analyzeChannels({ channels: [samples, samples], sampleRate: 8000 }, options, (value) => progress.push(value));
  assert.equal(result.channels.length, 2);
  assert.equal(result.duration, 0.128);
  assert.equal(progress.at(-1), 1);
});

test("analysis rejects invalid audio and options", () => {
  assert.throws(() => analyzeChannels({ channels: [], sampleRate: 8000 }, options), /no channels/);
  assert.throws(() => computeSpectrogram(new Float32Array(), 8000, options), /empty/);
  assert.throws(() => computeSpectrogram(new Float32Array(10), 8000, { ...options, overlap: 100 }), /Overlap/);
  assert.throws(
    () => computeSpectrogram(new Float32Array(3_000_000), 48000, { ...options, overlap: 93.75 }),
    /too large/
  );
});
