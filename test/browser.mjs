import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { access, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { chromium } from "playwright";

const port = 4179;
const url = `http://127.0.0.1:${port}`;
const audioPath = process.env.AUDIO_SAMPLE || join(tmpdir(), "spectrogram-browser-test.wav");
if (!process.env.AUDIO_SAMPLE) await writeFile(audioPath, makeToneWav());
await access(audioPath);

function makeToneWav() {
  const sampleRate = 8000;
  const sampleCount = sampleRate;
  const dataSize = sampleCount * 2;
  const buffer = Buffer.alloc(44 + dataSize);
  buffer.write("RIFF", 0);
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write("WAVEfmt ", 8);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * 2, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write("data", 36);
  buffer.writeUInt32LE(dataSize, 40);
  for (let index = 0; index < sampleCount; index++) {
    buffer.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * index) / sampleRate) * 16000), 44 + index * 2);
  }
  return buffer;
}

const server = spawn("npm", ["run", "dev", "--", "--host", "127.0.0.1", "--port", String(port)], {
  stdio: "ignore"
});

try {
  for (let attempt = 0; attempt < 60; attempt++) {
    try {
      if ((await fetch(url)).ok) break;
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 250));
  }

  const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome", headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await page.goto(url);
  await page.locator('input[type="file"]').setInputFiles(audioPath);
  await page.locator(".busy").waitFor({ state: "hidden", timeout: 120_000 });
  assert.match(await page.locator(".statusbar").innerText(), /frames/);
  const pixels = await page.locator("canvas").evaluate((canvas) => {
    const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    let colored = 0;
    for (let index = 0; index < data.length; index += 64) {
      if (data[index] || data[index + 1] || data[index + 2]) colored++;
    }
    return colored;
  });
  assert.ok(pixels > 100, `Expected a rendered spectrogram, found ${pixels} colored samples`);

  await page.setViewportSize({ width: 390, height: 844 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  assert.ok(overflow <= 1, `Mobile layout overflows horizontally by ${overflow}px`);
  await browser.close();
} finally {
  server.kill("SIGTERM");
}
