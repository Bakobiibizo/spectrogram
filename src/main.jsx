import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Download,
  FileAudio,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  ZoomIn,
  ZoomOut
} from "lucide-react";
import "./styles.css";
import { FFT_SIZES, OVERLAPS, WINDOWS } from "./dsp.js";

const PALETTES = ["inferno", "magma", "turbo", "ice", "rx"];

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return "0:00.000";
  const minutes = Math.floor(seconds / 60);
  const sec = seconds - minutes * 60;
  return `${minutes}:${sec.toFixed(3).padStart(6, "0")}`;
}

function formatHz(hz) {
  if (hz >= 1000) return `${(hz / 1000).toFixed(hz >= 10000 ? 0 : 1)} kHz`;
  return `${Math.round(hz)} Hz`;
}

function extractChannels(audioBuffer) {
  const channelCount = Math.min(2, audioBuffer.numberOfChannels);
  const channels = [];
  for (let channel = 0; channel < channelCount; channel++) {
    channels.push(new Float32Array(audioBuffer.getChannelData(channel)));
  }
  return channels.length ? channels : [new Float32Array(audioBuffer.length)];
}

function paletteColor(name, t) {
  t = clamp(t, 0, 1);
  if (name === "ice") {
    return interpolateStops(
      [
        [0.0, [2, 6, 23]],
        [0.18, [13, 45, 82]],
        [0.42, [28, 119, 156]],
        [0.7, [142, 217, 205]],
        [1.0, [252, 255, 246]]
      ],
      t
    );
  }
  if (name === "turbo") {
    return interpolateStops(
      [
        [0.0, [48, 18, 59]],
        [0.16, [43, 101, 184]],
        [0.34, [34, 190, 168]],
        [0.55, [160, 226, 52]],
        [0.76, [246, 163, 35]],
        [1.0, [122, 4, 3]]
      ],
      t
    );
  }
  if (name === "magma") {
    return interpolateStops(
      [
        [0.0, [0, 0, 4]],
        [0.22, [59, 15, 112]],
        [0.48, [140, 41, 129]],
        [0.75, [221, 81, 58]],
        [1.0, [252, 253, 191]]
      ],
      t
    );
  }
  if (name === "rx") {
    return interpolateStops(
      [
        [0.0, [2, 5, 8]],
        [0.1, [3, 12, 22]],
        [0.24, [6, 34, 47]],
        [0.42, [95, 68, 29]],
        [0.62, [190, 101, 24]],
        [0.82, [248, 149, 38]],
        [1.0, [255, 243, 165]]
      ],
      t
    );
  }
  return interpolateStops(
    [
      [0.0, [0, 0, 4]],
      [0.18, [31, 12, 72]],
      [0.4, [121, 28, 109]],
      [0.66, [217, 84, 38]],
      [0.86, [249, 171, 51]],
      [1.0, [252, 255, 164]]
    ],
    t
  );
}

function interpolateStops(stops, t) {
  for (let i = 0; i < stops.length - 1; i++) {
    const [aPos, a] = stops[i];
    const [bPos, b] = stops[i + 1];
    if (t >= aPos && t <= bPos) {
      const local = (t - aPos) / (bPos - aPos);
      return [
        Math.round(a[0] + (b[0] - a[0]) * local),
        Math.round(a[1] + (b[1] - a[1]) * local),
        Math.round(a[2] + (b[2] - a[2]) * local)
      ];
    }
  }
  return stops[stops.length - 1][1];
}

function renderSpectrogram(canvas, spec, view, settings) {
  if (!canvas || !spec) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.floor(rect.width * dpr));
  const height = Math.max(1, Math.floor(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d", { alpha: false });
  const image = ctx.createImageData(width, height);
  const data = image.data;
  const startFrame = Math.floor(view.start * (spec.frameCount - 1));
  const endFrame = Math.max(startFrame + 1, Math.ceil(view.end * (spec.frameCount - 1)));
  const visibleFrames = endFrame - startFrame;
  const lanes = spec.channels || [spec];
  const laneGap = lanes.length > 1 ? Math.max(4, Math.round(6 * dpr)) : 0;
  const laneHeight = Math.floor((height - laneGap * (lanes.length - 1)) / lanes.length);
  const lowHz = Math.max(10, settings.lowHz);
  const highHz = Math.min(spec.nyquist, settings.highHz);
  const minLog = Math.log10(lowHz);
  const maxLog = Math.log10(highHz);
  const dbFloor = settings.dbCeil - settings.dbRange;

  for (let x = 0; x < width; x++) {
    const frameFloat = startFrame + (x / Math.max(1, width - 1)) * visibleFrames;
    const frame = clamp(Math.round(frameFloat), 0, spec.frameCount - 1);
    for (let y = 0; y < height; y++) {
      const lane = Math.floor(y / Math.max(1, laneHeight + laneGap));
      const laneTop = lane * (laneHeight + laneGap);
      if (lane >= lanes.length || y - laneTop >= laneHeight) {
        const i = (y * width + x) * 4;
        data[i] = 0;
        data[i + 1] = 0;
        data[i + 2] = 0;
        data[i + 3] = 255;
        continue;
      }
      const channel = lanes[lane];
      const yNorm = 1 - (y - laneTop) / Math.max(1, laneHeight - 1);
      const hz = settings.logScale
        ? 10 ** (minLog + yNorm * (maxLog - minLog))
        : lowHz + yNorm * (highHz - lowHz);
      const binFloat = (hz / spec.nyquist) * (spec.binCount - 1);
      const binA = clamp(Math.floor(binFloat), 0, spec.binCount - 1);
      const binB = clamp(binA + 1, 0, spec.binCount - 1);
      const binMix = binFloat - binA;
      const v0 = channel.magnitudes[frame * spec.binCount + binA];
      const v1 = channel.magnitudes[frame * spec.binCount + binB];
      const db = v0 + (v1 - v0) * binMix;
      const norm = Math.pow(clamp((db - dbFloor) / settings.dbRange, 0, 1), settings.gamma);
      const [r, g, b] = paletteColor(settings.palette, norm);
      const i = (y * width + x) * 4;
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

function App() {
  const canvasRef = useRef(null);
  const audioRef = useRef(null);
  const sourceRef = useRef(null);
  const [audio, setAudio] = useState(null);
  const [fileName, setFileName] = useState("");
  const [error, setError] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playTime, setPlayTime] = useState(0);
  const [sourceVersion, setSourceVersion] = useState(0);
  const [view, setView] = useState({ start: 0, end: 1 });
  const [settings, setSettings] = useState({
    fftSize: 2048,
    overlap: 87.5,
    windowType: "hamming",
    dbRange: 95,
    dbCeil: -23,
    gamma: 1.52,
    palette: "rx",
    logScale: true,
    lowHz: 20,
    highHz: 20000
  });

  const visibleDuration = audio ? (view.end - view.start) * audio.duration : 0;
  const analysisKey = `${settings.fftSize}:${settings.overlap}:${settings.windowType}`;
  const laneCount = audio?.channels.length || 1;

  useEffect(() => {
    if (!audio) return;
    const targetHigh = Math.min(audio.nyquist, settings.highHz);
    if (targetHigh !== settings.highHz) {
      setSettings((current) => ({ ...current, highHz: targetHigh }));
    }
  }, [audio]);

  useEffect(() => {
    const source = sourceRef.current;
    if (!source) return;
    const worker = new Worker(new URL("./analysis.worker.js", import.meta.url), { type: "module" });
    setIsBusy(true);
    setProgress(0);
    worker.onmessage = ({ data }) => {
      if (data.type === "progress") {
        setProgress(data.progress);
      } else if (data.type === "result") {
        setAudio(data.result);
        setIsBusy(false);
        worker.terminate();
      } else if (data.type === "error") {
        setError(data.message);
        setIsBusy(false);
        worker.terminate();
      }
    };
    worker.onerror = () => {
      setError("The analysis worker stopped unexpectedly.");
      setIsBusy(false);
    };
    worker.postMessage({ source, options: settings });
    return () => {
      worker.terminate();
    };
  }, [analysisKey, sourceVersion]);

  useEffect(() => {
    renderSpectrogram(canvasRef.current, audio, view, settings);
  }, [audio, view, settings]);

  useEffect(() => {
    const onResize = () => renderSpectrogram(canvasRef.current, audio, view, settings);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [audio, view, settings]);

  useEffect(() => {
    let raf = 0;
    const tick = () => {
      if (audioRef.current) setPlayTime(audioRef.current.currentTime || 0);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  async function loadFile(file) {
    if (!file) return;
    setError("");
    setIsBusy(true);
    setProgress(0);
    setFileName(file.name);
    setIsPlaying(false);
    sourceRef.current = null;
    try {
      if (audioRef.current?.src) URL.revokeObjectURL(audioRef.current.src);
      const objectUrl = URL.createObjectURL(file);
      audioRef.current.src = objectUrl;
      const context = new AudioContext();
      const buffer = await file.arrayBuffer();
      const decoded = await context.decodeAudioData(buffer.slice(0));
      await context.close();
      const channels = extractChannels(decoded);
      sourceRef.current = { channels, sampleRate: decoded.sampleRate };
      setAudio(null);
      setSourceVersion((value) => value + 1);
      setView({ start: 0, end: 1 });
      setPlayTime(0);
    } catch (err) {
      sourceRef.current = null;
      setError(err?.message || "Could not decode that audio file.");
      setAudio(null);
    } finally {
      if (!sourceRef.current) setIsBusy(false);
    }
  }

  function recompute(nextSettings) {
    setSettings(nextSettings);
  }

  function handleDrop(event) {
    event.preventDefault();
    loadFile(event.dataTransfer.files?.[0]);
  }

  function togglePlayback() {
    const el = audioRef.current;
    if (!el || !audio) return;
    if (el.paused) {
      if (el.currentTime < view.start * audio.duration || el.currentTime > view.end * audio.duration) {
        el.currentTime = view.start * audio.duration;
      }
      el.play();
      setIsPlaying(true);
    } else {
      el.pause();
      setIsPlaying(false);
    }
  }

  function zoom(multiplier) {
    const center = (view.start + view.end) / 2;
    const span = clamp((view.end - view.start) * multiplier, 0.002, 1);
    const start = clamp(center - span / 2, 0, 1 - span);
    setView({ start, end: start + span });
  }

  function resetView() {
    setView({ start: 0, end: 1 });
  }

  function exportPng() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement("a");
    const safeName = (fileName || "spectrogram").replace(/\.[^.]+$/, "");
    link.download = `${safeName}-spectrogram.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  function seekFromCanvas(event) {
    if (!audio) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = clamp((event.clientX - rect.left) / rect.width, 0, 1);
    const t = (view.start + x * (view.end - view.start)) * audio.duration;
    audioRef.current.currentTime = t;
    setPlayTime(t);
  }

  const playheadPercent = useMemo(() => {
    if (!audio) return -1;
    const norm = playTime / audio.duration;
    if (norm < view.start || norm > view.end) return -1;
    return ((norm - view.start) / (view.end - view.start)) * 100;
  }, [audio, playTime, view]);

  const timeTicks = useMemo(() => {
    if (!audio) return [];
    const count = 9;
    const start = view.start * audio.duration;
    const end = view.end * audio.duration;
    return Array.from({ length: count }, (_, index) => {
      const position = index / (count - 1);
      return {
        position,
        label: `${(start + (end - start) * position).toFixed(visibleDuration < 12 ? 2 : 1)}s`
      };
    });
  }, [audio, view, visibleDuration]);

  const frequencyTicks = useMemo(() => {
    if (!audio) return [];
    const lowHz = Math.max(10, settings.lowHz);
    const highHz = Math.min(audio.nyquist, settings.highHz);
    const minLog = Math.log10(lowHz);
    const maxLog = Math.log10(highHz);
    return [20000, 15000, 10000, 7000, 5000, 3000, 2000, 1500, 1000, 500, 300, 100, 20]
      .filter((hz) => hz >= lowHz && hz <= highHz)
      .map((hz) => {
        const norm = settings.logScale
          ? (Math.log10(hz) - minLog) / (maxLog - minLog)
          : (hz - lowHz) / (highHz - lowHz);
        return {
          hz,
          top: `${(1 - clamp(norm, 0, 1)) * 100}%`
        };
      });
  }, [audio, settings.highHz, settings.logScale, settings.lowHz]);

  return (
    <main className="app" onDragOver={(event) => event.preventDefault()} onDrop={handleDrop}>
      <audio
        ref={audioRef}
        onPause={() => setIsPlaying(false)}
        onPlay={() => setIsPlaying(true)}
        onEnded={() => setIsPlaying(false)}
      />
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><FileAudio size={23} /></div>
          <div>
            <h1>Spectrogram Generator</h1>
            <p>Offline STFT analysis for high-detail spectral images.</p>
          </div>
        </div>

        <label className="dropzone">
          <input
            type="file"
            accept="audio/*,.wav,.aiff,.aif,.flac,.mp3,.m4a,.ogg"
            onChange={(event) => loadFile(event.target.files?.[0])}
          />
          <Upload size={22} />
          <span>{fileName || "Drop or choose audio"}</span>
        </label>

        {isBusy && (
          <div className="progress">
            <div style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
        )}
        {error && <p className="error">{error}</p>}

        <section className="panel">
          <h2><SlidersHorizontal size={16} /> Analysis</h2>
          <Control label="FFT size">
            <select
              value={settings.fftSize}
              onChange={(event) => {
                const next = { ...settings, fftSize: Number(event.target.value) };
                recompute(next);
              }}
            >
              {FFT_SIZES.map((size) => <option key={size}>{size}</option>)}
            </select>
          </Control>
          <Control label="Overlap">
            <select
              value={settings.overlap}
              onChange={(event) => recompute({ ...settings, overlap: Number(event.target.value) })}
            >
              {OVERLAPS.map((value) => <option key={value} value={value}>{value}%</option>)}
            </select>
          </Control>
          <Control label="Window">
            <select
              value={settings.windowType}
              onChange={(event) => recompute({ ...settings, windowType: event.target.value })}
            >
              {WINDOWS.map((value) => <option key={value}>{value}</option>)}
            </select>
          </Control>
        </section>

        <section className="panel">
          <h2>Display</h2>
          <Control label={`Range ${settings.dbRange} dB`}>
            <input
              type="range"
              min="40"
              max="150"
              value={settings.dbRange}
              onChange={(event) => setSettings({ ...settings, dbRange: Number(event.target.value) })}
            />
          </Control>
          <Control label={`Ceiling ${settings.dbCeil} dB`}>
            <input
              type="range"
              min="-80"
              max="0"
              value={settings.dbCeil}
              onChange={(event) => setSettings({ ...settings, dbCeil: Number(event.target.value) })}
            />
          </Control>
          <Control label={`Gamma ${settings.gamma.toFixed(2)}`}>
            <input
              type="range"
              min="0.35"
              max="1.8"
              step="0.01"
              value={settings.gamma}
              onChange={(event) => setSettings({ ...settings, gamma: Number(event.target.value) })}
            />
          </Control>
          <Control label={`Low ${formatHz(settings.lowHz)}`}>
            <input
              type="range"
              min="20"
              max="300"
              step="10"
              value={settings.lowHz}
              onChange={(event) => setSettings({ ...settings, lowHz: Number(event.target.value) })}
            />
          </Control>
          <Control label={`High ${formatHz(settings.highHz)}`}>
            <input
              type="range"
              min="8000"
              max={audio ? Math.round(audio.nyquist) : 24000}
              step="100"
              value={settings.highHz}
              onChange={(event) => setSettings({ ...settings, highHz: Number(event.target.value) })}
            />
          </Control>
          <Control label="Palette">
            <select
              value={settings.palette}
              onChange={(event) => setSettings({ ...settings, palette: event.target.value })}
            >
              {PALETTES.map((value) => <option key={value}>{value}</option>)}
            </select>
          </Control>
          <label className="toggle">
            <input
              type="checkbox"
              checked={settings.logScale}
              onChange={(event) => setSettings({ ...settings, logScale: event.target.checked })}
            />
            <span>Log frequency</span>
          </label>
        </section>
      </aside>

      <section className="workspace">
        <header className="toolbar">
          <button title="Play or pause" onClick={togglePlayback} disabled={!audio}>
            {isPlaying ? <Pause size={18} /> : <Play size={18} />}
          </button>
          <button title="Zoom in" onClick={() => zoom(0.5)} disabled={!audio}><ZoomIn size={18} /></button>
          <button title="Zoom out" onClick={() => zoom(2)} disabled={!audio}><ZoomOut size={18} /></button>
          <button title="Reset view" onClick={resetView} disabled={!audio}><RotateCcw size={18} /></button>
          <button title="Export PNG" onClick={exportPng} disabled={!audio}><Download size={18} /></button>
          <div className="readout">
            <strong>{formatTime(playTime)}</strong>
            <span>{audio ? `${formatTime(view.start * audio.duration)} - ${formatTime(view.end * audio.duration)}` : "No audio loaded"}</span>
          </div>
        </header>

        <div className="spectrogram-shell">
          <div className="freq-axis" style={{ "--lane-count": laneCount }}>
            {Array.from({ length: laneCount }, (_, laneIndex) => (
              <div className="freq-lane" key={laneIndex}>
                {frequencyTicks.map((tick) => (
                  <span key={`${laneIndex}-${tick.hz}`} style={{ top: tick.top }}>
                    {formatHz(tick.hz)}
                  </span>
                ))}
              </div>
            ))}
          </div>
          <div className="plot-column">
            <div className="canvas-wrap" onClick={seekFromCanvas}>
              <canvas ref={canvasRef} />
              {!audio && (
                <div className="empty-state">
                  <FileAudio size={46} />
                  <p>Load an audio file to render a detailed spectrogram.</p>
                </div>
              )}
              {isBusy && <div className="busy">Analyzing {Math.round(progress * 100)}%</div>}
              {playheadPercent >= 0 && <div className="playhead" style={{ left: `${playheadPercent}%` }} />}
            </div>
            <div className="time-axis">
              {timeTicks.map((tick) => (
                <span key={tick.position} style={{ left: `${tick.position * 100}%` }}>
                  {tick.label}
                </span>
              ))}
            </div>
          </div>
        </div>

        <footer className="statusbar">
          <span>{audio ? `${audio.frameCount.toLocaleString()} frames` : "Ready"}</span>
          <span>{audio ? `${audio.fftSize} FFT / ${audio.hopSize} hop` : "Blackman-Harris default"}</span>
          <span>{audio ? `${audio.channels.length} channel${audio.channels.length === 1 ? "" : "s"}` : "PNG export"}</span>
          <span>{audio ? `${visibleDuration.toFixed(2)}s visible` : ""}</span>
        </footer>
      </section>
    </main>
  );
}

function Control({ label, children }) {
  return (
    <label className="control">
      <span>{label}</span>
      {children}
    </label>
  );
}

createRoot(document.getElementById("root")).render(<App />);
