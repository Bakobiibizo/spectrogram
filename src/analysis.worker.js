import { analyzeChannels } from "./dsp.js";

self.onmessage = ({ data }) => {
  try {
    const result = analyzeChannels(data.source, data.options, (progress) => self.postMessage({ type: "progress", progress }));
    self.postMessage({ type: "result", result });
  } catch (error) {
    self.postMessage({ type: "error", message: error instanceof Error ? error.message : "Analysis failed" });
  }
};
