"use client";

import { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";

const CLASSES = ["paper", "rock", "scissors"] as const;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

function softmax(logits: Float32Array): number[] {
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits, (v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export default function GestureClassifierPage() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sessionRef = useRef<ort.InferenceSession | null>(null);

  const [status, setStatus] = useState("Loading ONNX model...");
  const [probs, setProbs] = useState<number[]>([0, 0, 0]);
  const [fps, setFps] = useState(0);

  useEffect(() => {
    let animationId: number;
    let stream: MediaStream | null = null;
    let isRunning = true;

    async function init() {
      try {
        // Point WASM binaries to /public
        ort.env.wasm.wasmPaths = "/";
        ort.env.wasm.numThreads = 1;

        const session = await ort.InferenceSession.create(
          "/gesture_mobilenetv2.onnx",
          { executionProviders: ["wasm"] }
        );
        sessionRef.current = session;

        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: "user" },
          audio: false,
        });

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }

        setStatus("Live");
        runLoop();
      } catch (err) {
        setStatus(`Error: ${(err as Error).message}`);
      }
    }

    async function runLoop() {
      if (!isRunning) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const session = sessionRef.current;

      if (video && canvas && session && video.readyState === 4) {
        const start = performance.now();
        const ctx = canvas.getContext("2d", { willReadFrequently: true })!;

        // 1. CenterCrop(400) + Mirror + Resize(224, 224)
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        const cropSize = Math.min(400, vw, vh);
        const sx = (vw - cropSize) / 2;
        const sy = (vh - cropSize) / 2;

        ctx.save();
        ctx.scale(-1, 1);
        ctx.drawImage(video, sx, sy, cropSize, cropSize, -224, 0, 224, 224);
        ctx.restore();

        // 2. Convert RGBA -> Normalized CHW Float32Array [1, 3, 224, 224]
        const { data } = ctx.getImageData(0, 0, 224, 224);
        const floatData = new Float32Array(1 * 3 * 224 * 224);
        const channelSize = 224 * 224;

        for (let i = 0; i < channelSize; i++) {
          const r = data[i * 4] / 255.0;
          const g = data[i * 4 + 1] / 255.0;
          const b = data[i * 4 + 2] / 255.0;

          floatData[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
          floatData[channelSize + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
          floatData[2 * channelSize + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        }

        // 3. Run ONNX inference
        const inputTensor = new ort.Tensor("float32", floatData, [1, 3, 224, 224]);
        const results = await session.run({ input: inputTensor });
        const logits = results.logits.data as Float32Array;
        setProbs(softmax(logits));

        const elapsed = performance.now() - start;
        setFps(Math.round(1000 / Math.max(elapsed, 1)));
      }

      animationId = requestAnimationFrame(runLoop);
    }

    init();

    return () => {
      isRunning = false;
      cancelAnimationFrame(animationId);
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const topIdx = probs.indexOf(Math.max(...probs));
  const topLabel = CLASSES[topIdx].toUpperCase();
  const topConf = (probs[topIdx] * 100).toFixed(1);

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col items-center justify-center p-6">
      <div className="max-w-xl w-full space-y-6">
        <div className="flex items-center justify-between">
          <h1 className="text-2xl font-bold tracking-tight">
            Rock · Paper · Scissors AI
          </h1>
          <span className="text-xs font-mono px-2.5 py-1 rounded bg-zinc-800 text-emerald-400">
            {status === "Live" ? `LIVE · ${fps} FPS` : status}
          </span>
        </div>

        {/* Mirrored Webcam Feed with CenterCrop Guide Box */}
        <div className="relative rounded-xl overflow-hidden border border-zinc-800 bg-black aspect-[4/3]">
          <video
            ref={videoRef}
            playsInline
            muted
            className="w-full h-full object-cover -scale-x-100"
          />
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <div className="w-[62.5%] aspect-square border-2 border-amber-400/80 rounded-lg" />
          </div>
          {status === "Live" && (
            <div className="absolute top-3 left-3 bg-zinc-950/80 backdrop-blur px-3 py-1.5 rounded-lg border border-zinc-800">
              <span className="text-lg font-bold text-emerald-400">
                {topLabel}
              </span>{" "}
              <span className="text-sm font-mono text-zinc-300">
                ({topConf}%)
              </span>
            </div>
          )}
        </div>

        {/* Hidden 224x224 preprocessing canvas */}
        <canvas ref={canvasRef} width={224} height={224} className="hidden" />

        {/* Live Probability Bars */}
        <div className="space-y-3 bg-zinc-900/70 p-4 rounded-xl border border-zinc-800">
          {CLASSES.map((name, idx) => {
            const pct = Math.round(probs[idx] * 100);
            return (
              <div key={name} className="space-y-1">
                <div className="flex justify-between text-sm font-medium capitalize">
                  <span>{name}</span>
                  <span className="font-mono text-zinc-400">{pct}%</span>
                </div>
                <div className="h-2 bg-zinc-800 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-emerald-500 transition-all duration-100"
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </main>
  );
}