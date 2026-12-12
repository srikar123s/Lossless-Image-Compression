import { Suspense, lazy, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Archive,
  ArrowDownToLine,
  Check,
  ChevronDown,
  CircleHelp,
  Clock3,
  FileImage,
  FileUp,
  Image as ImageIcon,
  LoaderCircle,
  Moon,
  ShieldCheck,
  Sun,
  Upload,
  X,
} from "lucide-react";
import { zipSync } from "fflate";
import ResidualDiagnostics from "./ResidualDiagnostics.jsx";
import {
  MAX_BATCH_BYTES,
  MAX_API_CAPX_BYTES,
  MAX_API_IMAGE_BYTES,
  MAX_BROWSER_PIXELS,
  MAX_FILE_BYTES,
  MAX_ZIP_BYTES,
} from "./limits.js";

const PerformanceChart = lazy(() => import("./PerformanceChart.jsx"));
const IMAGE_TYPES = [".bmp", ".png", ".tif", ".tiff"];

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatElapsed(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(seconds % 60).padStart(2, "0")}`;
}

function safeName(name) {
  return name.replace(/[<>:"/\\|?*\x00-\x1f]/g, "_").replace(/\.+$/, "") || "image";
}

function createBrowserProcessor(onProgress) {
  const worker = new Worker(new URL("./workers/codec.worker.js", import.meta.url), {
    type: "module",
  });
  let pending = null;

  function rejectPending(error) {
    if (!pending) return;
    const request = pending;
    pending = null;
    request.reject(error);
  }

  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      onProgress(data.message);
      return;
    }
    if (data.type === "error") {
      rejectPending(new Error(data.message));
      return;
    }
    if (data.type === "result" && pending) {
      const request = pending;
      pending = null;
      request.resolve(data);
    }
  };
  worker.onerror = (event) => {
    rejectPending(new Error(event.message || "The browser codec worker failed."));
  };

  return {
    process(file, mode) {
      if (pending) throw new Error("The browser codec is already processing a file.");
      return new Promise((resolve, reject) => {
        const request = { resolve, reject };
        pending = request;
        file.arrayBuffer().then((buffer) => {
          if (pending !== request) return;
          worker.postMessage({ type: "process", mode, buffer }, [buffer]);
        }).catch((issue) => {
          if (pending !== request) return;
          pending = null;
          reject(issue);
        });
      });
    },
    cancel() {
      worker.terminate();
      rejectPending(new DOMException("Processing cancelled.", "AbortError"));
    },
    dispose() {
      worker.terminate();
    },
  };
}

function download(blob, name) {
  const href = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}

async function responseError(response) {
  try {
    const body = await response.json();
    return body.detail || "The request could not be completed.";
  } catch {
    return "The request could not be completed.";
  }
}

function Metric({ label, value, icon: Icon }) {
  return (
    <div className="metric">
      <span className="metric-icon"><Icon size={16} aria-hidden="true" /></span>
      <span className="metric-label">{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ResultCard({ item, onRemove }) {
  const [previews, setPreviews] = useState({});
  useEffect(() => {
    const original = item.mode === "compress" ? URL.createObjectURL(item.file) : null;
    const reconstructed = item.reconstructed
      ? URL.createObjectURL(item.reconstructed)
      : null;
    setPreviews({ original, reconstructed });
    return () => {
      if (original) URL.revokeObjectURL(original);
      if (reconstructed) URL.revokeObjectURL(reconstructed);
    };
  }, [item]);

  return (
    <motion.article
      className="result-card"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      layout
    >
      <div className="result-heading">
        <div className="result-title">
          <span className="file-mark"><FileImage size={17} /></span>
          <div className="min-w-0">
            <h3 title={item.name}>{item.name}</h3>
            <span>{formatBytes(item.file.size)} · {item.metrics.width} × {item.metrics.height}</span>
          </div>
        </div>
        <button className="icon-button quiet" onClick={onRemove} aria-label={`Remove ${item.name}`}>
          <X size={17} />
        </button>
      </div>

      {item.mode === "compress" && item.reconstructed && (
        <div className="preview-grid">
          <figure>
            {previews.original && <img src={previews.original} alt={`Original ${item.name}`} />}
            <figcaption>Original</figcaption>
          </figure>
          <figure>
            {previews.reconstructed && (
              <img src={previews.reconstructed} alt={`Reconstructed ${item.name}`} />
            )}
            <figcaption>Reconstructed</figcaption>
          </figure>
        </div>
      )}
      {item.mode === "decompress" && previews.reconstructed && (
        <div className="preview-grid single-preview">
          <figure>
            <img src={previews.reconstructed} alt={`Reconstructed ${item.name}`} />
            <figcaption>Reconstructed from CAPX</figcaption>
          </figure>
        </div>
      )}

      <div className="metrics-grid">
        <Metric label="Original file" value={formatBytes(item.metrics.originalSize ?? item.file.size)} icon={FileImage} />
        {item.metrics.rawSize !== null && item.metrics.rawSize !== undefined && (
          <Metric label="Raw pixel data" value={formatBytes(item.metrics.rawSize)} icon={ImageIcon} />
        )}
        <Metric label="Compressed" value={formatBytes(item.metrics.compressed)} icon={Archive} />
        {item.metrics.ratio !== null && (
          <Metric label="File ratio" value={`${item.metrics.ratio.toFixed(2)}×`} icon={ChevronDown} />
        )}
        {item.metrics.rawRatio !== null && item.metrics.rawRatio !== undefined && (
          <Metric label="Raw-data ratio" value={`${item.metrics.rawRatio.toFixed(2)}×`} icon={ChevronDown} />
        )}
        {item.metrics.saved !== null && (
          <Metric label="Space saved" value={`${item.metrics.saved.toFixed(1)}%`} icon={ArrowDownToLine} />
        )}
        <Metric label="Rate" value={`${item.metrics.bpp.toFixed(2)} bpp`} icon={ImageIcon} />
        {item.metrics.bitsPerChannel !== null && item.metrics.bitsPerChannel !== undefined && (
          <Metric label="Bits / channel sample" value={item.metrics.bitsPerChannel.toFixed(2)} icon={ImageIcon} />
        )}
        {item.metrics.mse !== null && item.metrics.mse !== undefined && (
          <Metric label="MSE" value={item.metrics.mse.toFixed(4)} icon={Check} />
        )}
        {item.metrics.compressionTime !== null && (
          <Metric label="Compress" value={`${item.metrics.compressionTime.toFixed(3)} s`} icon={Clock3} />
        )}
        {item.metrics.decompressionTime !== null && (
          <Metric label="Decompress" value={`${item.metrics.decompressionTime.toFixed(3)} s`} icon={Clock3} />
        )}
        {item.metrics.psnr && (
          <Metric label="PSNR" value={item.metrics.psnr === "inf" ? "∞ dB" : `${Number(item.metrics.psnr).toFixed(2)} dB`} icon={CircleHelp} />
        )}
        <Metric
          label="Verification"
          value={item.metrics.verified === true ? "Pixel exact" : item.metrics.verified === false ? "Mismatch" : "Not compared"}
          icon={ShieldCheck}
        />
        {item.metrics.codecVersion && (
          <Metric label="Codec" value={item.metrics.codecVersion} icon={CircleHelp} />
        )}
      </div>
      {item.metrics.environment && (
        <p className="result-environment">Measured in {item.metrics.environment}</p>
      )}
      {item.mode === "compress" && (
        <ResidualDiagnostics diagnostics={item.metrics.diagnostics} />
      )}
      <div className="result-actions">
        {item.compressed && (
          <button
            className="button button-secondary"
            onClick={() => download(item.compressed, `${safeName(item.name)}_CAPRCppp.capx`)}
          >
            <ArrowDownToLine size={16} /> CAPX file
          </button>
        )}
        {item.reconstructed && (
          <button
            className="button button-secondary"
            onClick={() => download(item.reconstructed, `${safeName(item.name)}_reconstructed.png`)}
          >
            <ArrowDownToLine size={16} /> Reconstructed PNG
          </button>
        )}
      </div>
    </motion.article>
  );
}

export default function App() {
  const [mode, setMode] = useState("compress");
  const [files, setFiles] = useState([]);
  const [results, setResults] = useState([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [dark, setDark] = useState(() => localStorage.getItem("caprc-theme") === "dark");
  const [dragging, setDragging] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const processorRef = useRef(null);
  const requestControllerRef = useRef(null);
  const cancelledRef = useRef(false);
  const startedAtRef = useRef(0);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("caprc-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    if (!busy) {
      setElapsedSeconds(0);
      return undefined;
    }
    startedAtRef.current = Date.now();
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startedAtRef.current) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [busy]);

  const acceptedExtensions = mode === "compress" ? IMAGE_TYPES : [".capx", ".bin"];
  const accept = acceptedExtensions.join(",");

  function addFiles(fileList) {
    const incoming = Array.from(fileList || []);
    const oversized = incoming.filter((file) => file.size > MAX_FILE_BYTES);
    const unsupported = incoming.filter(
      (file) => !acceptedExtensions.some((ext) => file.name.toLowerCase().endsWith(ext)),
    );
    const valid = incoming.filter(
      (file) =>
        file.size <= MAX_FILE_BYTES &&
        acceptedExtensions.some((ext) => file.name.toLowerCase().endsWith(ext)),
    );
    const unique = new Map(files.map((file) => [`${file.name}:${file.size}:${file.lastModified}`, file]));
    valid.forEach((file) => {
      const key = `${file.name}:${file.size}:${file.lastModified}`;
      unique.set(key, file);
    });
    const proposedFiles = [...unique.values()];
    const batchSize = proposedFiles.reduce((sum, file) => sum + file.size, 0);
    const problems = [];
    if (oversized.length) {
      problems.push(
        `${oversized.map((file) => file.name).join(", ")} exceeds the 50,000,000-byte per-file limit.`,
      );
    }
    if (unsupported.length) {
      problems.push(
        `${unsupported.map((file) => file.name).join(", ")} has an unsupported file extension for ${mode} mode.`,
      );
    }
    if (batchSize > MAX_BATCH_BYTES) {
      problems.push(
        `The selected batch exceeds the ${formatBytes(MAX_BATCH_BYTES)} aggregate input limit; no new files were added.`,
      );
    } else {
      setFiles(proposedFiles);
    }
    setError(problems.join("\n"));
    setNotice("");
  }

  function changeMode(value) {
    if (busy) return;
    setMode(value);
    setFiles([]);
    setResults([]);
    setError("");
    setNotice("");
  }

  async function runBrowserProcessing(file, processingMode, processor) {
    const result = await processor.process(file, processingMode);
    return {
      mode: processingMode,
      file,
      name: file.name,
      compressed: result.capx
        ? new Blob([result.capx], { type: "application/octet-stream" })
        : null,
      reconstructed: new Blob([result.png], { type: "image/png" }),
      metrics: result.metrics,
    };
  }

  async function runCompression(file, getProcessor) {
    if (file.size > MAX_API_IMAGE_BYTES) {
      return runBrowserProcessing(file, "compress", getProcessor());
    }
    const form = new FormData();
    form.append("file", file);
    const controller = new AbortController();
    requestControllerRef.current = controller;
    const response = await fetch("/api/compress", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    if (response.status === 413) {
      requestControllerRef.current = null;
      return runBrowserProcessing(file, "compress", getProcessor());
    }
    if (!response.ok) throw new Error(await responseError(response));
    const compressed = await response.blob();
    const reconstructedRequest = new FormData();
    reconstructedRequest.append("file", new File([compressed], `${file.name}.capx`));
    const decoded = await fetch("/api/decompress", {
      method: "POST",
      body: reconstructedRequest,
      signal: controller.signal,
    });
    if (decoded.status === 413) {
      requestControllerRef.current = null;
      return runBrowserProcessing(file, "compress", getProcessor());
    }
    if (!decoded.ok) throw new Error(await responseError(decoded));
    const reconstructed = await decoded.blob();
    const diagnosticsForm = new FormData();
    diagnosticsForm.append("file", file);
    const diagnosticsResponse = await fetch("/api/diagnostics", {
      method: "POST",
      body: diagnosticsForm,
      signal: controller.signal,
    });
    if (diagnosticsResponse.status === 413) {
      requestControllerRef.current = null;
      return runBrowserProcessing(file, "compress", getProcessor());
    }
    if (!diagnosticsResponse.ok) {
      throw new Error(await responseError(diagnosticsResponse));
    }
    const diagnostics = await diagnosticsResponse.json();
    const map = diagnostics.residual_map;
    diagnostics.reconstruction_error_map = {
      width: map.width,
      height: map.height,
      scale: 255,
      values: Array(map.width * map.height).fill(0),
    };
    requestControllerRef.current = null;
    const originalSize = Number(response.headers.get("X-Original-Size"));
    const compressedSize = Number(response.headers.get("X-Compressed-Size"));
    return {
      mode: "compress",
      file,
      name: file.name,
      compressed,
      reconstructed,
      metrics: {
        width: Number(response.headers.get("X-Image-Width")),
        height: Number(response.headers.get("X-Image-Height")),
        compressed: compressedSize,
        ratio: Number(response.headers.get("X-Compression-Ratio")),
        saved: Number(response.headers.get("X-Space-Savings-Percent")),
        bpp: Number(response.headers.get("X-Bits-Per-Pixel")),
        bitsPerChannel: Number(response.headers.get("X-Bits-Per-Channel-Sample")),
        rawSize: Number(response.headers.get("X-Raw-Image-Size")),
        rawRatio: Number(response.headers.get("X-Raw-Compression-Ratio")),
        rawSaved: Number(response.headers.get("X-Raw-Space-Savings-Percent")),
        compressionTime: Number(response.headers.get("X-Compression-Time-Seconds")),
        decompressionTime: Number(response.headers.get("X-Decompression-Time-Seconds")),
        mse: Number(response.headers.get("X-MSE")),
        psnr: response.headers.get("X-PSNR"),
        diagnostics,
        channels: Number(response.headers.get("X-Channel-Count")),
        codecVersion: response.headers.get("X-Codec-Version"),
        environment: response.headers.get("X-Processing-Environment"),
        verified: response.headers.get("X-Lossless-Verified") === "true"
          ? true
          : response.headers.get("X-Lossless-Verified") === "false"
            ? false
            : null,
        originalSize,
      },
    };
  }

  async function runDecompression(file, getProcessor) {
    if (file.size > MAX_API_CAPX_BYTES) {
      return runBrowserProcessing(file, "decompress", getProcessor());
    }
    const form = new FormData();
    form.append("file", file);
    const controller = new AbortController();
    requestControllerRef.current = controller;
    const response = await fetch("/api/decompress", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    if (response.status === 413) {
      requestControllerRef.current = null;
      return runBrowserProcessing(file, "decompress", getProcessor());
    }
    if (response.status === 422) {
      const detail = await responseError(response);
      if (detail.toLowerCase().includes("pixel processing limit")) {
        requestControllerRef.current = null;
        return runBrowserProcessing(file, "decompress", getProcessor());
      }
      throw new Error(detail);
    }
    if (!response.ok) throw new Error(await responseError(response));
    const reconstructed = await response.blob();
    requestControllerRef.current = null;
    const compressedSize = file.size;
    const width = Number(response.headers.get("X-Image-Width"));
    const height = Number(response.headers.get("X-Image-Height"));
    return {
      mode: "decompress",
      file,
      name: file.name,
      reconstructed,
      metrics: {
        width,
        height,
        compressed: compressedSize,
        ratio: null,
        saved: null,
        rawRatio: null,
        bitsPerChannel: width * height
          ? (compressedSize * 8) / (width * height * Number(response.headers.get("X-Channel-Count") || 1))
          : 0,
        bpp: width * height ? (compressedSize * 8) / (width * height) : 0,
        compressionTime: null,
        decompressionTime: Number(response.headers.get("X-Decompression-Time-Seconds")),
        mse: null,
        psnr: null,
        verified: null,
        channels: Number(response.headers.get("X-Channel-Count")),
        codecVersion: response.headers.get("X-Codec-Version"),
        environment: "FastAPI",
      },
    };
  }

  async function processFiles() {
    if (!files.length || busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    setResults([]);
    cancelledRef.current = false;
    let completed = 0;
    let successful = 0;
    let browserProcessor = null;
    let activeFileLabel = "";
    const failures = [];
    const getProcessor = () => {
      if (!browserProcessor) {
        browserProcessor = createBrowserProcessor((message) => {
          setProgress(`${activeFileLabel} · ${message}`);
        });
        processorRef.current = browserProcessor;
      }
      return browserProcessor;
    };
    try {
      for (const file of files) {
        if (cancelledRef.current) break;
        activeFileLabel = `Processing ${completed + 1} of ${files.length}: ${file.name}`;
        setProgress(activeFileLabel);
        try {
          const result = mode === "compress"
            ? await runCompression(file, getProcessor)
            : await runDecompression(file, getProcessor);
          setResults((current) => [...current, result]);
          successful += 1;
        } catch (issue) {
          if (issue.name === "AbortError" || cancelledRef.current) break;
          failures.push(`${file.name}: ${issue.message}`);
        }
        completed += 1;
      }
    } finally {
      browserProcessor?.dispose();
      processorRef.current = null;
      requestControllerRef.current = null;
      setProgress("");
      setBusy(false);
    }
    if (failures.length) setError(failures.join("\n"));
    if (cancelledRef.current) {
      setNotice(`Processing cancelled. ${successful} completed result${successful === 1 ? "" : "s"} kept.`);
    } else if (successful) {
      setNotice(`${successful} file${successful === 1 ? "" : "s"} processed successfully.`);
    }
  }

  function cancelProcessing() {
    cancelledRef.current = true;
    requestControllerRef.current?.abort();
    processorRef.current?.cancel();
  }

  async function downloadZip() {
    const expandedBytes = results.reduce(
      (sum, item) =>
        sum +
        (item.compressed?.size || 0) +
        (item.reconstructed?.size || 0),
      0,
    );
    if (expandedBytes > MAX_ZIP_BYTES) {
      setError(
        `ZIP contents exceed the ${formatBytes(MAX_ZIP_BYTES)} memory-safe download limit. Download results individually.`,
      );
      return;
    }
    const entries = {};
    for (const [index, item] of results.entries()) {
      const base = `${safeName(item.name.replace(/\.[^.]+$/, ""))}_${index + 1}`;
      if (item.compressed) {
        entries[`${base}_CAPRCppp.capx`] = new Uint8Array(await item.compressed.arrayBuffer());
      }
      if (item.reconstructed) {
        entries[`${base}_reconstructed.png`] = new Uint8Array(await item.reconstructed.arrayBuffer());
      }
    }
    download(new Blob([zipSync(entries)], { type: "application/zip" }), "CAPRCppp_results.zip");
  }

  function downloadCsv() {
    const columns = ["Image", "Original bytes", "Raw pixel bytes", "Compressed bytes", "File compression ratio", "Raw-data compression ratio", "Space saved percent", "Bits per pixel", "Bits per channel sample", "MSE", "PSNR", "Compression seconds", "Decompression seconds", "Codec version", "Processing environment", "Lossless verified"];
    const rows = results.map((item) => [
      item.name,
      item.metrics.originalSize ?? item.file.size,
      item.metrics.rawSize ?? "",
      item.metrics.compressed,
      item.metrics.ratio,
      item.metrics.rawRatio ?? "",
      item.metrics.saved,
      item.metrics.bpp,
      item.metrics.bitsPerChannel ?? "",
      item.metrics.mse ?? "",
      item.metrics.psnr === "inf" ? "inf dB" : item.metrics.psnr ? `${item.metrics.psnr} dB` : "",
      item.metrics.compressionTime ?? "",
      item.metrics.decompressionTime ?? "",
      item.metrics.codecVersion ?? "",
      item.metrics.environment ?? "",
      item.metrics.verified,
    ]);
    const csv = [columns, ...rows].map((row) => row.map((field) => `"${String(field).replaceAll('"', '""')}"`).join(",")).join("\r\n");
    download(new Blob([csv], { type: "text/csv;charset=utf-8" }), "CAPRCppp_results.csv");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="CAP-RC+++ home">
          <span className="brand-symbol"><span /><span /><span /><span /></span>
          <span>CAP<span className="brand-accent">-RC+++</span></span>
        </a>
        <nav className="topnav" aria-label="Main navigation">
          <a href="#workspace">Workspace</a>
          <a href="#about">How it works</a>
          <a href="https://github.com/srikar123s/Lossless-Image-Compression" target="_blank" rel="noreferrer">Source</a>
        </nav>
        <button
          className="icon-button theme-button"
          onClick={() => setDark((value) => !value)}
          aria-label={`Switch to ${dark ? "light" : "dark"} theme`}
        >
          {dark ? <Sun size={18} /> : <Moon size={18} />}
        </button>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow"><span className="status-dot" /> RESEARCH DEMONSTRATION</div>
            <h1>Compression, <em>without compromise.</em></h1>
            <p>
              Explore context-adaptive range coding with a pixel-exact round trip.
              Larger files are processed locally in your browser and never uploaded.
            </p>
            <div className="hero-points">
              <span><Check size={15} /> Original CAP-RC+++ algorithm</span>
              <span><Check size={15} /> Pixel-level verification</span>
            </div>
          </div>
          <div className="hero-mark" aria-hidden="true">
            <div className="mark-ring ring-one" /><div className="mark-ring ring-two" />
            <div className="mark-core"><span>RC</span><small>24-BIT</small></div>
            <span className="mark-label label-one">CONTEXT</span>
            <span className="mark-label label-two">LOSSLESS</span>
          </div>
        </section>

        <section className="workspace" id="workspace">
          <div className="workspace-head">
            <div>
              <div className="section-kicker">IMAGE LAB</div>
              <h2>Start a compression run</h2>
              <p>Process a batch, review real performance metrics, and download your results.</p>
            </div>
            <div className="mode-toggle" role="tablist" aria-label="Processing mode">
              <button
                role="tab"
                aria-selected={mode === "compress"}
                className={mode === "compress" ? "selected" : ""}
                onClick={() => changeMode("compress")}
              >Compress</button>
              <button
                role="tab"
                aria-selected={mode === "decompress"}
                className={mode === "decompress" ? "selected" : ""}
                onClick={() => changeMode("decompress")}
              >Decompress</button>
            </div>
          </div>

          <label
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              addFiles(event.dataTransfer.files);
            }}
          >
            <input
              id="caprc-file-upload"
              type="file"
              multiple
              accept={accept}
              className="sr-only"
              onChange={(event) => {
                addFiles(event.target.files);
                event.target.value = "";
              }}
            />
            <div className="upload-icon"><Upload size={20} /></div>
            <div className="drop-copy">
              <strong>Drop {mode === "compress" ? "images" : "CAPX files"} here, or <span className="browse-link">browse files</span></strong>
              <span>
                {mode === "compress"
                  ? `BMP, PNG or TIFF · up to ${MAX_FILE_BYTES.toLocaleString()} bytes and ${MAX_BROWSER_PIXELS.toLocaleString()} pixels per image · ${formatBytes(MAX_BATCH_BYTES)} total batch`
                  : `CAPX or legacy BIN · up to ${MAX_FILE_BYTES.toLocaleString()} bytes; decoded images up to ${MAX_BROWSER_PIXELS.toLocaleString()} pixels · ${formatBytes(MAX_BATCH_BYTES)} total batch`}
              </span>
            </div>
            <FileUp className="drop-side-icon" size={21} />
          </label>

          {!!files.length && (
            <div className="selected-files">
              <div className="selected-heading"><span>{files.length} selected</span><button onClick={() => setFiles([])}>Clear all</button></div>
              {files.map((file) => (
                <div className="file-row" key={`${file.name}:${file.size}:${file.lastModified}`}>
                  <FileImage size={16} />
                  <span className="file-row-name">{file.name}</span>
                  <span>{formatBytes(file.size)}</span>
                  <button className="icon-button quiet" onClick={() => setFiles((current) => current.filter((entry) => entry !== file))} aria-label={`Remove ${file.name}`}><X size={15} /></button>
                </div>
              ))}
            </div>
          )}

          <div className="workspace-footer">
            <div className="privacy-note"><ShieldCheck size={16} /> Small files use the API; larger files stay in your browser · {formatBytes(MAX_BATCH_BYTES)} batch input cap</div>
            <div className="workspace-actions">
              {busy && (
                <button className="button button-secondary" onClick={cancelProcessing}>
                  Cancel
                </button>
              )}
              <button className="button button-primary" disabled={!files.length || busy} onClick={processFiles}>
                {busy ? <><LoaderCircle className="spin" size={17} /> Processing</> : <>{mode === "compress" ? "Compress images" : "Reconstruct images"} <ArrowDownToLine size={16} /></>}
              </button>
            </div>
          </div>

          {busy && (
            <div className="progress-line" role="status">
              <LoaderCircle className="spin" size={16} /> {progress} · elapsed {formatElapsed(elapsedSeconds)}
            </div>
          )}
          {error && <div className="alert alert-error" role="alert">{error}</div>}
          {notice && <div className="alert alert-success" role="status"><Check size={16} /> {notice}</div>}
        </section>

        <AnimatePresence>
          {results.length > 0 && (
            <motion.section className="results-section" initial={{ opacity: 0 }} animate={{ opacity: 1 }} id="results">
              <div className="results-head">
                <div>
                  <div className="section-kicker">RUN SUMMARY</div>
                  <h2>Processing results <span className="result-count">{results.length}</span></h2>
                </div>
                <div className="result-toolbar">
                  {mode === "compress" && <button className="button button-secondary" onClick={downloadCsv}>Download CSV</button>}
                  <button className="button button-secondary" onClick={downloadZip}><Archive size={16} /> Download ZIP</button>
                </div>
              </div>

              {mode === "compress" && results.length > 1 && (
                <div className="chart-card">
                  <div><h3>Batch performance</h3><span>Measured file ratio, bits per pixel, and codec timings</span></div>
                  <Suspense fallback={<div className="chart-loading">Preparing chart…</div>}>
                    <PerformanceChart results={results} />
                  </Suspense>
                </div>
              )}
              <div className="result-list">
                {results.map((item, index) => (
                  <ResultCard
                    key={`${item.name}:${index}`}
                    item={item}
                    onRemove={() => setResults((current) => current.filter((entry) => entry !== item))}
                  />
                ))}
              </div>
            </motion.section>
          )}
        </AnimatePresence>

        <section className="about-section" id="about">
          <div className="about-title">
            <div className="section-kicker">THE METHOD</div>
            <h2>A small codec.<br />A transparent process.</h2>
          </div>
          <div className="method-steps">
            <div className="method-step"><span>01</span><div><h3>Decorrelate</h3><p>RGB values are transformed into YCoCg components to reduce channel redundancy.</p></div></div>
            <div className="method-step"><span>02</span><div><h3>Predict & context</h3><p>A gradient-weighted predictor estimates pixels; local gradients select one of four contexts.</p></div></div>
            <div className="method-step"><span>03</span><div><h3>Range code</h3><p>Online context-specific residual models update as each symbol is range-coded in the versioned CAPX container.</p></div></div>
          </div>
        </section>

        <aside className="limit-note">
          <CircleHelp size={17} />
          <p>
            <strong>Browser processing limits.</strong> Each file may be up to {MAX_FILE_BYTES.toLocaleString()} bytes;
            images are limited to {MAX_BROWSER_PIXELS.toLocaleString()} pixels because the original codec uses sequential
            Python loops. Files up to 3 MiB (or 4 MiB CAPX) use the FastAPI function when possible;
            larger files run in a Web Worker in your browser. The Pyodide runtime and codec packages
            are loaded on demand from jsDelivr; image contents are not sent to that CDN. Large jobs
            can take time and use substantial browser memory.
          </p>
        </aside>
      </main>
      <footer className="footer">
        <span>CAP-RC+++ <span className="footer-muted">· Context-Adaptive Lossless Image Compression</span></span>
        <span className="footer-muted">Research demonstration · Images are not stored</span>
      </footer>
    </div>
  );
}
