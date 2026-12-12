import { useEffect, useRef } from "react";

function DiagnosticCanvas({ map, kind, label }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !map?.values?.length) return;
    canvas.width = map.width;
    canvas.height = map.height;
    const context = canvas.getContext("2d");
    if (!context) return;
    const image = context.createImageData(map.width, map.height);
    for (let index = 0; index < map.values.length; index += 1) {
      const intensity = Math.min(255, Math.round((map.values[index] / map.scale) * 255));
      const offset = index * 4;
      if (kind === "error") {
        image.data[offset] = intensity;
        image.data[offset + 1] = Math.round(intensity * 0.18);
        image.data[offset + 2] = Math.round(intensity * 0.12);
      } else {
        image.data[offset] = Math.round(intensity * 0.82);
        image.data[offset + 1] = Math.round(intensity * 0.72);
        image.data[offset + 2] = Math.round(intensity * 0.36);
      }
      image.data[offset + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }, [kind, map]);

  return (
    <figure className="diagnostic-figure">
      <canvas
        ref={canvasRef}
        className="diagnostic-canvas"
        role="img"
        aria-label={label}
      />
      <figcaption>{label}</figcaption>
    </figure>
  );
}

function ResidualHistogram({ histogram }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !histogram?.length) return;
    const width = Math.max(256, histogram.length);
    const height = 120;
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, width, height);
    let maximum = 1;
    for (const count of histogram) maximum = Math.max(maximum, count);
    const binWidth = width / histogram.length;
    context.fillStyle = "#287d70";
    for (let index = 0; index < histogram.length; index += 1) {
      const barHeight = (histogram[index] / maximum) * (height - 4);
      context.fillRect(index * binWidth, height - barHeight, Math.max(1, binWidth), barHeight);
    }
  }, [histogram]);

  return (
    <figure className="diagnostic-figure histogram-figure">
      <canvas
        ref={canvasRef}
        className="histogram-canvas"
        role="img"
        aria-label="Histogram of signed prediction residual counts from minus 510 to plus 510"
      />
      <figcaption>Signed prediction residual distribution (−510 to +510)</figcaption>
    </figure>
  );
}

export default function ResidualDiagnostics({ diagnostics }) {
  if (!diagnostics) return null;
  return (
    <section className="diagnostics-section" aria-label="Codec diagnostics">
      <h4>Prediction residuals and reconstruction error</h4>
      <p>
        Prediction residuals are source-minus-prediction values; reconstruction
        error compares source and decoded pixels. The residual map shows mean
        absolute Y/Co/Cg residual magnitude.
      </p>
      <div className="diagnostics-grid">
        <DiagnosticCanvas
          map={diagnostics.residual_map}
          kind="residual"
          label="Mean absolute prediction residual magnitude"
        />
        <DiagnosticCanvas
          map={diagnostics.reconstruction_error_map}
          kind="error"
          label="Maximum absolute RGB reconstruction error; zero means exact reconstruction"
        />
        <ResidualHistogram histogram={diagnostics.residual_histogram} />
      </div>
    </section>
  );
}
