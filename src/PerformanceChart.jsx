import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function PerformanceChart({ results }) {
  const data = results.map((item) => ({
    name: item.name.length > 18 ? `${item.name.slice(0, 15)}...` : item.name,
    ratio: item.metrics.ratio,
    bpp: item.metrics.bpp,
    compression: item.metrics.compressionTime,
    decompression: item.metrics.decompressionTime,
  }));

  const tooltipStyle = {
    background: "var(--surface)",
    border: "1px solid var(--line)",
    borderRadius: 10,
    color: "var(--text)",
  };
  const axis = { fill: "var(--muted)", fontSize: 11 };

  return (
    <div className="chart-grid">
      <div className="chart-wrap" role="img" aria-label="File compression ratio per image">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 12, bottom: 8, left: 0 }}>
            <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" vertical={false} />
            <XAxis dataKey="name" tick={axis} />
            <YAxis tick={axis} tickFormatter={(value) => `${value}×`} width={48} />
            <Tooltip
              cursor={{ fill: "var(--surface-alt)" }}
              contentStyle={tooltipStyle}
              formatter={(value) => [`${Number(value).toFixed(2)}×`, "File compression ratio"]}
            />
            <Bar dataKey="ratio" fill="#287d70" radius={[5, 5, 0, 0]} maxBarSize={56} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="chart-wrap" role="img" aria-label="Bits per pixel per image">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 12, bottom: 8, left: 0 }}>
            <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" vertical={false} />
            <XAxis dataKey="name" tick={axis} />
            <YAxis tick={axis} width={48} />
            <Tooltip
              cursor={{ fill: "var(--surface-alt)" }}
              contentStyle={tooltipStyle}
              formatter={(value) => [`${Number(value).toFixed(3)} bpp`, "Bits per pixel"]}
            />
            <Bar dataKey="bpp" fill="#7b73b9" radius={[5, 5, 0, 0]} maxBarSize={56} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="chart-wrap" role="img" aria-label="Compression and decompression time per image">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 12, bottom: 8, left: 0 }}>
            <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" vertical={false} />
            <XAxis dataKey="name" tick={axis} />
            <YAxis tick={axis} width={48} />
            <Tooltip
              cursor={{ fill: "var(--surface-alt)" }}
              contentStyle={tooltipStyle}
              formatter={(value, name) => [`${Number(value).toFixed(3)} s`, name === "compression" ? "Compression" : "Decompression"]}
            />
            <Bar dataKey="compression" name="Compression" fill="#d79b55" radius={[5, 5, 0, 0]} maxBarSize={56} />
            <Bar dataKey="decompression" name="Decompression" fill="#287d70" radius={[5, 5, 0, 0]} maxBarSize={56} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
