import React from 'react';

export function LineChart({
  data = [],
  series = [],
  xKey = 't',
  height = 210,
  markers = [],
  yLabel = '',
}) {
  if (!data.length || !series.length) {
    return <div style={{ color: 'var(--muted)', fontSize: '0.85rem' }}>No time-series data available.</div>;
  }

  const width = 560;
  const pad = { top: 18, right: 16, bottom: 28, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xs = data.map((d) => Number(d[xKey] ?? 0));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs) === minX ? minX + 1 : Math.max(...xs);

  const allY = series.flatMap((s) => data.map((d) => Number(d[s.key] ?? 0)));
  let minY = Math.min(...allY);
  let maxY = Math.max(...allY);
  if (maxY === minY) {
    minY -= 1;
    maxY += 1;
  }
  const marginY = (maxY - minY) * 0.08;
  minY -= marginY;
  maxY += marginY;

  const sx = (x) => pad.left + ((x - minX) / (maxX - minX)) * plotW;
  const sy = (y) => pad.top + plotH - ((y - minY) / (maxY - minY)) * plotH;

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
          const yVal = minY + frac * (maxY - minY);
          const py = sy(yVal);
          return (
            <g key={idx}>
              <line x1={pad.left} x2={width - pad.right} y1={py} y2={py} stroke="rgba(148,163,184,0.12)" />
              <text x={pad.left - 6} y={py + 3} textAnchor="end" fontSize="10" fill="#94a3b8">
                {yVal.toFixed(1)}
              </text>
            </g>
          );
        })}

        {markers.map((mx, i) => {
          const px = sx(mx);
          return (
            <line
              key={i}
              x1={px}
              x2={px}
              y1={pad.top}
              y2={height - pad.bottom}
              stroke="#10b981"
              strokeDasharray="4 3"
              strokeWidth="1.2"
            />
          );
        })}

        {series.map((s) => {
          const pts = data.map((d) => `${sx(Number(d[xKey])).toFixed(1)},${sy(Number(d[s.key])).toFixed(1)}`).join(' ');
          return <polyline key={s.key} fill="none" stroke={s.color} strokeWidth="2.2" points={pts} />;
        })}

        <text x={pad.left} y={height - 6} fontSize="10" fill="#94a3b8">
          {minX.toFixed(1)}s
        </text>
        <text x={width - pad.right} y={height - 6} textAnchor="end" fontSize="10" fill="#94a3b8">
          {maxX.toFixed(1)}s {yLabel ? `(${yLabel})` : ''}
        </text>
      </svg>
      <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginTop: '0.35rem', fontSize: '0.78rem' }}>
        {series.map((s) => (
          <span key={s.key} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem', color: 'var(--muted)' }}>
            <span style={{ width: 10, height: 3, background: s.color, display: 'inline-block' }} />
            {s.label}
          </span>
        ))}
        {markers.length > 0 && (
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem', color: '#34d399' }}>
            <span style={{ width: 10, height: 2, borderTop: '2px dashed #10b981', display: 'inline-block' }} />
            Detected Reps ({markers.length})
          </span>
        )}
      </div>
    </div>
  );
}

export function RocCurveChart({ curves = [] }) {
  if (!curves.length) {
    return <div style={{ color: 'var(--muted)', fontSize: '0.85rem' }}>ROC curve data unavailable.</div>;
  }
  const width = 420;
  const height = 250;
  const pad = { top: 16, right: 18, bottom: 30, left: 38 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const sx = (v) => pad.left + v * plotW;
  const sy = (v) => pad.top + (1 - v) * plotH;
  const colors = ['#38bdf8', '#10b981', '#a78bfa', '#f59e0b', '#fb7185'];

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto' }}>
        <line
          x1={sx(0)}
          y1={sy(0)}
          x2={sx(1)}
          y2={sy(1)}
          stroke="rgba(148,163,184,0.3)"
          strokeDasharray="4 4"
        />
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={pad.left} x2={width - pad.right} y1={sy(v)} y2={sy(v)} stroke="rgba(148,163,184,0.1)" />
            <text x={pad.left - 6} y={sy(v) + 3} fontSize="10" textAnchor="end" fill="#94a3b8">
              {v.toFixed(1)}
            </text>
            <text x={sx(v)} y={height - 10} fontSize="10" textAnchor="middle" fill="#94a3b8">
              {v.toFixed(1)}
            </text>
          </g>
        ))}
        {curves.map((c, idx) => {
          const pts = c.fpr.map((f, i) => `${sx(f).toFixed(1)},${sy(c.tpr[i]).toFixed(1)}`).join(' ');
          return <polyline key={c.label} fill="none" stroke={colors[idx % colors.length]} strokeWidth="2.2" points={pts} />;
        })}
      </svg>
      <div style={{ display: 'flex', gap: '0.85rem', flexWrap: 'wrap', fontSize: '0.78rem', marginTop: '0.25rem' }}>
        {curves.map((c, idx) => (
          <span key={c.label} style={{ color: 'var(--muted)', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
            <span style={{ width: 10, height: 3, background: colors[idx % colors.length] }} />
            {c.label} (AUC: {Number(c.auc).toFixed(3)})
          </span>
        ))}
      </div>
    </div>
  );
}

export function PhasePortraitChart({ points = [] }) {
  if (!points.length) {
    return <div style={{ color: 'var(--muted)', fontSize: '0.85rem' }}>Phase portrait unavailable (requires video input).</div>;
  }
  const width = 420;
  const height = 250;
  const pad = { top: 18, right: 20, bottom: 32, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const sx = (v) => pad.left + ((v + 1.05) / 2.1) * plotW;
  const sy = (v) => pad.top + plotH - ((v + 1.05) / 2.1) * plotH;
  const polyPts = points.map((p) => `${sx(p.theta_norm).toFixed(1)},${sy(p.omega_norm).toFixed(1)}`).join(' ');

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <line x1={sx(-1)} x2={sx(1)} y1={sy(0)} y2={sy(0)} stroke="rgba(148,163,184,0.28)" strokeDasharray="3 3" />
        <line x1={sx(0)} x2={sx(0)} y1={sy(-1)} y2={sy(1)} stroke="rgba(148,163,184,0.28)" strokeDasharray="3 3" />
        <circle cx={sx(0)} cy={sy(0)} r={Math.min(plotW, plotH) * 0.45} fill="none" stroke="rgba(56,189,248,0.14)" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="1.9" strokeOpacity="0.88" points={polyPts} />
        <circle cx={sx(points[0].theta_norm)} cy={sy(points[0].omega_norm)} r="4" fill="#10b981" />
        <circle cx={sx(points[points.length - 1].theta_norm)} cy={sy(points[points.length - 1].omega_norm)} r="4" fill="#f43f5e" />
        <text x={width / 2} y={height - 6} textAnchor="middle" fontSize="10" fill="#94a3b8">
          Normalized Joint Angle (θ&apos; ∈ [-1, 1])
        </text>
        <text x={12} y={height / 2} textAnchor="middle" transform={`rotate(-90 12 ${height / 2})`} fontSize="10" fill="#94a3b8">
          Velocity (ω&apos;)
        </text>
      </svg>
      <div style={{ display: 'flex', gap: '1rem', fontSize: '0.76rem', color: 'var(--muted)', marginTop: '0.25rem' }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#10b981', display: 'inline-block' }} /> Start
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#f43f5e', display: 'inline-block' }} /> End
        </span>
        <span>Limit-cycle orbit from Woo &amp; Jeong Eqs. (8)–(9)</span>
      </div>
    </div>
  );
}
