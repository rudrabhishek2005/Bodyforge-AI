import React from 'react';
import { BookOpen, ExternalLink } from 'lucide-react';

export default function AboutPage() {
  const apiBase = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="card">
        <div className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
            <BookOpen size={18} /> Body Forge Research Framework
          </span>
          <a href={`${apiBase}/docs`} target="_blank" rel="noreferrer" className="btn btn-secondary" style={{ textDecoration: 'none', padding: '0.4rem 0.8rem', fontSize: '0.82rem' }}>
            Swagger API Docs <ExternalLink size={14} />
          </a>
        </div>
        <p style={{ color: 'var(--muted)', fontSize: '0.92rem', marginBottom: '1rem' }}>
          Body Forge extends the IEEE Access 2025 base study by Woo &amp; Jeong (<i>Exercise Assessment Based on Human Pose Estimation and Relative Phase for Real-Time Remote Exercise System</i>) from single-exercise laboratory barbell back squats to multi-view, multi-exercise assessment across <b>Bodyweight Squats</b>, <b>Standard Push-Ups</b>, and <b>Alternating Dumbbell Biceps Curls</b>.
        </p>
        <div className="grid-3">
          <div style={{ background: 'var(--surface-2)', padding: '1rem', borderRadius: '0.75rem' }}>
            <div style={{ fontWeight: 700, marginBottom: '0.35rem' }}>1. View-Robust Pose Recovery</div>
            <p style={{ fontSize: '0.84rem', color: 'var(--muted)' }}>
              Extracts 33 2D + metric 3D world landmarks via MediaPipe Pose Landmarker Full with bilateral fallback so front, side, and diagonal views remain assessable.
            </p>
          </div>
          <div style={{ background: 'var(--surface-2)', padding: '1rem', borderRadius: '0.75rem' }}>
            <div style={{ fontWeight: 700, marginBottom: '0.35rem' }}>2. Extended Relative Phase (ERP)</div>
            <p style={{ fontSize: '0.84rem', color: 'var(--muted)' }}>
              Applies Hampel + Savitzky-Golay filtering, phase portrait normalization, and computes Δφ<sub>Angle</sub> and Δφ<sub>Distance</sub> across paired joint couplings.
            </p>
          </div>
          <div style={{ background: 'var(--surface-2)', padding: '1rem', borderRadius: '0.75rem' }}>
            <div style={{ fontWeight: 700, marginBottom: '0.35rem' }}>3. Clinical MQS &amp; Rep Fatigue Analytics</div>
            <p style={{ fontSize: '0.84rem', color: 'var(--muted)' }}>
              Computes a 0–100 Movement Quality Score (MQS), Phase Portrait Limit Cycles (θ&apos; vs. ω&apos;), per-rep Eccentric/Concentric tempo ratios, Dimensionless Jerk Smoothness, Bilateral Symmetry, and Set Fatigue Drift.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
