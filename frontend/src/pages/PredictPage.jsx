import React, { useState, useRef } from 'react';
import { Upload, Video, Activity, CheckCircle2, AlertTriangle, Loader2, Sparkles, SlidersHorizontal, Download } from 'lucide-react';
import { predictVideo, predictFeatures } from '../services/api';
import { LineChart, PhasePortraitChart } from '../components/Charts';
import LiveCameraPanel from '../components/LiveCameraPanel';

const EXERCISE_OPTIONS = [
  { value: '', label: 'Auto-Detect Exercise (Recommended)' },
  { value: 'bodyweight-squat', label: 'Bodyweight Squat' },
  { value: 'push-up', label: 'Standard Push-Up' },
  { value: 'biceps-curl', label: 'Alternating Dumbbell Biceps Curl' },
];

export default function PredictPage({ metrics }) {
  const [inputMode, setInputMode] = useState('upload'); // 'upload' | 'camera'
  const [file, setFile] = useState(null);
  const [exercise, setExercise] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [featureEx, setFeatureEx] = useState('bodyweight-squat');
  const [featureJson, setFeatureJson] = useState('');
  const fileRef = useRef(null);

  const handleFile = (f) => {
    if (!f) return;
    setFile(f);
    setError('');
  };

  const runVideoAnalysis = async (videoFile) => {
    if (!videoFile) {
      setError('Please select or drop an exercise video (.mp4, .mov, .avi, .webm) first.');
      return;
    }
    setLoading(true);
    setError('');
    try {
      const data = await predictVideo(videoFile, exercise);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    await runVideoAnalysis(file);
  };

  const handleLoadSampleFeatures = () => {
    const sample = metrics?.sample_features?.[featureEx];
    if (sample) {
      setFeatureJson(JSON.stringify(sample));
      setError('');
    } else {
      setError('Sample feature vector not available yet.');
    }
  };

  const handlePredictFeatures = async () => {
    setLoading(true);
    setError('');
    try {
      const parsed = JSON.parse(featureJson);
      const data = await predictFeatures(featureEx, parsed);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Invalid JSON feature vector.');
    } finally {
      setLoading(false);
    }
  };

  const handleExportReport = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `body_forge_${result.exercise}_clinical_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid-2" style={{ alignItems: 'start' }}>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
        <div className="card">
          <div className="card-title">
            <span>{inputMode === 'camera' ? 'Live Camera Exercise Capture' : 'Upload Exercise Video'}</span>
            <span className="badge info">MediaPipe + ERP</span>
          </div>

          <div className="nav-tabs" style={{ marginBottom: '1rem' }}>
            <button
              type="button"
              className={`nav-btn ${inputMode === 'upload' ? 'active' : ''}`}
              style={{ flex: 1, justifyContent: 'center', border: '1px solid var(--border)' }}
              onClick={() => { setInputMode('upload'); setError(''); }}
            >
              <Upload size={15} /> Upload Video
            </button>
            <button
              type="button"
              className={`nav-btn ${inputMode === 'camera' ? 'active' : ''}`}
              style={{ flex: 1, justifyContent: 'center', border: '1px solid var(--border)' }}
              onClick={() => { setInputMode('camera'); setError(''); }}
            >
              <Video size={15} /> Live Camera
            </button>
          </div>

          {inputMode === 'upload' ? (
            <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div
                className={`dropzone ${dragActive ? 'drag' : ''}`}
                onClick={() => fileRef.current?.click()}
                onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  handleFile(e.dataTransfer.files?.[0]);
                }}
              >
                <Upload size={30} style={{ color: 'var(--accent)', marginBottom: '0.5rem' }} />
                <div style={{ fontWeight: 600 }}>
                  {file ? file.name : 'Drop MP4 / MOV / WebM exercise clip here'}
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--muted)', marginTop: '0.25rem' }}>
                  {file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB ready` : 'Supports front, side, and diagonal camera views'}
                </div>
                <input
                  ref={fileRef}
                  type="file"
                  accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                  style={{ display: 'none' }}
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '0.82rem', color: 'var(--muted)', marginBottom: '0.35rem' }}>
                  Exercise Category (optional override)
                </label>
                <select className="select" value={exercise} onChange={(e) => setExercise(e.target.value)}>
                  {EXERCISE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </select>
              </div>

              <button className="btn btn-primary" type="submit" disabled={loading}>
                {loading ? <Loader2 size={18} className="spin" /> : <Activity size={18} />}
                {loading ? 'Extracting Pose & Analyzing ERP...' : 'Analyze Exercise Form'}
              </button>
            </form>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
              <div>
                <label style={{ display: 'block', fontSize: '0.82rem', color: 'var(--muted)', marginBottom: '0.35rem' }}>
                  Exercise Category (optional override)
                </label>
                <select className="select" value={exercise} onChange={(e) => setExercise(e.target.value)}>
                  {EXERCISE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </select>
              </div>
              <LiveCameraPanel
                loading={loading}
                onError={setError}
                onAnalyzeClip={(clipFile) => {
                  setFile(clipFile);
                  runVideoAnalysis(clipFile);
                }}
              />
            </div>
          )}

          {error && <div className="alert-err">{error}</div>}
        </div>

        <div className="card">
          <div className="card-title">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
              <SlidersHorizontal size={16} /> Quick Feature Vector Test (JSON)
            </span>
            <button type="button" className="btn btn-secondary" style={{ padding: '0.35rem 0.7rem', fontSize: '0.78rem' }} onClick={handleLoadSampleFeatures}>
              Load Real Test Sample
            </button>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <select className="select" value={featureEx} onChange={(e) => setFeatureEx(e.target.value)}>
              <option value="bodyweight-squat">Bodyweight Squat</option>
              <option value="push-up">Standard Push-Up</option>
              <option value="biceps-curl">Alternating Dumbbell Biceps Curl</option>
            </select>
            <textarea
              className="input"
              rows={3}
              placeholder="Click 'Load Real Test Sample' or paste a feature array [v1, v2, ...]"
              value={featureJson}
              onChange={(e) => setFeatureJson(e.target.value)}
            />
            <button type="button" className="btn btn-secondary" disabled={loading || !featureJson.trim()} onClick={handlePredictFeatures}>
              Run /predict/features
            </button>
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
        {!result ? (
          <div className="card" style={{ minHeight: 320, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', textAlign: 'center', color: 'var(--muted)' }}>
            <Sparkles size={34} style={{ color: 'var(--accent)', marginBottom: '0.75rem' }} />
            <div style={{ fontWeight: 700, color: 'var(--text)', marginBottom: '0.35rem' }}>
              Awaiting Exercise Video or Feature Sample
            </div>
            <p style={{ maxWidth: 420, fontSize: '0.9rem' }}>
              Upload a squat, push-up, or biceps curl video to inspect detected exercise class, good/incorrect form confidence, repetition count, joint angle trajectories, and Extended Relative Phase curves.
            </p>
          </div>
        ) : (
          <>
            <div className="grid-4" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))' }}>
              <div className="card">
                <div className="kpi-label">Detected Exercise</div>
                <div className="kpi-value" style={{ fontSize: '1.15rem', textTransform: 'capitalize' }}>
                  {result.exercise.replace('-', ' ')}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--accent)', marginTop: '0.25rem' }}>
                  {(result.exercise_confidence * 100).toFixed(1)}% confidence
                </div>
              </div>
              <div className="card">
                <div className="kpi-label">Form Classification</div>
                <div style={{ marginTop: '0.4rem' }}>
                  <span className={`badge ${result.form_label}`}>
                    {result.form_label === 'good' ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
                    {result.form_label === 'good' ? 'GOOD FORM' : 'INCORRECT'}
                  </span>
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--muted)', marginTop: '0.3rem' }}>
                  {(result.form_confidence * 100).toFixed(1)}% confidence
                </div>
              </div>
              <div className="card">
                <div className="kpi-label">Quality Score (MQS)</div>
                <div className="kpi-value" style={{ color: result.quality_score >= 75 ? 'var(--good)' : 'var(--accent)' }}>
                  {result.quality_score ?? 0}<span style={{ fontSize: '0.85rem', color: 'var(--muted)' }}>/100</span>
                </div>
                <div style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>{result.risk_level}</div>
              </div>
              <div className="card">
                <div className="kpi-label">Repetitions & ROM</div>
                <div className="kpi-value">{result.rep_count} reps</div>
                <div style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                  ROM: {result.rom_deg}° · Pose: {(result.pose_coverage * 100).toFixed(0)}%
                </div>
              </div>
            </div>

            {result.biomech_subscores && Object.keys(result.biomech_subscores).length > 0 && (
              <div className="card">
                <div className="card-title">
                  <span>Clinical Biomechanical Scorecard &amp; Fatigue Telemetry</span>
                  <button type="button" className="btn btn-secondary" onClick={handleExportReport} style={{ padding: '0.32rem 0.7rem', fontSize: '0.78rem' }}>
                    <Download size={14} /> Export Report
                  </button>
                </div>
                <div className="grid-2" style={{ gap: '1rem' }}>
                  {[
                    ['ROM Completion', result.biomech_subscores.rom_completion, '#38bdf8'],
                    ['ERP Phase Synchronization', result.biomech_subscores.erp_coordination, '#818cf8'],
                    ['Bilateral Symmetry Index', result.biomech_subscores.symmetry_index, '#10b981'],
                    ['Dimensionless Jerk Smoothness', result.biomech_subscores.smoothness_index, '#f59e0b'],
                  ].map(([lbl, val, col]) => (
                    <div key={lbl}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.2rem' }}>
                        <span>{lbl}</span>
                        <span><b>{Number(val ?? 0).toFixed(1)}</b> / 100</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.min(100, Number(val ?? 0))}%`, background: col }} />
                      </div>
                    </div>
                  ))}
                </div>
                <div style={{ display: 'flex', gap: '1.25rem', flexWrap: 'wrap', marginTop: '0.85rem', fontSize: '0.8rem', color: 'var(--muted)' }}>
                  <span>L/R Asymmetry: <b>{result.asymmetry_pct}%</b></span>
                  <span>Smoothness Score: <b>{result.smoothness_score}/100</b></span>
                  <span>Set Fatigue Drift (ΔROM): <b>{result.fatigue_drift_deg >= 0 ? `+${result.fatigue_drift_deg}` : result.fatigue_drift_deg}°</b></span>
                </div>
              </div>
            )}

            <div className="card">
              <div className="card-title">
                <span>Class Probabilities & Coaching Feedback</span>
                <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>{result.inference_ms} ms</span>
              </div>
              <div className="grid-2" style={{ gap: '1rem' }}>
                <div>
                  {Object.entries(result.form_probabilities).map(([k, v]) => (
                    <div key={k} style={{ marginBottom: '0.65rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', marginBottom: '0.2rem' }}>
                        <span style={{ textTransform: 'capitalize' }}>{k} form</span>
                        <span>{(v * 100).toFixed(1)}%</span>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${Math.round(v * 100)}%`,
                            background: k === 'good' ? 'var(--good)' : 'var(--bad)',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <ul style={{ paddingLeft: '1.1rem', fontSize: '0.86rem', color: 'var(--muted)', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                  {result.feedback.map((tip, i) => (
                    <li key={i}>{tip}</li>
                  ))}
                </ul>
              </div>
            </div>

            {result.angle_series?.length > 0 && (
              <div className="card">
                <div className="card-title">Primary Joint Angle Trajectory & Repetition Peaks</div>
                <LineChart
                  data={result.angle_series}
                  series={[{ key: 'angle', label: 'Primary Joint Angle (deg)', color: '#38bdf8' }]}
                  markers={result.rep_timestamps || []}
                  yLabel="deg"
                />
              </div>
            )}

            {result.erp_series?.length > 0 && (
              <div className="grid-2" style={{ gap: '1.25rem' }}>
                <div className="card">
                  <div className="card-title">Extended Relative Phase (Δφ Angle &amp; Δφ Distance)</div>
                  <LineChart
                    data={result.erp_series}
                    series={[
                      { key: 'delta_angle', label: 'Δφ Angle (sin)', color: '#818cf8' },
                      { key: 'delta_distance', label: 'Δφ Distance', color: '#f59e0b' },
                    ]}
                  />
                </div>
                <div className="card">
                  <div className="card-title">Phase Portrait Limit-Cycle (θ&apos; vs. ω&apos;)</div>
                  <PhasePortraitChart points={result.phase_portrait || []} />
                </div>
              </div>
            )}

            {result.rep_breakdown?.length > 0 && (
              <div className="card">
                <div className="card-title">Per-Repetition Kinematic &amp; Tempo Breakdown</div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Rep</th>
                        <th>Window (s)</th>
                        <th>Ecc / Conc (s)</th>
                        <th>ROM</th>
                        <th>Peak Angle</th>
                        <th>ERP Sync</th>
                        <th>Score</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.rep_breakdown.map((rep) => (
                        <tr key={rep.rep_index}>
                          <td><b>#{rep.rep_index}</b></td>
                          <td>{rep.start_s}–{rep.end_s}s ({rep.duration_s}s)</td>
                          <td>{rep.eccentric_s}s / {rep.concentric_s}s ({rep.tempo_ratio}x)</td>
                          <td>{rep.rom_deg}°</td>
                          <td>{rep.peak_flexion_deg}°</td>
                          <td>{rep.erp_sync}%</td>
                          <td><b>{rep.rep_quality}</b></td>
                          <td>
                            <span className={`badge ${rep.status === 'Optimal' ? 'good' : 'bad'}`}>
                              {rep.status}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {result.top_explanations?.length > 0 && (
              <div className="card">
                <div className="card-title">Top Biomechanical Feature Drivers</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                  {result.top_explanations.map((item) => (
                    <div key={item.feature}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                        <span>{item.feature}</span>
                        <span style={{ color: 'var(--muted)' }}>
                          val: {item.value} · weight: {(item.importance * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="bar-track" style={{ marginTop: '0.2rem' }}>
                        <div className="bar-fill" style={{ width: `${Math.min(100, item.importance * 400)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
