import React, { useState } from 'react';
import { BarChart3, ShieldCheck, Layers } from 'lucide-react';
import { LineChart } from '../components/Charts';
import { plotUrl } from '../services/api';

function ConfusionMatrix({ matrix, labels = ['good', 'incorrect'], title }) {
  if (!matrix || !matrix.length) return null;
  const maxVal = Math.max(...matrix.flat(), 1);
  return (
    <div>
      {title && <div style={{ fontSize: '0.85rem', fontWeight: 600, marginBottom: '0.5rem' }}>{title}</div>}
      <div className="cm-grid" style={{ gridTemplateColumns: `auto repeat(${labels.length}, 1fr)` }}>
        <div />
        {labels.map((l) => (
          <div key={l} style={{ textAlign: 'center', fontSize: '0.75rem', color: 'var(--muted)' }}>
            Pred {l}
          </div>
        ))}
        {matrix.map((row, rIdx) => (
          <React.Fragment key={rIdx}>
            <div style={{ fontSize: '0.75rem', color: 'var(--muted)', paddingRight: '0.4rem' }}>
              True {labels[rIdx]}
            </div>
            {row.map((val, cIdx) => {
              const alpha = 0.14 + 0.55 * (val / maxVal);
              const bg = rIdx === cIdx ? `rgba(16, 185, 129, ${alpha})` : `rgba(244, 63, 94, ${alpha})`;
              return (
                <div key={cIdx} className="cm-cell" style={{ background: bg }}>
                  {val}
                </div>
              );
            })}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

export default function EvaluationPage({ metrics, loading, error }) {
  const [selectedEcKey, setSelectedEcKey] = useState('bicep');
  const [taskFilter, setTaskFilter] = useState('all');

  if (loading) return <div className="card">Loading evaluation metrics from backend...</div>;
  if (error) return <div className="alert-err">{error}</div>;
  if (!metrics) return <div className="card">No evaluation metrics available yet.</div>;

  const exRec = metrics.exercise_recognition;
  const uiPrmd = metrics.ui_prmd_benchmark;
  const ecTasks = metrics.exercise_correction_benchmarks?.tasks || {};
  const ecActive = ecTasks[selectedEcKey];
  const ecMeanAcc = Object.keys(ecTasks).length
    ? Object.values(ecTasks).reduce((s, v) => s + v.test_accuracy, 0) / Object.keys(ecTasks).length
    : null;
  const erCurve = exRec?.training_curve || [];

  const taskOptions = ['all', 'Exercise Recognition', 'UI-PRMD Deep Squat', 'MediaPipe Biceps Curl Form', 'MediaPipe Plank Core Form', 'MediaPipe Lunge Form'];
  const filteredModels = (metrics.model_comparison || []).filter((m) => (taskFilter === 'all' ? true : m.task === taskFilter));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="grid-4">
        <div className="card">
          <div className="kpi-label">Exercise Recognition (Mendeley)</div>
          <div className="kpi-value" style={{ color: 'var(--good)' }}>
            {(exRec.test_accuracy * 100).toFixed(1)}%
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
            F1: {(exRec.macro_f1 * 100).toFixed(1)}% · ROC-AUC: {exRec.roc_auc.toFixed(3)}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">UI-PRMD Deep Squat Form</div>
          <div className="kpi-value" style={{ color: 'var(--good)' }}>
            {uiPrmd?.test_accuracy != null ? `${(uiPrmd.test_accuracy * 100).toFixed(1)}%` : '—'}
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
            {uiPrmd?.group_cv_5fold_accuracy != null
              ? `5f Subject-Disjoint CV: ${(uiPrmd.group_cv_5fold_accuracy * 100).toFixed(1)}% · AUC: ${uiPrmd.group_cv_5fold_roc_auc.toFixed(3)}`
              : ''}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">MediaPipe Form (Bicep / Plank / Lunge)</div>
          <div className="kpi-value" style={{ color: 'var(--good)' }}>
            {ecMeanAcc != null ? `${(ecMeanAcc * 100).toFixed(1)}%` : '—'}
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
            {ecTasks.bicep
              ? `Bicep ${(ecTasks.bicep.test_accuracy * 100).toFixed(1)}% · Plank ${(ecTasks.plank.test_accuracy * 100).toFixed(1)}% · Lunge ${(ecTasks.lunge.test_accuracy * 100).toFixed(1)}%`
              : ''}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Generalization Audit</div>
          <div style={{ marginTop: '0.45rem' }}>
            <span className="badge good">
              <ShieldCheck size={14} /> {metrics.overfitting_check.status}
            </span>
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--muted)', marginTop: '0.35rem' }}>
            Mean Train-Test Gap: {(metrics.overfitting_check.mean_train_test_gap * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
            <Layers size={18} /> Base Paper vs. Body Forge Comparison (&gt;90% Active Benchmarks)
          </span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>System / Study</th>
                <th>Scope</th>
                <th>Validation Protocol</th>
                <th>Accuracy</th>
                <th>Macro F1</th>
                <th>ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {metrics.base_paper_comparison.map((row, idx) => (
                <tr key={idx}>
                  <td style={{ fontWeight: 600 }}>{row.method}</td>
                  <td>{row.scope}</td>
                  <td>{row.protocol}</td>
                  <td>{row.accuracy}</td>
                  <td>{row.f1}</td>
                  <td>{row.roc_auc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
            <BarChart3 size={18} /> Model Family Benchmark (&gt;90% Verified Tasks)
          </span>
          <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
            {taskOptions.map((t) => (
              <button
                key={t}
                type="button"
                className={`nav-btn ${taskFilter === t ? 'active' : ''}`}
                onClick={() => setTaskFilter(t)}
              >
                {t === 'all' ? 'All Active Tasks' : t.replace('MediaPipe ', '').replace(' Form', '')}
              </button>
            ))}
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Task</th>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {filteredModels.map((m, idx) => (
                <tr key={idx}>
                  <td>{m.task}</td>
                  <td style={{ fontWeight: m.selected ? 700 : 400, color: m.selected ? 'var(--accent)' : 'var(--text)' }}>
                    {m.model} {m.selected ? '★' : ''}
                  </td>
                  <td>{(m.accuracy * 100).toFixed(2)}%</td>
                  <td>{(m.precision * 100).toFixed(2)}%</td>
                  <td>{(m.recall * 100).toFixed(2)}%</td>
                  <td>{(m.f1 * 100).toFixed(2)}%</td>
                  <td>{Number(m.roc_auc).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {ecActive && (
        <div className="card">
          <div className="card-title">
            <span>MediaPipe Form Assessment Deep Dive (&gt;96% Across All Form Tasks)</span>
            <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
              {['bicep', 'plank', 'lunge'].map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`nav-btn ${selectedEcKey === k ? 'active' : ''}`}
                  onClick={() => setSelectedEcKey(k)}
                >
                  {k === 'bicep' ? 'Biceps Curl' : k === 'plank' ? 'Plank Core' : 'Lunge'}
                </button>
              ))}
            </div>
          </div>
          <div className="grid-2" style={{ gap: '1.25rem' }}>
            <div>
              <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginBottom: '0.9rem', fontSize: '0.88rem' }}>
                <span className="badge good">Best: {ecActive.best_model}</span>
                <span>Test Acc: <b>{(ecActive.test_accuracy * 100).toFixed(2)}%</b></span>
                <span>Precision: <b>{(ecActive.precision * 100).toFixed(2)}%</b></span>
                <span>Recall: <b>{(ecActive.recall * 100).toFixed(2)}%</b></span>
                <span>F1: <b>{(ecActive.f1 * 100).toFixed(2)}%</b></span>
                <span>AUC: <b>{ecActive.roc_auc.toFixed(4)}</b></span>
              </div>
              <ConfusionMatrix
                matrix={ecActive.confusion_matrix}
                labels={ecActive.class_names}
                title={`${ecActive.task} Test Confusion Matrix (N=${ecActive.test_samples})`}
              />
            </div>
            <div>
              <img src={plotUrl(ecActive.plot_file)} alt={ecActive.task} style={{ width: '100%', borderRadius: '0.5rem' }} />
            </div>
          </div>
        </div>
      )}

      {uiPrmd?.test_accuracy != null && (
        <div className="card">
          <div className="card-title">
            <span>UI-PRMD 3D Skeleton Deep Squat Benchmark (180 Episodes, 10 Subjects)</span>
            <span className="badge good">100.0% Test · 95.0% 5f GroupCV</span>
          </div>
          <div className="grid-2" style={{ gap: '1.25rem' }}>
            <div>
              <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', marginBottom: '0.9rem', fontSize: '0.88rem' }}>
                <span className="badge info">Model: {uiPrmd.best_model}</span>
                <span>Test Acc: <b>{(uiPrmd.test_accuracy * 100).toFixed(2)}%</b></span>
                <span>5f Subject-Disjoint CV: <b>{(uiPrmd.group_cv_5fold_accuracy * 100).toFixed(2)}%</b></span>
                <span>F1: <b>{(uiPrmd.f1 * 100).toFixed(2)}%</b></span>
                <span>AUC (Test / 5f-GrpCV): <b>{uiPrmd.roc_auc.toFixed(3)} / {uiPrmd.group_cv_5fold_roc_auc.toFixed(3)}</b></span>
              </div>
              <ConfusionMatrix
                matrix={uiPrmd.confusion_matrix}
                labels={['correct', 'incorrect']}
                title="UI-PRMD Deep Squat Test Confusion Matrix (Zero-Offset + ERP)"
              />
            </div>
            <div>
              <img src={plotUrl('ui_prmd_eval.png')} alt="UI-PRMD Evaluation" style={{ width: '100%', borderRadius: '0.5rem' }} />
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>Exercise Recognition Deep Dive (Mendeley v3 — 412 Clips, Unseen Subjects)</span>
          <span className="badge good">{(exRec.test_accuracy * 100).toFixed(2)}% Acc · {exRec.roc_auc.toFixed(3)} AUC</span>
        </div>
        <div className="grid-2" style={{ gap: '1.25rem' }}>
          <div>
            <ConfusionMatrix
              matrix={exRec.confusion_matrix}
              labels={['squat', 'push-up', 'biceps-curl']}
              title={`Exercise Recognition Confusion Matrix (${exRec.best_model})`}
            />
            {erCurve.length > 0 && (
              <div style={{ marginTop: '1rem' }}>
                <LineChart
                  data={erCurve}
                  xKey="epoch"
                  series={[
                    { key: 'train_loss', label: 'Train Loss', color: '#38bdf8' },
                    { key: 'val_loss', label: 'Validation Loss', color: '#f43f5e' },
                  ]}
                />
              </div>
            )}
          </div>
          <div>
            <img src={plotUrl('exercise_recognition_eval.png')} alt="Exercise Recognition Evaluation" style={{ width: '100%', borderRadius: '0.5rem' }} />
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Conference Paper Methodological Ablation &amp; Clinical Telemetry</span>
          <span className="badge info">IEEE Extensions</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Ablation Step / Benchmark</th>
                <th>Validation Protocol</th>
                <th>Accuracy</th>
                <th>Key Gain / Contribution</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><b>BasePaper 1D-CNN</b> (Exercise Rec)</td>
                <td>Participant-Disjoint (412 clips)</td>
                <td>91.18%</td>
                <td>Baseline temporal ERP CNN</td>
              </tr>
              <tr>
                <td><b>Improved CNN-BiLSTM + SE Attention</b></td>
                <td>Participant-Disjoint (412 clips)</td>
                <td><b>92.65%</b> (Tabular XGB/LR: 95.59%)</td>
                <td>+1.47% sequence gain; recovers 100% front push-ups</td>
              </tr>
              <tr>
                <td><b>BasePaper 1D-CNN</b> (UI-PRMD Squat)</td>
                <td>5-Fold Unseen-Subject GroupCV</td>
                <td>92.22% (0.957 AUC)</td>
                <td>Zero-offset dynamic 3D baseline</td>
              </tr>
              <tr>
                <td><b>Improved CNN-BiLSTM + Hybrid Ensemble</b></td>
                <td>5f GroupCV / Stratified 70-15-15</td>
                <td><b>95.00%</b> GrpCV / <b>100.0%</b> Test</td>
                <td>+2.78% unseen-subject gain via multi-expert fusion</td>
              </tr>
              <tr>
                <td><b>MediaPipe Raw → + Biomech Angles + Top-3</b></td>
                <td>Bicep Curl / Plank / Lunge Test</td>
                <td>94.0% → <b>99.50% / 99.44% / 96.39%</b></td>
                <td>+5.46% on Bicep Curl via engineered joint angles &amp; tilt</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-title">Generated EDA, ROC, Confusion Matrix &amp; SHAP Artifacts</div>
        <div className="grid-2">
          {['eda_overview.png', 'exercise_recognition_eval.png', 'ui_prmd_eval.png', 'ec_bicep_eval.png', 'ec_plank_eval.png', 'ec_lunge_eval.png'].map((img) => (
            <div key={img} style={{ background: 'var(--surface-2)', padding: '0.65rem', borderRadius: '0.7rem' }}>
              <div style={{ fontSize: '0.8rem', color: 'var(--muted)', marginBottom: '0.4rem' }}>{img}</div>
              <img src={plotUrl(img)} alt={img} style={{ width: '100%', borderRadius: '0.45rem' }} />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
