import React, { useEffect, useState } from 'react';
import { Dumbbell, Activity, BarChart3, BookOpen } from 'lucide-react';
import { fetchHealth, fetchMetrics } from './services/api';
import PredictPage from './pages/PredictPage';
import EvaluationPage from './pages/EvaluationPage';
import AboutPage from './pages/AboutPage';

export default function App() {
  const [tab, setTab] = useState('predict');
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState('');

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth({ status: 'degraded', models_loaded: false }));
    fetchMetrics()
      .then((d) => {
        setMetrics(d);
        setMetricsError('');
      })
      .catch((err) => setMetricsError(err.message))
      .finally(() => setMetricsLoading(false));
  }, []);

  return (
    <div>
      <header className="navbar">
        <div className="container nav-inner">
          <div className="brand">
            <span className="brand-badge">
              <Dumbbell size={18} />
            </span>
            <span>Body Forge AI</span>
          </div>

          <nav className="nav-tabs">
            <button type="button" className={`nav-btn ${tab === 'predict' ? 'active' : ''}`} onClick={() => setTab('predict')}>
              <Activity size={16} /> Form Analyzer
            </button>
            <button type="button" className={`nav-btn ${tab === 'eval' ? 'active' : ''}`} onClick={() => setTab('eval')}>
              <BarChart3 size={16} /> Model Performance
            </button>
            <button type="button" className={`nav-btn ${tab === 'about' ? 'active' : ''}`} onClick={() => setTab('about')}>
              <BookOpen size={16} /> Paper &amp; Architecture
            </button>
          </nav>

          <div className="status-pill">
            <span className={`dot ${health?.models_loaded ? 'ok' : 'err'}`} />
            <span>{health?.models_loaded ? `API Ready (${health.device})` : 'API Offline / Loading'}</span>
          </div>
        </div>
      </header>

      <main className="container">
        {tab === 'predict' && <PredictPage metrics={metrics} />}
        {tab === 'eval' && <EvaluationPage metrics={metrics} loading={metricsLoading} error={metricsError} />}
        {tab === 'about' && <AboutPage />}
      </main>
    </div>
  );
}
