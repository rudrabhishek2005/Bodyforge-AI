const RAW_API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').trim().replace(/\/+$/, '');
const API_BASE = /^https?:\/\//i.test(RAW_API) ? RAW_API : `https://${RAW_API}`;

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchMetrics() {
  const res = await fetch(`${API_BASE}/metrics`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to load metrics (${res.status})`);
  }
  return res.json();
}

export async function predictVideo(file, exercise = '') {
  const form = new FormData();
  form.append('file', file);
  if (exercise) form.append('exercise', exercise);

  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: form,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Prediction failed (${res.status})`);
  }
  return data;
}

export async function predictFeatures(exercise, features) {
  const res = await fetch(`${API_BASE}/predict/features`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ exercise, features }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Feature prediction failed (${res.status})`);
  }
  return data;
}

export function plotUrl(filename) {
  return `${API_BASE}/plots/${filename}`;
}

export function poseModelUrl() {
  return `${API_BASE}/models/pose_landmarker_full.task`;
}
