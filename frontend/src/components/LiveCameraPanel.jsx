import React, { useEffect, useRef, useState } from 'react';
import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import {
  Activity,
  Camera,
  Download,
  Eye,
  EyeOff,
  FlipHorizontal,
  Loader2,
  RotateCcw,
  Square,
  SwitchCamera,
  UploadCloud,
  Video,
} from 'lucide-react';
import { poseModelUrl } from '../services/api';

const CDN_FALLBACK_POSE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

// Core biomechanical joints used in Squat, Push-Up, and Biceps Curl
const KEY_BIOMECH_NODES = new Set([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]);

function pickMimeType() {
  if (typeof window === 'undefined' || typeof window.MediaRecorder === 'undefined') {
    return '';
  }
  const candidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4',
  ];
  for (const type of candidates) {
    if (window.MediaRecorder.isTypeSupported?.(type)) {
      return type;
    }
  }
  return '';
}

function formatClock(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  return `${m}:${s}`;
}

function jointAngleDeg(a, b, c) {
  if (!a || !b || !c) return null;
  if ((a.visibility ?? 1) < 0.35 || (b.visibility ?? 1) < 0.35 || (c.visibility ?? 1) < 0.35) {
    return null;
  }
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const n1 = Math.hypot(v1x, v1y);
  const n2 = Math.hypot(v2x, v2y);
  if (n1 < 1e-5 || n2 < 1e-5) return null;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
  return Math.round((Math.acos(cos) * 180) / Math.PI);
}

function drawPoseOverlay(ctx, width, height, landmarks) {
  ctx.clearRect(0, 0, width, height);
  if (!landmarks || landmarks.length === 0) return;

  const connections = PoseLandmarker.POSE_CONNECTIONS || [];
  ctx.lineCap = 'round';

  // Draw skeleton edges
  for (const conn of connections) {
    const p1 = landmarks[conn.start];
    const p2 = landmarks[conn.end];
    if (!p1 || !p2) continue;
    const vis1 = p1.visibility ?? 1;
    const vis2 = p2.visibility ?? 1;
    if (vis1 < 0.35 || vis2 < 0.35) continue;

    const isCore = KEY_BIOMECH_NODES.has(conn.start) && KEY_BIOMECH_NODES.has(conn.end);
    ctx.strokeStyle = isCore ? 'rgba(56, 189, 248, 0.92)' : 'rgba(129, 140, 248, 0.6)';
    ctx.lineWidth = isCore ? Math.max(2.5, width * 0.0042) : Math.max(1.5, width * 0.0025);
    ctx.beginPath();
    ctx.moveTo(p1.x * width, p1.y * height);
    ctx.lineTo(p2.x * width, p2.y * height);
    ctx.stroke();
  }

  // Draw 33 joint nodes
  const baseRadius = Math.max(3.5, width * 0.0055);
  for (let i = 0; i < landmarks.length; i += 1) {
    const lm = landmarks[i];
    const vis = lm.visibility ?? 1;
    if (vis < 0.3) continue;

    const x = lm.x * width;
    const y = lm.y * height;
    const isCore = KEY_BIOMECH_NODES.has(i);
    const r = isCore ? baseRadius * 1.3 : baseRadius * 0.85;

    ctx.beginPath();
    ctx.arc(x, y, r + 1.5, 0, Math.PI * 2);
    ctx.fillStyle = '#06101f';
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = isCore ? (vis >= 0.65 ? '#10b981' : '#f59e0b') : '#38bdf8';
    ctx.fill();
  }
}

export default function LiveCameraPanel({ loading, onAnalyzeClip, onError }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const countdownTimerRef = useRef(null);
  const recTimerRef = useRef(null);
  const rafRef = useRef(null);
  const landmarkerRef = useRef(null);
  const landmarkerPromiseRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);
  const lastTsMsRef = useRef(0);
  const runIdRef = useRef(0);
  const durationLimitRef = useRef(10);
  const countdownSettingRef = useRef(3);
  const showNodesRef = useRef(true);

  const [phase, setPhase] = useState('starting'); // idle | starting | ready | countdown | recording | recorded
  const [facingMode, setFacingMode] = useState('user');
  const [mirrored, setMirrored] = useState(true);
  const [showNodes, setShowNodes] = useState(true);
  const [poseStatus, setPoseStatus] = useState('loading'); // loading | tracking | searching | off | error
  const [visibleNodeCount, setVisibleNodeCount] = useState(0);
  const [liveAngles, setLiveAngles] = useState({ knee: null, elbow: null });
  const [countdownSetting, setCountdownSetting] = useState(3);
  const [durationLimit, setDurationLimit] = useState(10);
  const [countdownLeft, setCountdownLeft] = useState(0);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [recordedFile, setRecordedFile] = useState(null);
  const [recordedUrl, setRecordedUrl] = useState('');

  durationLimitRef.current = durationLimit;
  countdownSettingRef.current = countdownSetting;
  showNodesRef.current = showNodes;

  const clearTimers = () => {
    if (countdownTimerRef.current) {
      clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    if (recTimerRef.current) {
      clearInterval(recTimerRef.current);
      recTimerRef.current = null;
    }
  };

  const stopPoseLoop = () => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    setVisibleNodeCount(0);
    setLiveAngles({ knee: null, elbow: null });
  };

  const ensurePoseLandmarker = async () => {
    if (landmarkerRef.current) return landmarkerRef.current;
    if (landmarkerPromiseRef.current) return landmarkerPromiseRef.current;

    setPoseStatus('loading');
    landmarkerPromiseRef.current = (async () => {
      const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      const modelCandidates = [poseModelUrl(), CDN_FALLBACK_POSE_MODEL];
      const delegates = ['GPU', 'CPU'];

      for (const modelAssetPath of modelCandidates) {
        for (const delegate of delegates) {
          try {
            const lm = await PoseLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath, delegate },
              runningMode: 'VIDEO',
              numPoses: 1,
              minPoseDetectionConfidence: 0.45,
              minPosePresenceConfidence: 0.45,
              minTrackingConfidence: 0.45,
            });
            landmarkerRef.current = lm;
            return lm;
          } catch {
            // Try next delegate / model URL
          }
        }
      }
      throw new Error('Could not initialize browser PoseLandmarker.');
    })();

    try {
      return await landmarkerPromiseRef.current;
    } catch (err) {
      landmarkerPromiseRef.current = null;
      setPoseStatus('error');
      throw err;
    }
  };

  const stopStream = (invalidateRun = true) => {
    if (invalidateRun) runIdRef.current += 1;
    clearTimers();
    stopPoseLoop();
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.onstop = null;
      try {
        recorderRef.current.stop();
      } catch {
        // ignore teardown stop errors
      }
    }
    recorderRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  };

  const stopRecording = () => {
    clearTimers();
    const rec = recorderRef.current;
    if (rec && rec.state !== 'inactive') {
      rec.stop();
    }
  };

  const beginCapture = (activeRunId) => {
    if (!streamRef.current || activeRunId !== runIdRef.current) return;
    onError?.('');
    chunksRef.current = [];
    setElapsedSec(0);

    const mimeType = pickMimeType();
    let recorder;
    try {
      recorder = mimeType
        ? new MediaRecorder(streamRef.current, { mimeType })
        : new MediaRecorder(streamRef.current);
    } catch {
      recorder = new MediaRecorder(streamRef.current);
    }

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        chunksRef.current.push(ev.data);
      }
    };

    recorder.onstop = () => {
      clearTimers();
      stopPoseLoop();
      if (activeRunId !== runIdRef.current) return;
      const activeMime = recorder.mimeType || mimeType || 'video/webm';
      const ext = activeMime.includes('mp4') ? 'mp4' : 'webm';
      const blob = new Blob(chunksRef.current, { type: activeMime });
      if (blob.size < 1024) {
        onError?.('Recorded clip was too short. Try recording at least 2–3 seconds of movement.');
        setPhase(streamRef.current ? 'ready' : 'idle');
        return;
      }
      const clipFile = new File([blob], `live_exercise_${Date.now()}.${ext}`, { type: activeMime });
      const url = URL.createObjectURL(blob);

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }

      setRecordedFile(clipFile);
      setRecordedUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return url;
      });
      setPhase('recorded');
      onAnalyzeClip?.(clipFile);
    };

    recorderRef.current = recorder;
    recorder.start(250);
    setPhase('recording');

    const startedAt = Date.now();
    recTimerRef.current = setInterval(() => {
      if (activeRunId !== runIdRef.current) {
        clearTimers();
        return;
      }
      const sec = Math.floor((Date.now() - startedAt) / 1000);
      setElapsedSec(sec);
      const limit = durationLimitRef.current;
      if (limit > 0 && sec >= limit) {
        stopRecording();
      }
    }, 250);
  };

  const startCountdownThenRecord = (activeRunId) => {
    if (!streamRef.current || activeRunId !== runIdRef.current) return;
    const delay = countdownSettingRef.current;
    if (delay <= 0) {
      beginCapture(activeRunId);
      return;
    }
    setCountdownLeft(delay);
    setPhase('countdown');
    let left = delay;
    countdownTimerRef.current = setInterval(() => {
      if (activeRunId !== runIdRef.current) {
        clearTimers();
        return;
      }
      left -= 1;
      if (left <= 0) {
        clearInterval(countdownTimerRef.current);
        countdownTimerRef.current = null;
        setCountdownLeft(0);
        beginCapture(activeRunId);
      } else {
        setCountdownLeft(left);
      }
    }, 1000);
  };

  const startCameraSession = async ({ nextFacing = facingMode, autoRecord = true } = {}) => {
    onError?.('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setPhase('idle');
      onError?.('Live camera requires HTTPS or localhost in a modern browser.');
      return;
    }
    if (typeof window.MediaRecorder === 'undefined') {
      setPhase('idle');
      onError?.('Video recording (MediaRecorder API) is not supported in this browser.');
      return;
    }

    stopStream(true);
    const activeRunId = runIdRef.current;
    setRecordedUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return '';
    });
    setRecordedFile(null);
    setPhase('starting');

    // Warm up MediaPipe PoseLandmarker in parallel with webcam opening
    ensurePoseLandmarker().catch(() => {});

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: nextFacing },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      if (activeRunId !== runIdRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;
      if (autoRecord) {
        startCountdownThenRecord(activeRunId);
      } else {
        setPhase('ready');
      }
    } catch (err) {
      if (activeRunId !== runIdRef.current) return;
      setPhase('idle');
      const msg =
        err?.name === 'NotAllowedError'
          ? 'Camera permission denied. Allow camera access in browser site settings and try again.'
          : err?.name === 'NotFoundError'
            ? 'No webcam detected on this device.'
            : `Unable to start camera: ${err?.message || 'Unknown error'}`;
      onError?.(msg);
    }
  };

  // Auto-open camera, record, and upload immediately when Live Camera tab is opened
  useEffect(() => {
    startCameraSession({ nextFacing: 'user', autoRecord: true });
    return () => {
      stopStream(true);
      if (landmarkerRef.current) {
        try {
          landmarkerRef.current.close();
        } catch {
          // ignore close errors
        }
        landmarkerRef.current = null;
        landmarkerPromiseRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    return () => {
      if (recordedUrl) {
        URL.revokeObjectURL(recordedUrl);
      }
    };
  }, [recordedUrl]);

  // Attach active stream and run real-time pose node detection loop
  useEffect(() => {
    const isLive = phase === 'ready' || phase === 'countdown' || phase === 'recording';
    if (!isLive || !videoRef.current || !streamRef.current) {
      stopPoseLoop();
      return undefined;
    }

    const video = videoRef.current;
    if (video.srcObject !== streamRef.current) {
      video.srcObject = streamRef.current;
    }
    video.play?.().catch(() => {});

    let active = true;
    lastVideoTimeRef.current = -1;

    const runDetectionLoop = async () => {
      let landmarker = null;
      try {
        landmarker = await ensurePoseLandmarker();
      } catch {
        return;
      }
      if (!active) return;

      const tick = () => {
        if (!active) return;
        const canvas = canvasRef.current;
        if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0 && canvas) {
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
          const ctx = canvas.getContext('2d');

          if (!showNodesRef.current) {
            ctx?.clearRect(0, 0, canvas.width, canvas.height);
            setPoseStatus('off');
          } else if (video.currentTime !== lastVideoTimeRef.current) {
            lastVideoTimeRef.current = video.currentTime;
            const nowMs = Math.max(Math.round(performance.now()), lastTsMsRef.current + 1);
            lastTsMsRef.current = nowMs;

            try {
              const res = landmarker.detectForVideo(video, nowMs);
              const lms = res?.landmarks?.[0];
              if (lms && lms.length > 0 && ctx) {
                drawPoseOverlay(ctx, canvas.width, canvas.height, lms);
                const visible = lms.filter((p) => (p.visibility ?? 1) >= 0.4).length;
                setVisibleNodeCount(visible);
                setPoseStatus('tracking');

                const lKnee = jointAngleDeg(lms[23], lms[25], lms[27]);
                const rKnee = jointAngleDeg(lms[24], lms[26], lms[28]);
                const lElbow = jointAngleDeg(lms[11], lms[13], lms[15]);
                const rElbow = jointAngleDeg(lms[12], lms[14], lms[16]);
                setLiveAngles({
                  knee: lKnee ?? rKnee,
                  elbow: lElbow ?? rElbow,
                });
              } else {
                ctx?.clearRect(0, 0, canvas.width, canvas.height);
                setVisibleNodeCount(0);
                setPoseStatus('searching');
              }
            } catch {
              // ignore transient frame read errors
            }
          }
        }
        rafRef.current = requestAnimationFrame(tick);
      };

      rafRef.current = requestAnimationFrame(tick);
    };

    runDetectionLoop();
    return () => {
      active = false;
      stopPoseLoop();
    };
  }, [phase]);

  const handleFlipCamera = () => {
    const next = facingMode === 'user' ? 'environment' : 'user';
    setFacingMode(next);
    setMirrored(next === 'user');
    startCameraSession({ nextFacing: next, autoRecord: phase !== 'ready' });
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
      <div
        style={{
          position: 'relative',
          borderRadius: '0.85rem',
          overflow: 'hidden',
          background: '#070b12',
          border: '1px solid var(--border)',
          aspectRatio: '16 / 10',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        {(phase === 'idle' || phase === 'starting') && (
          <div style={{ textAlign: 'center', padding: '1.5rem', color: 'var(--muted)' }}>
            {phase === 'starting' ? (
              <>
                <Loader2 size={32} className="spin" style={{ color: 'var(--accent)', marginBottom: '0.5rem' }} />
                <div style={{ fontWeight: 600, color: 'var(--text)' }}>Opening Camera &amp; Loading Pose Nodes...</div>
              </>
            ) : (
              <>
                <Camera size={34} style={{ color: 'var(--accent)', marginBottom: '0.55rem' }} />
                <div style={{ fontWeight: 600, color: 'var(--text)' }}>Live Camera Paused</div>
                <div style={{ fontSize: '0.82rem', marginTop: '0.3rem', maxWidth: 320 }}>
                  Click Start Auto-Record &amp; Upload to detect live skeleton nodes, record your set, and upload automatically.
                </div>
              </>
            )}
          </div>
        )}

        {(phase === 'ready' || phase === 'countdown' || phase === 'recording') && (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                objectFit: 'contain',
                transform: mirrored ? 'scaleX(-1)' : 'none',
              }}
            />
            <canvas
              ref={canvasRef}
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                objectFit: 'contain',
                pointerEvents: 'none',
                transform: mirrored ? 'scaleX(-1)' : 'none',
              }}
            />
          </>
        )}

        {phase === 'recorded' && recordedUrl && (
          <video
            src={recordedUrl}
            controls
            playsInline
            style={{ width: '100%', height: '100%', objectFit: 'contain', background: '#000' }}
          />
        )}

        {(phase === 'ready' || phase === 'countdown' || phase === 'recording') && (
          <div
            style={{
              position: 'absolute',
              top: '0.75rem',
              right: '0.75rem',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'flex-end',
              gap: '0.35rem',
              pointerEvents: 'none',
            }}
          >
            <div
              style={{
                padding: '0.28rem 0.65rem',
                borderRadius: '999px',
                fontSize: '0.74rem',
                fontWeight: 700,
                background:
                  poseStatus === 'tracking'
                    ? 'rgba(16, 185, 129, 0.88)'
                    : poseStatus === 'searching'
                      ? 'rgba(245, 158, 11, 0.88)'
                      : 'rgba(15, 23, 42, 0.82)',
                color: poseStatus === 'tracking' || poseStatus === 'searching' ? '#04120c' : 'var(--text)',
                border: '1px solid rgba(255,255,255,0.14)',
              }}
            >
              {poseStatus === 'tracking' && `${visibleNodeCount}/33 Nodes`}
              {poseStatus === 'searching' && 'No Pose in Frame'}
              {poseStatus === 'loading' && 'Loading Pose Nodes...'}
              {poseStatus === 'off' && 'Nodes Hidden'}
              {poseStatus === 'error' && 'Pose Overlay Unavailable'}
            </div>
            {poseStatus === 'tracking' && (liveAngles.knee !== null || liveAngles.elbow !== null) && (
              <div
                style={{
                  padding: '0.24rem 0.6rem',
                  borderRadius: '0.5rem',
                  fontSize: '0.72rem',
                  fontWeight: 600,
                  background: 'rgba(11, 15, 23, 0.82)',
                  color: 'var(--accent)',
                  border: '1px solid var(--border)',
                }}
              >
                {liveAngles.knee !== null ? `Knee ${liveAngles.knee}°` : ''}
                {liveAngles.knee !== null && liveAngles.elbow !== null ? ' · ' : ''}
                {liveAngles.elbow !== null ? `Elbow ${liveAngles.elbow}°` : ''}
              </div>
            )}
          </div>
        )}

        {phase === 'recorded' && loading && (
          <div
            style={{
              position: 'absolute',
              top: '0.75rem',
              left: '0.75rem',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.45rem',
              padding: '0.32rem 0.75rem',
              borderRadius: '999px',
              background: 'rgba(14, 165, 233, 0.92)',
              color: '#fff',
              fontSize: '0.78rem',
              fontWeight: 700,
            }}
          >
            <UploadCloud size={14} /> Uploading &amp; Analyzing Video...
          </div>
        )}

        {phase === 'countdown' && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'rgba(6, 10, 18, 0.3)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              pointerEvents: 'none',
            }}
          >
            <div style={{ fontSize: '3.6rem', fontWeight: 800, color: 'var(--accent)', lineHeight: 1 }}>
              {countdownLeft}
            </div>
            <div style={{ fontSize: '0.85rem', color: 'var(--text)', marginTop: '0.4rem' }}>
              Auto-recording starts in {countdownLeft}s — step into frame...
            </div>
          </div>
        )}

        {phase === 'recording' && (
          <>
            <div
              style={{
                position: 'absolute',
                top: '0.75rem',
                left: '0.75rem',
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.45rem',
                padding: '0.3rem 0.7rem',
                borderRadius: '999px',
                background: 'rgba(244, 63, 94, 0.92)',
                color: '#fff',
                fontSize: '0.78rem',
                fontWeight: 700,
              }}
            >
              <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#fff' }} />
              REC {formatClock(elapsedSec)}
              {durationLimit > 0 ? ` / ${formatClock(durationLimit)}` : ''}
            </div>
            {durationLimit > 0 && (
              <div
                style={{
                  position: 'absolute',
                  bottom: 0,
                  left: 0,
                  right: 0,
                  height: 4,
                  background: 'rgba(255,255,255,0.18)',
                }}
              >
                <div
                  style={{
                    height: '100%',
                    width: `${Math.min(100, (elapsedSec / durationLimit) * 100)}%`,
                    background: '#fb7185',
                    transition: 'width 0.25s linear',
                  }}
                />
              </div>
            )}
          </>
        )}
      </div>

      {/* Camera Options Row */}
      <div className="grid-2" style={{ gap: '0.65rem' }}>
        <div>
          <label style={{ display: 'block', fontSize: '0.76rem', color: 'var(--muted)', marginBottom: '0.25rem' }}>
            Step-Back Countdown
          </label>
          <select
            className="select"
            value={countdownSetting}
            disabled={phase === 'countdown' || phase === 'recording'}
            onChange={(e) => setCountdownSetting(Number(e.target.value))}
          >
            <option value={0}>0s (Instant Record)</option>
            <option value={3}>3 seconds</option>
            <option value={5}>5 seconds</option>
          </select>
        </div>
        <div>
          <label style={{ display: 'block', fontSize: '0.76rem', color: 'var(--muted)', marginBottom: '0.25rem' }}>
            Auto-Record &amp; Upload After
          </label>
          <select
            className="select"
            value={durationLimit}
            disabled={phase === 'countdown' || phase === 'recording'}
            onChange={(e) => setDurationLimit(Number(e.target.value))}
          >
            <option value={8}>8 seconds (Auto-Upload)</option>
            <option value={10}>10 seconds (Auto-Upload)</option>
            <option value={15}>15 seconds (Auto-Upload)</option>
            <option value={0}>Manual Stop &amp; Upload</option>
          </select>
        </div>
      </div>

      {/* Action Buttons */}
      <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
        {phase === 'idle' && (
          <button
            type="button"
            className="btn btn-primary"
            style={{ flex: 1 }}
            onClick={() => startCameraSession({ autoRecord: true })}
          >
            <Video size={17} /> Start Auto-Record &amp; Upload
          </button>
        )}

        {phase === 'ready' && (
          <>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1 }}
              onClick={() => startCountdownThenRecord(runIdRef.current)}
            >
              <Video size={17} /> Record Set &amp; Upload
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              title="Toggle pose nodes overlay"
              onClick={() => setShowNodes((v) => !v)}
            >
              {showNodes ? <Eye size={16} /> : <EyeOff size={16} />}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              title="Mirror preview"
              onClick={() => setMirrored((m) => !m)}
            >
              <FlipHorizontal size={16} />
            </button>
            <button type="button" className="btn btn-secondary" title="Switch front/back camera" onClick={handleFlipCamera}>
              <SwitchCamera size={16} />
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => {
                stopStream(true);
                setPhase('idle');
              }}
            >
              Close
            </button>
          </>
        )}

        {phase === 'countdown' && (
          <>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1 }}
              onClick={() => {
                clearTimers();
                setCountdownLeft(0);
                beginCapture(runIdRef.current);
              }}
            >
              <Video size={16} /> Record Now
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              title="Toggle pose nodes overlay"
              onClick={() => setShowNodes((v) => !v)}
            >
              {showNodes ? <Eye size={16} /> : <EyeOff size={16} />}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => {
                clearTimers();
                setCountdownLeft(0);
                setPhase('ready');
              }}
            >
              Pause
            </button>
          </>
        )}

        {phase === 'recording' && (
          <>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1, background: 'linear-gradient(135deg, #fb7185, #e11d48)', color: '#fff' }}
              onClick={stopRecording}
            >
              <Square size={16} /> Stop &amp; Upload Now
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              title="Toggle pose nodes overlay"
              onClick={() => setShowNodes((v) => !v)}
            >
              {showNodes ? <Eye size={16} /> : <EyeOff size={16} />}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              title="Mirror preview"
              onClick={() => setMirrored((m) => !m)}
            >
              <FlipHorizontal size={16} />
            </button>
          </>
        )}

        {phase === 'recorded' && (
          <>
            <button
              type="button"
              className="btn btn-primary"
              style={{ flex: 1 }}
              disabled={loading}
              onClick={() => startCameraSession({ autoRecord: true })}
            >
              {loading ? <Loader2 size={17} className="spin" /> : <RotateCcw size={17} />}
              {loading ? 'Uploading & Analyzing...' : 'Record & Upload Again'}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={loading || !recordedFile}
              onClick={() => recordedFile && onAnalyzeClip?.(recordedFile)}
            >
              <Activity size={16} /> Re-Upload
            </button>
            {recordedUrl && (
              <a
                href={recordedUrl}
                download={recordedFile?.name || 'live_exercise.webm'}
                className="btn btn-secondary"
                style={{ textDecoration: 'none' }}
              >
                <Download size={16} />
              </a>
            )}
          </>
        )}
      </div>
    </div>
  );
}
