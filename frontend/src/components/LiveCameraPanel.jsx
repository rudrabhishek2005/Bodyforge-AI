import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  Download,
  FlipHorizontal,
  Loader2,
  RotateCcw,
  Square,
  SwitchCamera,
  UploadCloud,
  Video,
} from 'lucide-react';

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

export default function LiveCameraPanel({ loading, onAnalyzeClip, onError }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const countdownTimerRef = useRef(null);
  const recTimerRef = useRef(null);
  const runIdRef = useRef(0);
  const durationLimitRef = useRef(10);
  const countdownSettingRef = useRef(3);

  const [phase, setPhase] = useState('starting'); // idle | starting | ready | countdown | recording | recorded
  const [facingMode, setFacingMode] = useState('user');
  const [mirrored, setMirrored] = useState(true);
  const [countdownSetting, setCountdownSetting] = useState(3);
  const [durationLimit, setDurationLimit] = useState(10); // default 10s auto-record + auto-upload
  const [countdownLeft, setCountdownLeft] = useState(0);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [recordedFile, setRecordedFile] = useState(null);
  const [recordedUrl, setRecordedUrl] = useState('');

  durationLimitRef.current = durationLimit;
  countdownSettingRef.current = countdownSetting;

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

  const stopStream = (invalidateRun = true) => {
    if (invalidateRun) runIdRef.current += 1;
    clearTimers();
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
    };
  }, []);

  useEffect(() => {
    return () => {
      if (recordedUrl) {
        URL.revokeObjectURL(recordedUrl);
      }
    };
  }, [recordedUrl]);

  // Attach active stream whenever live preview mounts
  useEffect(() => {
    if ((phase === 'ready' || phase === 'countdown' || phase === 'recording') && videoRef.current && streamRef.current) {
      if (videoRef.current.srcObject !== streamRef.current) {
        videoRef.current.srcObject = streamRef.current;
      }
      videoRef.current.play?.().catch(() => {});
    }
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
                <div style={{ fontWeight: 600, color: 'var(--text)' }}>Opening Camera &amp; Preparing Auto-Record...</div>
              </>
            ) : (
              <>
                <Camera size={34} style={{ color: 'var(--accent)', marginBottom: '0.55rem' }} />
                <div style={{ fontWeight: 600, color: 'var(--text)' }}>Live Camera Paused</div>
                <div style={{ fontSize: '0.82rem', marginTop: '0.3rem', maxWidth: 320 }}>
                  Click Start Auto-Record &amp; Upload to open the camera, record your set, and upload automatically.
                </div>
              </>
            )}
          </div>
        )}

        {(phase === 'ready' || phase === 'countdown' || phase === 'recording') && (
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              transform: mirrored ? 'scaleX(-1)' : 'none',
            }}
          />
        )}

        {phase === 'recorded' && recordedUrl && (
          <video
            src={recordedUrl}
            controls
            playsInline
            style={{ width: '100%', height: '100%', objectFit: 'contain', background: '#000' }}
          />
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
              background: 'rgba(6, 10, 18, 0.45)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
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
              {durationLimit > 0 ? ` / ${formatClock(durationLimit)} (Auto-Upload)` : ''}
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
