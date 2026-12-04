"use client";

import type { QualityInfo } from "@/lib/api";

export default function RejectionCard({
  message,
  reasons,
  quality,
  imageUrl,
  onReset,
}: {
  message: string;
  reasons: string[];
  quality?: QualityInfo;
  imageUrl?: string;
  onReset: () => void;
}) {
  const hasSim = quality?.top_similarity != null && quality?.ood_threshold != null;
  const sim = quality?.top_similarity ?? 0;
  const thr = quality?.ood_threshold ?? 0;

  return (
    <section className="card reject-card no-print" role="alert" aria-live="polite">
      <div className="reject-head">
        <div className="reject-icon" aria-hidden="true">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
            <line x1="9" y1="9" x2="15" y2="15" />
            <line x1="15" y1="9" x2="9" y2="15" />
          </svg>
        </div>
        <div className="reject-title-wrap">
          <span className="reject-pill">ULTRASOUND VALIDATION FAILED · REPORT BLOCKED</span>
          <h2>Not an Ultrasound Image</h2>
          <p className="reject-sub">{message}</p>
        </div>
        {imageUrl && <img src={imageUrl} alt="Rejected upload" className="reject-thumb" />}
      </div>

      <div className="reject-reasons">
        <h3>Why this upload was rejected</h3>
        <ul>
          {reasons.map((reason, idx) => (
            <li key={idx}>{reason}</li>
          ))}
        </ul>
      </div>

      {hasSim && (
        <div className="sim-meter">
          <div className="sim-meter-head">
            <span>Reference Corpus Match Score</span>
            <span>
              <strong>{sim.toFixed(3)}</strong> (minimum required: <strong>{thr.toFixed(3)}</strong>)
            </span>
          </div>
          <div className="sim-track">
            <div className="sim-fill-bad" style={{ width: `${Math.min(100, Math.max(2, sim * 100))}%` }} />
            <div className="sim-thr" style={{ left: `${Math.min(100, Math.max(0, thr * 100))}%` }} title={`Threshold: ${thr.toFixed(3)}`} />
          </div>
          <p className="muted small">
            Images scoring below the vertical threshold line are outside the ultrasound distribution, so no findings or
            impression are generated.
          </p>
        </div>
      )}

      <div className="guide-grid">
        <div className="guide-box guide-ok">
          <h4>Accepted inputs</h4>
          <ul>
            <li>Single grayscale B-mode ultrasound frames</li>
            <li>Multi-panel ultrasound scan sheets</li>
            <li>Scans with small color-Doppler overlays</li>
          </ul>
        </div>
        <div className="guide-box guide-no">
          <h4>Rejected inputs</h4>
          <ul>
            <li>Photos of paper reports, text, or forms</li>
            <li>General photographs, selfies, or screenshots</li>
            <li>Non-ultrasound imaging (X-ray, CT, MRI) or blank files</li>
          </ul>
        </div>
      </div>

      <div className="actions">
        <button type="button" onClick={onReset}>
          Upload a Valid Ultrasound Image
        </button>
      </div>
    </section>
  );
}
