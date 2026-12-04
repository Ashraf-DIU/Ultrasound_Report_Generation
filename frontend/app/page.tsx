"use client";

import { useState } from "react";
import RejectionCard from "@/components/RejectionCard";
import ReportView from "@/components/ReportView";
import ServerStatus from "@/components/ServerStatus";
import Uploader from "@/components/Uploader";
import { generateReport, NonUltrasoundError, type QualityInfo, type ReportResponse } from "@/lib/api";

type RejectionState = {
  message: string;
  reasons: string[];
  quality?: QualityInfo;
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string>("");
  const [dims, setDims] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rejection, setRejection] = useState<RejectionState | null>(null);
  const [result, setResult] = useState<ReportResponse | null>(null);
  const [agreed, setAgreed] = useState(false);

  function clearSelection() {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview("");
    setDims("");
    setError(null);
    setRejection(null);
    setResult(null);
  }

  async function run() {
    if (!file) return;
    setBusy(true);
    setError(null);
    setRejection(null);
    setResult(null);
    try {
      setResult(await generateReport(file));
    } catch (e) {
      if (e instanceof NonUltrasoundError) {
        setRejection({
          message: e.message,
          reasons: e.reasons,
          quality: e.quality,
        });
      } else {
        const msg = (e as Error).message;
        setError(
          msg === "Failed to fetch"
            ? "Could not reach the model server. It may still be waking up; wait a minute and try again."
            : msg,
        );
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="container">
      <section className="hero no-print">
        <div className="hero-top">
          <div>
            <span className="eyebrow">BIOMEDCLIP · TOP-K RETRIEVAL · CONSENSUS FUSION</span>
            <h1>Ultrasound Report Generator</h1>
          </div>
          <ServerStatus />
        </div>
        <p className="lead">
          Upload an ultrasound image to generate an evidence-backed draft report from the most similar verified studies.
          Non-ultrasound images are automatically blocked before report generation.
        </p>
        <div className="pipeline-strip" aria-hidden="true">
          <span>1. Ultrasound Gate</span>
          <span className="sep">→</span>
          <span>2. Frame Decomposition &amp; CLAHE</span>
          <span className="sep">→</span>
          <span>3. BiomedCLIP Retrieval (K=5)</span>
          <span className="sep">→</span>
          <span>4. Consensus Report Draft</span>
        </div>
      </section>

      <div className="disclaimer no-print">
        <strong>Medical disclaimer.</strong> This is a research prototype from a final-year project. It is not a
        medical device, it does not give a diagnosis, and its output must not be used for patient care. Every draft
        must be reviewed by a qualified radiologist or sonologist. Remove patient identifiers before uploading.
      </div>

      <section className="card no-print">
        <Uploader
          disabled={busy}
          onFile={(f, url) => {
            if (preview) URL.revokeObjectURL(preview);
            setFile(f);
            setPreview(url);
            setDims("");
            setResult(null);
            setRejection(null);
            setError(null);
          }}
        />
        {file && (
          <div className="selected">
            <img
              src={preview}
              alt="Selected scan preview"
              onLoad={(e) => {
                const img = e.currentTarget;
                setDims(`${img.naturalWidth} × ${img.naturalHeight} px`);
              }}
            />
            <div className="selected-meta">
              <div className="file-header">
                <div>
                  <strong>{file.name}</strong>
                  <div className="muted small">
                    {(file.size / 1024).toFixed(0)} KB {dims ? `· ${dims}` : ""}
                  </div>
                </div>
                <button type="button" className="secondary small-btn" onClick={clearSelection} disabled={busy}>
                  Clear
                </button>
              </div>
              <label className="check">
                <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
                I understand this is a research tool and not a clinical diagnosis.
              </label>
              <div className="actions-inline">
                <button type="button" onClick={run} disabled={busy || !agreed}>
                  {busy ? "Validating & Generating Report…" : "Generate Ultrasound Report"}
                </button>
              </div>
            </div>
          </div>
        )}
        {busy && (
          <div className="analyzing">
            <div className="progress">
              <span />
            </div>
            <p className="muted small">
              Validating ultrasound scan characteristics, encoding frames with BiomedCLIP, and computing similarity
              consensus…
            </p>
          </div>
        )}
        {error && <p className="error">{error}</p>}
      </section>

      {rejection && (
        <RejectionCard
          message={rejection.message}
          reasons={rejection.reasons}
          quality={rejection.quality}
          imageUrl={preview}
          onReset={clearSelection}
        />
      )}

      {result && <ReportView data={result} imageUrl={preview} />}
    </main>
  );
}
