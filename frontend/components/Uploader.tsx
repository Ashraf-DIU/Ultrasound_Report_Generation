"use client";

import { useRef, useState } from "react";

const MAX_MB = 10;
const ACCEPT = ["image/jpeg", "image/png", "image/bmp", "image/webp", "image/tiff"];

export default function Uploader({
  disabled,
  onFile,
}: {
  disabled?: boolean;
  onFile: (f: File, previewUrl: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  function take(f?: File | null) {
    setErr(null);
    if (!f) return;
    if (f.type && !ACCEPT.includes(f.type)) {
      setErr("Unsupported file type. Please choose a JPG, PNG, WEBP, BMP, or TIFF ultrasound image.");
      return;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setErr(`The image is larger than ${MAX_MB} MB.`);
      return;
    }
    onFile(f, URL.createObjectURL(f));
  }

  return (
    <div>
      <div
        className={`drop ${drag ? "drop-active" : ""} ${disabled ? "drop-disabled" : ""}`}
        onClick={() => !disabled && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          if (!disabled) take(e.dataTransfer.files?.[0]);
        }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && !disabled && input.current?.click()}
      >
        <div className="drop-icon" aria-hidden="true">
          <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path d="M12 16V4m0 0l-4 4m4-4l4 4" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
        <div className="drop-title">
          <strong>Drop an ultrasound image here</strong> or click to browse
        </div>
        <div className="muted small">
          Upload a single B-mode ultrasound frame or a multi-frame scan sheet. Non-ultrasound images are automatically
          rejected.
        </div>
        <div className="format-pills" aria-hidden="true">
          <span>JPG</span>
          <span>PNG</span>
          <span>WEBP</span>
          <span>TIFF</span>
          <span>Max {MAX_MB} MB</span>
        </div>
        <input
          ref={input}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            take(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>
      {err && <p className="error">{err}</p>}
    </div>
  );
}
