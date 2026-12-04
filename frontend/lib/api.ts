// Talks to the FastAPI service on Render.
// NEXT_PUBLIC_API_URL is set in Vercel (Settings -> Environment Variables).

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

export type Finding = { organ: string; text: string };

export type QualityInfo = {
  is_ultrasound?: boolean;
  n_frames: number;
  top_similarity: number | null;
  ood_threshold: number | null;
  out_of_distribution: boolean;
  warnings: string[];
  checks?: Record<string, number>;
};

export type ReportResponse = {
  is_ultrasound?: boolean;
  report: {
    exam_type: string | null;
    findings: Finding[];
    findings_text: string;
    impression: string;
  };
  consensus: { label: string; vote: number; kept: boolean; group: string }[];
  classifier: {
    label: string;
    probability: number;
    threshold: number;
    positive: boolean;
    cv_auc?: number | null;
  }[];
  similar_cases: {
    study_id: string;
    similarity: number;
    impression: string;
    exam_type: string | null;
    labels: string[];
  }[];
  frames: { index: number; box: number[]; thumbnail: string }[];
  quality: QualityInfo;
  method: { k: number; tau: number; model_name: string; corpus_size: number; seconds: number };
  disclaimer: string;
};

export class NonUltrasoundError extends Error {
  reasons: string[];
  quality?: QualityInfo;

  constructor(message: string, reasons: string[] = [], quality?: QualityInfo) {
    super(message);
    this.name = "NonUltrasoundError";
    this.reasons = reasons.length ? reasons : [message];
    this.quality = quality;
  }
}

export type Health = { status: "loading" | "ready" | "error" | "offline"; error?: string | null };

export async function getHealth(timeoutMs = 70000): Promise<Health> {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(`${API_URL}/health`, { signal: ctrl.signal, cache: "no-store" });
    if (!r.ok) return { status: "offline", error: `HTTP ${r.status}` };
    return (await r.json()) as Health;
  } catch (e) {
    return { status: "offline", error: (e as Error).message };
  } finally {
    clearTimeout(t);
  }
}

export async function generateReport(file: File): Promise<ReportResponse> {
  const fd = new FormData();
  fd.append("file", file);
  const r = await fetch(`${API_URL}/api/report`, { method: "POST", body: fd });

  if (!r.ok) {
    let msg = `Server error (${r.status})`;
    try {
      const j = await r.json();
      if (r.status === 422 && (j?.code === "NOT_ULTRASOUND" || j?.is_ultrasound === false)) {
        const detail = typeof j?.detail === "string" ? j.detail : "This image is not an ultrasound scan.";
        const reasons = Array.isArray(j?.reasons) ? j.reasons : [detail];
        throw new NonUltrasoundError(detail, reasons, j?.quality);
      }
      if (j?.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch (err) {
      if (err instanceof NonUltrasoundError) throw err;
      /* not JSON */
    }
    throw new Error(msg);
  }

  const data = (await r.json()) as ReportResponse;
  // Defence in depth: refuse to display fabricated findings if an older backend flags OOD.
  if (data.is_ultrasound === false || data.quality?.is_ultrasound === false || data.quality?.out_of_distribution) {
    throw new NonUltrasoundError(
      "This image does not appear to be an ultrasound scan. Report generation was blocked.",
      data.quality?.warnings?.length
        ? data.quality.warnings
        : ["The image looks unlike any ultrasound study in the reference corpus."],
      data.quality,
    );
  }

  return data;
}
