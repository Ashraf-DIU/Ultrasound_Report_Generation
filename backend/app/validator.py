"""Ultrasound-only input validation helpers.

Two-stage gate to prevent non-ultrasound uploads (e.g., paper documents,
photographs, screenshots, blank images, or non-ultrasound medical scans)
from receiving fabricated ultrasound reports and findings:

1. Pre-inference visual checks (pure OpenCV / NumPy):
   - Minimum spatial resolution and non-blank contrast
   - Grayscale dominance (catches colorful natural photos / UI screenshots,
     while permitting color-Doppler boxes and phone photos under room lighting)
   - Paper-document / white-page rejection (catches white sheets of text
     or light-mode screenshots that lack dark acoustic ultrasound regions)

2. Post-embedding corpus OOD check (BiomedCLIP cosine similarity):
   - Compares top-1 cosine similarity against the bundle's calibrated
     ``ood_threshold`` (plus an optional ``MIN_ULTRASOUND_SIMILARITY`` floor).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import preprocess as pp

MIN_IMAGE_DIM = 64
MIN_GRAY_STD = 8.0
# Color photos / UI screenshots have high chromatic saturation; B-mode scans
# (even with Doppler boxes or warm phone-photo tint) stay predominantly neutral.
MAX_CHROMA_FRAC = 0.42
MAX_MEAN_SPREAD = 45.0
# Printed paper documents / white screenshots have high brightness and very few
# dark acoustic regions inside extracted frames.
DOC_MEAN_GRAY = 158.0
DOC_MIN_DARK_FRAC = 0.10
DOC_MAX_BRIGHT_FRAC = 0.55


@dataclass
class ValidationResult:
    is_ultrasound: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _image_chroma_stats(bgr: np.ndarray) -> tuple[float, float]:
    """Return (saturated_pixel_fraction, mean_channel_spread)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    spread = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    chroma_frac = float(((sat > 75) & (spread > 35)).mean())
    mean_spread = float(spread.mean())
    return chroma_frac, mean_spread


def _panel_document_stats(panel_bgr: np.ndarray) -> tuple[float, float, float]:
    """Inspect a raw cropped panel (before CLAHE) for white-paper document traits."""
    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    mean_gray = float(gray.mean())
    dark_frac = float((gray < 65).mean())
    bright_frac = float((gray > 165).mean())
    return mean_gray, dark_frac, bright_frac


def validate_visual_ultrasound(
    bgr: np.ndarray,
    raw_panels: list[np.ndarray] | None = None,
) -> ValidationResult:
    """Fast visual check before running BiomedCLIP / RAG.

    ``raw_panels`` should contain the cropped regions (e.g., ``crop_sector(panel)``)
    *before* CLAHE contrast stretching so true brightness/darkness ratios remain intact.
    """
    h, w = bgr.shape[:2]
    reasons: list[str] = []

    if min(h, w) < MIN_IMAGE_DIM:
        reasons.append(
            f"Image resolution ({w}x{h}) is too small to be a diagnostic ultrasound scan."
        )
        return ValidationResult(
            is_ultrasound=False,
            reasons=reasons,
            metrics={"width": int(w), "height": int(h)},
        )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_std = float(gray.std())
    if gray_std < MIN_GRAY_STD:
        reasons.append(
            "Image appears blank or uniform with no detectable ultrasound tissue or echo structure."
        )

    # Downsample large images for fast, consistent chroma measurement.
    sample = bgr
    if max(h, w) > 800:
        scale = 800.0 / max(h, w)
        sample = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    chroma_frac, mean_spread = _image_chroma_stats(sample)
    if chroma_frac > MAX_CHROMA_FRAC or mean_spread > MAX_MEAN_SPREAD:
        reasons.append(
            "Image contains extensive color content typical of a standard photograph or graphic rather than a grayscale ultrasound scan."
        )

    # Check raw cropped panels (or whole image fallback) for bright paper/text documents.
    panels_to_check = raw_panels if raw_panels else [bgr]
    doc_like_panels = 0
    panel_means: list[float] = []
    panel_darks: list[float] = []
    panel_brights: list[float] = []

    for p in panels_to_check:
        if p.size == 0:
            continue
        p_chroma, p_spread = _image_chroma_stats(p)
        m_gray, d_frac, b_frac = _panel_document_stats(p)
        panel_means.append(m_gray)
        panel_darks.append(d_frac)
        panel_brights.append(b_frac)
        if m_gray > DOC_MEAN_GRAY and d_frac < DOC_MIN_DARK_FRAC and b_frac > DOC_MAX_BRIGHT_FRAC:
            doc_like_panels += 1
        elif p_chroma > 0.55 and p_spread > 55.0:
            doc_like_panels += 1

    if panel_means and doc_like_panels == len(panel_means):
        reasons.append(
            "Image resembles a bright paper document or light-background screenshot rather than an acoustic ultrasound scan."
        )

    metrics = {
        "width": int(w),
        "height": int(h),
        "gray_std": round(gray_std, 2),
        "chroma_frac": round(chroma_frac, 4),
        "mean_color_spread": round(mean_spread, 2),
        "mean_panel_brightness": round(float(np.mean(panel_means)) if panel_means else float(gray.mean()), 2),
        "mean_panel_dark_frac": round(float(np.mean(panel_darks)) if panel_darks else 0.0, 4),
    }

    return ValidationResult(
        is_ultrasound=len(reasons) == 0,
        reasons=reasons,
        metrics=metrics,
    )


def extract_raw_panels(bgr: np.ndarray, max_frames: int = 12) -> list[np.ndarray]:
    """Extract raw cropped sector panels (prior to CLAHE) for visual validation."""
    h, w = bgr.shape[:2]
    if max(h, w) > 4000:
        s = 4000 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    panels: list[np.ndarray] = []
    for (x0, y0, x1, y1) in pp.detect_panels(bgr):
        panel = bgr[y0:y1, x0:x1]
        if panel.size == 0:
            continue
        cropped = pp.crop_sector(panel)
        if cropped.size == 0:
            continue
        panels.append(cropped)
        if len(panels) >= max_frames:
            break
    return panels or [bgr]


def validate_embedding_similarity(
    top_similarity: float,
    ood_threshold: float | None,
    min_similarity_floor: float | None = None,
) -> ValidationResult:
    """Reject uploads whose BiomedCLIP similarity falls outside the ultrasound corpus."""
    reasons: list[str] = []
    effective_thr = ood_threshold
    if min_similarity_floor is not None:
        effective_thr = (
            max(float(effective_thr), float(min_similarity_floor))
            if effective_thr is not None
            else float(min_similarity_floor)
        )

    ood = effective_thr is not None and top_similarity < float(effective_thr)
    if ood:
        reasons.append(
            f"Visual embedding similarity ({top_similarity:.3f}) is below the reference ultrasound corpus threshold ({float(effective_thr):.3f}). The image does not match supported ultrasound studies."
        )

    return ValidationResult(
        is_ultrasound=not ood,
        reasons=reasons,
        metrics={
            "top_similarity": round(float(top_similarity), 4),
            "ood_threshold": round(float(effective_thr), 4) if effective_thr is not None else None,
            "out_of_distribution": bool(ood),
        },
    )
