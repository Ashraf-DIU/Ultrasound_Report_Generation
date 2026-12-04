"""Unit tests for ultrasound-only validation (no model bundle required)."""
import cv2
import numpy as np

from app import validator


def _synthetic_us_frame() -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.zeros((300, 400, 3), np.uint8)
    pts = np.array([[200, 40], [50, 280], [350, 280]], np.int32)
    cv2.fillPoly(img, [pts], (85, 85, 85))
    noise = rng.normal(0, 22, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise * (img > 0), 0, 255).astype(np.uint8)
    return img


def test_accepts_ultrasound_like_frame():
    us = _synthetic_us_frame()
    panels = validator.extract_raw_panels(us)
    res = validator.validate_visual_ultrasound(us, panels)
    assert res.is_ultrasound is True, res.reasons


def test_accepts_ultrasound_with_doppler_box():
    us = _synthetic_us_frame()
    # Small color Doppler ROI inside an otherwise grayscale B-mode frame
    cv2.rectangle(us, (175, 140), (225, 190), (20, 40, 220), -1)
    panels = validator.extract_raw_panels(us)
    res = validator.validate_visual_ultrasound(us, panels)
    assert res.is_ultrasound is True, res.reasons


def test_rejects_paper_document_photo():
    # Simulates a photographed white paper document on a dark desk
    img = np.zeros((600, 600, 3), np.uint8)
    img[50:550, 140:460] = (225, 225, 225)
    for y in range(90, 520, 22):
        cv2.line(img, (165, y), (435, y), (60, 60, 60), 2)
    panels = validator.extract_raw_panels(img)
    res = validator.validate_visual_ultrasound(img, panels)
    assert res.is_ultrasound is False
    assert any("document" in r.lower() for r in res.reasons)


def test_rejects_colorful_photo():
    img = np.zeros((320, 480, 3), np.uint8)
    img[:160, :] = (230, 140, 40)
    img[160:, :] = (50, 170, 60)
    panels = validator.extract_raw_panels(img)
    res = validator.validate_visual_ultrasound(img, panels)
    assert res.is_ultrasound is False
    assert any("color" in r.lower() for r in res.reasons)


def test_rejects_tiny_or_blank():
    tiny = np.zeros((32, 32, 3), np.uint8)
    assert validator.validate_visual_ultrasound(tiny).is_ultrasound is False

    blank = np.full((256, 256, 3), 100, np.uint8)
    assert validator.validate_visual_ultrasound(blank).is_ultrasound is False


def test_embedding_similarity_gate():
    bad = validator.validate_embedding_similarity(0.749, ood_threshold=0.785)
    assert bad.is_ultrasound is False
    assert bad.metrics["out_of_distribution"] is True

    good = validator.validate_embedding_similarity(0.842, ood_threshold=0.785)
    assert good.is_ultrasound is True
    assert good.metrics["out_of_distribution"] is False
