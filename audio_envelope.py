# -*- coding: utf-8 -*-
"""Zero-dependency WAV decoder (PCM & Float32) + RMS loudness envelope imprinting for OpenUtau."""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def read_wav_mono(path: str) -> Tuple[np.ndarray, int]:
    """
    Read PCM (8/16/24/32-bit) or IEEE Float32 WAV files into float32 mono [-1, 1]
    using only Python stdlib + NumPy (no soundfile/ffmpeg required).
    """
    with open(path, "rb") as f:
        raw = f.read()

    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("不是有效的 WAV 文件（缺少 RIFF/WAVE 头）")

    pos = 12
    audio_fmt = 1
    channels = 1
    sample_rate = 44100
    bits_per_sample = 16
    data_bytes = b""

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(len(raw), chunk_start + chunk_size)
        if chunk_id == b"fmt ":
            audio_fmt, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", raw, chunk_start)
            # WAVE_FORMAT_EXTENSIBLE (0xFFFE)
            if audio_fmt == 0xFFFE and chunk_size >= 40:
                subfmt = struct.unpack_from("<H", raw, chunk_start + 24)[0]
                audio_fmt = subfmt
        elif chunk_id == b"data":
            data_bytes = raw[chunk_start:chunk_end]
            break
        pos = chunk_end + (chunk_size % 2)

    if not data_bytes:
        raise ValueError("WAV 文件中未找到 audio data 数据块")

    if audio_fmt == 3 and bits_per_sample == 32:
        arr = np.frombuffer(data_bytes, dtype="<f4")
    elif audio_fmt == 1 and bits_per_sample == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits_per_sample == 24:
        n_samples = len(data_bytes) // 3
        b = np.frombuffer(data_bytes[: n_samples * 3], dtype=np.uint8).reshape(-1, 3)
        vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        arr = vals.astype(np.float32) / 8388608.0
    elif audio_fmt == 1 and bits_per_sample == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    elif audio_fmt == 1 and bits_per_sample == 8:
        arr = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"暂不支持该 WAV 编码格式 (fmt={audio_fmt}, bits={bits_per_sample})")

    if channels > 1:
        trim = (len(arr) // channels) * channels
        arr = arr[:trim].reshape(-1, channels).mean(axis=1)

    return arr, int(sample_rate)


def extract_waveform_and_envelope(
    samples: np.ndarray,
    sample_rate: int,
    hop_ms: float = 20.0,
) -> Dict[str, Any]:
    """Compute lightweight visualization peaks & smooth RMS dB envelope (every hop_ms)."""
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    n_frames = max(1, len(samples) // hop)
    trimmed = samples[: n_frames * hop].reshape(n_frames, hop)

    peaks = np.max(np.abs(trimmed), axis=1)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-5))

    # Light temporal smoothing on dB envelope (3-frame Hann)
    if len(db) >= 5:
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        db = np.convolve(db, kernel, mode="same")

    # Compute singing reference dB (65th percentile of active frames above -45 dB)
    active = db[db > -45.0]
    ref_db = float(np.percentile(active, 65)) if len(active) > 10 else -18.0

    duration_ms = round((len(samples) / float(sample_rate)) * 1000.0, 1)
    return {
        "sample_rate": sample_rate,
        "duration_ms": duration_ms,
        "hop_ms": hop_ms,
        "ref_db": round(ref_db, 2),
        "peaks": [round(float(x), 4) for x in peaks],
        "env_db": [round(float(x), 2) for x in db],
    }


def load_wav_envelope_file(path: str, hop_ms: float = 20.0) -> Dict[str, Any]:
    from consonant_aligner import extract_spectral_features_from_samples
    samples, sr = read_wav_mono(path)
    out = extract_waveform_and_envelope(samples, sr, hop_ms=hop_ms)
    out["spectral"] = extract_spectral_features_from_samples(samples, sr, hop_ms=10.0)
    out["source"] = path
    return out


def _tick_to_ms_map(project: Dict[str, Any], abs_tick: float) -> float:
    """Convert absolute project tick to milliseconds respecting multi-BPM tempos."""
    tempos = project.get("tempos") or [{"position": 0, "bpm": project.get("bpm") or 120.0}]
    tempos = sorted(tempos, key=lambda t: t.get("position", 0))
    ms = 0.0
    prev_tick = 0.0
    prev_bpm = float(tempos[0].get("bpm") or 120.0)

    for t in tempos:
        t_pos = float(t.get("position", 0))
        if t_pos <= 0:
            prev_bpm = float(t.get("bpm") or prev_bpm)
            continue
        if abs_tick <= t_pos:
            break
        ms += ((t_pos - prev_tick) / 480.0) * (60000.0 / max(prev_bpm, 1.0))
        prev_tick = t_pos
        prev_bpm = float(t.get("bpm") or prev_bpm)

    ms += ((abs_tick - prev_tick) / 480.0) * (60000.0 / max(prev_bpm, 1.0))
    return ms


def _upsert_curve_span(curve: Dict[str, Any], x_start: int, x_end: int, new_pts: List[Tuple[int, int]]) -> None:
    xs = curve.get("xs") or []
    ys = curve.get("ys") or []
    kept = [(x, y) for x, y in zip(xs, ys) if x < x_start or x > x_end]
    merged = sorted(kept + new_pts, key=lambda p: p[0])
    dedup: List[Tuple[int, int]] = []
    for x, y in merged:
        if dedup and dedup[-1][0] == x:
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    curve["xs"] = [int(p[0]) for p in dedup]
    curve["ys"] = [int(p[1]) for p in dedup]


def imprint_envelope_to_part(
    project: Dict[str, Any],
    part_idx: int,
    envelope: Dict[str, Any],
    vb_caps: Dict[str, bool],
    params: Dict[str, Any],
    apply: bool = False,
) -> Dict[str, Any]:
    """
    Imprint a reference vocal's RMS loudness envelope onto OpenUtau dyn / voic / brec (/ ene).
    params:
      - audio_offset_ms: float (shift audio alignment relative to project tick 0)
      - dyn_gain: float (0..1.5, maps dB delta -> dyn)
      - voic_gain: float (0..1.2, maps dB delta -> voic)
      - brec_inverse_gain: float (0..1.0, gently boosts brec where reference is quieter)
      - smooth_window: int (1..9 frames)
      - step_ticks: int (curve sampling density, default 45)
      - scope: 'all' | 'selected'
      - selected_indices: list[int]
    """
    vp = project["voice_parts"][part_idx]
    notes = vp.get("notes") or []
    if not notes:
        return {"applied": apply, "points": 0, "notes_covered": 0, "curves_written": []}

    env_db = np.array(envelope.get("env_db") or [], dtype=np.float32)
    if len(env_db) == 0:
        raise ValueError("尚未加载参考干声音频包络")

    hop_ms = float(envelope.get("hop_ms") or 20.0)
    ref_db = float(envelope.get("ref_db") if envelope.get("ref_db") is not None else -18.0)
    audio_offset_ms = float(params.get("audio_offset_ms") or 0.0)
    dyn_gain = float(params.get("dyn_gain", 0.7))
    voic_gain = float(params.get("voic_gain", 0.4))
    brec_inv = float(params.get("brec_inverse_gain", 0.25))
    tenc_gain = float(params.get("tenc_gain", 0.35))
    smooth_w = max(1, min(11, int(params.get("smooth_window", 5))))
    step_ticks = max(20, min(120, int(params.get("step_ticks", 45))))
    scope = params.get("scope", "all")
    sel = set(int(i) for i in (params.get("selected_indices") or []))

    # Extra smoothing on envelope for clean musical phrasing
    if smooth_w > 1 and len(env_db) > smooth_w:
        k = np.ones(smooth_w, dtype=np.float32) / float(smooth_w)
        env_db = np.convolve(env_db, k, mode="same")

    part_pos = int(vp.get("position", 0))
    target_notes = [n for i, n in enumerate(notes) if scope != "selected" or i in sel]
    if not target_notes:
        return {"applied": apply, "points": 0, "notes_covered": 0, "curves_written": []}

    # Build contiguous note spans (merge adjacent notes separated by < 120 ticks)
    spans: List[Tuple[int, int]] = []
    for n in target_notes:
        s = int(n["position"])
        e = s + int(n["duration"])
        if spans and s - spans[-1][1] <= 120:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))

    dyn_pts_all: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    voic_pts_all: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    brec_pts_all: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    ene_pts_all: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    tenc_pts_all: List[Tuple[int, int, List[Tuple[int, int]]]] = []

    use_voic = vb_caps.get("voic", False) and voic_gain > 0.01
    use_brec = vb_caps.get("brec", False) and brec_inv > 0.01
    use_ene = vb_caps.get("ene", False) and voic_gain > 0.01
    use_tenc = vb_caps.get("tenc", False) and tenc_gain > 0.01
    use_dyn = dyn_gain > 0.01

    total_pts = 0
    for s, e in spans:
        # CRITICAL: voic defaults to 100 in OpenUtau (0..100), NOT 0!
        d_pts: List[Tuple[int, int]] = [(max(0, s - 15), 0)]
        v_pts: List[Tuple[int, int]] = [(max(0, s - 15), 100)]
        b_pts: List[Tuple[int, int]] = [(max(0, s - 15), 0)]
        en_pts: List[Tuple[int, int]] = [(max(0, s - 15), 0)]
        t_pts: List[Tuple[int, int]] = [(max(0, s - 15), 0)]

        tk = s
        while tk <= e:
            ms = _tick_to_ms_map(project, part_pos + tk) - audio_offset_ms
            f_idx = int(round(ms / hop_ms))
            if 0 <= f_idx < len(env_db):
                raw_db = float(env_db[f_idx])
                # Ignore unaligned silent gaps (< -48 dB) so they never crush vocal loudness
                if raw_db < -48.0:
                    delta_db = 0.0
                else:
                    delta_db = float(max(-10.0, min(8.0, raw_db - ref_db)))
            else:
                delta_db = 0.0

            # Map dB delta safely around each curve's true OpenUtau default
            if use_dyn:
                # 1 dB ≈ 6 dyn units, gentle floor -65 so vocals stay full & audible
                val_d = int(round(max(-65, min(60, delta_db * 6.0 * dyn_gain))))
                d_pts.append((tk, val_d))
            if use_voic:
                # voic default = 100 (0..100). Keep loud/normal frames at 100, dip gently on quiet singing
                if delta_db >= -1.0:
                    val_v = 100
                else:
                    val_v = int(round(max(62, min(100, 100.0 + (delta_db + 1.0) * 4.0 * voic_gain))))
                v_pts.append((tk, val_v))
            if use_ene:
                val_e = int(round(max(-45, min(50, delta_db * 4.5 * voic_gain))))
                en_pts.append((tk, val_e))
            if use_brec:
                # Gently boost breathiness only on genuinely quiet singing frames
                quiet_amt = max(0.0, -(delta_db + 2.0))
                val_b = int(round(min(40, quiet_amt * 3.5 * brec_inv)))
                b_pts.append((tk, val_b))
            if use_tenc:
                # Map vocal effort dB delta to tension (-32..+42, anchored at 0)
                val_t = int(round(max(-32, min(42, delta_db * 5.2 * tenc_gain))))
                t_pts.append((tk, val_t))

            total_pts += 1
            if tk == e:
                break
            tk = min(e, tk + step_ticks)

        d_pts.append((e + 15, 0))
        v_pts.append((e + 15, 100))
        b_pts.append((e + 15, 0))
        en_pts.append((e + 15, 0))
        t_pts.append((e + 15, 0))

        dyn_pts_all.append((max(0, s - 15), e + 15, d_pts))
        voic_pts_all.append((max(0, s - 15), e + 15, v_pts))
        brec_pts_all.append((max(0, s - 15), e + 15, b_pts))
        ene_pts_all.append((max(0, s - 15), e + 15, en_pts))
        tenc_pts_all.append((max(0, s - 15), e + 15, t_pts))

    written: List[str] = []
    if use_dyn:
        written.append("dyn")
    if use_voic:
        written.append("voic")
    if use_brec:
        written.append("brec")
    if use_tenc:
        written.append("tenc")
    if use_ene:
        written.append("ene")

    if apply:
        curves = vp.setdefault("curves", [])

        def get_c(abbr: str) -> Dict[str, Any]:
            for c in curves:
                if c.get("abbr") == abbr:
                    return c
            c = {"xs": [], "ys": [], "abbr": abbr}
            curves.append(c)
            return c

        if use_dyn:
            c = get_c("dyn")
            for a, b, pts in dyn_pts_all:
                _upsert_curve_span(c, a, b, pts)
        if use_voic:
            c = get_c("voic")
            for a, b, pts in voic_pts_all:
                _upsert_curve_span(c, a, b, pts)
        if use_brec:
            c = get_c("brec")
            for a, b, pts in brec_pts_all:
                _upsert_curve_span(c, a, b, pts)
        if use_tenc:
            c = get_c("tenc")
            for a, b, pts in tenc_pts_all:
                _upsert_curve_span(c, a, b, pts)
        if use_ene:
            c = get_c("ene")
            for a, b, pts in ene_pts_all:
                _upsert_curve_span(c, a, b, pts)

    return {
        "applied": apply,
        "spans": len(spans),
        "points": total_pts,
        "notes_covered": len(target_notes),
        "curves_written": written,
    }
