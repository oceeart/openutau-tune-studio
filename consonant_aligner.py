# -*- coding: utf-8 -*-
"""
Consonant Alignment Engine for OU-Tune Studio:
1. OpenUtau-faithful dsdur raw phoneme position simulator (via voicebank ONNX or phonetic fallback).
2. Dry-vocal multi-band spectral consonant onset detector (zero extra models, ZH + JA).
3. Praat .TextGrid forced-alignment importer (SOFA / HubertFA / MFA, long & short formats).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from audio_envelope import _tick_to_ms_map
from phonetics import KANA_TO_ROMAJI, SPECIAL_LYRICS, katakana_to_hiragana, normalize_lyric_token
from ustx_engine import (
    analyze_voice_part,
    get_bpm_at_tick,
    ms_to_ticks,
    set_phoneme_offset,
    ticks_to_ms,
)
from voicebank import detect_voicebank_info

try:
    import onnxruntime as ort
    HAS_ORT = True
except Exception:
    HAS_ORT = False

FRAME_MS = 512.0 / 44100.0 * 1000.0  # 11.609977 ms
PAUSE_SET = {"AP", "SP", "R", "r", "br", "BR", "sil", "pau", "bre", "Breath", "breath", ""}

# Fallback default consonant durations (ms) if voicebank ONNX is not installed locally
FALLBACK_CONS_MS = {
    "fricative": 92.0,
    "affricate": 88.0,
    "stop_aspirated": 75.0,
    "stop_voiceless": 68.0,
    "stop_unaspirated": 52.0,
    "stop_voiced": 52.0,
    "nasal_liquid": 60.0,
    "semivowel": 56.0,
}

_DSDUR_SESSION_CACHE: Dict[str, Dict[str, Any]] = {}


# =============================================================================
# 1. Exact OpenUtau dsdur Raw Phoneme Position Simulator
# =============================================================================
def _load_dsdur_bundle(singer_name: Optional[str], lang: str) -> Optional[Dict[str, Any]]:
    if not HAS_ORT or not singer_name:
        return None
    key = f"{singer_name}::{lang}"
    if key in _DSDUR_SESSION_CACHE:
        return _DSDUR_SESSION_CACHE[key]

    vb = detect_voicebank_info(singer_name)
    if not vb.get("found") or not vb.get("dir"):
        return None
    dsdur_dir = Path(vb["dir"]) / "dsdur"
    cfg_p = dsdur_dir / "dsconfig.yaml"
    if not cfg_p.is_file():
        return None

    try:
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        ph_map = json.loads((dsdur_dir / cfg["phonemes"]).read_text(encoding="utf-8"))
        # Load dict for exact phoneme decomposition
        dict_entries: Dict[str, List[str]] = {}
        vowels = set()
        for cand in [f"dsdict-{lang}.yaml", "dsdict.yaml"]:
            dp = dsdur_dir / cand
            if dp.is_file():
                d = yaml.safe_load(dp.read_text(encoding="utf-8")) or {}
                for s in d.get("symbols") or []:
                    if s.get("type") == "vowel":
                        vowels.add(s["symbol"])
                for e in d.get("entries") or []:
                    g = str(e.get("grapheme") or "").strip().lower()
                    if g and g not in dict_entries:
                        dict_entries[g] = list(e.get("phonemes") or [])
        s_ling = ort.InferenceSession(str(dsdur_dir / cfg["linguistic"]))
        s_dur = ort.InferenceSession(str(dsdur_dir / cfg["dur"]))
        hop = int(cfg.get("hop_size", 512))
        sr = int(cfg.get("sample_rate", 44100))
        bundle = {
            "ph_map": ph_map,
            "dict_entries": dict_entries,
            "vowels": vowels,
            "s_ling": s_ling,
            "s_dur": s_dur,
            "frame_ms": (hop / float(sr)) * 1000.0,
            "use_lang_id": bool(cfg.get("use_lang_id", False)),
            "dur_inputs": {i.name for i in s_dur.get_inputs()},
            "ling_inputs": {i.name for i in s_ling.get_inputs()},
        }
        _DSDUR_SESSION_CACHE[key] = bundle
        return bundle
    except Exception:
        return None


def predict_raw_phoneme_positions(
    project: Dict[str, Any],
    part_idx: int,
    analysis: Dict[str, Any],
) -> Dict[int, Dict[str, Any]]:
    """
    Compute OpenUtau's exact baseline (rawPosition) millisecond & tick positions
    for index 0 (consonant) and index 1 (vowel) of each note BEFORE phoneme_overrides.
    Returns dict[note_idx] -> {raw_c_ms, raw_v_ms, raw_c_dur_ms, symbols}
    """
    vp = project["voice_parts"][part_idx]
    part_pos = int(vp.get("position", 0))
    notes = analysis["notes"]
    lang = analysis["lang"]
    bundle = _load_dsdur_bundle(analysis.get("singer"), lang)

    result: Dict[int, Dict[str, Any]] = {}

    # Split notes into contiguous OpenUtau phrases (broken on gaps > 0 or pause lyrics)
    phrases: List[List[Dict[str, Any]]] = []
    cur_phrase: List[Dict[str, Any]] = []
    for n in notes:
        lyr = (n["lyric"] or "").strip()
        if lyr in PAUSE_SET:
            if cur_phrase:
                phrases.append(cur_phrase)
                cur_phrase = []
            continue
        if lyr.startswith("+") and cur_phrase:
            # Slur note extends the preceding note's duration in OpenUtau
            cur_phrase[-1] = {**cur_phrase[-1], "_ext_end": n["position"] + n["duration"]}
            continue
        if cur_phrase:
            prev_end = cur_phrase[-1].get("_ext_end", cur_phrase[-1]["position"] + cur_phrase[-1]["duration"])
            if n["position"] - prev_end > 5:
                phrases.append(cur_phrase)
                cur_phrase = []
        cur_phrase.append(dict(n))
    if cur_phrase:
        phrases.append(cur_phrase)

    for phrase in phrases:
        if bundle is not None:
            try:
                ph_map = bundle["ph_map"]
                dict_entries = bundle["dict_entries"]
                vowels = bundle["vowels"]
                frame_ms = bundle["frame_ms"]

                groups: List[List[str]] = [["SP"]]
                group_durs_ms: List[float] = [500.0]
                note_sym_info: List[Tuple[int, List[str], int]] = []  # (note_idx, syms, v_idx)

                for item in phrase:
                    n_idx = item["idx"]
                    reading = (item["reading"] or "").lower().strip()
                    phs = dict_entries.get(reading)
                    if not phs:
                        # Construct from phonetics initial + final
                        phs = []
                        if item["initial"] and item["initial"] in ph_map:
                            phs.append(item["initial"])
                        if item["final"] and item["final"] in ph_map:
                            phs.append(item["final"])
                    phs = [s for s in (phs or []) if s in ph_map]
                    if not phs:
                        phs = ["SP"]
                    v_idx = next((k for k, s in enumerate(phs) if s in vowels), 0)
                    groups[-1].extend(phs[:v_idx])
                    groups.append(list(phs[v_idx:]))

                    s_ms = _tick_to_ms_map(project, part_pos + item["position"])
                    e_tick = item.get("_ext_end", item["position"] + item["duration"])
                    e_ms = _tick_to_ms_map(project, part_pos + e_tick)
                    group_durs_ms.append(max(frame_ms, e_ms - s_ms))
                    note_sym_info.append((n_idx, phs, v_idx))

                flat_toks = [t for g in groups for t in g]
                word_div = [len(g) for g in groups]
                word_dur = [max(1, int(round(ms / frame_ms))) for ms in group_durs_ms]

                t_arr = np.array([[ph_map[t] for t in flat_toks]], dtype=np.int64)
                wd_arr = np.array([word_div], dtype=np.int64)
                wr_arr = np.array([word_dur], dtype=np.int64)

                l_in: Dict[str, Any] = {"tokens": t_arr}
                if "word_div" in bundle["ling_inputs"]:
                    l_in["word_div"] = wd_arr
                if "word_dur" in bundle["ling_inputs"]:
                    l_in["word_dur"] = wr_arr
                if "languages" in bundle["ling_inputs"]:
                    l_in["languages"] = np.ones_like(t_arr, dtype=np.int64)
                enc, mask = bundle["s_ling"].run(None, l_in)

                d_in: Dict[str, Any] = {
                    "encoder_out": enc,
                    "x_masks": mask,
                    "ph_midi": np.full_like(t_arr, 64),
                }
                if "word_div" in bundle["dur_inputs"]:
                    d_in["word_div"] = wd_arr
                if "word_dur" in bundle["dur_inputs"]:
                    d_in["word_dur"] = wr_arr
                dur_frames = bundle["s_dur"].run(None, d_in)[0][0].astype(np.float64)

                # OpenUtau DiffSingerBasePhonemizer.cs L498-510 exact alignment math
                cum_idx = [0]
                for g in groups:
                    cum_idx.append(cum_idx[-1] + len(g))
                # positions for each token index 1..len(flat_toks)-1
                tok_pos_ms: Dict[int, float] = {}
                first_note_ms = _tick_to_ms_map(project, part_pos + phrase[0]["position"])

                # Starting consonants (indices 1 .. cum_idx[1]-1)
                start_cons = dur_frames[1 : cum_idx[1]]
                if len(start_cons) > 0:
                    cur_t = first_note_ms - float(np.sum(start_cons)) * frame_ms
                    for k, df in enumerate(start_cons):
                        tok_pos_ms[1 + k] = cur_t
                        cur_t += float(df) * frame_ms

                # Words w = 1 .. len(phrase)
                for w_i, item in enumerate(phrase):
                    s_ms = _tick_to_ms_map(project, part_pos + item["position"])
                    e_tick = item.get("_ext_end", item["position"] + item["duration"])
                    e_ms = _tick_to_ms_map(project, part_pos + e_tick)
                    a = cum_idx[w_i + 1]
                    b = cum_idx[w_i + 2]
                    grp_f = dur_frames[a:b]
                    tot_f = max(1e-6, float(np.sum(grp_f)))
                    ratio = (e_ms - s_ms) / tot_f
                    cur_t = s_ms
                    for k, df in enumerate(grp_f):
                        tok_pos_ms[a + k] = cur_t
                        cur_t += float(df) * ratio

                # Map back to each note's index 0 (consonant) & index 1 (vowel)
                tok_cursor = 1
                for item, (n_idx, phs, v_idx) in zip(phrase, note_sym_info):
                    v_ms = _tick_to_ms_map(project, part_pos + item["position"])
                    c_ms = tok_pos_ms.get(tok_cursor, v_ms)
                    if v_idx > 0:
                        v_tok_ms = tok_pos_ms.get(tok_cursor + v_idx, v_ms)
                        result[n_idx] = {
                            "raw_c_ms": c_ms,
                            "raw_v_ms": v_tok_ms,
                            "raw_c_dur_ms": max(0.0, v_tok_ms - c_ms),
                            "symbols": phs,
                            "has_consonant": True,
                        }
                    else:
                        result[n_idx] = {
                            "raw_c_ms": v_ms,
                            "raw_v_ms": v_ms,
                            "raw_c_dur_ms": 0.0,
                            "symbols": phs,
                            "has_consonant": False,
                        }
                    tok_cursor += len(phs)
                continue
            except Exception:
                pass

        # Fallback if ONNX not available: estimate from phonetic table
        for idx_in_p, item in enumerate(phrase):
            n_idx = item["idx"]
            v_ms = _tick_to_ms_map(project, part_pos + item["position"])
            if item["has_consonant"]:
                est_c = FALLBACK_CONS_MS.get(item["group"], 65.0)
                if idx_in_p > 0:
                    prev_dur_ms = ticks_to_ms(phrase[idx_in_p - 1]["duration"], item["bpm"])
                    est_c = min(est_c, prev_dur_ms * 0.40)
                result[n_idx] = {
                    "raw_c_ms": v_ms - est_c,
                    "raw_v_ms": v_ms,
                    "raw_c_dur_ms": est_c,
                    "symbols": [item["initial"], item["final"]],
                    "has_consonant": True,
                }
            else:
                result[n_idx] = {
                    "raw_c_ms": v_ms,
                    "raw_v_ms": v_ms,
                    "raw_c_dur_ms": 0.0,
                    "symbols": [item["final"]],
                    "has_consonant": False,
                }

    return result


# =============================================================================
# 2. Multi-band Spectral Feature Extraction (for backend WAV path)
# =============================================================================
def extract_spectral_features_from_samples(
    samples: np.ndarray,
    sample_rate: int,
    hop_ms: float = 10.0,
) -> Dict[str, Any]:
    """Extract 10ms-hop multi-band acoustic features via NumPy STFT for consonant detection."""
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    win_len = 512 if sample_rate <= 24000 else 1024
    n_frames = max(1, (len(samples) - win_len) // hop + 1)
    if n_frames <= 1:
        return {"hop_ms": hop_ms, "rms_db": [], "low_db": [], "high_db": [], "zcr": []}

    window = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sample_rate)
    low_mask = (freqs >= 160.0) & (freqs <= 1700.0)
    high_mask = (freqs >= 2400.0) & (freqs <= min(9500.0, sample_rate * 0.48))

    # Vectorized strided framing
    strides = (samples.strides[0] * hop, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, win_len), strides=strides)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-5))

    # Zero-crossing rate
    signs = frames >= 0
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1).astype(np.float32)

    # STFT power
    spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2
    low_e = np.sqrt(np.mean(spec[:, low_mask], axis=1) + 1e-12) / (win_len * 0.25)
    high_e = np.sqrt(np.mean(spec[:, high_mask], axis=1) + 1e-12) / (win_len * 0.25)
    low_db = 20.0 * np.log10(np.maximum(low_e, 1e-5))
    high_db = 20.0 * np.log10(np.maximum(high_e, 1e-5))

    return {
        "hop_ms": hop_ms,
        "rms_db": [round(float(x), 2) for x in rms_db],
        "low_db": [round(float(x), 2) for x in low_db],
        "high_db": [round(float(x), 2) for x in high_db],
        "zcr": [round(float(x), 4) for x in zcr],
    }


# =============================================================================
# 3. Feature 1: Spectral Consonant Onset Detector (from Dry Vocal)
# =============================================================================
def detect_consonants_from_audio(
    project: Dict[str, Any],
    part_idx: int,
    envelope: Dict[str, Any],
    params: Dict[str, Any],
    apply: bool = False,
) -> Dict[str, Any]:
    """
    Detect true consonant start times from imported dry vocal spectral features
    and compute exact OpenUtau `phoneme_overrides` (index 0) relative to dsdur raw positions.
    """
    lang = params.get("lang", "auto")
    phrase_gap = int(params.get("phrase_gap_ticks", 120))
    analysis = analyze_voice_part(project, part_idx, lang=lang, phrase_gap_ticks=phrase_gap)
    raw_map = predict_raw_phoneme_positions(project, part_idx, analysis)

    spec = envelope.get("spectral")
    if not spec or not spec.get("low_db"):
        raise ValueError("当前加载的音频缺少频谱特征，请重新拖入干声音频文件。")

    hop_ms = float(spec.get("hop_ms") or 10.0)
    rms_db = np.array(spec["rms_db"], dtype=np.float32)
    low_db = np.array(spec["low_db"], dtype=np.float32)
    high_db = np.array(spec["high_db"], dtype=np.float32)
    zcr = np.array(spec["zcr"], dtype=np.float32)
    n_f = len(low_db)

    # Smooth slightly (3-frame = 30ms) to suppress single-frame noise spikes
    if n_f >= 5:
        k3 = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        low_s = np.convolve(low_db, k3, mode="same")
        high_s = np.convolve(high_db, k3, mode="same")
        rms_s = np.convolve(rms_db, k3, mode="same")
    else:
        low_s, high_s, rms_s = low_db, high_db, rms_db

    # Global singing reference levels
    act_low = low_s[low_s > -55.0]
    ref_low = float(np.percentile(act_low, 60)) if len(act_low) > 20 else -25.0
    act_high = high_s[high_s > -65.0]
    floor_high = float(np.percentile(act_high, 20)) if len(act_high) > 20 else -55.0

    audio_offset_ms = float(params.get("audio_offset_ms") or 0.0)
    min_conf = params.get("min_confidence", "medium")  # 'high' | 'medium' | 'low'
    conf_rank = {"high": 3, "medium": 2, "low": 1}
    min_rank = conf_rank.get(min_conf, 2)
    scope = params.get("scope", "all")
    sel = set(int(i) for i in (params.get("selected_indices") or []))
    max_shift_ms = float(params.get("max_shift_ms", 95.0))
    align_vowels = bool(params.get("align_vowels", False))

    vp = project["voice_parts"][part_idx]
    part_pos = int(vp.get("position", 0))
    notes = analysis["notes"]

    changes: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []  # For Canvas visualization
    stats = {"high": 0, "medium": 0, "low": 0, "skipped_silent": 0, "skipped_conf": 0, "total_checked": 0}

    unvoiced_groups = {"fricative", "affricate", "stop_aspirated", "stop_voiceless"}

    for n in notes:
        idx = n["idx"]
        if not n["has_consonant"] or n["group"] == "special":
            continue
        if scope == "selected" and sel and idx not in sel:
            continue
        if scope == "untuned_only" and n["offset0"] is not None:
            continue

        raw_info = raw_map.get(idx)
        if not raw_info or not raw_info.get("has_consonant"):
            continue

        stats["total_checked"] += 1
        note_abs_ms = _tick_to_ms_map(project, part_pos + n["position"])
        note_aud_ms = note_abs_ms - audio_offset_ms
        raw_c_aud_ms = raw_info["raw_c_ms"] - audio_offset_ms
        note_dur_ms = ticks_to_ms(n["duration"], n["bpm"])

        # Local search window bounded so we never cross into the previous vowel's core
        if n["is_phrase_start"]:
            max_pre = min(190.0, max(120.0, raw_info["raw_c_dur_ms"] + 85.0))
        else:
            prev_dur_ms = ticks_to_ms(notes[idx - 1]["duration"], n["bpm"]) if idx > 0 else 200.0
            max_pre = min(155.0, max(65.0, prev_dur_ms * 0.58 + ticks_to_ms(max(0, n["gap"]), n["bpm"])))

        w_left_f = max(0, int(round((note_aud_ms - max_pre) / hop_ms)))
        w_right_f = min(n_f - 1, int(round((note_aud_ms + min(75.0, note_dur_ms * 0.65)) / hop_ms)))
        if w_right_f - w_left_f < 4:
            stats["skipped_silent"] += 1
            continue

        win_rms = rms_s[w_left_f : w_right_f + 1]
        if float(np.max(win_rms)) < -46.0:
            stats["skipped_silent"] += 1
            continue

        # Step A: Find Vowel Onset (v_f) near note start [note_aud_ms - 65ms .. w_right_f]
        v_left_f = max(w_left_f + 1, int(round((note_aud_ms - 65.0) / hop_ms)))
        v_right_f = w_right_f
        if v_right_f <= v_left_f:
            v_f = int(round(note_aud_ms / hop_ms))
        else:
            # Steepest positive rise in harmonic vowel band (low_s) biased toward note_aud_ms
            d_low = np.diff(low_s[v_left_f - 1 : v_right_f + 1])
            best_score = -1e9
            v_f = int(round(note_aud_ms / hop_ms))
            for rel_k, slope in enumerate(d_low):
                f_cur = v_left_f + rel_k
                if low_s[f_cur] < ref_low - 24.0:
                    continue
                dist_pen = abs((f_cur * hop_ms) - note_aud_ms) * 0.06
                zcr_bonus = 2.0 if (f_cur > 0 and zcr[f_cur - 1] - zcr[f_cur] > 0.03) else 0.0
                score = float(slope) + zcr_bonus - dist_pen
                if score > best_score:
                    best_score = score
                    v_f = f_cur

        v_aud_ms = v_f * hop_ms
        grp = n["group"]

        # Step B: Detect Consonant Onset (c_f) before v_f
        c_left_f = max(w_left_f, int(round((v_aud_ms - max_pre) / hop_ms)))
        c_right_f = max(c_left_f, v_f - 2)  # At least 20ms before vowel

        if grp in unvoiced_groups:
            # High-frequency friction / burst detection using local contrast + spectral tilt + ZCR
            seg_hi = high_s[c_left_f : v_f + 1]
            seg_lo = low_s[c_left_f : v_f + 1]
            seg_zcr = zcr[c_left_f : v_f + 1]
            hi_peak = float(np.max(seg_hi[:-1])) if len(seg_hi) > 1 else -80.0
            v_hi = float(high_s[min(n_f - 1, v_f + 1)])
            hi_min = float(np.min(seg_hi)) if len(seg_hi) else -80.0
            # Local contrast against either pre-consonant silence or following vowel's high band
            hi_contrast = hi_peak - min(hi_min, v_hi)
            hi_thresh = max(-58.0, hi_peak - 12.0)

            c_f = c_right_f
            found_burst = False
            if len(seg_hi) >= 2:
                # Score each frame before v_f by high-band energy + spectral tilt (high - low)
                tilt = seg_hi[:-1] - seg_lo[:-1]
                score_arr = seg_hi[:-1] + 0.5 * np.clip(tilt, -20.0, 25.0)
                pk_rel = int(np.argmax(score_arr))
                pk_f = c_left_f + pk_rel
                pk_zcr = float(seg_zcr[pk_rel])
                pk_tilt = float(tilt[pk_rel])
                if hi_peak > -55.0 and (hi_contrast >= 5.0 or pk_zcr >= 0.14 or pk_tilt >= -6.0):
                    found_burst = True
                    c_f = pk_f
                    while c_f > c_left_f:
                        if high_s[c_f - 1] >= hi_thresh and (high_s[c_f - 1] > -58.0 or zcr[c_f - 1] >= 0.13):
                            c_f -= 1
                        else:
                            break
            if found_burst and (hi_contrast >= 8.0 or (pk_zcr >= 0.18 and hi_peak > -48.0)):
                conf = "high"
            elif found_burst and (hi_contrast >= 4.5 or pk_zcr >= 0.13):
                conf = "medium"
            else:
                conf = "low"
        else:
            # Voiced stops / nasals / liquids / semivowels: find pre-vowel energy dip / inflection
            seg_low = low_s[c_left_f : v_f + 1]
            if len(seg_low) >= 3:
                dip_rel = int(np.argmin(seg_low[:-1]))
                dip_f = c_left_f + dip_rel
                dip_depth = float(low_s[v_f] - seg_low[dip_rel])
                # Step slightly earlier to start of dip if descending
                c_f = max(c_left_f, dip_f - 1)
                if dip_depth >= 7.0:
                    conf = "high"
                elif dip_depth >= 3.5:
                    conf = "medium"
                else:
                    conf = "low"
            else:
                c_f = c_right_f
                conf = "low"

        stats[conf] += 1
        c_aud_ms = c_f * hop_ms
        # Enforce plausible consonant duration [25ms, 155ms]
        c_dur_ms = v_aud_ms - c_aud_ms
        if c_dur_ms < 25.0:
            c_aud_ms = v_aud_ms - 35.0
        elif c_dur_ms > 155.0:
            c_aud_ms = v_aud_ms - 145.0

        # Calculate shift relative to OpenUtau's dsdur raw position
        shift_ms = max(-max_shift_ms, min(max_shift_ms, c_aud_ms - raw_c_aud_ms))
        new_off0 = ms_to_ticks(shift_ms, n["bpm"])
        new_off0_val = None if new_off0 == 0 else int(new_off0)

        new_off1_val = n["offset1"]
        if align_vowels:
            v_shift_ms = max(-60.0, min(60.0, v_aud_ms - note_aud_ms))
            off1 = ms_to_ticks(v_shift_ms, n["bpm"])
            new_off1_val = None if off1 == 0 else int(off1)

        # Record canvas visual marker regardless of confidence threshold
        det_abs_ms = c_aud_ms + audio_offset_ms
        det_tick = int(round(n["position"] + ms_to_ticks(det_abs_ms - note_abs_ms, n["bpm"])))
        markers.append({
            "idx": idx,
            "tick": det_tick,
            "conf": conf,
            "c_dur_ms": round(v_aud_ms - c_aud_ms, 1),
        })

        if conf_rank[conf] < min_rank:
            stats["skipped_conf"] += 1
            continue

        if new_off0_val == n["offset0"] and (not align_vowels or new_off1_val == n["offset1"]):
            continue

        changes.append({
            "idx": idx,
            "lyric": n["lyric"],
            "reading": n["reading"],
            "initial": n["initial"],
            "group": grp,
            "is_phrase_start": n["is_phrase_start"],
            "bpm": n["bpm"],
            "old_offset": n["offset0"],
            "new_offset": new_off0_val,
            "old_ms": n["offset0_ms"],
            "new_ms": round(ticks_to_ms(new_off0_val, n["bpm"]), 1) if new_off0_val is not None else None,
            "new_offset1": new_off1_val if align_vowels else None,
            "confidence": conf,
            "detected_c_dur_ms": round(v_aud_ms - c_aud_ms, 1),
            "reason": f"干声频谱({conf}·{round(v_aud_ms - c_aud_ms)}ms)",
        })

    if apply and changes:
        raw_notes = vp["notes"]
        for ch in changes:
            set_phoneme_offset(raw_notes[ch["idx"]], ch["new_offset"], index=0)
            if align_vowels and ch.get("new_offset1") is not None:
                set_phoneme_offset(raw_notes[ch["idx"]], ch["new_offset1"], index=1)

    return {
        "applied": apply,
        "target_index": 0,
        "changed_count": len(changes),
        "stats": stats,
        "markers": markers,
        "changes": changes,
    }


# =============================================================================
# 4. Feature 2: Praat .TextGrid Parser & Forced Alignment Importer (SOFA / HubertFA)
# =============================================================================
def parse_textgrid(text: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Parse both Praat Long and Short TextGrid files into {tier_name: [{xmin, xmax, text}]}.
    Zero external dependencies.
    """
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
    if not lines:
        raise ValueError("TextGrid 文件为空")

    tiers: Dict[str, List[Dict[str, Any]]] = {}

    # Detect Long format ("item [1]:" / "xmin = ...") vs Short format
    is_long = any("intervals [" in ln or "xmin =" in ln for ln in lines[:40])

    if is_long:
        cur_tier: Optional[str] = None
        i = 0
        while i < len(lines):
            ln = lines[i]
            m_name = re.match(r'^name\s*=\s*"(.*)"$', ln)
            if m_name:
                cur_tier = m_name.group(1)
                tiers.setdefault(cur_tier, [])
                i += 1
                continue
            m_xmin = re.match(r'^xmin\s*=\s*([0-9eE.+\-]+)$', ln)
            if m_xmin and cur_tier is not None and i + 2 < len(lines):
                m_xmax = re.match(r'^xmax\s*=\s*([0-9eE.+\-]+)$', lines[i + 1])
                m_txt = re.match(r'^text\s*=\s*"(.*)"$', lines[i + 2])
                if m_xmax and m_txt:
                    tiers[cur_tier].append({
                        "xmin": float(m_xmin.group(1)),
                        "xmax": float(m_xmax.group(1)),
                        "text": m_txt.group(1).strip(),
                    })
                    i += 3
                    continue
            i += 1
    else:
        # Praat Short TextGrid format
        # Header: File type, Object class, xmin, xmax, <exists>, tier_count
        idx = 0
        while idx < len(lines) and not lines[idx].startswith('"IntervalTier"'):
            idx += 1
        while idx < len(lines):
            if lines[idx] == '"IntervalTier"' and idx + 4 < len(lines):
                t_name = lines[idx + 1].strip('"')
                count = int(float(lines[idx + 4]))
                idx += 5
                arr = []
                for _ in range(count):
                    if idx + 2 >= len(lines):
                        break
                    arr.append({
                        "xmin": float(lines[idx]),
                        "xmax": float(lines[idx + 1]),
                        "text": lines[idx + 2].strip('"').strip(),
                    })
                    idx += 3
                tiers[t_name] = arr
            else:
                idx += 1

    if not tiers:
        raise ValueError("未能从 TextGrid 中解析出任何 IntervalTier 音素层")
    return tiers


def _pick_phone_tier(tiers: Dict[str, List[Dict[str, Any]]]) -> Tuple[str, List[Dict[str, Any]]]:
    for key in ["phones", "phonemes", "phone", "ph", "phoneme"]:
        for name, intervals in tiers.items():
            if name.lower() == key and intervals:
                return name, intervals
    # Pick tier with the most non-empty intervals
    best = max(tiers.items(), key=lambda kv: sum(1 for x in kv[1] if x["text"] and x["text"] not in ("SP", "AP", "sil", "pau")))
    return best


def align_part_from_textgrid(
    project: Dict[str, Any],
    part_idx: int,
    tg_text: str,
    params: Dict[str, Any],
    apply: bool = False,
) -> Dict[str, Any]:
    """
    Match SOFA / HubertFA .TextGrid phoneme timestamps to .ustx notes and write
    exact consonant (index 0) and optional vowel (index 1) phoneme_overrides.
    """
    lang = params.get("lang", "auto")
    phrase_gap = int(params.get("phrase_gap_ticks", 120))
    tg_offset_ms = float(params.get("tg_offset_ms") or 0.0)
    align_vowels = bool(params.get("align_vowels", True))
    max_match_ms = float(params.get("max_match_ms", 280.0))
    scope = params.get("scope", "all")
    sel = set(int(i) for i in (params.get("selected_indices") or []))

    tiers = parse_textgrid(tg_text)
    tier_name, intervals = _pick_phone_tier(tiers)
    phones = [
        {
            "start_ms": it["xmin"] * 1000.0 + tg_offset_ms,
            "end_ms": it["xmax"] * 1000.0 + tg_offset_ms,
            "sym": it["text"],
            "sym_low": it["text"].lower(),
        }
        for it in intervals
        if it["text"] and it["text"] not in ("SP", "AP", "sil", "pau", "<eps>")
    ]
    if not phones:
        raise ValueError(f"TextGrid 层「{tier_name}」中没有有效音素区间")

    analysis = analyze_voice_part(project, part_idx, lang=lang, phrase_gap_ticks=phrase_gap)
    raw_map = predict_raw_phoneme_positions(project, part_idx, analysis)
    vp = project["voice_parts"][part_idx]
    part_pos = int(vp.get("position", 0))
    notes = analysis["notes"]

    changes: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []
    matched_count = 0
    unmatched_count = 0

    for n in notes:
        idx = n["idx"]
        if n["group"] == "special":
            continue
        if scope == "selected" and sel and idx not in sel:
            continue
        if scope == "untuned_only" and n["offset0"] is not None:
            continue

        raw_info = raw_map.get(idx)
        if not raw_info:
            continue

        note_ms = _tick_to_ms_map(project, part_pos + n["position"])
        note_end_ms = _tick_to_ms_map(project, part_pos + n["position"] + n["duration"])
        raw_c_ms = raw_info["raw_c_ms"]
        raw_v_ms = raw_info["raw_v_ms"]

        exp_c = (n["initial"] or "").lower()
        exp_v = (n["final"] or "").lower()

        # Find best matching vowel interval near note start
        best_v_idx = None
        best_v_score = 1e9
        for pi, ph in enumerate(phones):
            dist = abs(ph["start_ms"] - note_ms)
            if dist > max_match_ms:
                continue
            sym_match = (ph["sym_low"] == exp_v) or (exp_v and ph["sym_low"].startswith(exp_v[0]))
            score = dist - (80.0 if sym_match else 0.0)
            if score < best_v_score:
                best_v_score = score
                best_v_idx = pi

        if best_v_idx is None:
            unmatched_count += 1
            continue

        v_ph = phones[best_v_idx]
        matched_count += 1

        new_off0 = n["offset0"]
        new_off1 = n["offset1"]

        if n["has_consonant"] and raw_info.get("has_consonant"):
            # Look immediately left of the matched vowel for its consonant interval
            c_ph = None
            if best_v_idx > 0:
                prev_ph = phones[best_v_idx - 1]
                # Adjacent (or within 40ms) and consonant matches or duration <= 220ms
                if abs(prev_ph["end_ms"] - v_ph["start_ms"]) <= 45.0:
                    if prev_ph["sym_low"] == exp_c or (prev_ph["end_ms"] - prev_ph["start_ms"] <= 220.0):
                        c_ph = prev_ph

            if c_ph is not None:
                c_shift_ms = max(-350.0, min(350.0, c_ph["start_ms"] - raw_c_ms))
                off0 = ms_to_ticks(c_shift_ms, n["bpm"])
                new_off0 = None if off0 == 0 else int(off0)
                det_tick = int(round(n["position"] + ms_to_ticks(c_ph["start_ms"] - note_ms, n["bpm"])))
                markers.append({
                    "idx": idx,
                    "tick": det_tick,
                    "conf": "high",
                    "c_dur_ms": round(c_ph["end_ms"] - c_ph["start_ms"], 1),
                })

            if align_vowels:
                v_shift_ms = max(-180.0, min(180.0, v_ph["start_ms"] - raw_v_ms))
                off1 = ms_to_ticks(v_shift_ms, n["bpm"])
                new_off1 = None if off1 == 0 else int(off1)
        elif align_vowels:
            # Pure vowel note: index 0 IS the vowel!
            v_shift_ms = max(-180.0, min(180.0, v_ph["start_ms"] - raw_v_ms))
            off0 = ms_to_ticks(v_shift_ms, n["bpm"])
            new_off0 = None if off0 == 0 else int(off0)

        if new_off0 == n["offset0"] and new_off1 == n["offset1"]:
            continue

        changes.append({
            "idx": idx,
            "lyric": n["lyric"],
            "reading": n["reading"],
            "initial": n["initial"],
            "group": n["group"],
            "is_phrase_start": n["is_phrase_start"],
            "bpm": n["bpm"],
            "old_offset": n["offset0"],
            "new_offset": new_off0,
            "old_ms": n["offset0_ms"],
            "new_ms": round(ticks_to_ms(new_off0, n["bpm"]), 1) if new_off0 is not None else None,
            "new_offset1": new_off1 if (align_vowels and n["has_consonant"]) else None,
            "reason": f"TextGrid({tier_name})",
        })

    if apply and changes:
        raw_notes = vp["notes"]
        for ch in changes:
            set_phoneme_offset(raw_notes[ch["idx"]], ch["new_offset"], index=0)
            if align_vowels and ch.get("new_offset1") is not None:
                set_phoneme_offset(raw_notes[ch["idx"]], ch["new_offset1"], index=1)

    return {
        "applied": apply,
        "tier_name": tier_name,
        "total_phones": len(phones),
        "matched_notes": matched_count,
        "unmatched_notes": unmatched_count,
        "target_index": 0,
        "changed_count": len(changes),
        "markers": markers,
        "changes": changes,
    }
