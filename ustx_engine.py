# -*- coding: utf-8 -*-
"""OpenUtau .ustx parser, lossless YAML serializer, and DiffSinger tuning engine."""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import re
import shutil
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from phonetics import (
    SPECIAL_LYRICS,
    analyze_notes_phonetics,
    convert_ja_lyric,
    detect_track_language,
    get_groups_for_lang,
)

YAMLLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# =============================================================================
# Fast, OpenUtau-compatible YAML Serializer
# =============================================================================
# OpenUtau uses YamlDotNet. Key invariants to preserve:
# - ustx_version MUST stay quoted string (e.g. "0.10"), never float 0.1!
# - Preserve key order (no alphabetical sorting).
# - Keep pitch.data items and vibrato in compact flow style just like OpenUtau.
# - Curves (xs/ys) can have 50,000+ ints: write them directly without slow PyYAML overhead.

_SAFE_UNQUOTED_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff\u3040-\u30ff]+$")
_YAML_KEYWORDS = {
    "true", "false", "null", "yes", "no", "on", "off", "y", "n", "~",
    "True", "False", "Null", "Yes", "No", "On", "Off", "TRUE", "FALSE", "NULL",
}


def _yaml_scalar(val: Any, force_quote_str: bool = False) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return "0"
        s = repr(val)
        if s.endswith(".0"):
            s = s[:-2]
        return s
    s = str(val)
    if force_quote_str:
        return json.dumps(s, ensure_ascii=False)
    if s == "":
        return '""'
    if s in _YAML_KEYWORDS:
        return json.dumps(s, ensure_ascii=False)
    # Quote numbers stored as strings (e.g. "0.10", "123") or special leading chars
    try:
        float(s)
        return json.dumps(s, ensure_ascii=False)
    except ValueError:
        pass
    if any(ch in s for ch in ':#{}[]&*!|>\'"%@`,?\n\r\t') or s[0] in "-+ " or s[-1] == " ":
        return json.dumps(s, ensure_ascii=False)
    return s


def _yaml_flow_dict(d: Dict[str, Any]) -> str:
    parts = [f"{k}: {_yaml_scalar(v)}" for k, v in d.items()]
    return "{" + ", ".join(parts) + "}"


def _dump_node(obj: Any, indent: int, out: List[str], key_name: Optional[str] = None) -> None:
    prefix = " " * indent
    if isinstance(obj, dict):
        if not obj:
            out.append("{}")
            return
        for k, v in obj.items():
            force_q = (k == "ustx_version")
            if k == "vibrato" and isinstance(v, dict):
                out.append(f"{prefix}{k}: {_yaml_flow_dict(v)}")
                continue
            if isinstance(v, dict):
                if not v:
                    out.append(f"{prefix}{k}: {{}}")
                else:
                    out.append(f"{prefix}{k}:")
                    _dump_node(v, indent + 2, out, k)
            elif isinstance(v, list):
                if not v:
                    out.append(f"{prefix}{k}: []")
                elif k in ("xs", "ys") and all(isinstance(x, (int, float)) for x in v):
                    # Fast path for huge OpenUtau curve arrays (tens of thousands of ints)
                    out.append(f"{prefix}{k}:")
                    item_prefix = f"{prefix}- "
                    out.extend(f"{item_prefix}{x}" for x in v)
                elif k == "data" and all(isinstance(x, dict) for x in v):
                    out.append(f"{prefix}{k}:")
                    for item in v:
                        out.append(f"{prefix}- {_yaml_flow_dict(item)}")
                else:
                    out.append(f"{prefix}{k}:")
                    _dump_list(v, indent, out, k)
            else:
                out.append(f"{prefix}{k}: {_yaml_scalar(v, force_quote_str=force_q)}")
    elif isinstance(obj, list):
        _dump_list(obj, indent, out, key_name)
    else:
        out.append(f"{prefix}{_yaml_scalar(obj)}")


def _dump_list(lst: List[Any], indent: int, out: List[str], key_name: Optional[str] = None) -> None:
    prefix = " " * indent
    for item in lst:
        if isinstance(item, dict):
            if not item:
                out.append(f"{prefix}- {{}}")
                continue
            # Check if compact flow style is preferred (pitch point / tiny dict)
            if key_name == "data":
                out.append(f"{prefix}- {_yaml_flow_dict(item)}")
                continue
            items_iter = list(item.items())
            first_k, first_v = items_iter[0]
            if isinstance(first_v, dict):
                if not first_v:
                    out.append(f"{prefix}- {first_k}: {{}}")
                else:
                    out.append(f"{prefix}- {first_k}:")
                    _dump_node(first_v, indent + 4, out, first_k)
            elif isinstance(first_v, list):
                if not first_v:
                    out.append(f"{prefix}- {first_k}: []")
                else:
                    out.append(f"{prefix}- {first_k}:")
                    _dump_list(first_v, indent + 2, out, first_k)
            else:
                out.append(f"{prefix}- {first_k}: {_yaml_scalar(first_v)}")
            for k, v in items_iter[1:]:
                sub_prefix = " " * (indent + 2)
                if k == "vibrato" and isinstance(v, dict):
                    out.append(f"{sub_prefix}{k}: {_yaml_flow_dict(v)}")
                elif isinstance(v, dict):
                    if not v:
                        out.append(f"{sub_prefix}{k}: {{}}")
                    else:
                        out.append(f"{sub_prefix}{k}:")
                        _dump_node(v, indent + 4, out, k)
                elif isinstance(v, list):
                    if not v:
                        out.append(f"{sub_prefix}{k}: []")
                    elif k in ("xs", "ys") and all(isinstance(x, (int, float)) for x in v):
                        out.append(f"{sub_prefix}{k}:")
                        item_p = f"{sub_prefix}- "
                        out.extend(f"{item_p}{x}" for x in v)
                    elif k == "data" and all(isinstance(x, dict) for x in v):
                        out.append(f"{sub_prefix}{k}:")
                        for pt in v:
                            out.append(f"{sub_prefix}- {_yaml_flow_dict(pt)}")
                    else:
                        out.append(f"{sub_prefix}{k}:")
                        _dump_list(v, indent + 2, out, k)
                else:
                    out.append(f"{sub_prefix}{k}: {_yaml_scalar(v)}")
        elif isinstance(item, list):
            out.append(f"{prefix}-")
            _dump_list(item, indent + 2, out)
        else:
            out.append(f"{prefix}- {_yaml_scalar(item)}")


def dump_ustx_yaml(data: Dict[str, Any]) -> str:
    """Serialize USTX dictionary to OpenUtau-compatible YAML quickly and safely."""
    lines: List[str] = []
    _dump_node(data, 0, lines)
    return "\n".join(lines) + "\n"


def load_ustx_text(text: str) -> Dict[str, Any]:
    data = yaml.load(text, Loader=YAMLLoader)
    if not isinstance(data, dict) or "voice_parts" not in data:
        raise ValueError("不是有效的 OpenUtau .ustx 工程文件（缺少 voice_parts 字段）")
    # Ensure ustx_version stays string
    if "ustx_version" in data and data["ustx_version"] is not None:
        data["ustx_version"] = str(data["ustx_version"])
    return data


def load_ustx_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return load_ustx_text(f.read())


# =============================================================================
# Tempo & Tick <-> Millisecond conversion (OpenUtau 480 ticks/beat)
# =============================================================================
TICKS_PER_BEAT = 480


def get_primary_bpm(project: Dict[str, Any]) -> float:
    tempos = project.get("tempos") or []
    if tempos and isinstance(tempos[0], dict) and tempos[0].get("bpm"):
        return float(tempos[0]["bpm"])
    return float(project.get("bpm") or 120.0)


def get_bpm_at_tick(project: Dict[str, Any], abs_tick: int) -> float:
    tempos = project.get("tempos") or []
    if not tempos:
        return float(project.get("bpm") or 120.0)
    bpm = float(tempos[0].get("bpm") or project.get("bpm") or 120.0)
    for t in tempos:
        if t.get("position", 0) <= abs_tick:
            bpm = float(t.get("bpm") or bpm)
        else:
            break
    return bpm


def ticks_to_ms(ticks: float, bpm: float) -> float:
    return (ticks / TICKS_PER_BEAT) * (60000.0 / max(bpm, 1.0))


def ms_to_ticks(ms: float, bpm: float) -> int:
    return int(round((ms / (60000.0 / max(bpm, 1.0))) * TICKS_PER_BEAT))


# =============================================================================
# Phoneme Override helpers
# =============================================================================
def get_phoneme_override(note: Dict[str, Any], index: int = 0) -> Optional[Dict[str, Any]]:
    for ov in note.get("phoneme_overrides") or []:
        if ov.get("index") == index:
            return ov
    return None


def get_phoneme_offset(note: Dict[str, Any], index: int = 0) -> Optional[int]:
    ov = get_phoneme_override(note, index)
    if ov is None or ov.get("offset") is None:
        return None
    return int(ov["offset"])


def set_phoneme_offset(note: Dict[str, Any], offset: Optional[int], index: int = 0) -> None:
    """Set or remove phoneme override offset for a given phoneme index."""
    ovs = note.get("phoneme_overrides")
    if ovs is None:
        ovs = []
        note["phoneme_overrides"] = ovs

    existing = None
    for ov in ovs:
        if ov.get("index") == index:
            existing = ov
            break

    if offset is None or offset == 0:
        if existing is not None:
            existing.pop("offset", None)
            # Remove entry if only 'index' remains
            other_keys = [k for k, v in existing.items() if k != "index" and v is not None and v != ""]
            if not other_keys:
                ovs.remove(existing)
        return

    if existing is not None:
        existing["offset"] = int(offset)
    else:
        ovs.append({"index": int(index), "offset": int(offset)})
        ovs.sort(key=lambda x: x.get("index", 0))


def set_phoneme_alias(note: Dict[str, Any], phoneme: Optional[str], index: int = 0) -> None:
    ovs = note.get("phoneme_overrides")
    if ovs is None:
        ovs = []
        note["phoneme_overrides"] = ovs

    existing = None
    for ov in ovs:
        if ov.get("index") == index:
            existing = ov
            break

    clean = (phoneme or "").strip()
    if not clean:
        if existing is not None:
            existing.pop("phoneme", None)
            other_keys = [k for k, v in existing.items() if k != "index" and v is not None and v != ""]
            if not other_keys:
                ovs.remove(existing)
        return

    if existing is not None:
        existing["phoneme"] = clean
    else:
        ovs.append({"index": int(index), "phoneme": clean})
        ovs.sort(key=lambda x: x.get("index", 0))


# =============================================================================
# Part Analysis & Summary
# =============================================================================
def summarize_project(project: Dict[str, Any], file_path: Optional[str] = None) -> Dict[str, Any]:
    tracks = project.get("tracks") or []
    voice_parts = project.get("voice_parts") or []
    bpm = get_primary_bpm(project)
    ts = (project.get("time_signatures") or [{"beat_per_bar": project.get("beat_per_bar", 4), "beat_unit": project.get("beat_unit", 4)}])[0]

    parts_info = []
    for idx, vp in enumerate(voice_parts):
        track_no = vp.get("track_no", 0)
        tr = tracks[track_no] if 0 <= track_no < len(tracks) else {}
        notes = vp.get("notes") or []
        lyrics = [n.get("lyric", "") for n in notes]
        detected_lang = detect_track_language(tr.get("phonemizer"), tr.get("singer"), lyrics)
        tuned_cnt = sum(1 for n in notes if get_phoneme_offset(n, 0) is not None)
        parts_info.append({
            "index": idx,
            "name": vp.get("name") or f"Part {idx + 1}",
            "track_no": track_no,
            "track_name": tr.get("track_name") or f"Track {track_no + 1}",
            "singer": tr.get("singer") or "(未指定歌手)",
            "phonemizer": tr.get("phonemizer") or "",
            "renderer": (tr.get("renderer_settings") or {}).get("renderer") or "",
            "position": vp.get("position", 0),
            "duration": vp.get("duration", 0),
            "note_count": len(notes),
            "tuned_count": tuned_cnt,
            "detected_lang": detected_lang,
            "curves": [c.get("abbr") for c in (vp.get("curves") or []) if c.get("xs")],
        })

    return {
        "name": project.get("name") or "Untitled",
        "file_path": file_path,
        "ustx_version": str(project.get("ustx_version") or "0.10"),
        "bpm": bpm,
        "tempos": project.get("tempos") or [{"position": 0, "bpm": bpm}],
        "beat_per_bar": ts.get("beat_per_bar", 4),
        "beat_unit": ts.get("beat_unit", 4),
        "track_count": len(tracks),
        "voice_parts": parts_info,
    }


def analyze_voice_part(
    project: Dict[str, Any],
    part_idx: int,
    lang: str = "auto",
    phrase_gap_ticks: int = 120,
) -> Dict[str, Any]:
    voice_parts = project.get("voice_parts") or []
    if not (0 <= part_idx < len(voice_parts)):
        raise ValueError(f"轨道片段索引越界: {part_idx}")
    vp = voice_parts[part_idx]
    tracks = project.get("tracks") or []
    track_no = vp.get("track_no", 0)
    tr = tracks[track_no] if 0 <= track_no < len(tracks) else {}
    notes = vp.get("notes") or []
    part_pos = vp.get("position", 0)

    if lang == "auto":
        lang = detect_track_language(tr.get("phonemizer"), tr.get("singer"), [n.get("lyric", "") for n in notes])

    phonetics = analyze_notes_phonetics(notes, lang=lang)
    analyzed_notes = []
    phrase_id = 0
    group_counts: Dict[str, int] = {}
    tuned_offsets: List[int] = []

    pause_lyrics = {"AP", "SP", "R", "r", "br", "BR", "sil", "pau", "bre", "Breath", "breath"}
    for i, n in enumerate(notes):
        pos = int(n.get("position", 0))
        dur = int(n.get("duration", 0))
        tone = int(n.get("tone", 60))
        cur_lyr = (n.get("lyric") or "").strip()
        if i == 0:
            gap = pos
            is_phrase_start = cur_lyr not in pause_lyrics
        else:
            prev = notes[i - 1]
            prev_lyr = (prev.get("lyric") or "").strip()
            prev_end = int(prev.get("position", 0)) + int(prev.get("duration", 0))
            gap = pos - prev_end
            # OpenUtau DiffSinger starts a new phrase after a rest gap OR after AP/SP/R!
            is_phrase_start = (cur_lyr not in pause_lyrics) and (
                gap >= phrase_gap_ticks or prev_lyr in pause_lyrics
            )
            if is_phrase_start:
                phrase_id += 1

        next_gap = 99999
        next_is_pause = False
        if i + 1 < len(notes):
            next_gap = int(notes[i + 1].get("position", 0)) - (pos + dur)
            next_is_pause = (notes[i + 1].get("lyric") or "").strip() in pause_lyrics
        is_phrase_end = (cur_lyr not in pause_lyrics) and (next_gap >= phrase_gap_ticks or next_is_pause)

        bpm = get_bpm_at_tick(project, part_pos + pos)
        ph = phonetics[i]
        off0 = get_phoneme_offset(n, 0)
        off1 = get_phoneme_offset(n, 1)
        ov0 = get_phoneme_override(n, 0)
        ov1 = get_phoneme_override(n, 1)

        if off0 is not None:
            tuned_offsets.append(off0)
        grp = ph["group"]
        group_counts[grp] = group_counts.get(grp, 0) + 1

        exprs = {}
        for ex in n.get("phoneme_expressions") or []:
            if ex.get("index", 0) == 0 and ex.get("abbr"):
                exprs[ex["abbr"]] = ex.get("value")

        analyzed_notes.append({
            "idx": i,
            "position": pos,
            "duration": dur,
            "tone": tone,
            "lyric": n.get("lyric", ""),
            "gap": gap,
            "next_gap": next_gap,
            "is_phrase_start": is_phrase_start,
            "is_phrase_end": is_phrase_end,
            "phrase_id": phrase_id,
            "bpm": bpm,
            "lang": ph["lang"],
            "reading": ph["reading"],
            "initial": ph["initial"],
            "final": ph["final"],
            "group": grp,
            "has_consonant": ph["has_consonant"],
            "offset0": off0,
            "offset0_ms": round(ticks_to_ms(off0, bpm), 1) if off0 is not None else None,
            "offset1": off1,
            "offset1_ms": round(ticks_to_ms(off1, bpm), 1) if off1 is not None else None,
            "phoneme0": ov0.get("phoneme") if ov0 else None,
            "phoneme1": ov1.get("phoneme") if ov1 else None,
            "expressions": exprs,
        })

    stats = {
        "total": len(notes),
        "tuned": len(tuned_offsets),
        "untuned": len(notes) - len(tuned_offsets),
        "consonant_notes": sum(1 for a in analyzed_notes if a["has_consonant"]),
        "phrase_count": phrase_id + 1 if notes else 0,
        "group_counts": group_counts,
        "offset_median": round(statistics.median(tuned_offsets), 1) if tuned_offsets else 0,
        "offset_min": min(tuned_offsets) if tuned_offsets else 0,
        "offset_max": max(tuned_offsets) if tuned_offsets else 0,
    }

    return {
        "part_idx": part_idx,
        "name": vp.get("name") or f"Part {part_idx + 1}",
        "singer": tr.get("singer") or "(未指定歌手)",
        "phonemizer": tr.get("phonemizer") or "",
        "lang": lang,
        "bpm": get_primary_bpm(project),
        "groups": get_groups_for_lang(lang),
        "stats": stats,
        "notes": analyzed_notes,
    }


# =============================================================================
# Core Engine 1: Consonant Offset Batch Engine + Learn from Manual Edits
# =============================================================================
def compute_consonant_changes(
    project: Dict[str, Any],
    part_idx: int,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute dry-run consonant offset changes without mutating project.
    params:
      - lang: 'auto' | 'zh' | 'ja'
      - mode: 'set' | 'delta' | 'reset'
      - scope: 'untuned_only' | 'all' | 'tuned_only' | 'selected'
      - selected_indices: list[int] (when scope == 'selected')
      - unit: 'ticks' | 'ms'
      - use_groups: bool
      - global_offset: float (ticks or ms)
      - group_offsets: dict[group_id, float]
      - enabled_groups: list[group_id]
      - include_vowel: bool (default False)
      - phrase_gap_ticks: int (default 120)
      - phrase_start_mode: 'same' | 'custom' | 'skip'
      - phrase_start_offset: float
      - scale_short_notes: bool
      - short_note_threshold: int (ticks, default 240)
      - clamp_to_prev_note: bool (prevent colliding across previous note)
      - clamp_min: int (default -480)
      - clamp_max: int (default 960)
      - target_index: int (0 = consonant/initial, 1 = vowel/final)
    """
    lang = params.get("lang", "auto")
    phrase_gap = int(params.get("phrase_gap_ticks", 120))
    analysis = analyze_voice_part(project, part_idx, lang=lang, phrase_gap_ticks=phrase_gap)
    notes = analysis["notes"]

    mode = params.get("mode", "set")
    scope = params.get("scope", "untuned_only")
    selected_set = set(int(i) for i in (params.get("selected_indices") or []))
    unit = params.get("unit", "ticks")
    use_groups = bool(params.get("use_groups", True))
    global_val = float(params.get("global_offset", -40))
    group_offsets = params.get("group_offsets") or {}
    enabled_groups = set(params.get("enabled_groups") or [])
    include_vowel = bool(params.get("include_vowel", False))
    phrase_start_mode = params.get("phrase_start_mode", "same")
    phrase_start_val = float(params.get("phrase_start_offset", 0))
    scale_short = bool(params.get("scale_short_notes", True))
    short_thresh = max(60, int(params.get("short_note_threshold", 240)))
    clamp_prev = bool(params.get("clamp_to_prev_note", True))
    clamp_min = int(params.get("clamp_min", -600))
    clamp_max = int(params.get("clamp_max", 960))
    target_idx = int(params.get("target_index", 0))

    changes = []
    skipped_counts = {
        "special": 0,
        "vowel": 0,
        "scope_protected": 0,
        "group_disabled": 0,
        "phrase_start_skipped": 0,
        "unchanged": 0,
    }

    for n in notes:
        idx = n["idx"]
        grp = n["group"]
        cur_off = n["offset0"] if target_idx == 0 else n["offset1"]

        # Scope check
        if scope == "selected" and idx not in selected_set:
            continue
        if scope == "untuned_only" and cur_off is not None and mode != "reset":
            skipped_counts["scope_protected"] += 1
            continue
        if scope == "tuned_only" and cur_off is None:
            skipped_counts["scope_protected"] += 1
            continue

        # Reset mode clears offsets in scope
        if mode == "reset":
            if cur_off is not None:
                changes.append({
                    "idx": idx,
                    "lyric": n["lyric"],
                    "reading": n["reading"],
                    "initial": n["initial"],
                    "group": grp,
                    "is_phrase_start": n["is_phrase_start"],
                    "bpm": n["bpm"],
                    "old_offset": cur_off,
                    "new_offset": None,
                    "old_ms": round(ticks_to_ms(cur_off, n["bpm"]), 1),
                    "new_ms": None,
                    "reason": "重置偏移",
                })
            else:
                skipped_counts["unchanged"] += 1
            continue

        # Skip special/slur/breath notes
        if grp == "special":
            skipped_counts["special"] += 1
            continue
        if grp == "vowel" and not include_vowel:
            skipped_counts["vowel"] += 1
            continue
        if enabled_groups and grp not in enabled_groups:
            skipped_counts["group_disabled"] += 1
            continue

        # Phrase start handling
        if n["is_phrase_start"] and phrase_start_mode == "skip":
            skipped_counts["phrase_start_skipped"] += 1
            continue

        if n["is_phrase_start"] and phrase_start_mode == "custom":
            raw_val = phrase_start_val
            reason = "句首自定义"
        elif use_groups:
            raw_val = float(group_offsets.get(grp, global_val))
            reason = f"分组:{grp}"
        else:
            raw_val = global_val
            reason = "全局统一"

        # Convert ms -> ticks at note's local BPM
        val_ticks = ms_to_ticks(raw_val, n["bpm"]) if unit == "ms" else int(round(raw_val))

        # Adaptive scaling for short notes (e.g., fast 16th notes)
        if scale_short and n["duration"] < short_thresh and not (n["is_phrase_start"] and phrase_start_mode == "custom"):
            ratio = max(0.35, n["duration"] / float(short_thresh))
            val_ticks = int(round(val_ticks * ratio))
            reason += f" (短音×{ratio:.2f})"

        if mode == "delta":
            new_off = (cur_off or 0) + val_ticks
        else:
            new_off = val_ticks

        # Clamp to safe bounds & prevent stepping deeply over short preceding note
        if clamp_prev and not n["is_phrase_start"] and idx > 0:
            prev_dur = notes[idx - 1]["duration"]
            # Avoid negative offset exceeding 65% of previous note duration + gap
            max_left = -max(30, int((prev_dur * 0.65) + max(0, n["gap"])))
            if new_off < max_left:
                new_off = max_left
                reason += " (防撞车限幅)"
            # Avoid positive offset exceeding 80% of current note duration
            max_right = max(30, int(n["duration"] * 0.85))
            if new_off > max_right:
                new_off = max_right
                reason += " (时长限幅)"

        new_off = max(clamp_min, min(clamp_max, int(new_off)))
        if new_off == 0:
            new_off_val: Optional[int] = None
        else:
            new_off_val = new_off

        if new_off_val == cur_off:
            skipped_counts["unchanged"] += 1
            continue

        changes.append({
            "idx": idx,
            "lyric": n["lyric"],
            "reading": n["reading"],
            "initial": n["initial"],
            "group": grp,
            "is_phrase_start": n["is_phrase_start"],
            "bpm": n["bpm"],
            "old_offset": cur_off,
            "new_offset": new_off_val,
            "old_ms": round(ticks_to_ms(cur_off, n["bpm"]), 1) if cur_off is not None else None,
            "new_ms": round(ticks_to_ms(new_off_val, n["bpm"]), 1) if new_off_val is not None else None,
            "reason": reason,
        })

    return {
        "part_idx": part_idx,
        "lang": analysis["lang"],
        "target_index": target_idx,
        "changed_count": len(changes),
        "skipped": skipped_counts,
        "changes": changes,
    }


def apply_consonant_changes(project: Dict[str, Any], part_idx: int, params: Dict[str, Any]) -> Dict[str, Any]:
    preview = compute_consonant_changes(project, part_idx, params)
    notes = project["voice_parts"][part_idx]["notes"]
    target_idx = preview["target_index"]
    for ch in preview["changes"]:
        set_phoneme_offset(notes[ch["idx"]], ch["new_offset"], index=target_idx)
    return preview


def learn_from_manual_edits(
    project: Dict[str, Any],
    part_idx: int,
    lang: str = "auto",
    phrase_gap_ticks: int = 120,
) -> Dict[str, Any]:
    """
    Analyze already manually-tuned notes in a voice part to extract the user's
    consonant offset habits (separating phrase-start vs connected notes & groups).
    """
    analysis = analyze_voice_part(project, part_idx, lang=lang, phrase_gap_ticks=phrase_gap_ticks)
    notes = analysis["notes"]
    groups = analysis["groups"]

    connected_all: List[int] = []
    phrase_start_all: List[int] = []
    by_group: Dict[str, List[int]] = {}

    for n in notes:
        if n["offset0"] is None or n["group"] == "special":
            continue
        if n["is_phrase_start"]:
            phrase_start_all.append(n["offset0"])
        else:
            connected_all.append(n["offset0"])
            by_group.setdefault(n["group"], []).append(n["offset0"])

    total_samples = len(connected_all) + len(phrase_start_all)
    if total_samples == 0:
        return {
            "ok": False,
            "message": "当前轨道还没有已手动调整过偏移的音符，无法提取规律。",
            "samples": 0,
        }

    base_median = int(round(statistics.median(connected_all))) if connected_all else int(round(statistics.median(phrase_start_all)))
    phrase_median = int(round(statistics.median(phrase_start_all))) if phrase_start_all else base_median

    learned_groups: Dict[str, int] = {}
    group_stats: List[Dict[str, Any]] = []
    for g in groups:
        gid = g["id"]
        vals = by_group.get(gid, [])
        if vals:
            med = int(round(statistics.median(vals)))
            learned_groups[gid] = med
            group_stats.append({
                "id": gid,
                "label": g["label"],
                "count": len(vals),
                "median": med,
                "min": min(vals),
                "max": max(vals),
            })
        else:
            learned_groups[gid] = 0 if gid == "vowel" else base_median
            group_stats.append({
                "id": gid,
                "label": g["label"],
                "count": 0,
                "median": learned_groups[gid],
                "min": None,
                "max": None,
            })

    # Detect whether phrase starts differ markedly from connected notes
    use_custom_phrase = bool(phrase_start_all) and abs(phrase_median - base_median) >= 40

    return {
        "ok": True,
        "lang": analysis["lang"],
        "samples": total_samples,
        "connected_samples": len(connected_all),
        "phrase_start_samples": len(phrase_start_all),
        "global_offset": base_median,
        "phrase_start_mode": "custom" if use_custom_phrase else "same",
        "phrase_start_offset": phrase_median,
        "group_offsets": learned_groups,
        "group_stats": group_stats,
        "include_vowel": len(by_group.get("vowel", [])) >= 3,
        "message": (
            f"已从 {total_samples} 个已手调音符中提取规律"
            f"（连音中位数 {base_median:+d} tick，句首中位数 {phrase_median:+d} tick）。"
        ),
    }


# =============================================================================
# Core Engine 2: OpenUtau Auxiliary Tuning Tools
# =============================================================================
def _make_note(position: int, duration: int, tone: int, lyric: str) -> Dict[str, Any]:
    return {
        "position": int(position),
        "duration": int(duration),
        "tone": int(tone),
        "lyric": lyric,
        "pitch": {
            "data": [
                {"x": -40, "y": 0, "shape": "io"},
                {"x": 40, "y": 0, "shape": "io"},
            ],
            "snap_first": True,
        },
        "vibrato": {
            "length": 0, "period": 175, "depth": 25,
            "in": 10, "out": 10, "shift": 0, "drift": 0, "vol_link": 0,
        },
        "tuning": 0,
        "phoneme_expressions": [],
        "phoneme_overrides": [],
    }


def tool_auto_breath(
    project: Dict[str, Any],
    part_idx: int,
    breath_lyric: str = "AP",
    min_gap_ticks: int = 240,
    breath_duration: int = 120,
    gap_before_note: int = 0,
    auto_duration: bool = True,
    suppress_ap_vol: int = 65,
    apply: bool = False,
) -> Dict[str, Any]:
    """Preview or insert smart breath notes (AP / br) before phrase starts.
    When auto_duration=True, scales AP length smoothly based on upcoming phrase length & BPM.
    When suppress_ap_vol < 100, attenuates AP volume & dyn to avoid harsh 'asthma' breaths.
    """
    vp = project["voice_parts"][part_idx]
    notes = vp["notes"]
    breath_lyric = (breath_lyric or "AP").strip()
    min_gap_ticks = max(60, int(min_gap_ticks))
    breath_duration = max(30, int(breath_duration))
    gap_before_note = max(0, int(gap_before_note))
    suppress_ap_vol = max(20, min(100, int(suppress_ap_vol)))

    breath_aliases = {"AP", "br", "BR", "bre", "Breath", "breath", "吸气", "换气"}
    insertions = []

    for i, n in enumerate(notes):
        lyr = (n.get("lyric") or "").strip()
        if lyr in breath_aliases or lyr in ("+", "-", "R", "SP"):
            continue
        pos = int(n.get("position", 0))
        if i == 0:
            gap = pos
            prev_is_breath = False
        else:
            prev = notes[i - 1]
            prev_end = int(prev.get("position", 0)) + int(prev.get("duration", 0))
            gap = pos - prev_end
            prev_is_breath = (prev.get("lyric") or "").strip() in breath_aliases

        if prev_is_breath:
            continue

        # Estimate upcoming phrase length to adapt AP duration naturally
        target_dur = breath_duration
        if auto_duration:
            phrase_ticks = int(n.get("duration", 0))
            j = i + 1
            while j < len(notes):
                g_next = int(notes[j].get("position", 0)) - (int(notes[j - 1].get("position", 0)) + int(notes[j - 1].get("duration", 0)))
                if g_next >= 120:
                    break
                phrase_ticks += int(notes[j].get("duration", 0))
                j += 1
            # Short quick phrase -> crisp short breath; long lyrical phrase -> fuller breath
            bpm = get_bpm_at_tick(project, int(vp.get("position", 0)) + pos)
            if phrase_ticks < 960:
                ms_target = 110.0
            elif phrase_ticks < 2400:
                ms_target = 165.0
            else:
                ms_target = 220.0
            target_dur = max(45, min(240, ms_to_ticks(ms_target, bpm)))

        needed = target_dur + gap_before_note
        if gap >= min_gap_ticks and pos >= needed:
            dur = min(target_dur, max(40, gap - gap_before_note - 15))
            b_pos = pos - gap_before_note - dur
            insertions.append({
                "before_idx": i,
                "before_lyric": lyr,
                "position": b_pos,
                "duration": dur,
                "tone": int(n.get("tone", 60)),
                "lyric": breath_lyric,
                "gap": gap,
            })

    if apply and insertions:
        new_notes = []
        for x in insertions:
            bn = _make_note(x["position"], x["duration"], x["tone"], x["lyric"])
            if suppress_ap_vol < 100:
                bn["phoneme_expressions"] = [{"index": 0, "abbr": "vol", "value": suppress_ap_vol}]
            new_notes.append(bn)
        notes.extend(new_notes)
        notes.sort(key=lambda x: (int(x.get("position", 0)), int(x.get("duration", 0))))

        # Also gently dip dyn on AP spans when suppress_ap_vol < 100
        if suppress_ap_vol < 100:
            curves = vp.setdefault("curves", [])
            dyn_c = next((c for c in curves if c.get("abbr") == "dyn"), None)
            if dyn_c is None:
                dyn_c = {"xs": [], "ys": [], "abbr": "dyn"}
                curves.append(dyn_c)
            dip = int(round((suppress_ap_vol - 100) * 1.4))  # e.g. vol=65 -> dyn=-49
            for x in insertions:
                s = x["position"]
                e = s + x["duration"]
                mid = s + x["duration"] // 2
                _upsert_curve_span(dyn_c, max(0, s - 10), e + 10, [
                    (max(0, s - 10), 0),
                    (s + 10, dip),
                    (mid, int(dip * 0.7)),
                    (e, int(dip * 0.4)),
                    (e + 10, 0),
                ])

    return {
        "applied": apply,
        "count": len(insertions),
        "auto_duration": auto_duration,
        "suppress_ap_vol": suppress_ap_vol,
        "insertions": insertions[:200],
    }


# =============================================================================
# OpenUtau Curve Defaults & Bounds (verified against OpenUtau DiffSingerUtils.cs)
# CRITICAL: `voic` & `velc` default to 100 (NOT 0)! Writing 0 to `voic` drops
# harmonic voicing energy by -12 dB across the entire phrase!
# =============================================================================
CURVE_SPECS: Dict[str, Tuple[int, int, int]] = {
    # abbr: (min, max, default)
    "dyn": (-240, 120, 0),
    "brec": (-100, 100, 0),
    "voic": (0, 100, 100),
    "genc": (-100, 100, 0),
    "tenc": (-100, 100, 0),
    "ene": (-100, 100, 0),
    "velc": (0, 200, 100),
    "pitd": (-1200, 1200, 0),
    "pexp": (0, 100, 100),
}


def get_curve_spec(project: Dict[str, Any], abbr: str) -> Tuple[int, int, int]:
    ex = (project.get("expressions") or {}).get(abbr)
    if isinstance(ex, dict) and ex.get("default_value") is not None:
        return (
            int(ex.get("min", CURVE_SPECS.get(abbr, (-100, 100, 0))[0])),
            int(ex.get("max", CURVE_SPECS.get(abbr, (-100, 100, 0))[1])),
            int(ex.get("default_value", CURVE_SPECS.get(abbr, (-100, 100, 0))[2])),
        )
    return CURVE_SPECS.get(abbr, (-100, 100, 0))


# =============================================================================
# V2 Engine Additions: Style/Energy Macro Brush, Groove, Curve Post, Tail Vibrato
# =============================================================================
# All deltas below are RELATIVE to each curve's OpenUtau default_value
# (e.g. voic default=100, so delta=-32 writes voic=68; dyn default=0, delta=+38 writes +38).
STYLE_RECIPES: Dict[str, Dict[str, Any]] = {
    "chorus_power": {
        "name": "副歌爆发 (响度与底气↑)",
        "desc": "保持满实声 (VOIC=100)、略收气声更集中，并提升动态 +3.8 dB 增强副歌冲击力",
        "deltas": {"voic": 0, "brec": -12, "dyn": 38, "ene": 35, "tenc": 25},
        "tail_only": False,
    },
    "solid_belt": {
        "name": "扎实强混 (类张力↑)",
        "desc": "满实声 + 压低气声 (-28)，声带闭合更紧实、高音靠前不发飘，动态微抬",
        "deltas": {"voic": 0, "brec": -28, "dyn": 22, "tenc": 38},
        "tail_only": False,
    },
    "whisper_falsetto": {
        "name": "假声气唱 (温柔空气感)",
        "desc": "适度柔化实声 (VOIC≈68)、抬高气声 (+36) 并放松张力 (TENC -26)，保持清晰不发闷",
        "deltas": {"voic": -32, "brec": 36, "dyn": -15, "genc": -8, "tenc": -26},
        "tail_only": False,
    },
    "verse_intimate": {
        "name": "主歌叙事 (松弛轻唱)",
        "desc": "轻柔放松实声、动态与张力 (TENC -14)，微补气息感，与副歌自然拉开层次",
        "deltas": {"voic": -14, "brec": 16, "dyn": -14, "ene": -15, "tenc": -14},
        "tail_only": False,
    },
    "phrase_tail_release": {
        "name": "句尾泄气收声",
        "desc": "句尾长音后半段平滑降实声 (100→62) + 抬气声 (0→+36) + 放松张力 (-24) + 末段柔和渐弱",
        "deltas": {"voic": -38, "brec": 36, "dyn": -75, "tenc": -24},
        "tail_only": True,
    },
}


def tool_style_brush(
    project: Dict[str, Any],
    part_idx: int,
    recipe_id: str,
    vb_caps: Dict[str, bool],
    intensity: float = 1.0,
    scope: str = "selected",
    selected_indices: Optional[List[int]] = None,
    phrase_gap_ticks: int = 120,
    apply: bool = False,
) -> Dict[str, Any]:
    """Apply a multi-curve vocal style / energy recipe respecting each curve's true default_value."""
    if recipe_id not in STYLE_RECIPES:
        raise ValueError(f"未知的唱腔配方: {recipe_id}")
    recipe = STYLE_RECIPES[recipe_id]
    vp = project["voice_parts"][part_idx]
    notes = vp.get("notes") or []
    sel = set(int(i) for i in (selected_indices or []))
    intensity = max(0.2, min(1.8, float(intensity)))

    # Filter curves by voicebank capabilities & compute absolute target values around default
    active_targets: Dict[str, Tuple[int, int]] = {}  # abbr -> (default_val, target_val)
    display_deltas: Dict[str, int] = {}
    for abbr, base_delta in recipe["deltas"].items():
        if abbr == "dyn" or vb_caps.get(abbr, False):
            c_min, c_max, c_def = get_curve_spec(project, abbr)
            scaled_delta = int(round(base_delta * intensity))
            target_val = max(c_min, min(c_max, c_def + scaled_delta))
            active_targets[abbr] = (c_def, target_val)
            display_deltas[abbr] = target_val if c_def != 0 else scaled_delta

    # Determine spans
    spans: List[Tuple[int, int]] = []
    if recipe.get("tail_only"):
        for i, n in enumerate(notes):
            if scope == "selected" and sel and i not in sel:
                continue
            pos = int(n["position"])
            dur = int(n["duration"])
            next_gap = int(notes[i + 1]["position"]) - (pos + dur) if i + 1 < len(notes) else 99999
            if (next_gap >= phrase_gap_ticks and dur >= 300) or (scope == "selected" and i in sel and dur >= 240):
                fade_s = pos + int(dur * 0.45)
                spans.append((fade_s, pos + dur))
    else:
        picked = [n for i, n in enumerate(notes) if scope != "selected" or i in sel]
        for n in picked:
            s = int(n["position"])
            e = s + int(n["duration"])
            if spans and s - spans[-1][1] <= 180:
                spans[-1] = (spans[-1][0], max(spans[-1][1], e))
            else:
                spans.append((s, e))

    if apply and spans and active_targets:
        curves = vp.setdefault("curves", [])

        def get_c(abbr: str) -> Dict[str, Any]:
            for c in curves:
                if c.get("abbr") == abbr:
                    return c
            c = {"xs": [], "ys": [], "abbr": abbr}
            curves.append(c)
            return c

        for abbr, (c_def, target_val) in active_targets.items():
            c = get_c(abbr)
            for s, e in spans:
                span_len = max(30, e - s)
                if recipe.get("tail_only"):
                    steps = 6
                    pts = []
                    for k in range(steps + 1):
                        frac = k / steps
                        ease = 0.5 * (1.0 - math.cos(math.pi * frac))
                        x = int(round(s + span_len * frac))
                        y = int(round(c_def + (target_val - c_def) * ease))
                        pts.append((x, y))
                    pts.append((e + 15, c_def))
                    _upsert_curve_span(c, s, e + 15, pts)
                else:
                    ramp = min(120, span_len // 4)
                    pts = [
                        (max(0, s - 15), c_def),
                        (s + ramp, target_val),
                        (max(s + ramp, e - ramp), target_val),
                        (e + 15, c_def),
                    ]
                    _upsert_curve_span(c, max(0, s - 15), e + 15, pts)

    return {
        "applied": apply,
        "recipe_id": recipe_id,
        "recipe_name": recipe["name"],
        "spans": len(spans),
        "curves": display_deltas,
    }


def tool_curve_postprocess(
    project: Dict[str, Any],
    part_idx: int,
    abbr: str,
    action: str,
    scale_factor: float = 0.75,
    smooth_passes: int = 2,
    scope: str = "all",
    selected_indices: Optional[List[int]] = None,
    apply: bool = False,
) -> Dict[str, Any]:
    """Scale (around curve default_value!), smooth, or clear an existing expression curve."""
    vp = project["voice_parts"][part_idx]
    curves = vp.get("curves") or []
    curve = next((c for c in curves if c.get("abbr") == abbr), None)
    if curve is None or not curve.get("xs"):
        return {"applied": apply, "abbr": abbr, "action": action, "affected_points": 0}

    c_min, c_max, c_def = get_curve_spec(project, abbr)
    xs = list(curve.get("xs") or [])
    ys = list(curve.get("ys") or [])
    notes = vp.get("notes") or []
    sel = set(int(i) for i in (selected_indices or []))

    ranges: List[Tuple[int, int]] = []
    if scope == "selected" and sel:
        for i in sorted(sel):
            if 0 <= i < len(notes):
                s = int(notes[i]["position"])
                ranges.append((s - 30, s + int(notes[i]["duration"]) + 30))

    def in_scope(x: int) -> bool:
        if scope != "selected" or not ranges:
            return True
        return any(a <= x <= b for a, b in ranges)

    affected = sum(1 for x in xs if in_scope(x))
    if apply and affected > 0:
        if action == "clear":
            kept = [(x, y) for x, y in zip(xs, ys) if not in_scope(x)]
            curve["xs"] = [p[0] for p in kept]
            curve["ys"] = [p[1] for p in kept]
        elif action == "scale":
            f = max(0.0, min(2.0, float(scale_factor)))
            new_ys = [
                max(c_min, min(c_max, int(round(c_def + (y - c_def) * f)))) if in_scope(x) else y
                for x, y in zip(xs, ys)
            ]
            curve["ys"] = new_ys
        elif action == "smooth":
            passes = max(1, min(6, int(smooth_passes)))
            cur_y = [float(y) for y in ys]
            for _ in range(passes):
                nxt = list(cur_y)
                for k in range(1, len(cur_y) - 1):
                    if in_scope(xs[k]) and (xs[k + 1] - xs[k - 1] <= 240):
                        nxt[k] = 0.25 * cur_y[k - 1] + 0.5 * cur_y[k] + 0.25 * cur_y[k + 1]
                cur_y = nxt
            curve["ys"] = [max(c_min, min(c_max, int(round(y)))) for y in cur_y]

    return {"applied": apply, "abbr": abbr, "action": action, "affected_points": affected}


def tool_groove_dynamics(
    project: Dict[str, Any],
    part_idx: int,
    vb_caps: Dict[str, bool],
    amount: int = 22,
    include_voic: bool = True,
    apply: bool = False,
) -> Dict[str, Any]:
    """Generate natural strong/weak beat groove dynamics on dyn (+ subtle voic anchored at 100)."""
    vp = project["voice_parts"][part_idx]
    notes = vp.get("notes") or []
    ts = (project.get("time_signatures") or [{"beat_per_bar": 4}])[0]
    bpb = max(2, int(ts.get("beat_per_bar", 4)))
    bar_ticks = bpb * TICKS_PER_BEAT
    amount = max(5, min(50, int(amount)))

    targets = 0
    dyn_spans: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    voic_spans: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    tenc_spans: List[Tuple[int, int, List[Tuple[int, int]]]] = []

    for n in notes:
        lyr = (n.get("lyric") or "").strip()
        if lyr in SPECIAL_LYRICS or lyr.startswith("+"):
            continue
        pos = int(n["position"])
        dur = int(n["duration"])
        if dur < 90:
            continue
        in_bar = pos % bar_ticks
        beat_pos = in_bar / float(TICKS_PER_BEAT)
        dist_beat = abs(beat_pos - round(beat_pos))
        beat_idx = int(round(beat_pos)) % bpb

        if dist_beat > 0.18:
            mult = 0.5
        elif beat_idx == 0:
            mult = 1.0
        elif bpb == 4 and beat_idx == 2:
            mult = 0.5
        else:
            mult = -0.45

        d_val = int(round(amount * mult))
        # voic default is 100! Keep strong beats at 100, gently soften weak beats to ~90-95
        v_val = 100 if mult >= 0 else max(80, int(round(100 + amount * 0.4 * mult)))
        # tenc default is 0 (-100..100). Add subtle bite on strong beats, slight relaxation on weak beats
        t_val = max(-15, min(26, int(round(amount * 0.55 * mult))))
        mid = pos + min(dur // 2, 160)
        dyn_spans.append((pos, pos + dur, [(pos, int(d_val * 0.4)), (mid, d_val), (pos + dur, 0)]))
        voic_spans.append((pos, pos + dur, [(pos, 100), (mid, v_val), (pos + dur, 100)]))
        tenc_spans.append((pos, pos + dur, [(pos, int(t_val * 0.35)), (mid, t_val), (pos + dur, 0)]))
        targets += 1

    curves_written = ["dyn"]
    if include_voic and vb_caps.get("voic", False):
        curves_written.append("voic")
    if vb_caps.get("tenc", False):
        curves_written.append("tenc")

    if apply and targets > 0:
        curves = vp.setdefault("curves", [])

        def get_c(abbr: str) -> Dict[str, Any]:
            for c in curves:
                if c.get("abbr") == abbr:
                    return c
            c = {"xs": [], "ys": [], "abbr": abbr}
            curves.append(c)
            return c

        dc = get_c("dyn")
        for s, e, pts in dyn_spans:
            _upsert_curve_span(dc, s, e, pts)
        if include_voic and vb_caps.get("voic", False):
            vc = get_c("voic")
            for s, e, pts in voic_spans:
                _upsert_curve_span(vc, s, e, pts)
        if vb_caps.get("tenc", False):
            tc = get_c("tenc")
            for s, e, pts in tenc_spans:
                _upsert_curve_span(tc, s, e, pts)

    return {"applied": apply, "count": targets, "amount": amount, "curves_written": curves_written}


# =============================================================================
# Standard UTAU .ust (v1.20) Exporter
# =============================================================================
def export_part_to_ust(project: Dict[str, Any], part_idx: int) -> str:
    """Export a single OpenUtau voice part to a standard UTF-8 UTAU .ust (v1.20) file."""
    voice_parts = project.get("voice_parts") or []
    if not (0 <= part_idx < len(voice_parts)):
        raise ValueError(f"轨道片段索引越界: {part_idx}")
    vp = voice_parts[part_idx]
    notes = sorted(vp.get("notes") or [], key=lambda x: int(x.get("position", 0)))
    part_pos = int(vp.get("position", 0))
    init_bpm = get_bpm_at_tick(project, part_pos)
    proj_name = vp.get("name") or project.get("name") or "Exported"

    lines: List[str] = [
        "[#VERSION]",
        "UST Version1.20",
        "[#SETTING]",
        f"Tempo={init_bpm:.2f}",
        "Tracks=1",
        f"ProjectName={proj_name}",
        "Mode2=True",
        "Charset=UTF-8",
    ]

    entry_no = 0
    cursor = 0
    last_bpm = init_bpm

    def emit_rest(length: int) -> None:
        nonlocal entry_no
        if length <= 0:
            return
        lines.append(f"[#{entry_no:04d}]")
        lines.append(f"Length={int(length)}")
        lines.append("Lyric=R")
        lines.append("NoteNum=60")
        entry_no += 1

    for n in notes:
        pos = int(n.get("position", 0))
        dur = max(1, int(n.get("duration", 120)))
        tone = int(n.get("tone", 60))
        lyric = str(n.get("lyric") or "a")

        if pos > cursor:
            emit_rest(pos - cursor)
        elif pos < cursor:
            # Clamp overlap cleanly for classic .ust sequential timeline
            pos = cursor

        cur_bpm = get_bpm_at_tick(project, part_pos + pos)
        lines.append(f"[#{entry_no:04d}]")
        lines.append(f"Length={dur}")
        lines.append(f"Lyric={lyric}")
        lines.append(f"NoteNum={tone}")

        if abs(cur_bpm - last_bpm) > 0.01:
            lines.append(f"Tempo={cur_bpm:.2f}")
            last_bpm = cur_bpm

        # Map per-note expressions (vol -> Intensity, vel -> Velocity, bre/gen -> Flags)
        exprs = {e.get("abbr"): e.get("value") for e in (n.get("phoneme_expressions") or []) if e.get("index", 0) == 0}
        intensity = int(round(exprs["vol"])) if exprs.get("vol") is not None else 100
        lines.append(f"Intensity={intensity}")
        lines.append("Modulation=0")
        if exprs.get("vel") is not None:
            lines.append(f"Velocity={int(round(exprs['vel']))}")

        flags_parts = []
        if exprs.get("bre") is not None:
            flags_parts.append(f"B{int(round(exprs['bre']))}")
        if exprs.get("gen") is not None:
            flags_parts.append(f"g{int(round(exprs['gen']))}")
        if flags_parts:
            lines.append("Flags=" + "".join(flags_parts))

        # Mode2 Pitch Points (PBS / PBW / PBY / PBM)
        p_data = (n.get("pitch") or {}).get("data") or []
        if len(p_data) >= 2:
            first_x = float(p_data[0].get("x", -40))
            first_y = float(p_data[0].get("y", 0))
            lines.append(f"PBS={first_x:g};{first_y:g}")
            pbw = []
            pby = []
            pbm = []
            for k in range(1, len(p_data)):
                dx = max(0.0, float(p_data[k].get("x", 0)) - float(p_data[k - 1].get("x", 0)))
                pbw.append(f"{dx:g}")
                if k < len(p_data) - 1:
                    pby.append(f"{float(p_data[k].get('y', 0)):g}")
                sh = str(p_data[k - 1].get("shape") or "io")
                pbm.append("" if sh == "io" else ("s" if sh == "l" else ("r" if sh == "o" else ("j" if sh == "i" else ""))))
            lines.append("PBW=" + ",".join(pbw))
            if pby:
                lines.append("PBY=" + ",".join(pby))
            if any(pbm):
                lines.append("PBM=" + ",".join(pbm))

        # Vibrato (VBR=length,period,depth,in,out,phase,pitch,0)
        vib = n.get("vibrato") or {}
        if float(vib.get("length", 0)) > 0:
            lines.append(
                f"VBR={float(vib.get('length', 0)):g},{float(vib.get('period', 175)):g},"
                f"{float(vib.get('depth', 25)):g},{float(vib.get('in', 10)):g},"
                f"{float(vib.get('out', 10)):g},{float(vib.get('shift', 0)):g},"
                f"{float(vib.get('drift', 0)):g},0"
            )

        entry_no += 1
        cursor = pos + dur

    lines.append("[#TRACKEND]")
    return "\r\n".join(lines) + "\r\n"


# =============================================================================
# Standard UTAU .ust (v1.20) Importer
# =============================================================================
def _decode_ust_bytes(raw: bytes) -> str:
    """Decode .ust bytes respecting Charset header, UTF-8, Shift-JIS, or GBK."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    head = raw[:1024].decode("ascii", errors="ignore")
    m = re.search(r"(?im)^Charset\s*=\s*([^\r\n]+)", head)
    if m:
        cs = m.group(1).strip().lower()
        enc_map = {
            "utf-8": "utf-8",
            "utf8": "utf-8",
            "shift_jis": "cp932",
            "shift-jis": "cp932",
            "sjis": "cp932",
            "cp932": "cp932",
            "gbk": "gb18030",
            "gb2312": "gb18030",
            "gb18030": "gb18030",
        }
        enc = enc_map.get(cs)
        if enc:
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                return raw.decode(enc, errors="replace")
    for enc in ("utf-8", "cp932", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_ust_pitch(kv: Dict[str, str]) -> Dict[str, Any]:
    pbs = kv.get("PBS")
    if not pbs:
        return {
            "data": [{"x": -40, "y": 0, "shape": "io"}, {"x": 40, "y": 0, "shape": "io"}],
            "snap_first": True,
        }
    parts = pbs.split(";")
    try:
        cur_x = float(parts[0]) if parts[0] else -40.0
        cur_y = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
    except ValueError:
        cur_x, cur_y = -40.0, 0.0

    pbw = [x.strip() for x in kv.get("PBW", "").split(",")] if kv.get("PBW") else []
    pby = [x.strip() for x in kv.get("PBY", "").split(",")] if kv.get("PBY") else []
    pbm = [x.strip() for x in kv.get("PBM", "").split(",")] if kv.get("PBM") else []

    shape_map = {"": "io", "s": "l", "r": "o", "j": "i"}
    data: List[Dict[str, Any]] = [{"x": round(cur_x, 2), "y": round(cur_y, 2), "shape": shape_map.get(pbm[0] if pbm else "", "io")}]
    for i, w_str in enumerate(pbw):
        try:
            dx = float(w_str) if w_str else 0.0
        except ValueError:
            dx = 0.0
        cur_x += dx
        if i < len(pbw) - 1:
            try:
                y = float(pby[i]) if i < len(pby) and pby[i] else 0.0
            except ValueError:
                y = 0.0
        else:
            y = 0.0
        sh = shape_map.get(pbm[i + 1] if i + 1 < len(pbm) else "", "io")
        data.append({"x": round(cur_x, 2), "y": round(y, 2), "shape": sh})

    if len(data) < 2:
        data.append({"x": round(cur_x + 40.0, 2), "y": 0, "shape": "io"})
    return {"data": data, "snap_first": True}


def load_ust_text(text: str, project_name: str = "Imported UST") -> Dict[str, Any]:
    """Parse a standard UTAU .ust text into an OpenUtau-compatible .ustx dict."""
    sections: List[tuple[str, Dict[str, str]]] = []
    cur_name: Optional[str] = None
    cur_kv: Dict[str, str] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[#") and line.endswith("]"):
            if cur_name is not None:
                sections.append((cur_name, cur_kv))
            cur_name = line[2:-1].strip()
            cur_kv = {}
        elif "=" in line and cur_name is not None:
            k, v = line.split("=", 1)
            cur_kv[k.strip()] = v.strip()

    if cur_name is not None:
        sections.append((cur_name, cur_kv))

    init_bpm = 120.0
    proj_name = project_name
    for sec_name, kv in sections:
        if sec_name.upper() == "SETTING":
            if kv.get("Tempo"):
                try:
                    init_bpm = float(kv["Tempo"].replace(",", "."))
                except ValueError:
                    pass
            if kv.get("ProjectName"):
                proj_name = kv["ProjectName"]

    tempos: List[Dict[str, Any]] = [{"position": 0, "bpm": init_bpm}]
    last_bpm = init_bpm
    notes: List[Dict[str, Any]] = []
    cursor = 0

    for sec_name, kv in sections:
        if not sec_name.isdigit():
            continue
        try:
            length = max(1, int(round(float(kv.get("Length", "480")))))
        except ValueError:
            length = 480
        lyric = kv.get("Lyric", "R").strip()

        if kv.get("Tempo"):
            try:
                t_bpm = float(kv["Tempo"].replace(",", "."))
                if abs(t_bpm - last_bpm) > 0.01:
                    tempos.append({"position": cursor, "bpm": t_bpm})
                    last_bpm = t_bpm
            except ValueError:
                pass

        if lyric in ("", "R", "r"):
            cursor += length
            continue

        try:
            tone = int(kv.get("NoteNum", "60"))
        except ValueError:
            tone = 60

        vib = {"length": 0, "period": 175, "depth": 25, "in": 10, "out": 10, "shift": 0, "drift": 0}
        if kv.get("VBR"):
            vp = kv["VBR"].split(",")
            keys = ("length", "period", "depth", "in", "out", "shift", "drift")
            for k, v in zip(keys, vp):
                if v.strip():
                    try:
                        vib[k] = float(v.strip())
                    except ValueError:
                        pass

        exprs: List[Dict[str, Any]] = []
        if kv.get("Intensity"):
            try:
                iv = float(kv["Intensity"])
                if abs(iv - 100.0) > 0.01:
                    exprs.append({"index": 0, "abbr": "vol", "value": iv})
            except ValueError:
                pass
        if kv.get("Velocity"):
            try:
                vv = float(kv["Velocity"])
                if abs(vv - 100.0) > 0.01:
                    exprs.append({"index": 0, "abbr": "vel", "value": vv})
            except ValueError:
                pass
        flags = kv.get("Flags", "")
        if flags:
            mb = re.search(r"B(-?\d+)", flags)
            if mb:
                exprs.append({"index": 0, "abbr": "bre", "value": float(mb.group(1))})
            mg = re.search(r"g(-?\d+)", flags)
            if mg:
                exprs.append({"index": 0, "abbr": "gen", "value": float(mg.group(1))})

        note: Dict[str, Any] = {
            "position": cursor,
            "duration": length,
            "tone": tone,
            "lyric": lyric,
            "pitch": _parse_ust_pitch(kv),
            "vibrato": vib,
            "phoneme_expressions": exprs,
            "phoneme_overrides": [],
        }
        notes.append(note)
        cursor += length

    return {
        "name": proj_name,
        "comment": "Imported from .ust by OU-Tune Studio",
        "output_dir": "Vocal",
        "cache_dir": "UCache",
        "ustx_version": "0.10",
        "resolution": 480,
        "bpm": init_bpm,
        "beat_per_bar": 4,
        "beat_unit": 4,
        "expressions": {
            "dyn": {"name": "dynamics (curve)", "abbr": "dyn", "type": "Curve", "min": -240, "max": 120, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "pitd": {"name": "pitch deviation (curve)", "abbr": "pitd", "type": "Curve", "min": -1200, "max": 1200, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "clr": {"name": "voice color", "abbr": "clr", "type": "Options", "min": 0, "max": -1, "default_value": 0, "is_flag": False, "options": [], "skip_output_if_default": False},
            "eng": {"name": "resampler engine", "abbr": "eng", "type": "Options", "min": 0, "max": 1, "default_value": 0, "is_flag": False, "options": ["", "worldline"], "skip_output_if_default": False},
            "vel": {"name": "velocity", "abbr": "vel", "type": "Numerical", "min": 0, "max": 200, "default_value": 100, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "vol": {"name": "volume", "abbr": "vol", "type": "Numerical", "min": 0, "max": 200, "default_value": 100, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "atk": {"name": "attack", "abbr": "atk", "type": "Numerical", "min": 0, "max": 200, "default_value": 100, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "dec": {"name": "decay", "abbr": "dec", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "gen": {"name": "gender", "abbr": "gen", "type": "Numerical", "min": -100, "max": 100, "default_value": 0, "is_flag": True, "flag": "g", "skip_output_if_default": False},
            "genc": {"name": "gender (curve)", "abbr": "genc", "type": "Curve", "min": -100, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "bre": {"name": "breath", "abbr": "bre", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": True, "flag": "B", "skip_output_if_default": False},
            "brec": {"name": "breathiness (curve)", "abbr": "brec", "type": "Curve", "min": -100, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "lpf": {"name": "lowpass", "abbr": "lpf", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": True, "flag": "H", "skip_output_if_default": False},
            "norm": {"name": "normalize", "abbr": "norm", "type": "Numerical", "min": 0, "max": 100, "default_value": 86, "is_flag": True, "flag": "P", "skip_output_if_default": False},
            "mod": {"name": "modulation", "abbr": "mod", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "mod+": {"name": "modulation plus", "abbr": "mod+", "type": "Numerical", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "alt": {"name": "alternate", "abbr": "alt", "type": "Numerical", "min": 0, "max": 16, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "dir": {"name": "direct", "abbr": "dir", "type": "Options", "min": 0, "max": 1, "default_value": 0, "is_flag": False, "options": [False, True], "skip_output_if_default": False},
            "shft": {"name": "tone shift", "abbr": "shft", "type": "Numerical", "min": -36, "max": 36, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "shfc": {"name": "tone shift (curve)", "abbr": "shfc", "type": "Curve", "min": -1200, "max": 1200, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "tenc": {"name": "tension (curve)", "abbr": "tenc", "type": "Curve", "min": -100, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "voic": {"name": "voicing (curve)", "abbr": "voic", "type": "Curve", "min": 0, "max": 100, "default_value": 100, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "clry": {"name": "voice color y", "abbr": "clry", "type": "Options", "min": 0, "max": -1, "default_value": 0, "is_flag": False, "options": [], "skip_output_if_default": False},
            "xsy": {"name": "cross synthesis (curve)", "abbr": "xsy", "type": "Curve", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "grwc": {"name": "growl (curve)", "abbr": "grwc", "type": "Curve", "min": 0, "max": 100, "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "rpit": {"name": "rendered pitch (masked curve)", "abbr": "rpit", "type": "MaskedCurve", "min": 2400, "max": 10800, "default_value": 6000, "is_flag": False, "flag": "", "skip_output_if_default": False},
            "pito": {"name": "pitch override (masked curve)", "abbr": "pito", "type": "MaskedCurve", "min": 2400, "max": 10800, "default_value": 6000, "is_flag": False, "flag": "", "skip_output_if_default": False},
        },
        "exp_selectors": ["dyn", "pitd", "clr", "eng", "vel", "vol", "atk", "dec", "gen", "bre"],
        "exp_primary": 0,
        "exp_secondary": 1,
        "key": 0,
        "time_signatures": [{"bar_position": 0, "beat_per_bar": 4, "beat_unit": 4}],
        "tempos": tempos,
        "tracks": [
            {
                "track_name": proj_name,
                "track_color": "Blue",
                "mute": False,
                "solo": False,
                "volume": 0,
                "pan": 0,
                "track_expressions": [],
                "voice_color_names": [""],
            }
        ],
        "voice_parts": [
            {
                "duration": max(cursor, 1920),
                "name": proj_name,
                "comment": "",
                "track_no": 0,
                "position": 0,
                "notes": notes,
                "curves": [],
            }
        ],
        "wave_parts": [],
    }


def load_ust_file(path: str) -> Dict[str, Any]:
    raw = Path(path).read_bytes()
    text = _decode_ust_bytes(raw)
    return load_ust_text(text, project_name=Path(path).stem)


def tool_auto_vibrato(
    project: Dict[str, Any],
    part_idx: int,
    min_duration: int = 480,
    length_pct: float = 58.0,
    period_ms: float = 175.0,
    depth_cents: float = 24.0,
    fade_in_pct: float = 28.0,
    fade_out_pct: float = 15.0,
    only_if_empty: bool = True,
    scope: str = "all",
    selected_indices: Optional[List[int]] = None,
    apply: bool = False,
) -> Dict[str, Any]:
    """Add natural tail-onset vibrato to sustained notes (straight head, smooth tail fade-in)."""
    notes = project["voice_parts"][part_idx]["notes"]
    sel = set(int(i) for i in (selected_indices or []))
    min_duration = max(240, int(min_duration))
    targets = []

    for i, n in enumerate(notes):
        if scope == "selected" and i not in sel:
            continue
        lyr = (n.get("lyric") or "").strip()
        if lyr in ("AP", "SP", "R", "br", ""):
            continue
        dur = int(n.get("duration", 0))
        if dur < min_duration:
            continue
        vib = n.get("vibrato") or {}
        if only_if_empty and float(vib.get("length", 0)) > 0:
            continue

        # Scale depth gently with duration so very long notes feel rich without over-shaking
        dur_bonus = min(1.25, max(0.85, dur / 720.0))
        eff_depth = round(float(depth_cents) * dur_bonus, 1)
        eff_len = round(min(72.0, max(35.0, float(length_pct))), 1)
        targets.append({"idx": i, "lyric": lyr, "duration": dur, "length": eff_len, "depth": eff_depth})

        if apply:
            n["vibrato"] = {
                "length": eff_len,
                "period": round(float(period_ms), 1),
                "depth": eff_depth,
                "in": round(float(fade_in_pct), 1),
                "out": round(float(fade_out_pct), 1),
                "shift": 0,
                "drift": 0,
                "vol_link": 0,
            }

    return {"applied": apply, "count": len(targets), "targets": targets[:150]}


def tool_fix_overlap_legato(
    project: Dict[str, Any],
    part_idx: int,
    fix_overlap: bool = True,
    snap_micro_gap_ticks: int = 20,
    min_note_duration: int = 30,
    apply: bool = False,
) -> Dict[str, Any]:
    """Fix accidental note overlaps and snap tiny micro-gaps into seamless legato."""
    notes = project["voice_parts"][part_idx]["notes"]
    snap_micro_gap_ticks = max(0, int(snap_micro_gap_ticks))
    min_note_duration = max(15, int(min_note_duration))

    pause_lyrics = {"AP", "SP", "R", "r", "br", "BR", "sil", "pau", "bre", "Breath", "breath"}
    edits = []
    for i in range(len(notes) - 1):
        cur = notes[i]
        nxt = notes[i + 1]
        cur_pos = int(cur.get("position", 0))
        cur_dur = int(cur.get("duration", 0))
        nxt_pos = int(nxt.get("position", 0))
        gap = nxt_pos - (cur_pos + cur_dur)
        cur_is_pause = (cur.get("lyric") or "").strip() in pause_lyrics
        nxt_is_pause = (nxt.get("lyric") or "").strip() in pause_lyrics

        if fix_overlap and gap < 0:
            new_dur = max(min_note_duration, nxt_pos - cur_pos)
            if new_dur != cur_dur:
                edits.append({
                    "idx": i,
                    "lyric": cur.get("lyric", ""),
                    "type": "overlap",
                    "gap": gap,
                    "old_duration": cur_dur,
                    "new_duration": new_dur,
                })
                if apply:
                    cur["duration"] = new_dur
        elif snap_micro_gap_ticks > 0 and 0 < gap <= snap_micro_gap_ticks and not cur_is_pause and not nxt_is_pause:
            new_dur = nxt_pos - cur_pos
            edits.append({
                "idx": i,
                "lyric": cur.get("lyric", ""),
                "type": "legato",
                "gap": gap,
                "old_duration": cur_dur,
                "new_duration": new_dur,
            })
            if apply:
                cur["duration"] = new_dur

    return {
        "applied": apply,
        "count": len(edits),
        "overlap_count": sum(1 for e in edits if e["type"] == "overlap"),
        "legato_count": sum(1 for e in edits if e["type"] == "legato"),
        "edits": edits[:200],
    }


def _upsert_curve_span(curve: Dict[str, Any], x_start: int, x_end: int, new_pts: List[Tuple[int, int]]) -> None:
    """Replace curve points within [x_start, x_end] while preserving surrounding points."""
    xs = curve.get("xs") or []
    ys = curve.get("ys") or []
    kept = [(x, y) for x, y in zip(xs, ys) if x < x_start or x > x_end]
    merged = sorted(kept + new_pts, key=lambda p: p[0])
    # Deduplicate same x (keep last)
    dedup: List[Tuple[int, int]] = []
    for x, y in merged:
        if dedup and dedup[-1][0] == x:
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    curve["xs"] = [int(p[0]) for p in dedup]
    curve["ys"] = [int(p[1]) for p in dedup]


def tool_phrase_dynamics(
    project: Dict[str, Any],
    part_idx: int,
    phrase_gap_ticks: int = 120,
    min_end_duration: int = 360,
    dyn_drop: int = -85,
    brec_boost: int = 35,
    fade_ratio: float = 0.55,
    apply_dyn: bool = True,
    apply_brec: bool = False,
    apply: bool = False,
) -> Dict[str, Any]:
    """Shape phrase-ending long notes with natural dyn fade-out & optional brec airy release."""
    vp = project["voice_parts"][part_idx]
    notes = vp.get("notes") or []
    min_end_duration = max(120, int(min_end_duration))
    fade_ratio = max(0.15, min(0.95, float(fade_ratio)))
    dyn_drop = max(-240, min(120, int(dyn_drop)))
    brec_boost = max(-100, min(100, int(brec_boost)))

    targets = []
    for i, n in enumerate(notes):
        pos = int(n.get("position", 0))
        dur = int(n.get("duration", 0))
        next_gap = int(notes[i + 1]["position"]) - (pos + dur) if i + 1 < len(notes) else 99999
        if next_gap >= phrase_gap_ticks and dur >= min_end_duration:
            fade_start = pos + int(dur * (1.0 - fade_ratio))
            fade_end = pos + dur
            targets.append({
                "idx": i,
                "lyric": n.get("lyric", ""),
                "position": pos,
                "duration": dur,
                "fade_start": fade_start,
                "fade_end": fade_end,
            })

    if apply and targets:
        curves = vp.setdefault("curves", [])

        def get_or_create_curve(abbr: str) -> Dict[str, Any]:
            for c in curves:
                if c.get("abbr") == abbr:
                    return c
            c = {"xs": [], "ys": [], "abbr": abbr}
            curves.append(c)
            return c

        if apply_dyn:
            dyn_c = get_or_create_curve("dyn")
            for t in targets:
                s, e = t["fade_start"], t["fade_end"]
                steps = 6
                pts = []
                for k in range(steps + 1):
                    frac = k / steps
                    # Smooth ease-in curve (cosine)
                    ease = 0.5 * (1.0 - math.cos(math.pi * frac))
                    x = int(round(s + (e - s) * frac))
                    y = int(round(dyn_drop * ease))
                    pts.append((x, y))
                pts.append((e + 15, 0))
                _upsert_curve_span(dyn_c, s, e + 15, pts)

        if apply_brec:
            brec_c = get_or_create_curve("brec")
            for t in targets:
                s, e = t["fade_start"], t["fade_end"]
                steps = 5
                pts = []
                for k in range(steps + 1):
                    frac = k / steps
                    ease = 0.5 * (1.0 - math.cos(math.pi * frac))
                    x = int(round(s + (e - s) * frac))
                    y = int(round(brec_boost * ease))
                    pts.append((x, y))
                pts.append((e + 15, 0))
                _upsert_curve_span(brec_c, s, e + 15, pts)

    return {
        "applied": apply,
        "count": len(targets),
        "targets": targets[:200],
    }


def tool_batch_expression(
    project: Dict[str, Any],
    part_idx: int,
    abbr: str,
    value: Optional[float],
    scope: str = "all",
    selected_indices: Optional[List[int]] = None,
    apply: bool = False,
) -> Dict[str, Any]:
    """Batch set or clear a per-note phoneme expression (e.g. vel, vol, atk, dec, bre, gen)."""
    notes = project["voice_parts"][part_idx]["notes"]
    sel = set(int(i) for i in (selected_indices or []))
    abbr = abbr.strip()
    changed = 0

    for i, n in enumerate(notes):
        if scope == "selected" and i not in sel:
            continue
        exprs = n.get("phoneme_expressions")
        if exprs is None:
            exprs = []
            if apply:
                n["phoneme_expressions"] = exprs
        existing = next((e for e in exprs if e.get("index", 0) == 0 and e.get("abbr") == abbr), None)
        if value is None:
            if existing is not None:
                changed += 1
                if apply:
                    exprs.remove(existing)
        else:
            num_val = int(round(value)) if float(value).is_integer() else round(float(value), 2)
            if existing is None or existing.get("value") != num_val:
                changed += 1
                if apply:
                    if existing is not None:
                        existing["value"] = num_val
                    else:
                        exprs.append({"index": 0, "abbr": abbr, "value": num_val})

    return {"applied": apply, "abbr": abbr, "value": value, "count": changed}


def tool_convert_lyrics(
    project: Dict[str, Any],
    part_idx: int,
    action: str,
    scope: str = "all",
    selected_indices: Optional[List[int]] = None,
    apply: bool = False,
) -> Dict[str, Any]:
    """Batch convert or clean lyrics (JA hiragana/katakana/romaji, strip punctuation/spaces, slur normalize)."""
    notes = project["voice_parts"][part_idx]["notes"]
    sel = set(int(i) for i in (selected_indices or []))
    edits = []

    for i, n in enumerate(notes):
        if scope == "selected" and i not in sel:
            continue
        old = n.get("lyric", "")
        new = old
        if action in ("hiragana", "katakana", "romaji"):
            new = convert_ja_lyric(old, action)
        elif action == "clean_punct":
            # Strip punctuation & surrounding spaces while keeping + / - / valid lyrics
            stripped = old.strip()
            if stripped not in SPECIAL_LYRICS and not stripped.startswith("+"):
                new = re.sub(r"[，。！？、,.!?;；:：\"'“”‘’（）()\[\]【】\s]+", "", stripped)
                if not new:
                    new = old
        elif action == "dash_to_plus":
            if old.strip() in ("-", "ー", "—"):
                new = "+"
        elif action == "plus_to_dash":
            if old.strip() == "+":
                new = "-"

        if new != old:
            edits.append({"idx": i, "old": old, "new": new})
            if apply:
                n["lyric"] = new

    return {"applied": apply, "action": action, "count": len(edits), "edits": edits[:200]}


def update_single_note(
    project: Dict[str, Any],
    part_idx: int,
    note_idx: int,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Update a single note's lyric, phoneme offsets/aliases, or expressions."""
    notes = project["voice_parts"][part_idx]["notes"]
    if not (0 <= note_idx < len(notes)):
        raise ValueError(f"音符索引越界: {note_idx}")
    n = notes[note_idx]
    if "lyric" in payload:
        n["lyric"] = str(payload["lyric"])
    if "offset0" in payload:
        set_phoneme_offset(n, payload["offset0"], index=0)
    if "offset1" in payload:
        set_phoneme_offset(n, payload["offset1"], index=1)
    if "phoneme0" in payload:
        set_phoneme_alias(n, payload["phoneme0"], index=0)
    if "phoneme1" in payload:
        set_phoneme_alias(n, payload["phoneme1"], index=1)
    if "expressions" in payload and isinstance(payload["expressions"], dict):
        exprs = n.setdefault("phoneme_expressions", [])
        for abbr, val in payload["expressions"].items():
            existing = next((e for e in exprs if e.get("index", 0) == 0 and e.get("abbr") == abbr), None)
            if val is None or val == "":
                if existing is not None:
                    exprs.remove(existing)
            else:
                num = float(val)
                num_val = int(round(num)) if num.is_integer() else round(num, 2)
                if existing is not None:
                    existing["value"] = num_val
                else:
                    exprs.append({"index": 0, "abbr": abbr, "value": num_val})
    return n


# =============================================================================
# Safe Local Backup & Save
# =============================================================================
def backup_ustx_file(file_path: str) -> Optional[str]:
    src = Path(file_path)
    if not src.exists():
        return None
    bdir = src.parent / ".ou_tune_backups"
    bdir.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = bdir / f"{src.stem}_{ts}{src.suffix}"
    shutil.copy2(src, dst)
    return str(dst)


def list_backups_for_file(file_path: str) -> List[Dict[str, Any]]:
    src = Path(file_path)
    bdir = src.parent / ".ou_tune_backups"
    if not bdir.exists():
        return []
    prefix = f"{src.stem}_"
    items = []
    for p in sorted(bdir.glob(f"{src.stem}_*{src.suffix}"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.name.startswith(prefix):
            st = p.stat()
            items.append({
                "path": str(p),
                "name": p.name,
                "size": st.st_size,
                "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            })
    return items[:25]


def save_ustx_local(project: Dict[str, Any], target_path: str, make_backup: bool = True) -> Dict[str, Any]:
    backup_path = backup_ustx_file(target_path) if make_backup else None
    text = dump_ustx_yaml(project)
    tmp_path = f"{target_path}.tmp_ou_tune"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp_path, target_path)
    return {
        "saved_path": target_path,
        "backup_path": backup_path,
        "bytes": len(text.encode("utf-8")),
    }


# =============================================================================
# Built-in DiffSinger Tuning Presets
# =============================================================================
BUILTIN_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "zh_crisp_advance",
        "name": "中文 DiffSinger · 声母标准提前（清晰咬字）",
        "lang": "zh",
        "builtin": True,
        "desc": "擦音/塞擦音提前较多，塞音中等，鼻边音轻微，保护已手调音符",
        "params": {
            "mode": "set",
            "scope": "untuned_only",
            "unit": "ms",
            "use_groups": True,
            "global_offset": -30,
            "group_offsets": {
                "fricative": -45,
                "affricate": -40,
                "stop_aspirated": -35,
                "stop_unaspirated": -22,
                "nasal_liquid": -18,
                "semivowel": -15,
                "vowel": 0,
            },
            "include_vowel": False,
            "phrase_start_mode": "same",
            "phrase_start_offset": -35,
            "scale_short_notes": True,
            "short_note_threshold": 240,
            "clamp_to_prev_note": True,
        },
    },
    {
        "id": "zh_fast_pop",
        "name": "中文快歌 · 强提前防拖拍",
        "lang": "zh",
        "builtin": True,
        "desc": "适合节奏明快/说唱/高 BPM 曲目，整体把声母拉早一档",
        "params": {
            "mode": "set",
            "scope": "untuned_only",
            "unit": "ms",
            "use_groups": True,
            "global_offset": -45,
            "group_offsets": {
                "fricative": -65,
                "affricate": -55,
                "stop_aspirated": -45,
                "stop_unaspirated": -30,
                "nasal_liquid": -25,
                "semivowel": -20,
                "vowel": 0,
            },
            "include_vowel": False,
            "phrase_start_mode": "same",
            "phrase_start_offset": -50,
            "scale_short_notes": True,
            "short_note_threshold": 240,
            "clamp_to_prev_note": True,
        },
    },
    {
        "id": "zh_tighten_dsdur",
        "name": "中文 · 收紧过长声母（+正向右移）",
        "lang": "zh",
        "builtin": True,
        "desc": "当 dsdur 预测的声母太早/太长时，统一向右收紧靠近拍点",
        "params": {
            "mode": "set",
            "scope": "untuned_only",
            "unit": "ticks",
            "use_groups": True,
            "global_offset": 80,
            "group_offsets": {
                "fricative": 100,
                "affricate": 90,
                "stop_aspirated": 80,
                "stop_unaspirated": 65,
                "nasal_liquid": 70,
                "semivowel": 95,
                "vowel": 0,
            },
            "include_vowel": False,
            "phrase_start_mode": "custom",
            "phrase_start_offset": 180,
            "scale_short_notes": True,
            "short_note_threshold": 240,
            "clamp_to_prev_note": True,
        },
    },
    {
        "id": "ja_crisp_advance",
        "name": "日语 DiffSinger · 辅音标准提前（清晰抢拍）",
        "lang": "ja",
        "builtin": True,
        "desc": "さ行/は行/ち・つ提前较多，か・た・ぱ中等，ま・な・ら轻微",
        "params": {
            "mode": "set",
            "scope": "untuned_only",
            "unit": "ms",
            "use_groups": True,
            "global_offset": -28,
            "group_offsets": {
                "fricative": -45,
                "affricate": -40,
                "stop_voiceless": -32,
                "stop_voiced": -20,
                "nasal_liquid": -18,
                "semivowel": -15,
                "vowel": 0,
            },
            "include_vowel": False,
            "phrase_start_mode": "same",
            "phrase_start_offset": -30,
            "scale_short_notes": True,
            "short_note_threshold": 240,
            "clamp_to_prev_note": True,
        },
    },
    {
        "id": "ja_tighten_dsdur",
        "name": "日语 · 收紧过长辅音（+正向右移 / 句首拉回）",
        "lang": "ja",
        "builtin": True,
        "desc": "适配 dsdur 句首过早/辅音偏长的日语声库（支持句首独立回拉）",
        "params": {
            "mode": "set",
            "scope": "untuned_only",
            "unit": "ticks",
            "use_groups": True,
            "global_offset": 65,
            "group_offsets": {
                "fricative": 75,
                "affricate": 60,
                "stop_voiceless": 65,
                "stop_voiced": 45,
                "nasal_liquid": 80,
                "semivowel": 80,
                "vowel": 0,
            },
            "include_vowel": False,
            "phrase_start_mode": "custom",
            "phrase_start_offset": 550,
            "scale_short_notes": True,
            "short_note_threshold": 240,
            "clamp_to_prev_note": True,
        },
    },
]
