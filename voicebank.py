# -*- coding: utf-8 -*-
"""Voicebank auto-detection (dsconfig/dsdict), cross-project tuning profiles, and track health audit."""

from __future__ import annotations

import datetime
import json
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from phonetics import (
    HAS_PYPINYIN,
    RE_HANZI,
    RE_HIRAGANA,
    RE_KATAKANA,
    SPECIAL_LYRICS,
    katakana_to_hiragana,
    normalize_lyric_token,
)

if HAS_PYPINYIN:
    from pypinyin import Style, pinyin as pypinyin_full

YAMLLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# Curated high-frequency singing polyphones where reading often changes meaning/consonant
COMMON_SINGING_POLYPHONES: Set[str] = set(
    "长乐行重着还得地差发觉数藏调弹颤曲露血薄倒为间空好和没系落假禁背将教切宿朝强相应转累看散舍宁当称处乘担分更供划晃济尽卷量模难铺省盛吐鲜兴载正中种给曾朝参单都恶佛干降劲卡壳率埋闷蒙拧宁扒屏泊朴奇牵悄翘圈塞扫刹折什似宿踏提挑贴吐瓦咽殷应吁载脏择扎轧占涨折挣只转着"
)


def _candidate_singers_roots() -> List[Path]:
    home = Path.home()
    roots: List[Path] = []
    env_dirs = os.environ.get("OPENUTAU_SINGERS_DIR", "")
    if env_dirs:
        for entry in env_dirs.split(os.pathsep):
            entry = entry.strip()
            if entry:
                roots.append(Path(entry).expanduser())
    roots.extend([
        home / "OneDrive" / "文档" / "OpenUtau" / "Singers",
        home / "OneDrive" / "Documents" / "OpenUtau" / "Singers",
        home / "Documents" / "OpenUtau" / "Singers",
        home / "文档" / "OpenUtau" / "Singers",
        home / "Library" / "OpenUtau" / "Singers",
        home / ".local" / "share" / "OpenUtau" / "Singers",
    ])
    appdata = os.environ.get("APPDATA")
    if appdata:
        roots.append(Path(appdata) / "OpenUtau" / "Singers")
    deduped: List[Path] = []
    seen: Set[str] = set()
    for r in roots:
        if r.is_dir():
            key = str(r.resolve()).lower()
            if key not in seen:
                seen.add(key)
                deduped.append(r)
    return deduped


def _find_singer_dir(singer_name: Optional[str]) -> Optional[Path]:
    if not singer_name:
        return None
    target = singer_name.strip().lower()
    for root in _candidate_singers_roots():
        direct = root / singer_name.strip()
        if direct.is_dir():
            return direct
        for child in root.iterdir():
            if not child.is_dir():
                continue
            if child.name.lower() == target:
                return child
            # Check character.yaml name
            cy = child / "character.yaml"
            if cy.is_file():
                try:
                    cinfo = yaml.load(cy.read_text(encoding="utf-8", errors="ignore"), Loader=YAMLLoader) or {}
                    cname = str(cinfo.get("name") or "").strip().lower()
                    if cname and cname == target:
                        return child
                except Exception:
                    pass
    return None


_VB_CACHE: Dict[str, Dict[str, Any]] = {}


def detect_voicebank_info(singer_name: Optional[str]) -> Dict[str, Any]:
    """
    Auto-detect installed OpenUtau DiffSinger voicebank capabilities from dsconfig.yaml
    and load grapheme dictionary from dsdict*.yaml for missing-word auditing.
    """
    key = (singer_name or "").strip()
    if key in _VB_CACHE:
        return _VB_CACHE[key]

    default_caps = {
        "dyn": True,
        "pitd": True,
        "voic": False,
        "brec": False,
        "genc": False,
        "velc": False,
        "ene": False,
        "tenc": False,
    }

    sdir = _find_singer_dir(key)
    if not sdir:
        info = {
            "found": False,
            "singer": key or "(未指定歌手)",
            "dir": None,
            "capabilities": {**default_caps, "voic": True, "brec": True, "genc": True},
            "dict_graphemes": set(),
            "dict_files": [],
            "hint": "未在默认 OpenUtau/Singers 目录找到该声库，已按通用 DiffSinger 能力显示。",
        }
        return info

    # Read dsconfig.yaml (root + optional dsvariance/dsconfig.yaml)
    cfg: Dict[str, Any] = {}
    for rel in ["dsconfig.yaml", "dsvariance/dsconfig.yaml", "dsmain/dsconfig.yaml"]:
        p = sdir / rel
        if p.is_file():
            try:
                loaded = yaml.load(p.read_text(encoding="utf-8", errors="ignore"), Loader=YAMLLoader) or {}
                if isinstance(loaded, dict):
                    cfg.update(loaded)
            except Exception:
                pass

    caps = {
        "dyn": True,
        "pitd": True,
        "voic": bool(cfg.get("use_voicing_embed") or cfg.get("predict_voicing")),
        "brec": bool(cfg.get("use_breathiness_embed") or cfg.get("predict_breathiness")),
        "genc": bool(cfg.get("use_key_shift_embed")),
        "velc": bool(cfg.get("use_speed_embed")),
        "ene": bool(cfg.get("use_energy_embed") or cfg.get("predict_energy")),
        "tenc": bool(cfg.get("use_tension_embed") or cfg.get("predict_tension")),
    }

    # Load dsdict graphemes for missing-lyric checks
    graphemes: Set[str] = set()
    dict_files: List[str] = []
    for p in sorted(sdir.glob("dsdict*.yaml")):
        try:
            d = yaml.load(p.read_text(encoding="utf-8", errors="ignore"), Loader=YAMLLoader) or {}
            entries = d.get("entries") or []
            for ent in entries:
                g = str(ent.get("grapheme") or "").strip().lower()
                if g:
                    graphemes.add(g)
            if entries:
                dict_files.append(p.name)
        except Exception:
            pass

    active_names = [k.upper() for k in ("voic", "brec", "genc", "velc", "ene", "tenc") if caps[k]]
    inactive_names = [k.upper() for k in ("ene", "tenc", "voic", "brec") if not caps[k]]
    hint = f"已自动读取 {sdir.name}/dsconfig.yaml：生效 {', '.join(active_names) or '仅基础曲线'}"
    if inactive_names:
        hint += f"（未训练 {', '.join(inactive_names)}，已自动适配替代联动）"

    info = {
        "found": True,
        "singer": key,
        "dir": str(sdir),
        "capabilities": caps,
        "dict_graphemes": graphemes,
        "dict_files": dict_files,
        "hint": hint,
    }
    _VB_CACHE[key] = info
    return info


def voicebank_info_public(info: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-serializable view of voicebank info."""
    return {
        "found": info["found"],
        "singer": info["singer"],
        "dir": info["dir"],
        "capabilities": info["capabilities"],
        "dict_size": len(info["dict_graphemes"]),
        "dict_files": info["dict_files"],
        "hint": info["hint"],
    }


# =============================================================================
# B1: Cross-Project Voicebank Tuning Profiles
# =============================================================================
def build_voicebank_profile(
    analysis: Dict[str, Any],
    name: str,
    source_name: str = "",
    note: str = "",
) -> Dict[str, Any]:
    """Extract a fine-grained voicebank consonant profile from a tuned voice part."""
    notes = analysis["notes"]
    connected_all: List[int] = []
    phrase_start_all: List[int] = []
    by_initial: Dict[str, List[int]] = {}
    by_group: Dict[str, List[int]] = {}
    short_vals: List[int] = []
    normal_vals: List[int] = []

    for n in notes:
        off = n["offset0"]
        if off is None or n["group"] == "special":
            continue
        if n["is_phrase_start"]:
            phrase_start_all.append(off)
        else:
            connected_all.append(off)
            if n["initial"]:
                by_initial.setdefault(n["initial"], []).append(off)
            by_group.setdefault(n["group"], []).append(off)
            if n["duration"] < 240:
                short_vals.append(off)
            else:
                normal_vals.append(off)

    total = len(connected_all) + len(phrase_start_all)
    if total < 3:
        raise ValueError("当前轨道已手调音符少于 3 个，不足以生成跨工程声库档案。")

    conn_med = int(round(statistics.median(connected_all))) if connected_all else int(round(statistics.median(phrase_start_all)))
    phrase_med = int(round(statistics.median(phrase_start_all))) if phrase_start_all else conn_med

    init_medians = {
        ini: int(round(statistics.median(vals)))
        for ini, vals in by_initial.items()
        if len(vals) >= 2
    }
    group_medians = {
        grp: int(round(statistics.median(vals)))
        for grp, vals in by_group.items()
        if vals
    }

    short_ratio = 1.0
    if short_vals and normal_vals:
        nm = statistics.median(normal_vals)
        sm = statistics.median(short_vals)
        if abs(nm) >= 15 and (nm * sm > 0):
            short_ratio = round(max(0.4, min(1.2, sm / nm)), 2)

    return {
        "id": f"vb_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}_{abs(hash(name)) % 10000}",
        "name": name.strip(),
        "singer": analysis.get("singer") or "",
        "lang": analysis.get("lang") or "zh",
        "source_bpm": analysis.get("bpm") or 120.0,
        "source_project": source_name,
        "note": note.strip(),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "sample_count": total,
        "connected_samples": len(connected_all),
        "phrase_start_samples": len(phrase_start_all),
        "connected_median": conn_med,
        "phrase_start_median": phrase_med,
        "use_custom_phrase": bool(phrase_start_all) and abs(phrase_med - conn_med) >= 40,
        "by_initial": init_medians,
        "by_group": group_medians,
        "short_ratio": short_ratio,
        "include_vowel": len(by_group.get("vowel", [])) >= 3,
    }


def compute_profile_changes(
    analysis: Dict[str, Any],
    profile: Dict[str, Any],
    scope: str = "untuned_only",
    selected_indices: Optional[List[int]] = None,
    strength: float = 1.0,
    adapt_bpm: bool = True,
    clamp_prev: bool = True,
) -> Dict[str, Any]:
    """Preview applying a cross-project voicebank profile to a voice part."""
    notes = analysis["notes"]
    sel = set(int(i) for i in (selected_indices or []))
    strength = max(0.1, min(2.0, float(strength)))
    src_bpm = float(profile.get("source_bpm") or 120.0)
    by_init = profile.get("by_initial") or {}
    by_group = profile.get("by_group") or {}
    conn_med = float(profile.get("connected_median") or 0)
    phrase_med = float(profile.get("phrase_start_median") or conn_med)
    use_phrase = bool(profile.get("use_custom_phrase"))
    inc_vowel = bool(profile.get("include_vowel"))
    short_ratio = float(profile.get("short_ratio") or 1.0)

    changes = []
    skipped = {"special": 0, "vowel": 0, "scope_protected": 0, "unchanged": 0}

    for n in notes:
        idx = n["idx"]
        cur = n["offset0"]
        if scope == "selected" and idx not in sel:
            continue
        if scope == "untuned_only" and cur is not None:
            skipped["scope_protected"] += 1
            continue
        if n["group"] == "special":
            skipped["special"] += 1
            continue
        if n["group"] == "vowel" and not inc_vowel:
            skipped["vowel"] += 1
            continue

        if n["is_phrase_start"] and use_phrase:
            base_ticks = phrase_med
            src_tag = "档案·句首"
        elif n["initial"] and n["initial"] in by_init:
            base_ticks = float(by_init[n["initial"]])
            src_tag = f"档案·声母({n['initial']})"
        elif n["group"] in by_group:
            base_ticks = float(by_group[n["group"]])
            src_tag = f"档案·分组({n['group']})"
        else:
            base_ticks = conn_med
            src_tag = "档案·全局"

        # Adapt tick magnitude to target song BPM so physical ms duration matches!
        bpm_scale = (n["bpm"] / src_bpm) if adapt_bpm and src_bpm > 0 else 1.0
        val = base_ticks * bpm_scale * strength
        if n["duration"] < 240 and not (n["is_phrase_start"] and use_phrase):
            val *= short_ratio

        new_off = int(round(val))
        if clamp_prev and not n["is_phrase_start"] and idx > 0:
            prev_dur = notes[idx - 1]["duration"]
            max_left = -max(30, int((prev_dur * 0.65) + max(0, n["gap"])))
            max_right = max(30, int(n["duration"] * 0.85))
            new_off = max(max_left, min(max_right, new_off))

        new_off = max(-600, min(960, new_off))
        new_val = None if new_off == 0 else new_off
        if new_val == cur:
            skipped["unchanged"] += 1
            continue

        changes.append({
            "idx": idx,
            "lyric": n["lyric"],
            "reading": n["reading"],
            "initial": n["initial"],
            "group": n["group"],
            "is_phrase_start": n["is_phrase_start"],
            "bpm": n["bpm"],
            "old_offset": cur,
            "new_offset": new_val,
            "old_ms": n["offset0_ms"],
            "new_ms": round((new_val / 480.0) * (60000.0 / max(n["bpm"], 1.0)), 1) if new_val is not None else None,
            "reason": src_tag,
        })

    return {
        "profile_name": profile["name"],
        "target_index": 0,
        "changed_count": len(changes),
        "skipped": skipped,
        "changes": changes,
    }


# =============================================================================
# B2: Full-Track Health Audit & Chinese Polyphone Detection
# =============================================================================
def get_polyphone_candidates(char: str) -> List[str]:
    """Return distinct tone-free pinyin readings for a Chinese character."""
    if not HAS_PYPINYIN or not char or not RE_HANZI.match(char):
        return []
    res = pypinyin_full(char, style=Style.NORMAL, heteronym=True)
    if not res or not res[0]:
        return []
    seen: List[str] = []
    for p in res[0]:
        clean = p.strip().lower()
        if clean and clean not in seen:
            seen.append(clean)
    return seen


def audit_voice_part(
    analysis: Dict[str, Any],
    vb_info: Dict[str, Any],
    pitch_low: int = 48,
    pitch_high: int = 81,
) -> Dict[str, Any]:
    """Scan a voice part for actionable DiffSinger tuning pitfalls."""
    notes = analysis["notes"]
    lang = analysis["lang"]
    graphemes: Set[str] = vb_info.get("dict_graphemes") or set()

    issues: List[Dict[str, Any]] = []
    counts = {
        "polyphone": 0,
        "missing_dict": 0,
        "short_swallow": 0,
        "overlap": 0,
        "pitch_range": 0,
    }

    for n in notes:
        idx = n["idx"]
        lyr = (n["lyric"] or "").strip()
        tok = normalize_lyric_token(lyr)

        # 1. Overlap check
        if n["gap"] < 0:
            counts["overlap"] += 1
            issues.append({
                "idx": idx,
                "lyric": lyr,
                "type": "overlap",
                "severity": "error",
                "title": f"音符重叠 ({n['gap']} tick)",
                "detail": "与前一音符重叠，可能导致渲染异常，可用一键修复重叠。",
            })

        if n["group"] == "special" or not tok:
            continue

        # 2. Chinese polyphone check
        if lang == "zh" and len(tok) == 1 and RE_HANZI.match(tok) and tok in COMMON_SINGING_POLYPHONES:
            cands = get_polyphone_candidates(tok)
            if len(cands) >= 2:
                counts["polyphone"] += 1
                issues.append({
                    "idx": idx,
                    "lyric": lyr,
                    "type": "polyphone",
                    "severity": "warn",
                    "title": f"多音字「{tok}」当前推算: {n['reading']}",
                    "detail": "点击下方拼音可直接改为显式拼音歌词，避免 DiffSinger 读错音。",
                    "candidates": cands,
                    "current_reading": n["reading"],
                })

        # 3. Missing from voicebank dsdict
        if graphemes:
            check_key = (n["reading"] or tok).lower()
            if lang == "ja" and (RE_HIRAGANA.search(tok) or RE_KATAKANA.search(tok)):
                check_key = (n["reading"] or "").lower()
            if check_key and check_key not in graphemes:
                # Try pure kana or raw token as fallback
                alt = katakana_to_hiragana(tok).lower()
                if alt not in graphemes and tok.lower() not in graphemes:
                    counts["missing_dict"] += 1
                    issues.append({
                        "idx": idx,
                        "lyric": lyr,
                        "type": "missing_dict",
                        "severity": "error",
                        "title": f"声库词典未命中「{lyr}」({check_key})",
                        "detail": "OpenUtau 中可能显示红字/无法发声，建议改写为标准拼音或假名。",
                    })

        # 4. Short note + long consonant swallow risk
        if (
            n["duration"] <= 150
            and n["group"] in ("fricative", "affricate", "stop_aspirated", "stop_voiceless")
            and (n["offset0"] is None or n["offset0"] > 40)
        ):
            counts["short_swallow"] += 1
            issues.append({
                "idx": idx,
                "lyric": lyr,
                "type": "short_swallow",
                "severity": "info",
                "title": f"短音符({n['duration']}t) 叠长声母({n['initial']})",
                "detail": "快歌短字配擦音/塞擦音容易吞字，建议把声母稍微提前或微提 vel。",
            })

        # 5. Extreme pitch range
        if n["tone"] < pitch_low or n["tone"] > pitch_high:
            counts["pitch_range"] += 1
            hi_lo = "过高" if n["tone"] > pitch_high else "过低"
            issues.append({
                "idx": idx,
                "lyric": lyr,
                "type": "pitch_range",
                "severity": "info",
                "title": f"音域{hi_lo} (MIDI {n['tone']})",
                "detail": "超出常规发声舒适区，建议用「假声气唱」或「扎实有力」唱腔笔刷平滑过渡。",
            })

    return {
        "total": len(issues),
        "counts": counts,
        "issues": issues[:300],
    }
