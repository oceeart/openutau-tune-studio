# -*- coding: utf-8 -*-
"""Local HTTP server for OU-Tune Studio v2 (OpenUtau DiffSinger Tuning Web UI)."""

from __future__ import annotations

import argparse
import base64
import copy
import json
import mimetypes
import os
import socket
import threading
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from audio_envelope import imprint_envelope_to_part, load_wav_envelope_file
from consonant_aligner import align_part_from_textgrid, detect_consonants_from_audio
from ustx_engine import (
    BUILTIN_PRESETS,
    STYLE_RECIPES,
    analyze_voice_part,
    apply_consonant_changes,
    compute_consonant_changes,
    dump_ustx_yaml,
    export_part_to_ust,
    learn_from_manual_edits,
    list_backups_for_file,
    _decode_ust_bytes,
    load_ust_file,
    load_ust_text,
    load_ustx_file,
    load_ustx_text,
    save_ustx_local,
    set_phoneme_offset,
    summarize_project,
    tool_auto_breath,
    tool_auto_vibrato,
    tool_batch_expression,
    tool_convert_lyrics,
    tool_curve_postprocess,
    tool_fix_overlap_legato,
    tool_groove_dynamics,
    tool_phrase_dynamics,
    tool_style_brush,
    update_single_note,
)
from voicebank import (
    audit_voice_part,
    build_voicebank_profile,
    compute_profile_changes,
    detect_voicebank_info,
    get_polyphone_candidates,
    voicebank_info_public,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
PRESETS_FILE = APP_DIR / "presets.json"
PROFILES_FILE = APP_DIR / "voicebank_profiles.json"
RECENT_FILE = APP_DIR / "recent_files.json"

MAX_UNDO = 30


class AppState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.project: Optional[Dict[str, Any]] = None
        self.file_path: Optional[str] = None
        self.file_mtime: Optional[float] = None
        self.dirty: bool = False
        self.undo_stack: List[Dict[str, Any]] = []
        self.redo_stack: List[Dict[str, Any]] = []
        self.recent_files: List[str] = self._load_json_list(RECENT_FILE)
        self.custom_presets: List[Dict[str, Any]] = self._load_json_list(PRESETS_FILE)
        self.vb_profiles: List[Dict[str, Any]] = self._load_json_list(PROFILES_FILE)
        self.ref_envelope: Optional[Dict[str, Any]] = None

    def _load_json_list(self, p: Path) -> List[Any]:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def _save_json(self, p: Path, obj: Any) -> None:
        try:
            p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def add_recent(self, path: str) -> None:
        norm = str(Path(path).resolve())
        self.recent_files = [x for x in self.recent_files if str(x).lower() != norm.lower()]
        self.recent_files.insert(0, norm)
        self.recent_files = self.recent_files[:15]
        self._save_json(RECENT_FILE, self.recent_files)

    def push_undo(self, label: str) -> None:
        if self.project is None:
            return
        self.undo_stack.append({"label": label, "project": copy.deepcopy(self.project)})
        if len(self.undo_stack) > MAX_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.dirty = True

    def status_meta(self) -> Dict[str, Any]:
        return {
            "loaded": self.project is not None,
            "file_path": self.file_path,
            "dirty": self.dirty,
            "undo_count": len(self.undo_stack),
            "redo_count": len(self.redo_stack),
            "undo_label": self.undo_stack[-1]["label"] if self.undo_stack else None,
            "redo_label": self.redo_stack[-1]["label"] if self.redo_stack else None,
            "has_ref_audio": self.ref_envelope is not None,
        }


STATE = AppState()


def _enriched_part_response(project: Dict[str, Any], part_idx: int, lang: str = "auto", phrase_gap: int = 120) -> Dict[str, Any]:
    part_data = analyze_voice_part(project, part_idx, lang=lang, phrase_gap_ticks=phrase_gap)
    vb_info = detect_voicebank_info(part_data.get("singer"))
    audit = audit_voice_part(part_data, vb_info)
    # Attach polyphone candidates to notes for one-click switching in Inspector
    poly_map = {iss["idx"]: iss.get("candidates", []) for iss in audit["issues"] if iss["type"] == "polyphone"}
    for n in part_data["notes"]:
        if n["idx"] in poly_map:
            n["polyphone_candidates"] = poly_map[n["idx"]]
    part_data["voicebank"] = voicebank_info_public(vb_info)
    part_data["audit"] = audit
    return part_data


def discover_ustx_files() -> List[Dict[str, Any]]:
    seen = set()
    results: List[Dict[str, Any]] = []

    def add_file(p: Path, source: str) -> None:
        try:
            rp = str(p.resolve())
        except Exception:
            return
        key = rp.lower()
        if key in seen or not p.is_file() or ".ou_tune_backups" in p.parts:
            return
        seen.add(key)
        st = p.stat()
        results.append({
            "path": rp,
            "name": p.name,
            "folder": str(p.parent),
            "size": st.st_size,
            "mtime": st.st_mtime,
            "source": source,
        })

    for r in STATE.recent_files:
        p = Path(r)
        if p.exists():
            add_file(p, "recent")

    roots = [APP_DIR, APP_DIR.parent]
    home = Path.home()
    for rel in ["Desktop", "OneDrive/Desktop", "Documents/OpenUtau", "OneDrive/文档/OpenUtau"]:
        cand = home / rel
        if cand.exists():
            roots.append(cand)

    visited_dirs = 0
    max_dirs = 400
    for root in roots:
        if not root.exists() or visited_dirs >= max_dirs:
            continue
        try:
            for cur_root, dirs, files in os.walk(root):
                visited_dirs += 1
                if visited_dirs > max_dirs:
                    break
                rel_depth = len(Path(cur_root).relative_to(root).parts)
                dirs[:] = [
                    d for d in dirs
                    if not d.startswith(".")
                    and d not in ("node_modules", "__pycache__", "UCache", "Singers", "Logs", "Backups", ".venv", "venv")
                    and rel_depth < 3
                ]
                for fn in files:
                    if fn.lower().endswith(".ustx"):
                        add_file(Path(cur_root) / fn, "discovered")
                        if len(results) >= 40:
                            break
                if len(results) >= 40:
                    break
        except Exception:
            continue

    results.sort(key=lambda x: (0 if x["source"] == "recent" else 1, -x["mtime"]))
    return results[:30]


class TuneRequestHandler(BaseHTTPRequestHandler):
    server_version = "OUTuneStudio/2.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        rel_path = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
        target = (STATIC_DIR / rel_path).resolve()
        static_root = STATIC_DIR.resolve()
        if not target.is_relative_to(static_root) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            mime = "text/html; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/api/health":
                self._send_json({"ok": True, "version": "2.0", **STATE.status_meta()})
                return
            if path == "/api/discover":
                self._send_json({"ok": True, "files": discover_ustx_files()})
                return
            if path == "/api/file-watch":
                with STATE.lock:
                    changed = False
                    disk_mtime = None
                    if STATE.file_path and STATE.file_mtime is not None:
                        p = Path(STATE.file_path)
                        if p.is_file():
                            disk_mtime = p.stat().st_mtime
                            changed = abs(disk_mtime - STATE.file_mtime) > 0.5
                    self._send_json({"ok": True, "changed_on_disk": changed, "file_path": STATE.file_path})
                return
            if path == "/api/project":
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": True, "loaded": False, **STATE.status_meta()})
                        return
                    self._send_json({"ok": True, "project": summarize_project(STATE.project, STATE.file_path), **STATE.status_meta()})
                return
            if path == "/api/part":
                part_idx = int(qs.get("part_idx", ["0"])[0])
                lang = qs.get("lang", ["auto"])[0]
                phrase_gap = int(qs.get("phrase_gap_ticks", ["120"])[0])
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载 .ustx 工程"}, 400)
                        return
                    part_data = _enriched_part_response(STATE.project, part_idx, lang=lang, phrase_gap=phrase_gap)
                    self._send_json({"ok": True, "part": part_data, **STATE.status_meta()})
                return
            if path == "/api/backups":
                with STATE.lock:
                    self._send_json({"ok": True, "backups": list_backups_for_file(STATE.file_path) if STATE.file_path else []})
                return
            if path == "/api/presets":
                with STATE.lock:
                    self._send_json({"ok": True, "presets": BUILTIN_PRESETS + STATE.custom_presets})
                return
            if path == "/api/profiles":
                with STATE.lock:
                    self._send_json({"ok": True, "profiles": STATE.vb_profiles})
                return
            if path == "/api/style-recipes":
                self._send_json({"ok": True, "recipes": STYLE_RECIPES})
                return
            if path == "/api/export-download":
                with STATE.lock:
                    if STATE.project is None:
                        self.send_error(400, "No project loaded")
                        return
                    text = dump_ustx_yaml(STATE.project).encode("utf-8")
                    base_name = Path(STATE.file_path).stem if STATE.file_path else (STATE.project.get("name") or "project")
                    encoded = urllib.parse.quote(f"{base_name}_tuned.ustx")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{encoded}")
                    self.send_header("Content-Length", str(len(text)))
                    self.end_headers()
                    self.wfile.write(text)
                return
            if path == "/api/export-ust":
                part_idx = int(qs.get("part_idx", ["0"])[0])
                with STATE.lock:
                    if STATE.project is None:
                        self.send_error(400, "No project loaded")
                        return
                    ust_text = export_part_to_ust(STATE.project, part_idx).encode("utf-8")
                    base_name = Path(STATE.file_path).stem if STATE.file_path else (STATE.project.get("name") or "project")
                    vp_name = (STATE.project["voice_parts"][part_idx].get("name") or f"part{part_idx + 1}").strip()
                    safe_vp = "".join(c for c in vp_name if c not in r'\/:*?"<>|') or f"part{part_idx + 1}"
                    encoded = urllib.parse.quote(f"{base_name}_{safe_vp}.ust")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{encoded}")
                    self.send_header("Content-Length", str(len(ust_text)))
                    self.end_headers()
                    self.wfile.write(ust_text)
                return

            self._serve_static(path)
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, 500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()

            if path == "/api/load-path":
                fp = (body.get("path") or "").strip().strip('"').strip("'")
                p = Path(fp)
                if not fp or not p.is_file():
                    self._send_json({"ok": False, "error": f"找不到文件: {fp}"}, 404)
                    return
                is_ust = p.suffix.lower() == ".ust"
                proj = load_ust_file(str(p)) if is_ust else load_ustx_file(str(p))
                with STATE.lock:
                    STATE.project = proj
                    STATE.file_path = None if is_ust else str(p.resolve())
                    STATE.file_mtime = None if is_ust else p.stat().st_mtime
                    STATE.dirty = is_ust
                    STATE.undo_stack.clear()
                    STATE.redo_stack.clear()
                    if not is_ust:
                        STATE.add_recent(STATE.file_path)
                    summary = summarize_project(STATE.project, STATE.file_path)
                    if is_ust:
                        summary["uploaded_filename"] = p.name
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "project": summary, **meta})
                return

            if path == "/api/load-upload":
                content = body.get("content") or ""
                content_b64 = body.get("content_b64") or ""
                name = body.get("filename") or "uploaded.ustx"
                raw_bytes: Optional[bytes] = None
                if content_b64:
                    raw_bytes = base64.b64decode(content_b64)
                elif not content.strip():
                    self._send_json({"ok": False, "error": "上传的文件内容为空"}, 400)
                    return
                is_ust = name.lower().endswith(".ust") or (
                    raw_bytes is not None and raw_bytes.lstrip().startswith(b"[#")
                ) or content.lstrip().startswith("[#")
                if is_ust:
                    text = _decode_ust_bytes(raw_bytes) if raw_bytes is not None else content
                    proj = load_ust_text(text, project_name=Path(name).stem)
                else:
                    text = raw_bytes.decode("utf-8-sig", errors="replace") if raw_bytes is not None else content
                    proj = load_ustx_text(text)
                with STATE.lock:
                    STATE.project = proj
                    STATE.file_path = None
                    STATE.file_mtime = None
                    if not proj.get("name") or proj.get("name") == "New Project":
                        proj["name"] = Path(name).stem
                    STATE.dirty = is_ust
                    STATE.undo_stack.clear()
                    STATE.redo_stack.clear()
                    summary = summarize_project(STATE.project, None)
                    summary["uploaded_filename"] = name
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "project": summary, **meta})
                return

            if path == "/api/consonant/preview":
                part_idx = int(body.get("part_idx", 0))
                params = body.get("params") or {}
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    res = compute_consonant_changes(STATE.project, part_idx, params)
                self._send_json({"ok": True, "preview": res})
                return

            if path == "/api/consonant/apply":
                part_idx = int(body.get("part_idx", 0))
                params = body.get("params") or {}
                lang = params.get("lang", "auto")
                phrase_gap = int(params.get("phrase_gap_ticks", 120))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    STATE.push_undo("批量调整声母偏移")
                    res = apply_consonant_changes(STATE.project, part_idx, params)
                    if res["changed_count"] == 0:
                        STATE.undo_stack.pop()
                    part_data = _enriched_part_response(STATE.project, part_idx, lang=lang, phrase_gap=phrase_gap)
                    summary = summarize_project(STATE.project, STATE.file_path)
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "result": res, "part": part_data, "project": summary, **meta})
                return

            if path == "/api/consonant/learn":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                phrase_gap = int(body.get("phrase_gap_ticks", 120))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    learned = learn_from_manual_edits(STATE.project, part_idx, lang=lang, phrase_gap_ticks=phrase_gap)
                self._send_json({"ok": True, "learned": learned})
                return

            # B1: Cross-project voicebank profiles
            if path == "/api/profiles":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                name = (body.get("name") or "").strip()
                note = (body.get("note") or "").strip()
                if not name:
                    self._send_json({"ok": False, "error": "请输入声库档案名称"}, 400)
                    return
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    analysis = analyze_voice_part(STATE.project, part_idx, lang=lang)
                    src_name = Path(STATE.file_path).name if STATE.file_path else (STATE.project.get("name") or "")
                    prof = build_voicebank_profile(analysis, name=name, source_name=src_name, note=note)
                    STATE.vb_profiles.insert(0, prof)
                    STATE._save_json(PROFILES_FILE, STATE.vb_profiles)
                    all_p = list(STATE.vb_profiles)
                self._send_json({"ok": True, "profile": prof, "profiles": all_p})
                return

            if path in ("/api/profiles/preview", "/api/profiles/apply"):
                apply_flag = path.endswith("/apply")
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                profile_id = body.get("profile_id")
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    prof = next((p for p in STATE.vb_profiles if p.get("id") == profile_id), None)
                    if not prof:
                        self._send_json({"ok": False, "error": "找不到指定的声库档案"}, 404)
                        return
                    analysis = analyze_voice_part(STATE.project, part_idx, lang=lang)
                    res = compute_profile_changes(
                        analysis,
                        prof,
                        scope=body.get("scope", "untuned_only"),
                        selected_indices=body.get("selected_indices"),
                        strength=float(body.get("strength", 1.0)),
                        adapt_bpm=bool(body.get("adapt_bpm", True)),
                        clamp_prev=bool(body.get("clamp_prev", True)),
                    )
                    if apply_flag and res["changed_count"] > 0:
                        STATE.push_undo(f"套用声库档案「{prof['name']}」")
                        notes = STATE.project["voice_parts"][part_idx]["notes"]
                        for ch in res["changes"]:
                            set_phoneme_offset(notes[ch["idx"]], ch["new_offset"], index=0)
                        part_data = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        summary = summarize_project(STATE.project, STATE.file_path)
                        self._send_json({"ok": True, "result": res, "part": part_data, "project": summary, **STATE.status_meta()})
                        return
                self._send_json({"ok": True, "preview": res})
                return

            # A2 + C1: Reference Audio Waveform & RMS Loudness Imprinting
            if path == "/api/audio/load-wav":
                fp = (body.get("path") or "").strip().strip('"').strip("'")
                if not fp or not Path(fp).is_file():
                    self._send_json({"ok": False, "error": f"找不到 WAV 文件: {fp}"}, 404)
                    return
                env = load_wav_envelope_file(fp, hop_ms=20.0)
                with STATE.lock:
                    STATE.ref_envelope = env
                self._send_json({"ok": True, "audio": env})
                return

            if path == "/api/audio/set-envelope":
                env = body.get("envelope")
                if not isinstance(env, dict) or not env.get("env_db"):
                    self._send_json({"ok": False, "error": "无效的音频包络数据"}, 400)
                    return
                with STATE.lock:
                    STATE.ref_envelope = env
                self._send_json({"ok": True, "duration_ms": env.get("duration_ms"), "ref_db": env.get("ref_db")})
                return

            if path == "/api/audio/imprint":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", False))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if STATE.ref_envelope is None:
                        self._send_json({"ok": False, "error": "请先拖入或加载原唱干声音频"}, 400)
                        return
                    tr_no = STATE.project["voice_parts"][part_idx].get("track_no", 0)
                    singer = STATE.project["tracks"][tr_no].get("singer") if tr_no < len(STATE.project.get("tracks", [])) else None
                    vb_caps = detect_voicebank_info(singer)["capabilities"]
                    if apply_flag:
                        STATE.push_undo("拓印原唱响度包络")
                    res = imprint_envelope_to_part(STATE.project, part_idx, STATE.ref_envelope, vb_caps, body.get("params") or {}, apply=apply_flag)
                    if apply_flag and res["points"] == 0:
                        STATE.undo_stack.pop()
                    out: Dict[str, Any] = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/audio/detect-consonants":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", False))
                params = dict(body.get("params") or {})
                params["lang"] = lang
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if STATE.ref_envelope is None:
                        self._send_json({"ok": False, "error": "请先在「能量唱腔」拖入干声音频"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo("干声频谱检测对齐声母")
                    res = detect_consonants_from_audio(STATE.project, part_idx, STATE.ref_envelope, params, apply=apply_flag)
                    if apply_flag and res["changed_count"] == 0:
                        STATE.undo_stack.pop()
                    out: Dict[str, Any] = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/align/textgrid":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", False))
                tg_text = body.get("textgrid_text") or ""
                if not tg_text and body.get("path"):
                    tp = Path(str(body.get("path")).strip().strip('"').strip("'"))
                    if not tp.is_file():
                        self._send_json({"ok": False, "error": f"找不到 TextGrid 文件: {tp}"}, 404)
                        return
                    tg_text = tp.read_text(encoding="utf-8-sig", errors="ignore")
                if not tg_text.strip():
                    self._send_json({"ok": False, "error": "TextGrid 内容为空"}, 400)
                    return
                params = dict(body.get("params") or {})
                params["lang"] = lang
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo("导入 TextGrid 精准对齐")
                    res = align_part_from_textgrid(STATE.project, part_idx, tg_text, params, apply=apply_flag)
                    if apply_flag and res["changed_count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            # A3: Style / Energy Macro Brush
            if path == "/api/style-brush":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", False))
                recipe_id = str(body.get("recipe_id", "chorus_power"))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    tr_no = STATE.project["voice_parts"][part_idx].get("track_no", 0)
                    singer = STATE.project["tracks"][tr_no].get("singer") if tr_no < len(STATE.project.get("tracks", [])) else None
                    vb_caps = detect_voicebank_info(singer)["capabilities"]
                    if apply_flag:
                        STATE.push_undo(f"应用唱腔笔刷 ({recipe_id})")
                    res = tool_style_brush(
                        STATE.project,
                        part_idx,
                        recipe_id=recipe_id,
                        vb_caps=vb_caps,
                        intensity=float(body.get("intensity", 1.0)),
                        scope=body.get("scope", "selected"),
                        selected_indices=body.get("selected_indices"),
                        phrase_gap_ticks=int(body.get("phrase_gap_ticks", 120)),
                        apply=apply_flag,
                    )
                    if apply_flag and res["spans"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            # A4: Curve Post-Processing & Beat Groove
            if path == "/api/curves/postprocess":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", True))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo(f"曲线处理 {body.get('abbr')}/{body.get('action')}")
                    res = tool_curve_postprocess(
                        STATE.project,
                        part_idx,
                        abbr=str(body.get("abbr", "dyn")),
                        action=str(body.get("action", "smooth")),
                        scale_factor=float(body.get("scale_factor", 0.75)),
                        smooth_passes=int(body.get("smooth_passes", 2)),
                        scope=body.get("scope", "all"),
                        selected_indices=body.get("selected_indices"),
                        apply=apply_flag,
                    )
                    if apply_flag and res["affected_points"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/tools/groove":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", False))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    tr_no = STATE.project["voice_parts"][part_idx].get("track_no", 0)
                    singer = STATE.project["tracks"][tr_no].get("singer") if tr_no < len(STATE.project.get("tracks", [])) else None
                    vb_caps = detect_voicebank_info(singer)["capabilities"]
                    if apply_flag:
                        STATE.push_undo("生成拍点强弱律动")
                    res = tool_groove_dynamics(
                        STATE.project,
                        part_idx,
                        vb_caps=vb_caps,
                        amount=int(body.get("amount", 24)),
                        include_voic=bool(body.get("include_voic", True)),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/tools/vibrato":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                apply_flag = bool(body.get("apply", False))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo("长音自然尾颤")
                    res = tool_auto_vibrato(
                        STATE.project,
                        part_idx,
                        min_duration=int(body.get("min_duration", 480)),
                        length_pct=float(body.get("length_pct", 58)),
                        period_ms=float(body.get("period_ms", 175)),
                        depth_cents=float(body.get("depth_cents", 24)),
                        only_if_empty=bool(body.get("only_if_empty", True)),
                        scope=body.get("scope", "all"),
                        selected_indices=body.get("selected_indices"),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/note/update":
                part_idx = int(body.get("part_idx", 0))
                note_idx = int(body.get("note_idx", 0))
                lang = body.get("lang", "auto")
                phrase_gap = int(body.get("phrase_gap_ticks", 120))
                payload = body.get("payload") or {}
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    STATE.push_undo(f"编辑音符 #{note_idx + 1}")
                    update_single_note(STATE.project, part_idx, note_idx, payload)
                    part_data = _enriched_part_response(STATE.project, part_idx, lang=lang, phrase_gap=phrase_gap)
                    summary = summarize_project(STATE.project, STATE.file_path)
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "part": part_data, "project": summary, **meta})
                return

            if path == "/api/tools/breath":
                part_idx = int(body.get("part_idx", 0))
                apply_flag = bool(body.get("apply", False))
                lang = body.get("lang", "auto")
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo("智能插入换气音符")
                    res = tool_auto_breath(
                        STATE.project,
                        part_idx,
                        breath_lyric=body.get("breath_lyric", "AP"),
                        min_gap_ticks=int(body.get("min_gap_ticks", 240)),
                        breath_duration=int(body.get("breath_duration", 120)),
                        gap_before_note=int(body.get("gap_before_note", 0)),
                        auto_duration=bool(body.get("auto_duration", True)),
                        suppress_ap_vol=int(body.get("suppress_ap_vol", 65)),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/tools/legato":
                part_idx = int(body.get("part_idx", 0))
                apply_flag = bool(body.get("apply", False))
                lang = body.get("lang", "auto")
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo("修复重叠与微缝吸附")
                    res = tool_fix_overlap_legato(
                        STATE.project,
                        part_idx,
                        fix_overlap=bool(body.get("fix_overlap", True)),
                        snap_micro_gap_ticks=int(body.get("snap_micro_gap_ticks", 20)),
                        min_note_duration=int(body.get("min_note_duration", 30)),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/tools/dynamics":
                part_idx = int(body.get("part_idx", 0))
                apply_flag = bool(body.get("apply", False))
                lang = body.get("lang", "auto")
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo("句尾动态/气声柔化")
                    res = tool_phrase_dynamics(
                        STATE.project,
                        part_idx,
                        phrase_gap_ticks=int(body.get("phrase_gap_ticks", 120)),
                        min_end_duration=int(body.get("min_end_duration", 360)),
                        dyn_drop=int(body.get("dyn_drop", -85)),
                        brec_boost=int(body.get("brec_boost", 35)),
                        fade_ratio=float(body.get("fade_ratio", 0.55)),
                        apply_dyn=bool(body.get("apply_dyn", True)),
                        apply_brec=bool(body.get("apply_brec", False)),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/tools/expression":
                part_idx = int(body.get("part_idx", 0))
                apply_flag = bool(body.get("apply", False))
                lang = body.get("lang", "auto")
                val = body.get("value")
                num_val = None if (val is None or val == "") else float(val)
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo(f"批量设置表情 {body.get('abbr', '')}")
                    res = tool_batch_expression(
                        STATE.project,
                        part_idx,
                        abbr=str(body.get("abbr", "vel")),
                        value=num_val,
                        scope=body.get("scope", "all"),
                        selected_indices=body.get("selected_indices"),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/tools/lyrics":
                part_idx = int(body.get("part_idx", 0))
                apply_flag = bool(body.get("apply", False))
                lang = body.get("lang", "auto")
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if apply_flag:
                        STATE.push_undo(f"批量歌词处理 ({body.get('action', '')})")
                    res = tool_convert_lyrics(
                        STATE.project,
                        part_idx,
                        action=str(body.get("action", "clean_punct")),
                        scope=body.get("scope", "all"),
                        selected_indices=body.get("selected_indices"),
                        apply=apply_flag,
                    )
                    if apply_flag and res["count"] == 0:
                        STATE.undo_stack.pop()
                    out = {"ok": True, "result": res, **STATE.status_meta()}
                    if apply_flag:
                        out["part"] = _enriched_part_response(STATE.project, part_idx, lang=lang)
                        out["project"] = summarize_project(STATE.project, STATE.file_path)
                self._send_json(out)
                return

            if path == "/api/undo":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                with STATE.lock:
                    if not STATE.undo_stack or STATE.project is None:
                        self._send_json({"ok": False, "error": "没有可撤销的操作"}, 400)
                        return
                    snap = STATE.undo_stack.pop()
                    STATE.redo_stack.append({"label": snap["label"], "project": copy.deepcopy(STATE.project)})
                    STATE.project = snap["project"]
                    STATE.dirty = len(STATE.undo_stack) > 0
                    p_i = min(part_idx, len(STATE.project["voice_parts"]) - 1)
                    part_data = _enriched_part_response(STATE.project, p_i, lang=lang)
                    summary = summarize_project(STATE.project, STATE.file_path)
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "label": snap["label"], "part": part_data, "project": summary, **meta})
                return

            if path == "/api/redo":
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                with STATE.lock:
                    if not STATE.redo_stack or STATE.project is None:
                        self._send_json({"ok": False, "error": "没有可重做的操作"}, 400)
                        return
                    snap = STATE.redo_stack.pop()
                    STATE.undo_stack.append({"label": snap["label"], "project": copy.deepcopy(STATE.project)})
                    STATE.project = snap["project"]
                    STATE.dirty = True
                    p_i = min(part_idx, len(STATE.project["voice_parts"]) - 1)
                    part_data = _enriched_part_response(STATE.project, p_i, lang=lang)
                    summary = summarize_project(STATE.project, STATE.file_path)
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "label": snap["label"], "part": part_data, "project": summary, **meta})
                return

            if path == "/api/save-ust-local":
                part_idx = int(body.get("part_idx", 0))
                target = (body.get("path") or "").strip().strip('"').strip("'")
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    if not target:
                        if not STATE.file_path:
                            self._send_json({"ok": False, "error": "请填写 .ust 导出路径，或使用「导出下载 .ust」"}, 400)
                            return
                        p = Path(STATE.file_path)
                        target = str(p.with_suffix(".ust"))
                    ust_text = export_part_to_ust(STATE.project, part_idx)
                    Path(target).parent.mkdir(parents=True, exist_ok=True)
                    with open(target, "w", encoding="utf-8", newline="") as f:
                        f.write(ust_text)
                self._send_json({"ok": True, "saved_path": target, "bytes": len(ust_text.encode("utf-8"))})
                return

            if path == "/api/save-local":
                target = (body.get("path") or "").strip().strip('"').strip("'")
                make_backup = bool(body.get("backup", True))
                with STATE.lock:
                    if STATE.project is None:
                        self._send_json({"ok": False, "error": "尚未加载工程"}, 400)
                        return
                    dest = target or STATE.file_path
                    if not dest:
                        self._send_json({"ok": False, "error": "当前为上传文件，请使用「另存为」或「导出」"}, 400)
                        return
                    info = save_ustx_local(STATE.project, dest, make_backup=make_backup)
                    STATE.file_path = str(Path(dest).resolve())
                    STATE.file_mtime = Path(STATE.file_path).stat().st_mtime
                    STATE.dirty = False
                    STATE.add_recent(STATE.file_path)
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "save": info, **meta})
                return

            if path == "/api/backups/restore":
                backup_path = (body.get("backup_path") or "").strip()
                part_idx = int(body.get("part_idx", 0))
                lang = body.get("lang", "auto")
                if not backup_path or not Path(backup_path).is_file():
                    self._send_json({"ok": False, "error": "找不到指定的备份文件"}, 404)
                    return
                proj = load_ustx_file(backup_path)
                with STATE.lock:
                    if STATE.project is not None:
                        STATE.push_undo("从备份恢复")
                    STATE.project = proj
                    STATE.dirty = True
                    p_i = min(part_idx, len(STATE.project["voice_parts"]) - 1)
                    part_data = _enriched_part_response(STATE.project, p_i, lang=lang)
                    summary = summarize_project(STATE.project, STATE.file_path)
                    meta = STATE.status_meta()
                self._send_json({"ok": True, "part": part_data, "project": summary, **meta})
                return

            if path == "/api/presets":
                name = (body.get("name") or "").strip()
                if not name:
                    self._send_json({"ok": False, "error": "请填写预设名称"}, 400)
                    return
                preset = {
                    "id": f"custom_{int(os.urandom(4).hex(), 16)}",
                    "name": name,
                    "lang": body.get("lang") or "zh",
                    "desc": (body.get("desc") or "").strip(),
                    "builtin": False,
                    "params": body.get("params") or {},
                }
                with STATE.lock:
                    STATE.custom_presets.insert(0, preset)
                    STATE._save_json(PRESETS_FILE, STATE.custom_presets)
                    all_p = BUILTIN_PRESETS + STATE.custom_presets
                self._send_json({"ok": True, "preset": preset, "presets": all_p})
                return

            self.send_error(404, "Unknown API endpoint")
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, 500)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/api/presets/"):
            pid = parsed.path.split("/")[-1]
            with STATE.lock:
                STATE.custom_presets = [p for p in STATE.custom_presets if p.get("id") != pid]
                STATE._save_json(PRESETS_FILE, STATE.custom_presets)
                all_p = BUILTIN_PRESETS + STATE.custom_presets
            self._send_json({"ok": True, "presets": all_p})
            return
        if parsed.path.startswith("/api/profiles/"):
            pid = parsed.path.split("/")[-1]
            with STATE.lock:
                STATE.vb_profiles = [p for p in STATE.vb_profiles if p.get("id") != pid]
                STATE._save_json(PROFILES_FILE, STATE.vb_profiles)
                all_p = list(STATE.vb_profiles)
            self._send_json({"ok": True, "profiles": all_p})
            return
        self.send_error(404, "Not Found")


def pick_port(preferred: int = 18765, host: str = "127.0.0.1") -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return 0


def check_existing_instance(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=0.6) as resp:
            if resp.status == 200:
                return bool(json.loads(resp.read().decode("utf-8")).get("ok"))
    except Exception:
        pass
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="OU-Tune Studio v2 · OpenUtau DiffSinger Tuning Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--open-file", default="")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if check_existing_instance(args.host, args.port):
        url = f"http://{args.host}:{args.port}"
        print(f"OU-Tune Studio is already running at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return

    if args.open_file and Path(args.open_file).is_file():
        try:
            STATE.project = load_ustx_file(args.open_file)
            STATE.file_path = str(Path(args.open_file).resolve())
            STATE.file_mtime = Path(STATE.file_path).stat().st_mtime
            STATE.add_recent(STATE.file_path)
        except Exception as exc:
            print(f"[WARN] Failed to auto-load {args.open_file}: {exc}")

    port = pick_port(args.port, args.host)
    httpd = ThreadingHTTPServer((args.host, port), TuneRequestHandler)
    actual_port = httpd.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print("============================================================")
    print("  OU-Tune Studio v2 · OpenUtau DiffSinger 调教助手已启动")
    print(f"  访问地址: {url}")
    print("  按 Ctrl+C 可关闭服务")
    print("============================================================")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
