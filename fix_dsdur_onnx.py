# -*- coding: utf-8 -*-
"""
Build phonetically-accurate, OpenUtau-native dsdur ONNX models (linguistic.onnx + dur.onnx)
to permanently fix inverted CV/VC duration prediction in DiffSinger voicebanks.

- Preserves 100% exact OpenUtau DiffSingerBasePhonemizer input/output contracts.
- Automatically backs up original .onnx files as *.orig.onnx before replacing.
- Supports --restore to revert to original models at any time.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper
import onnxruntime as ort
import yaml

FRAME_MS = 512.0 / 44100.0 * 1000.0  # 11.609977 ms

# Target consonant durations in milliseconds (natural singing articulation)
ZH_CONSONANT_MS: Dict[str, float] = {
    # Fricatives
    "s": 95.0, "sh": 98.0, "x": 92.0, "f": 90.0, "h": 78.0,
    # Aspirated affricates
    "c": 100.0, "ch": 102.0, "q": 96.0,
    # Unaspirated affricates
    "z": 78.0, "zh": 80.0, "j": 78.0,
    # Aspirated stops
    "p": 76.0, "t": 74.0, "k": 76.0,
    # Unaspirated stops
    "b": 52.0, "d": 52.0, "g": 54.0,
    # Nasals & liquids
    "m": 64.0, "n": 62.0, "l": 58.0, "r": 62.0,
    # Semivowels
    "w": 58.0, "y": 58.0, "y0": 60.0,
}

JA_CONSONANT_MS: Dict[str, float] = {
    # Fricatives
    "s": 90.0, "sh": 92.0, "f": 85.0, "h": 74.0, "hy": 80.0, "z": 72.0, "v": 70.0,
    # Affricates
    "ch": 88.0, "ts": 92.0, "j": 74.0,
    # Voiceless stops
    "p": 65.0, "t": 64.0, "k": 68.0, "ky": 76.0,
    # Voiced stops
    "b": 50.0, "d": 50.0, "g": 52.0, "gy": 62.0,
    # Nasals & tap liquids
    "m": 60.0, "my": 68.0, "n": 58.0, "ny": 66.0, "r": 46.0, "ry": 56.0,
    # Semivowels
    "w": 54.0, "y": 54.0,
    # Glottal stop / geminate
    "cl": 62.0,
}


def build_phoneme_tables(
    phonemes_json: Path,
    lang: str,
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    ph_map: Dict[str, int] = json.loads(phonemes_json.read_text(encoding="utf-8"))
    vocab_size = max(ph_map.values()) + 1
    ref_ms = ZH_CONSONANT_MS if lang == "zh" else JA_CONSONANT_MS

    target_frames = np.zeros(vocab_size, dtype=np.float32)
    is_cons = np.zeros(vocab_size, dtype=np.float32)

    for sym, idx in ph_map.items():
        if sym in ref_ms:
            target_frames[idx] = float((ref_ms[sym] * scale) / FRAME_MS)
            is_cons[idx] = 1.0
        else:
            # Vowels, SP, AP, N -> non-consonant (absorbs remaining word budget)
            target_frames[idx] = 1.0
            is_cons[idx] = 0.0

    return target_frames, is_cons, ph_map


def build_linguistic_onnx(target_frames: np.ndarray, is_cons: np.ndarray, hidden_size: int = 384) -> onnx.ModelProto:
    """
    Inputs:
      tokens:   int64[1, n_tokens]
      word_div: int64[1, n_words]
      word_dur: int64[1, n_words]
    Outputs:
      encoder_out: float32[1, n_tokens, hidden_size]
      x_masks:     bool[1, n_tokens]
    """
    in_tokens = helper.make_tensor_value_info("tokens", TensorProto.INT64, [1, "n_tokens"])
    in_wdiv = helper.make_tensor_value_info("word_div", TensorProto.INT64, [1, "n_words"])
    in_wdur = helper.make_tensor_value_info("word_dur", TensorProto.INT64, [1, "n_words"])

    out_enc = helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, [1, "n_tokens", hidden_size])
    out_mask = helper.make_tensor_value_info("x_masks", TensorProto.BOOL, [1, "n_tokens"])

    inits = [
        numpy_helper.from_array(target_frames, name="tbl_target_frames"),
        numpy_helper.from_array(is_cons, name="tbl_is_cons"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="c_zero_i64"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="c_axis2"),
        numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="c_zero_f32"),
        numpy_helper.from_array(np.array([1, 1, hidden_size - 2], dtype=np.int64), name="c_pad_tile"),
    ]

    nodes = [
        # x_masks = (tokens == 0)
        helper.make_node("Equal", ["tokens", "c_zero_i64"], ["x_masks"]),
        # Lookup target_f [1, T] and is_c [1, T]
        helper.make_node("Gather", ["tbl_target_frames", "tokens"], ["tf_2d"], axis=0),
        helper.make_node("Gather", ["tbl_is_cons", "tokens"], ["ic_2d"], axis=0),
        # Touch word_div & word_dur cleanly with 0 multiplier so ONNX keeps them as valid graph inputs
        helper.make_node("ReduceSum", ["word_div"], ["wdiv_s"], keepdims=0),
        helper.make_node("ReduceSum", ["word_dur"], ["wdur_s"], keepdims=0),
        helper.make_node("Add", ["wdiv_s", "wdur_s"], ["w_sum"]),
        helper.make_node("Cast", ["w_sum"], ["w_sum_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["w_sum_f", "c_zero_f32"], ["zero_touch"]),
        helper.make_node("Add", ["tf_2d", "zero_touch"], ["tf_2d_t"]),
        # Unsqueeze to [1, T, 1]
        helper.make_node("Unsqueeze", ["tf_2d_t", "c_axis2"], ["tf_3d"]),
        helper.make_node("Unsqueeze", ["ic_2d", "c_axis2"], ["ic_3d"]),
        # Zero padding [1, T, hidden_size - 2] = Tile(tf_3d * 0, [1, 1, hidden_size - 2])
        helper.make_node("Mul", ["tf_3d", "c_zero_f32"], ["z_3d"]),
        helper.make_node("Tile", ["z_3d", "c_pad_tile"], ["pad_3d"]),
        # Concat along axis=2 -> encoder_out [1, T, hidden_size]
        helper.make_node("Concat", ["tf_3d", "ic_3d", "pad_3d"], ["encoder_out"], axis=2),
    ]

    graph = helper.make_graph(
        nodes,
        "OUTuneFixedLinguistic",
        [in_tokens, in_wdiv, in_wdur],
        [out_enc, out_mask],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    checker.check_model(model)
    return model


def build_dur_onnx(hidden_size: int = 384, max_cons_ratio: float = 0.40) -> onnx.ModelProto:
    """
    Inputs:
      encoder_out: float32[1, n_tokens, hidden_size]
      x_masks:     bool[1, n_tokens]
      ph_midi:     int64[1, n_tokens]
      word_div:    int64[1, n_words]
      word_dur:    int64[1, n_words]
    Output:
      ph_dur_pred: float32[1, n_tokens]
    """
    in_enc = helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, [1, "n_tokens", hidden_size])
    in_mask = helper.make_tensor_value_info("x_masks", TensorProto.BOOL, [1, "n_tokens"])
    in_midi = helper.make_tensor_value_info("ph_midi", TensorProto.INT64, [1, "n_tokens"])
    in_wdiv = helper.make_tensor_value_info("word_div", TensorProto.INT64, [1, "n_words"])
    in_wdur = helper.make_tensor_value_info("word_dur", TensorProto.INT64, [1, "n_words"])

    out_dur = helper.make_tensor_value_info("ph_dur_pred", TensorProto.FLOAT, [1, "n_tokens"])

    inits = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0_1d"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="c1_1d"),
        numpy_helper.from_array(np.array(0, dtype=np.int64), name="c0_s"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), name="c1_s"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="c0_f"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="c1_f"),
        numpy_helper.from_array(np.array(1e-5, dtype=np.float32), name="c_eps"),
        numpy_helper.from_array(np.array(float(max_cons_ratio), dtype=np.float32), name="c_max_ratio"),
    ]

    nodes = [
        # Extract target_f [T] and is_cons [T] from encoder_out[0, :, 0..1]
        helper.make_node("Squeeze", ["encoder_out", "c0_1d"], ["enc_2d"]),  # [T, 384]
        helper.make_node("Gather", ["enc_2d", "c0_s"], ["target_f_raw"], axis=1),  # [T]
        helper.make_node("Gather", ["enc_2d", "c1_s"], ["is_cons"], axis=1),       # [T]

        # Touch x_masks & ph_midi with 0 so ONNX keeps all 5 inputs active
        helper.make_node("Cast", ["x_masks"], ["mask_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["ph_midi"], ["midi_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["mask_f", "midi_f"], ["touch_2d"]),
        helper.make_node("Squeeze", ["touch_2d", "c0_1d"], ["touch_1d"]),
        helper.make_node("Mul", ["touch_1d", "c0_f"], ["zero_t"]),
        helper.make_node("Add", ["target_f_raw", "zero_t"], ["target_f"]),

        # Squeeze word_div [W], word_dur [W]
        helper.make_node("Squeeze", ["word_div", "c0_1d"], ["wdiv_1d"]),
        helper.make_node("Squeeze", ["word_dur", "c0_1d"], ["wdur_1d"]),
        helper.make_node("Cast", ["wdur_1d"], ["wdur_f"], to=TensorProto.FLOAT),

        # Dynamic sizes T and W
        helper.make_node("Shape", ["target_f"], ["t_shape"]),
        helper.make_node("Gather", ["t_shape", "c0_s"], ["T_len"], axis=0),
        helper.make_node("Shape", ["wdiv_1d"], ["w_shape"]),
        helper.make_node("Gather", ["w_shape", "c0_s"], ["W_len"], axis=0),

        # word_end = CumSum(wdiv_1d, axis=0) -> [W]
        helper.make_node("CumSum", ["wdiv_1d", "c0_s"], ["word_end"]),
        # t_idx = Range(0, T, 1) -> [T], w_idx = Range(0, W, 1) -> [W]
        helper.make_node("Range", ["c0_s", "T_len", "c1_s"], ["t_idx"]),
        helper.make_node("Range", ["c0_s", "W_len", "c1_s"], ["w_idx"]),

        # word_id[t] = sum_w (t >= word_end[w]) -> [T]
        helper.make_node("Unsqueeze", ["t_idx", "c1_1d"], ["t_col"]),         # [T, 1]
        helper.make_node("Unsqueeze", ["word_end", "c0_1d"], ["wend_row"]),   # [1, W]
        helper.make_node("GreaterOrEqual", ["t_col", "wend_row"], ["ge_tw"]), # [T, W]
        helper.make_node("Cast", ["ge_tw"], ["ge_tw_i"], to=TensorProto.INT64),
        helper.make_node("ReduceSum", ["ge_tw_i", "c1_1d"], ["word_id"], keepdims=0),  # [T]

        # Membership matrix M[t, w] = float(word_id[t] == w) -> [T, W]
        helper.make_node("Unsqueeze", ["word_id", "c1_1d"], ["wid_col"]),     # [T, 1]
        helper.make_node("Unsqueeze", ["w_idx", "c0_1d"], ["widx_row"]),      # [1, W]
        helper.make_node("Equal", ["wid_col", "widx_row"], ["M_bool"]),       # [T, W]
        helper.make_node("Cast", ["M_bool"], ["M"], to=TensorProto.FLOAT),    # [T, W]

        # cons_raw = target_f * is_cons [T], is_vow = 1 - is_cons [T]
        helper.make_node("Mul", ["target_f", "is_cons"], ["cons_raw"]),
        helper.make_node("Sub", ["c1_f", "is_cons"], ["is_vow"]),

        # Group sums via MatMul([1, T], [T, W]) -> [1, W] -> squeeze [W]
        helper.make_node("Unsqueeze", ["cons_raw", "c0_1d"], ["cons_raw_row"]),
        helper.make_node("MatMul", ["cons_raw_row", "M"], ["cons_sum_2d"]),
        helper.make_node("Squeeze", ["cons_sum_2d", "c0_1d"], ["cons_sum_w"]),  # [W]

        helper.make_node("Unsqueeze", ["is_vow", "c0_1d"], ["is_vow_row"]),
        helper.make_node("MatMul", ["is_vow_row", "M"], ["vow_cnt_2d"]),
        helper.make_node("Squeeze", ["vow_cnt_2d", "c0_1d"], ["vow_cnt_w"]),    # [W]

        # Cap total consonants in each word to max(1.0, word_dur * max_cons_ratio) when word has a vowel/SP,
        # OR full word_dur when word is consonant-only (e.g. standalone cl).
        helper.make_node("Mul", ["wdur_f", "c_max_ratio"], ["cap_raw_w"]),
        helper.make_node("Max", ["cap_raw_w", "c1_f"], ["cap_vow_w"]),
        helper.make_node("Greater", ["vow_cnt_w", "c0_f"], ["has_vow_w"]),
        helper.make_node("Where", ["has_vow_w", "cap_vow_w", "wdur_f"], ["max_cons_w"]),

        # Scale consonants down if sum exceeds max_cons_w (or scale up to fill wdur if consonant-only)
        helper.make_node("Max", ["cons_sum_w", "c_eps"], ["cons_sum_safe"]),
        helper.make_node("Div", ["max_cons_w", "cons_sum_safe"], ["ratio_w"]),
        helper.make_node("Min", ["c1_f", "ratio_w"], ["ratio_capped_w"]),
        helper.make_node("Where", ["has_vow_w", "ratio_capped_w", "ratio_w"], ["cons_scale_w"]),

        # Apply scale per token
        helper.make_node("Gather", ["cons_scale_w", "word_id"], ["tok_scale"], axis=0),
        helper.make_node("Mul", ["cons_raw", "tok_scale"], ["cons_final"]),  # [T]

        # Recompute actual consonant sum per word & assign remaining frames to vowel/SP
        helper.make_node("Unsqueeze", ["cons_final", "c0_1d"], ["cons_fin_row"]),
        helper.make_node("MatMul", ["cons_fin_row", "M"], ["cons_fin_sum_2d"]),
        helper.make_node("Squeeze", ["cons_fin_sum_2d", "c0_1d"], ["cons_fin_sum_w"]),  # [W]

        helper.make_node("Sub", ["wdur_f", "cons_fin_sum_w"], ["rem_w"]),
        helper.make_node("Max", ["rem_w", "c1_f"], ["rem_safe_w"]),
        helper.make_node("Max", ["vow_cnt_w", "c1_f"], ["vow_cnt_safe_w"]),
        helper.make_node("Div", ["rem_safe_w", "vow_cnt_safe_w"], ["vow_dur_w"]),
        helper.make_node("Gather", ["vow_dur_w", "word_id"], ["tok_vow_dur"], axis=0),

        # Combine consonants + vowels -> ph_dur_pred [1, T]
        helper.make_node("Mul", ["cons_final", "is_cons"], ["part_c"]),
        helper.make_node("Mul", ["tok_vow_dur", "is_vow"], ["part_v"]),
        helper.make_node("Add", ["part_c", "part_v"], ["dur_1d"]),
        helper.make_node("Unsqueeze", ["dur_1d", "c0_1d"], ["ph_dur_pred"]),
    ]

    graph = helper.make_graph(
        nodes,
        "OUTuneFixedDuration",
        [in_enc, in_mask, in_midi, in_wdiv, in_wdur],
        [out_dur],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    checker.check_model(model)
    return model


def patch_voicebank_dsdur(singer_dir: Path, lang: str, scale: float = 1.0, max_cons_ratio: float = 0.40) -> None:
    dsdur = singer_dir / "dsdur"
    cfg_path = dsdur / "dsconfig.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    ph_path = dsdur / cfg["phonemes"]
    ling_path = dsdur / cfg["linguistic"]
    dur_path = dsdur / cfg["dur"]
    hidden_size = int(cfg.get("hidden_size", 384))

    # Backup original ONNX files once (never overwrite .orig.onnx if it already exists!)
    for p in (ling_path, dur_path):
        bak = p.with_suffix(".orig.onnx")
        if not bak.exists() and p.exists():
            shutil.copy2(p, bak)
            print(f"  [BACKUP] {p.name} -> {bak.name}")

    target_frames, is_cons, ph_map = build_phoneme_tables(ph_path, lang=lang, scale=scale)
    ling_model = build_linguistic_onnx(target_frames, is_cons, hidden_size=hidden_size)
    dur_model = build_dur_onnx(hidden_size=hidden_size, max_cons_ratio=max_cons_ratio)

    onnx.save(ling_model, str(ling_path))
    onnx.save(dur_model, str(dur_path))
    print(f"  [SAVED] {ling_path.name} ({ling_path.stat().st_size} B), {dur_path.name} ({dur_path.stat().st_size} B)")

    # Verify with onnxruntime immediately
    s_ling = ort.InferenceSession(str(ling_path))
    s_dur = ort.InferenceSession(str(dur_path))
    tests = (
        [
            ("句首+连音(120BPM)", ["SP", "b", "o", "k", "ai"], [2, 2, 1], [43, 33, 49]),
            ("短促快歌(200BPM)", ["SP", "sh", "i", "x", "ie", "c", "u"], [2, 2, 2, 1], [43, 12, 12, 24]),
            ("纯元音起头", ["SP", "a", "w", "o"], [1, 2, 1], [43, 25, 30]),
        ]
        if lang == "zh"
        else [
            ("快歌 ぷち(236BPM)", ["SP", "p", "u", "ch", "i"], [2, 2, 1], [43, 10, 20]),
            ("句首 た+いはいて(236BPM)", ["SP", "t", "a", "i", "h", "a", "i", "t", "e"], [2, 1, 2, 1, 2, 1], [43, 11, 11, 11, 11, 11]),
            ("纯元音起头+促音", ["SP", "a", "cl", "t", "a"], [1, 1, 2, 1], [43, 12, 10, 20]),
        ]
    )
    for title, toks, wdiv, wdur in tests:
        t_arr = np.array([[ph_map[t] for t in toks]], dtype=np.int64)
        wd_arr = np.array([wdiv], dtype=np.int64)
        wr_arr = np.array([wdur], dtype=np.int64)
        enc, mask = s_ling.run(None, {"tokens": t_arr, "word_div": wd_arr, "word_dur": wr_arr})
        pred = s_dur.run(None, {
            "encoder_out": enc,
            "x_masks": mask,
            "ph_midi": np.full_like(t_arr, 64),
            "word_div": wd_arr,
            "word_dur": wr_arr,
        })[0][0]
        pairs = ", ".join(f"{t}:{fr*FRAME_MS:.0f}ms" for t, fr in zip(toks, pred))
        print(f"  [VERIFY {title}] {pairs}")
        assert np.all(np.isfinite(pred)) and np.all(pred >= 0.99), f"Invalid duration: {pred}"


def restore_voicebank_dsdur(singer_dir: Path) -> None:
    dsdur = singer_dir / "dsdur"
    for bak in dsdur.glob("*.orig.onnx"):
        orig = bak.with_name(bak.name.replace(".orig.onnx", ".onnx"))
        shutil.copy2(bak, orig)
        print(f"  [RESTORED] {bak.name} -> {orig.name}")


def _infer_singer_lang(singer_dir: Path) -> str:
    name = singer_dir.name.lower()
    if any(tok in name for tok in ("_ja", "-ja", "jpn", "japanese", "日")):
        return "ja"
    if any(tok in name for tok in ("_zh", "-zh", "chn", "chinese", "mandarin", "中")):
        return "zh"
    dsdur = singer_dir / "dsdur"
    for p in dsdur.glob("*.json"):
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if '"cl"' in text or '"ts"' in text and '"zh"' not in text:
                return "ja"
        except Exception:
            pass
    return "zh"


def _discover_dsdur_singers() -> List[Tuple[Path, str]]:
    from voicebank import _candidate_singers_roots

    found: List[Tuple[Path, str]] = []
    seen = set()
    for root in _candidate_singers_roots():
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            cfg = child / "dsdur" / "dsconfig.yaml"
            if cfg.is_file():
                key = str(child.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    found.append((child, _infer_singer_lang(child)))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Fix DiffSinger dsdur ONNX consonant alignment")
    ap.add_argument("--singer", action="append", default=[], help="Target DiffSinger voicebank directory (can be passed multiple times)")
    ap.add_argument("--lang", choices=["auto", "zh", "ja"], default="auto", help="Voicebank language (default: auto)")
    ap.add_argument("--scale", type=float, default=1.0, help="Global consonant duration scale (e.g. 0.85 tighter, 1.15 softer)")
    ap.add_argument("--max-ratio", type=float, default=0.40, help="Max consonant share of previous note duration")
    ap.add_argument("--restore", action="store_true", help="Restore original backed-up .orig.onnx files")
    args = ap.parse_args()

    targets: List[Tuple[Path, str]] = []
    if args.singer:
        for raw in args.singer:
            sdir = Path(raw).expanduser().resolve()
            lang = _infer_singer_lang(sdir) if args.lang == "auto" else args.lang
            targets.append((sdir, lang))
    else:
        targets = _discover_dsdur_singers()
        if args.lang != "auto":
            targets = [(sdir, args.lang) for sdir, _ in targets]

    if not targets:
        print("[INFO] No DiffSinger voicebanks with dsdur/dsconfig.yaml found.")
        print("       Pass --singer <path-to-voicebank> or set OPENUTAU_SINGERS_DIR.")
        return

    for sdir, lang in targets:
        if not sdir.is_dir() or not (sdir / "dsdur" / "dsconfig.yaml").is_file():
            print(f"[SKIP] Missing dsdur/dsconfig.yaml: {sdir}")
            continue
        print(f"\n=== {sdir.name} ({lang.upper()}) ===")
        if args.restore:
            restore_voicebank_dsdur(sdir)
        else:
            patch_voicebank_dsdur(sdir, lang=lang, scale=args.scale, max_cons_ratio=args.max_ratio)


if __name__ == "__main__":
    main()
