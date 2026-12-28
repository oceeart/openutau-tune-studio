# -*- coding: utf-8 -*-
"""Chinese & Japanese phonetic analyzer and lyric helper for OpenUtau DiffSinger."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from pypinyin import Style, lazy_pinyin
    HAS_PYPINYIN = True
except Exception:
    HAS_PYPINYIN = False

# =============================================================================
# Special / Non-singing / Slur lyrics in OpenUtau DiffSinger
# =============================================================================
SPECIAL_LYRICS = {
    "", "-", "+", "+~", "+*", "ー", "R", "r", "SP", "AP", "br", "BR", "cl", "Cl",
    "sil", "pau", "bre", "Breath", "breath", "吸气", "换气",
}

# =============================================================================
# Phonetic groups (aligned with dsdict-zh.yaml & dsdict-ja.yaml)
# =============================================================================
ZH_GROUPS = [
    {
        "id": "fricative",
        "label": "擦音 (s/sh/x/f/h)",
        "initials": ["s", "sh", "x", "f", "h"],
        "desc": "气流摩擦音，起音较长，常需较大幅度调整",
    },
    {
        "id": "affricate",
        "label": "塞擦音 (z/zh/j/c/ch/q)",
        "initials": ["z", "zh", "j", "c", "ch", "q"],
        "desc": "先闭塞后摩擦，送气音 c/ch/q 往往比不送气音略长",
    },
    {
        "id": "stop_aspirated",
        "label": "送气塞音 (p/t/k)",
        "initials": ["p", "t", "k"],
        "desc": "爆破带明显送气，中等调整幅度",
    },
    {
        "id": "stop_unaspirated",
        "label": "不送气塞音 (b/d/g)",
        "initials": ["b", "d", "g"],
        "desc": "短促爆破音，轻微调整即可清晰咬字",
    },
    {
        "id": "nasal_liquid",
        "label": "鼻音/边音 (m/n/l/r)",
        "initials": ["m", "n", "l", "r"],
        "desc": "浊辅音过渡柔和，适合轻微调整",
    },
    {
        "id": "semivowel",
        "label": "半元音 (y/w)",
        "initials": ["y", "y0", "w"],
        "desc": "DiffSinger 中 我(w o)/有(y ou)/沿(y0 an) 等带半元音声母",
    },
    {
        "id": "vowel",
        "label": "纯零声母韵母 (a/o/e...)",
        "initials": [],
        "desc": "无声母单音素字（啊/爱/安/哦等），默认跳过",
    },
]

JA_GROUPS = [
    {
        "id": "fricative",
        "label": "擦音 (s/sh/h/hy/f/z/v)",
        "initials": ["s", "sh", "h", "hy", "f", "z", "v"],
        "desc": "さ行・は行・ざ行等摩擦音，起音较长",
    },
    {
        "id": "affricate",
        "label": "塞擦音 (ch/ts/j)",
        "initials": ["ch", "ts", "j"],
        "desc": "ち・つ・じ・ちゃ行等塞擦音",
    },
    {
        "id": "stop_voiceless",
        "label": "清塞音 (k/ky/t/p/py)",
        "initials": ["k", "ky", "t", "p", "py"],
        "desc": "か行・た行・ぱ行清爆破音",
    },
    {
        "id": "stop_voiced",
        "label": "浊塞音 (g/gy/d/b/by)",
        "initials": ["g", "gy", "d", "b", "by"],
        "desc": "が行・だ行・ば行浊爆破音",
    },
    {
        "id": "nasal_liquid",
        "label": "鼻音/弹音 (m/my/n/ny/r/ry)",
        "initials": ["m", "my", "n", "ny", "r", "ry"],
        "desc": "ま行・な行・ら行，过渡柔和",
    },
    {
        "id": "semivowel",
        "label": "半元音 (y/w)",
        "initials": ["y", "w"],
        "desc": "や行・わ行（如 わ=w a、よ=y o）",
    },
    {
        "id": "vowel",
        "label": "纯元音/拨音 (a/i/u/e/o/N)",
        "initials": [],
        "desc": "あいうえお・ん 等单音素，默认跳过",
    },
]

# Unified cross-language group mapping for mixed/auto mode
UNIFIED_GROUPS = [
    {"id": "fricative", "label": "擦音 (s/sh/x/f/h/z)"},
    {"id": "affricate", "label": "塞擦音 (c/ch/q/z/zh/j/ts)"},
    {"id": "stop_voiceless", "label": "送气/清塞音 (p/t/k/ky)"},
    {"id": "stop_voiced", "label": "不送气/浊塞音 (b/d/g/gy)"},
    {"id": "nasal_liquid", "label": "鼻音/边音/弹音 (m/n/l/r)"},
    {"id": "semivowel", "label": "半元音 (y/w)"},
    {"id": "vowel", "label": "纯元音/零声母 (默认跳过)"},
]

ZH_INITIAL_TO_GROUP: Dict[str, str] = {}
for g in ZH_GROUPS:
    for ini in g["initials"]:
        ZH_INITIAL_TO_GROUP[ini] = g["id"]

JA_INITIAL_TO_GROUP: Dict[str, str] = {}
for g in JA_GROUPS:
    for ini in g["initials"]:
        JA_INITIAL_TO_GROUP[ini] = g["id"]

# Map ZH group IDs to unified IDs if needed
ZH_TO_UNIFIED = {
    "fricative": "fricative",
    "affricate": "affricate",
    "stop_aspirated": "stop_voiceless",
    "stop_unaspirated": "stop_voiced",
    "nasal_liquid": "nasal_liquid",
    "semivowel": "semivowel",
    "vowel": "vowel",
    "special": "special",
}

# =============================================================================
# Chinese Pinyin initial parsing
# =============================================================================
ZH_INITIALS_SORTED = [
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
    "y", "w",
]

# Valid Chinese pinyin finals (for direct pinyin lyrics)
ZH_PURE_VOWELS = {
    "a", "ai", "an", "ang", "ao",
    "e", "ei", "en", "eng", "er",
    "o", "ou",
}

# =============================================================================
# Complete Hiragana / Katakana -> Romaji & (initial, vowel) table
# =============================================================================
KANA_TO_ROMAJI: Dict[str, str] = {
    # Vowels & N & small tsu
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    "ん": "n", "っ": "cl",
    # K
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "きぇ": "kye",
    # G
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo", "ぎぇ": "gye",
    # S
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho", "しぇ": "she",
    "すぃ": "si",
    # Z / J
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo", "じぇ": "je",
    "ずぃ": "zi",
    # T / CH / TS
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "ちぇ": "che",
    "てぃ": "ti", "とぅ": "tu", "つぁ": "tsa", "つぃ": "tsi", "つぇ": "tse", "つぉ": "tso",
    "てゃ": "tya", "てゅ": "tyu", "てょ": "tyo",
    # D
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ぢゃ": "ja", "ぢゅ": "ju", "ぢょ": "jo",
    "でぃ": "di", "どぅ": "du", "でゅ": "dyu",
    # N
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo", "にぇ": "nye",
    # H / F
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo", "ひぇ": "hye",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "ふゅ": "fyu",
    # B
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo", "びぇ": "bye",
    # P
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo", "ぴぇ": "pye",
    # M
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo", "みぇ": "mye",
    # Y
    "や": "ya", "ゆ": "yu", "よ": "yo", "いぇ": "ye",
    # R
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo", "りぇ": "rye",
    # W
    "わ": "wa", "ゐ": "wi", "ゑ": "we", "を": "o",
    "うぁ": "wa", "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
    # V
    "ゔ": "vu", "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo", "ゔゅ": "vyu",
}

# Build reverse Romaji -> Hiragana table (preferring canonical forms)
ROMAJI_TO_HIRAGANA: Dict[str, str] = {}
for k, v in KANA_TO_ROMAJI.items():
    if v not in ROMAJI_TO_HIRAGANA and k not in {"ぁ", "ぃ", "ぅ", "ぇ", "ぉ", "ぢ", "づ", "ぢゃ", "ぢゅ", "ぢょ", "を", "ゐ", "ゑ", "うぁ"}:
        ROMAJI_TO_HIRAGANA[v] = k
# Common alternate romaji spellings
ROMAJI_TO_HIRAGANA.update({
    "si": "し", "ti": "ち", "tu": "つ", "hu": "ふ", "zi": "じ",
    "sya": "しゃ", "syu": "しゅ", "syo": "しょ",
    "tya": "ちゃ", "tyu": "ちゅ", "tyo": "ちょ",
    "zya": "じゃ", "zyu": "じゅ", "zyo": "じょ",
    "jya": "じゃ", "jyu": "じゅ", "jyo": "じょ",
    "wo": "を", "nn": "ん", "n'": "ん",
})

JA_CONSONANTS_SORTED = [
    "sh", "ch", "ts",
    "ky", "gy", "ny", "hy", "by", "py", "my", "ry", "ty", "dy", "fy", "vy",
    "k", "g", "s", "z", "j", "t", "d", "n", "h", "f", "b", "p", "m", "y", "r", "w", "v",
]

RE_HANZI = re.compile(r"[\u4e00-\u9fff]")
RE_HIRAGANA = re.compile(r"[\u3041-\u3096\u309d-\u309f]")
RE_KATAKANA = re.compile(r"[\u30a1-\u30fa\u30fd-\u30ff]")
RE_ASCII_ALPHA = re.compile(r"^[a-zA-Z]+$")


def katakana_to_hiragana(text: str) -> str:
    """Convert Katakana characters to Hiragana (preserving ー and other chars)."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        elif ch == "ヴ":
            out.append("ゔ")
        else:
            out.append(ch)
    return "".join(out)


def hiragana_to_katakana(text: str) -> str:
    """Convert Hiragana characters to Katakana."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        elif ch == "ゔ":
            out.append("ヴ")
        else:
            out.append(ch)
    return "".join(out)


def normalize_lyric_token(lyric: str) -> str:
    """Strip whitespace and OpenUtau prefix/suffix decorators (e.g., '- か', 'ka_1')."""
    if not lyric:
        return ""
    s = lyric.strip()
    if s in SPECIAL_LYRICS or s.startswith("+"):
        return s
    # Handle VCV style like "- か" or "a か" -> take the last space-separated token
    if " " in s:
        parts = [p for p in s.split() if p]
        if parts:
            s = parts[-1]
    # Remove trailing tone/alias suffix like _1, -2, C4 if appended to pure kana/pinyin
    s = re.sub(r"[0-9]+$", "", s)
    return s.strip()


def detect_track_language(phonemizer: Optional[str], singer: Optional[str], lyrics: List[str]) -> str:
    """Auto-detect track language: 'zh' or 'ja'."""
    meta = f"{phonemizer or ''} {singer or ''}".lower()
    if any(k in meta for k in ["chinese", "mandarin", "zh", "chn", "pinyin", "cantonese"]):
        return "zh"
    if any(k in meta for k in ["japanese", "ja", "jpn", "jp", "vcv", "cvvc"]):
        return "ja"

    kana_count = 0
    hanzi_count = 0
    for lyr in lyrics[:200]:
        if not lyr:
            continue
        if RE_HIRAGANA.search(lyr) or RE_KATAKANA.search(lyr):
            kana_count += 1
        elif RE_HANZI.search(lyr):
            hanzi_count += 1
    if kana_count > hanzi_count:
        return "ja"
    if hanzi_count > 0:
        return "zh"
    # Check romaji vs pinyin heuristic
    ja_hits = sum(1 for lyr in lyrics[:200] if normalize_lyric_token(lyr).lower() in ROMAJI_TO_HIRAGANA)
    if ja_hits >= 5:
        return "ja"
    return "zh"


def split_zh_pinyin(py: str) -> Tuple[str, str]:
    """Split Mandarin pinyin into (initial, final) matching dsdict-zh.yaml."""
    p = py.lower().strip()
    if not p or p in ZH_PURE_VOWELS:
        return ("", p)
    for ini in ZH_INITIALS_SORTED:
        if p.startswith(ini):
            fin = p[len(ini):]
            if ini == "y" and fin in ("u", "ue", "uan", "un", "v", "ve", "van", "vn"):
                return ("y0", fin)
            return (ini, fin)
    return ("", p)


def split_ja_romaji(rom: str) -> Tuple[str, str]:
    """Split Japanese romaji into (initial, vowel) matching dsdict-ja.yaml."""
    r = rom.lower().strip()
    if not r or r in ("a", "i", "u", "e", "o", "n", "nn", "cl"):
        return ("", "N" if r in ("n", "nn") else r)
    # Handle leading small tsu doubling like "kka" -> "k", "a"
    if len(r) >= 3 and r[0] == r[1] and r[0] not in "aeiou":
        r = r[1:]
    for ini in JA_CONSONANTS_SORTED:
        if r.startswith(ini):
            fin = r[len(ini):]
            # Normalize palatalized consonants matching dsdict-ja.yaml
            if ini in ("by", "py", "ty", "dy", "fy", "vy"):
                return (ini, fin)
            return (ini, fin)
    return ("", r)


def analyze_notes_phonetics(notes: List[Dict[str, Any]], lang: str = "zh") -> List[Dict[str, Any]]:
    """
    Analyze phonetic initial/final/group for every note in a voice part.
    For Chinese, runs phrase-level pypinyin so polyphones get context-aware readings!
    """
    n_count = len(notes)
    results: List[Dict[str, Any]] = [{} for _ in range(n_count)]

    # Pre-compute phrase-level Hanzi pinyin for Chinese
    zh_pinyin_map: Dict[int, str] = {}
    if lang == "zh" and HAS_PYPINYIN:
        # Group contiguous Chinese characters into phrases for accurate polyphone resolution
        phrase_indices: List[int] = []
        phrase_chars: List[str] = []

        def flush_phrase() -> None:
            if not phrase_chars:
                return
            text = "".join(phrase_chars)
            pinyins = lazy_pinyin(text, style=Style.NORMAL, errors=lambda x: [x])
            if len(pinyins) == len(phrase_indices):
                for idx, py in zip(phrase_indices, pinyins):
                    zh_pinyin_map[idx] = py
            else:
                # Fallback char-by-char if lengths ever differ
                for idx, ch in zip(phrase_indices, phrase_chars):
                    zh_pinyin_map[idx] = lazy_pinyin(ch, style=Style.NORMAL)[0]
            phrase_indices.clear()
            phrase_chars.clear()

        for i, note in enumerate(notes):
            raw = (note.get("lyric") or "").strip()
            tok = normalize_lyric_token(raw)
            # Break phrase on large rest gaps
            if i > 0 and phrase_indices:
                prev = notes[i - 1]
                gap = note.get("position", 0) - (prev.get("position", 0) + prev.get("duration", 0))
                if gap > 240:
                    flush_phrase()
            if len(tok) == 1 and RE_HANZI.match(tok):
                phrase_indices.append(i)
                phrase_chars.append(tok)
            else:
                if tok not in ("+", "-", "+~", "+*"):
                    flush_phrase()
        flush_phrase()

    for i, note in enumerate(notes):
        raw_lyric = (note.get("lyric") or "").strip()
        tok = normalize_lyric_token(raw_lyric)

        # Check special / slur / rest / breath
        if (
            not raw_lyric
            or raw_lyric in SPECIAL_LYRICS
            or raw_lyric.startswith("+")
            or tok in SPECIAL_LYRICS
            or tok.startswith("+")
            or tok == "っ"
            or tok == "ッ"
        ):
            results[i] = {
                "lang": lang,
                "reading": tok or raw_lyric,
                "initial": "",
                "final": "",
                "group": "special",
                "has_consonant": False,
                "phoneme_count_est": 1 if tok not in ("", "+", "-") else 0,
            }
            continue

        # Decide effective note language
        eff_lang = lang
        if RE_HIRAGANA.search(tok) or RE_KATAKANA.search(tok):
            eff_lang = "ja"
        elif RE_HANZI.search(tok):
            eff_lang = "zh"

        if eff_lang == "zh":
            reading = zh_pinyin_map.get(i, "")
            if not reading:
                if RE_HANZI.search(tok) and HAS_PYPINYIN:
                    reading = lazy_pinyin(tok[0], style=Style.NORMAL)[0]
                elif RE_ASCII_ALPHA.match(tok):
                    reading = tok.lower()
                else:
                    reading = tok.lower()
            ini, fin = split_zh_pinyin(reading)
            if ini:
                grp = ZH_INITIAL_TO_GROUP.get(ini, "vowel")
                has_cons = True
                ph_cnt = 2
            else:
                grp = "vowel"
                has_cons = False
                ph_cnt = 1
            results[i] = {
                "lang": "zh",
                "reading": reading,
                "initial": ini,
                "final": fin,
                "group": grp,
                "has_consonant": has_cons,
                "phoneme_count_est": ph_cnt,
            }
        else:
            # Japanese: Kana or Romaji
            hira = katakana_to_hiragana(tok)
            # Handle trailing elongation ー or small っ
            hira_clean = hira.rstrip("ー")
            if hira_clean in KANA_TO_ROMAJI:
                rom = KANA_TO_ROMAJI[hira_clean]
            elif len(hira_clean) >= 2 and hira_clean[:2] in KANA_TO_ROMAJI:
                rom = KANA_TO_ROMAJI[hira_clean[:2]]
            elif len(hira_clean) >= 1 and hira_clean[0] in KANA_TO_ROMAJI:
                rom = KANA_TO_ROMAJI[hira_clean[0]]
            elif RE_ASCII_ALPHA.match(tok):
                rom = tok.lower()
            else:
                rom = tok.lower()

            if rom == "cl":
                results[i] = {
                    "lang": "ja",
                    "reading": "cl",
                    "initial": "",
                    "final": "cl",
                    "group": "special",
                    "has_consonant": False,
                    "phoneme_count_est": 1,
                }
                continue

            ini, fin = split_ja_romaji(rom)
            if ini:
                grp = JA_INITIAL_TO_GROUP.get(ini, "vowel")
                has_cons = True
                ph_cnt = 2
            else:
                grp = "vowel"
                has_cons = False
                ph_cnt = 1
            results[i] = {
                "lang": "ja",
                "reading": rom,
                "initial": ini,
                "final": fin,
                "group": grp,
                "has_consonant": has_cons,
                "phoneme_count_est": ph_cnt,
            }

    return results


def convert_ja_lyric(lyric: str, target: str) -> str:
    """Convert Japanese lyric token between 'hiragana', 'katakana', 'romaji'."""
    s = (lyric or "").strip()
    if not s or s in SPECIAL_LYRICS or s.startswith("+"):
        return lyric
    if target == "hiragana":
        if RE_KATAKANA.search(s):
            return katakana_to_hiragana(s)
        low = s.lower()
        if low in ROMAJI_TO_HIRAGANA:
            return ROMAJI_TO_HIRAGANA[low]
        return lyric
    if target == "katakana":
        hira = convert_ja_lyric(s, "hiragana")
        return hiragana_to_katakana(hira)
    if target == "romaji":
        hira = katakana_to_hiragana(s)
        if hira in KANA_TO_ROMAJI:
            return KANA_TO_ROMAJI[hira]
        return lyric
    return lyric


def get_groups_for_lang(lang: str) -> List[Dict[str, Any]]:
    if lang == "ja":
        return JA_GROUPS
    return ZH_GROUPS
