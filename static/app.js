/* OU-Tune Studio v2 · Minimalist OpenUtau DiffSinger Tuning Studio */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // =========================================================================
  // Application State
  // =========================================================================
  const state = {
    project: null,
    filePath: null,
    dirty: false,
    undoCount: 0,
    redoCount: 0,
    partIdx: 0,
    part: null,
    langOverride: "auto",
    unit: "ms",
    preview: null,
    previewMap: new Map(),
    selected: new Set(),
    activeNoteIdx: null,
    filter: "all",
    tableTab: "preview",
    searchQuery: "",
    auditFilter: "all",
    presets: [],
    profiles: [],
    activeProfileId: null,
    activeRecipe: "chorus_power",
    groupOffsets: {},
    enabledGroups: new Set(),
    // Reference audio waveform & envelope (C1 + A2 + Spectral Consonant Detection)
    refAudio: null, // { name, duration_ms, hop_ms, ref_db, peaks, env_db, spectral }
    showWave: true,
    audioOffsetMs: 0,
    alignMarkers: [], // [{idx, tick, conf, c_dur_ms}]
    tgText: null,
    tgName: "",
    // Hot reload dismissed state
    hotReloadDismissed: false,
    // Canvas viewport
    pxPerTick: 0.14,
    scrollTick: 0,
    hoverNoteIdx: null,
    dragBox: null,
    isPanning: false,
    panStartX: 0,
    panStartTick: 0,
  };

  let previewTimer = null;

  // =========================================================================
  // Helpers
  // =========================================================================
  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `请求失败 (${res.status})`);
    }
    return data;
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toastStack").appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s";
      setTimeout(() => el.remove(), 260);
    }, 2900);
  }

  function fmtOffset(val) {
    if (val === null || val === undefined) return "—";
    return val > 0 ? `+${val}` : `${val}`;
  }

  function ticksToMs(ticks, bpm) {
    return (ticks / 480) * (60000 / Math.max(bpm || 120, 1));
  }

  function msToTicks(ms, bpm) {
    return (ms / (60000 / Math.max(bpm || 120, 1))) * 480;
  }

  function midiToName(tone) {
    const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    return names[((tone % 12) + 12) % 12] + (Math.floor(tone / 12) - 1);
  }

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // =========================================================================
  // Header, Voicebank Badges & Hot Reload
  // =========================================================================
  function syncHeader(meta) {
    if (meta) {
      if (meta.file_path !== undefined) state.filePath = meta.file_path;
      if (meta.dirty !== undefined) state.dirty = meta.dirty;
      if (meta.undo_count !== undefined) state.undoCount = meta.undo_count;
      if (meta.redo_count !== undefined) state.redoCount = meta.redo_count;
    }
    const loaded = !!state.project;
    $("btnUndo").disabled = state.undoCount === 0;
    $("btnRedo").disabled = state.redoCount === 0;
    $("undoCount").textContent = state.undoCount > 0 ? `${state.undoCount}` : "";
    $("btnSaveLocal").disabled = !loaded;
    $("btnMoreMenu").disabled = !loaded;
    $("btnBackups").disabled = !state.filePath;
    $("partPickerWrap").classList.toggle("hidden", !loaded);
    $("welcomeOverlay").classList.toggle("hidden", loaded);
    $("canvasLegend").classList.toggle("hidden", !loaded);

    const dot = $("dirtyDot");
    dot.className = "status-dot" + (state.dirty ? " dirty" : loaded ? " loaded" : "");

    if (loaded) {
      const p = state.project;
      const shortName = state.filePath
        ? state.filePath.split(/[\\/]/).pop()
        : p.uploaded_filename || p.name;
      $("projectTitle").textContent = shortName;
      $("projectMeta").textContent = `${p.bpm} BPM`;
      if (state.filePath) $("localPathInput").value = state.filePath;
    } else {
      $("projectTitle").textContent = "打开工程文件";
      $("projectMeta").textContent = "";
      $("vbCapsStrip").classList.add("hidden");
    }
  }

  function renderVoicebankCaps(vb) {
    const strip = $("vbCapsStrip");
    if (!vb || !vb.capabilities) {
      strip.classList.add("hidden");
      return;
    }
    const caps = vb.capabilities;
    const keys = ["voic", "brec", "genc", "velc", "ene", "tenc"];
    strip.innerHTML = keys
      .map(
        (k) =>
          `<span class="cap-pill ${caps[k] ? "cap-on" : "cap-off"}" title="${k.toUpperCase()} ${
            caps[k] ? "当前声库支持" : "当前声库未训练"
          }">${k.toUpperCase()}</span>`
      )
      .join("");
    strip.classList.remove("hidden");

    $("vbInfoCard").querySelector(".vb-info-title").textContent = `声库：${vb.singer || "未指定"}`;
    $("vbInfoDesc").textContent = vb.hint || "";
  }

  async function pollFileWatch() {
    if (!state.filePath) return;
    try {
      const data = await api("/api/file-watch");
      if (data.changed_on_disk && !state.hotReloadDismissed) {
        $("hotReloadBar").classList.remove("hidden");
        document.body.classList.add("has-hotbar");
      }
    } catch (_) {}
  }

  // =========================================================================
  // Project Discovery, Drawer & Loading
  // =========================================================================
  function openDrawer(show) {
    $("projectDrawer").classList.toggle("hidden", !show);
    if (show) refreshDiscovered();
  }

  async function refreshDiscovered() {
    const list = $("discoveredList");
    const quick = $("welcomeQuickList");
    try {
      const data = await api("/api/discover");
      const files = data.files || [];
      if (!files.length) {
        list.innerHTML = `<div class="empty-soft">暂未扫描到 .ustx 文件，请拖拽或粘贴路径打开</div>`;
        quick.innerHTML = "";
        return;
      }
      list.innerHTML = files
        .map((f) => {
          const active = state.filePath && state.filePath.toLowerCase() === f.path.toLowerCase();
          return `
            <div class="file-item ${active ? "active" : ""}" data-path="${escHtml(f.path)}">
              <div class="file-item-name">${escHtml(f.name)}</div>
              <div class="file-item-dir">${escHtml(f.folder)}</div>
            </div>`;
        })
        .join("");
      list.querySelectorAll(".file-item").forEach((el) => {
        el.addEventListener("click", () => {
          openDrawer(false);
          loadLocalPath(el.dataset.path);
        });
      });

      quick.innerHTML = files
        .slice(0, 4)
        .map(
          (f) => `<button class="quick-file-chip" data-path="${escHtml(f.path)}">${escHtml(f.name)}</button>`
        )
        .join("");
      quick.querySelectorAll(".quick-file-chip").forEach((btn) => {
        btn.addEventListener("click", () => loadLocalPath(btn.dataset.path));
      });
    } catch (e) {
      list.innerHTML = `<div class="empty-soft">${escHtml(e.message)}</div>`;
    }
  }

  async function loadLocalPath(path) {
    if (!path) return;
    try {
      const data = await api("/api/load-path", { method: "POST", body: JSON.stringify({ path }) });
      state.project = data.project;
      state.partIdx = 0;
      state.selected.clear();
      state.activeNoteIdx = null;
      state.activeProfileId = null;
      state.hotReloadDismissed = false;
      $("hotReloadBar").classList.add("hidden");
      document.body.classList.remove("has-hotbar");
      syncHeader(data);
      renderPartDropdown();
      await loadPart(0, true);
      toast(`已打开：${data.project.name}`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    try {
      const buf = new Uint8Array(await file.arrayBuffer());
      let bin = "";
      for (let i = 0; i < buf.length; i += 0x8000) {
        bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      }
      const content_b64 = btoa(bin);
      const data = await api("/api/load-upload", {
        method: "POST",
        body: JSON.stringify({ filename: file.name, content_b64 }),
      });
      state.project = data.project;
      state.partIdx = 0;
      state.selected.clear();
      state.activeNoteIdx = null;
      state.activeProfileId = null;
      syncHeader(data);
      renderPartDropdown();
      await loadPart(0, true);
      toast(`已加载：${file.name}`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  function renderPartDropdown() {
    const sel = $("partSelect");
    if (!state.project) return;
    sel.innerHTML = state.project.voice_parts
      .map(
        (vp) =>
          `<option value="${vp.index}" ${vp.index === state.partIdx ? "selected" : ""}>${escHtml(vp.name)} (${
            vp.detected_lang.toUpperCase()
          } · ${vp.tuned_count}/${vp.note_count})</option>`
      )
      .join("");
  }

  async function loadPart(idx, resetViewport = false) {
    if (!state.project) return;
    state.partIdx = idx;
    renderPartDropdown();
    try {
      const gap = parseInt($("cPhraseGap").value, 10) || 120;
      const data = await api(
        `/api/part?part_idx=${idx}&lang=${encodeURIComponent(state.langOverride)}&phrase_gap_ticks=${gap}`
      );
      state.part = data.part;
      syncHeader(data);
      updatePartUI(resetViewport);
      schedulePreview();
    } catch (e) {
      toast(e.message, "err");
    }
  }

  function updatePartUI(resetViewport = false) {
    const part = state.part;
    if (!part) return;
    const s = part.stats;
    renderVoicebankCaps(part.voicebank);
    renderAudit(part.audit);

    $("partStatsInline").textContent = `共 ${s.total} 字 · 已调 ${s.tuned} · ${s.phrase_count} 句`;
    const ms100 = ticksToMs(100, part.bpm).toFixed(0);
    $("bpmHelper").textContent = `BPM ${part.bpm} · 100t ≈ ${ms100}ms`;

    // Smart direction guard: if existing tuned notes are predominantly positive, warn against negative advance!
    const notice = $("learnResult");
    if (s.tuned >= 5 && s.offset_median > 15 && !state.activeProfileId) {
      notice.classList.remove("hidden");
      notice.innerHTML = `检测到当前轨已有 <strong>${s.tuned}</strong> 个手调音符偏向<strong>正数 (+)</strong>（中位 <b>+${Math.round(
        s.offset_median
      )}t</b>，向右收紧声母）。建议点上方「<strong>学习已手调</strong>」，避免点负数提前导致声母撞进前一元音。`;
    }

    rebuildGroupSliders(part.groups, s.group_counts);

    if (resetViewport && part.notes.length) {
      state.scrollTick = Math.max(0, part.notes[0].position - 480);
    }

    updateSelectionChip();
    renderInspector();
    renderTable();
    drawCanvas();
  }

  // =========================================================================
  // Consonant Alignment Controls, Quick Moods & Voicebank Profiles (B1)
  // =========================================================================
  function defaultOffsetForGroup(gid, unit) {
    const msDefaults = {
      fricative: -45,
      affricate: -40,
      stop_aspirated: -35,
      stop_voiceless: -32,
      stop_unaspirated: -22,
      stop_voiced: -20,
      nasal_liquid: -18,
      semivowel: -15,
      vowel: 0,
    };
    const ms = msDefaults[gid] ?? -25;
    if (unit === "ms") return ms;
    const bpm = state.part ? state.part.bpm : 120;
    return Math.round(msToTicks(ms, bpm));
  }

  function applyQuickMood(mood) {
    const lang = state.part ? state.part.lang : "zh";
    if (mood === "advance_std") {
      setUnit("ms", false);
      applyParamsToUI({
        mode: "set",
        scope: $("cProtectTuned").checked ? "untuned_only" : "all",
        unit: "ms",
        use_groups: true,
        global_offset: -30,
        phrase_start_mode: "same",
        group_offsets:
          lang === "ja"
            ? { fricative: -45, affricate: -40, stop_voiceless: -32, stop_voiced: -20, nasal_liquid: -18, semivowel: -15 }
            : { fricative: -45, affricate: -40, stop_aspirated: -35, stop_unaspirated: -22, nasal_liquid: -18, semivowel: -15 },
      });
      toast("已切换为「标准提前」清晰咬字方案", "info");
    } else if (mood === "advance_fast") {
      setUnit("ms", false);
      applyParamsToUI({
        mode: "set",
        scope: $("cProtectTuned").checked ? "untuned_only" : "all",
        unit: "ms",
        use_groups: true,
        global_offset: -48,
        phrase_start_mode: "same",
        group_offsets:
          lang === "ja"
            ? { fricative: -65, affricate: -55, stop_voiceless: -45, stop_voiced: -30, nasal_liquid: -25, semivowel: -20 }
            : { fricative: -65, affricate: -55, stop_aspirated: -45, stop_unaspirated: -30, nasal_liquid: -25, semivowel: -20 },
      });
      toast("已切换为「快歌强提前」防拖拍方案", "info");
    } else if (mood === "tighten") {
      setUnit("ticks", false);
      applyParamsToUI({
        mode: "set",
        scope: $("cProtectTuned").checked ? "untuned_only" : "all",
        unit: "ticks",
        use_groups: true,
        global_offset: 75,
        phrase_start_mode: "custom",
        phrase_start_offset: lang === "ja" ? 500 : 180,
        group_offsets:
          lang === "ja"
            ? { fricative: 75, affricate: 60, stop_voiceless: 65, stop_voiced: 45, nasal_liquid: 80, semivowel: 80 }
            : { fricative: 100, affricate: 90, stop_aspirated: 80, stop_unaspirated: 65, nasal_liquid: 70, semivowel: 95 },
      });
      toast("已切换为「向右收紧」方案（适合 dsdur 辅音偏长）", "info");
    }
  }

  function setUnit(u, resetVals = true) {
    state.unit = u;
    $("unitBtnMs").classList.toggle("active", u === "ms");
    $("unitBtnTick").classList.toggle("active", u === "ticks");
    const minV = u === "ms" ? -200 : -450;
    const maxV = u === "ms" ? 320 : 800;
    $("cGlobalRange").min = minV;
    $("cGlobalRange").max = maxV;
    $("cPhraseRange").min = minV;
    $("cPhraseRange").max = u === "ms" ? 500 : 900;
    if (resetVals && state.part) {
      state.groupOffsets = {};
      rebuildGroupSliders(state.part.groups, state.part.stats.group_counts);
      schedulePreview();
    }
  }

  function rebuildGroupSliders(groups, counts) {
    const unit = state.unit;
    const minV = unit === "ms" ? -220 : -500;
    const maxV = unit === "ms" ? 400 : 900;
    const list = $("groupSlidersList");
    const prevVals = { ...state.groupOffsets };
    list.innerHTML = "";

    groups.forEach((g) => {
      const gid = g.id;
      if (gid === "vowel") return;
      const cnt = counts[gid] || 0;
      const val = prevVals[gid] !== undefined ? prevVals[gid] : defaultOffsetForGroup(gid, unit);
      state.groupOffsets[gid] = val;
      if (!state.enabledGroups.size || state.enabledGroups.has(gid)) state.enabledGroups.add(gid);
      const checked = state.enabledGroups.has(gid);

      const row = document.createElement("div");
      row.innerHTML = `
        <div class="slider-head">
          <label class="chk"><input type="checkbox" class="grp-enable" data-gid="${gid}" ${checked ? "checked" : ""}/><span>${escHtml(g.label)}</span></label>
          <span class="mono muted">${cnt}字 · ${unit}</span>
        </div>
        <div class="slider-line">
          <input type="range" class="grp-range" data-gid="${gid}" min="${minV}" max="${maxV}" step="1" value="${val}" />
          <input type="number" class="grp-num" data-gid="${gid}" step="1" value="${val}" />
        </div>`;
      list.appendChild(row);
    });

    list.querySelectorAll(".grp-enable").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) state.enabledGroups.add(cb.dataset.gid);
        else state.enabledGroups.delete(cb.dataset.gid);
        state.activeProfileId = null;
        schedulePreview();
      });
    });
    list.querySelectorAll(".grp-range").forEach((rng) => {
      rng.addEventListener("input", () => {
        const gid = rng.dataset.gid;
        const v = Number(rng.value);
        state.groupOffsets[gid] = v;
        state.activeProfileId = null;
        const num = list.querySelector(`.grp-num[data-gid="${gid}"]`);
        if (num) num.value = v;
        schedulePreview();
      });
    });
    list.querySelectorAll(".grp-num").forEach((num) => {
      num.addEventListener("input", () => {
        const gid = num.dataset.gid;
        const v = Number(num.value || 0);
        state.groupOffsets[gid] = v;
        state.activeProfileId = null;
        const rng = list.querySelector(`.grp-range[data-gid="${gid}"]`);
        if (rng) rng.value = Math.max(Number(rng.min), Math.min(Number(rng.max), v));
        schedulePreview();
      });
    });
  }

  function gatherConsonantParams() {
    const includeVowel = $("cIncludeVowel").checked;
    const enabled = Array.from(state.enabledGroups);
    if (includeVowel && !enabled.includes("vowel")) enabled.push("vowel");
    return {
      lang: state.langOverride,
      mode: $("cMode").value,
      scope: $("cScope").value,
      selected_indices: Array.from(state.selected),
      unit: state.unit,
      target_index: parseInt($("cTargetIdx").value, 10) || 0,
      use_groups: $("cUseGroups").checked,
      global_offset: Number($("cGlobalNum").value || 0),
      group_offsets: { ...state.groupOffsets, vowel: includeVowel ? Number($("cGlobalNum").value || 0) : 0 },
      enabled_groups: enabled,
      include_vowel: includeVowel,
      phrase_gap_ticks: parseInt($("cPhraseGap").value, 10) || 120,
      phrase_start_mode: $("cPhraseMode").value,
      phrase_start_offset: Number($("cPhraseNum").value || 0),
      scale_short_notes: $("cScaleShort").checked,
      short_note_threshold: parseInt($("cShortThresh").value, 10) || 240,
      clamp_to_prev_note: $("cClampPrev").checked,
    };
  }

  function applyParamsToUI(params) {
    if (!params) return;
    state.activeProfileId = null;
    if (params.mode) $("cMode").value = params.mode;
    if (params.scope) {
      $("cScope").value = params.scope;
      $("cProtectTuned").checked = params.scope === "untuned_only";
    }
    if (params.unit) setUnit(params.unit, false);
    if (params.use_groups !== undefined) $("cUseGroups").checked = !!params.use_groups;
    if (params.global_offset !== undefined) {
      $("cGlobalNum").value = params.global_offset;
      $("cGlobalRange").value = Math.max(Number($("cGlobalRange").min), Math.min(Number($("cGlobalRange").max), params.global_offset));
    }
    if (params.phrase_start_mode) $("cPhraseMode").value = params.phrase_start_mode;
    if (params.phrase_start_offset !== undefined) {
      $("cPhraseNum").value = params.phrase_start_offset;
      $("cPhraseRange").value = params.phrase_start_offset;
    }
    if (params.include_vowel !== undefined) $("cIncludeVowel").checked = !!params.include_vowel;
    if (params.group_offsets) {
      state.groupOffsets = { ...params.group_offsets };
      state.enabledGroups = new Set(Object.keys(params.group_offsets).filter((k) => k !== "vowel"));
    }
    syncConsonantVisibility();
    if (state.part) rebuildGroupSliders(state.part.groups, state.part.stats.group_counts);
    schedulePreview();
  }

  function syncConsonantVisibility() {
    const phraseMode = $("cPhraseMode").value;
    $("phraseCustomBox").classList.toggle("hidden", phraseMode !== "custom");
    $("mainOffsetLabel").textContent = $("cUseGroups").checked
      ? `整体微调基准（已启用按声母分档 · ${state.unit}）`
      : `全局统一声母偏移 (${state.unit})`;
  }

  function schedulePreview() {
    if (!state.part) return;
    clearTimeout(previewTimer);
    previewTimer = setTimeout(runPreview, 110);
  }

  async function runPreview() {
    if (!state.part) return;
    try {
      if (state.activeProfileId) {
        await runProfilePreview();
        return;
      }
      const params = gatherConsonantParams();
      const data = await api("/api/consonant/preview", {
        method: "POST",
        body: JSON.stringify({ part_idx: state.partIdx, params }),
      });
      setPreviewData(data.preview);
    } catch (e) {
      $("previewSummary").textContent = `预览错误: ${e.message}`;
    }
  }

  function setPreviewData(prev) {
    state.preview = prev;
    state.previewMap = new Map((prev.changes || []).map((c) => [c.idx, c]));
    const cnt = prev.changed_count || 0;
    const sk = prev.skipped || {};
    $("pillChangedCnt").textContent = cnt;
    $("tblPreviewCnt").textContent = cnt;
    $("btnApplyConsonant").disabled = cnt === 0;
    $("previewSummary").textContent =
      cnt > 0
        ? `实时预览：将调整 ${cnt} 个音符（保护已调 ${sk.scope_protected || 0} · 跳过元音 ${sk.vowel || 0}）`
        : `当前条件无变更（已保护 ${sk.scope_protected || 0} 个手调音符）`;
    renderTable();
    drawCanvas();
  }

  async function applyConsonant() {
    if (!state.part) return;
    try {
      if (state.activeProfileId) {
        await applySelectedProfile();
        return;
      }
      const params = gatherConsonantParams();
      const data = await api("/api/consonant/apply", {
        method: "POST",
        body: JSON.stringify({ part_idx: state.partIdx, params }),
      });
      state.project = data.project;
      state.part = data.part;
      syncHeader(data);
      renderPartDropdown();
      updatePartUI(false);
      await runPreview();
      toast(`已调整 ${data.result.changed_count} 个音符声母（Ctrl+Z 可撤回）`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function learnFromManual() {
    if (!state.part) return toast("请先打开一个 .ustx 工程", "err");
    try {
      const gap = parseInt($("cPhraseGap").value, 10) || 120;
      const data = await api("/api/consonant/learn", {
        method: "POST",
        body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride, phrase_gap_ticks: gap }),
      });
      const L = data.learned;
      const box = $("learnResult");
      box.classList.remove("hidden");
      if (!L.ok) {
        box.textContent = L.message;
        return toast(L.message, "err");
      }
      box.innerHTML = `<strong>${escHtml(L.message)}</strong><div style="margin-top:3px;opacity:0.85">已自动填入参数并开启「保护已手调」，直接点下方「应用声母调整」即可推广到全曲未调音符。</div>`;
      applyParamsToUI({
        mode: "set",
        scope: "untuned_only",
        unit: "ticks",
        use_groups: true,
        global_offset: L.global_offset,
        group_offsets: L.group_offsets,
        phrase_start_mode: L.phrase_start_mode,
        phrase_start_offset: L.phrase_start_offset,
        include_vowel: L.include_vowel,
      });
      toast("已学会你的手调习惯！确认预览后一键应用即可", "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  // Cross-project Voicebank Profiles (B1)
  async function loadProfiles() {
    try {
      const data = await api("/api/profiles");
      state.profiles = data.profiles || [];
      renderProfiles();
    } catch (_) {}
  }

  function renderProfiles() {
    const box = $("profilesList");
    if (!state.profiles.length) {
      box.innerHTML = `<div class="empty-soft">暂无保存的声库档案。打开一首已调好的工程，点「保存当前轨」即可建档。</div>`;
      $("profileApplyBar").classList.add("hidden");
      return;
    }
    box.innerHTML = state.profiles
      .map(
        (p) => `
      <div class="prof-item ${state.activeProfileId === p.id ? "active" : ""}" data-id="${escHtml(p.id)}">
        <div>
          <div style="font-weight:600;font-size:12px">${escHtml(p.name)}</div>
          <div class="prof-meta">${escHtml(p.singer || p.lang.toUpperCase())} · ${p.sample_count}样本 · 连音${fmtOffset(p.connected_median)}t</div>
        </div>
        <button class="icon-mini btn-del-prof" data-id="${escHtml(p.id)}" title="删除档案">✕</button>
      </div>`
      )
      .join("");

    box.querySelectorAll(".prof-item").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.classList.contains("btn-del-prof")) return;
        state.activeProfileId = el.dataset.id;
        renderProfiles();
        $("profileApplyBar").classList.remove("hidden");
        runProfilePreview();
      });
    });
    box.querySelectorAll(".btn-del-prof").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = btn.dataset.id;
        const data = await api(`/api/profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
        state.profiles = data.profiles || [];
        if (state.activeProfileId === id) {
          state.activeProfileId = null;
          $("profileApplyBar").classList.add("hidden");
          schedulePreview();
        }
        renderProfiles();
        toast("已删除声库档案", "info");
      });
    });
  }

  async function saveCurrentAsProfile() {
    if (!state.part) return toast("请先加载工程", "err");
    const name = $("profNameInput").value.trim() || `${state.part.singer} 手调档案`;
    try {
      const data = await api("/api/profiles", {
        method: "POST",
        body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride, name }),
      });
      state.profiles = data.profiles || [];
      $("profNameInput").value = "";
      renderProfiles();
      toast(`已保存跨工程声库档案「${data.profile.name}」（${data.profile.sample_count} 个精细样本）`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function runProfilePreview() {
    if (!state.part || !state.activeProfileId) return;
    try {
      const data = await api("/api/profiles/preview", {
        method: "POST",
        body: JSON.stringify({
          part_idx: state.partIdx,
          lang: state.langOverride,
          profile_id: state.activeProfileId,
          scope: $("cScope").value,
          selected_indices: Array.from(state.selected),
          strength: Number($("profStrength").value || 100) / 100,
          adapt_bpm: $("profAdaptBpm").checked,
          clamp_prev: $("cClampPrev").checked,
        }),
      });
      setPreviewData(data.preview);
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function applySelectedProfile() {
    if (!state.part || !state.activeProfileId) return;
    try {
      const data = await api("/api/profiles/apply", {
        method: "POST",
        body: JSON.stringify({
          part_idx: state.partIdx,
          lang: state.langOverride,
          profile_id: state.activeProfileId,
          scope: $("cScope").value,
          selected_indices: Array.from(state.selected),
          strength: Number($("profStrength").value || 100) / 100,
          adapt_bpm: $("profAdaptBpm").checked,
          clamp_prev: $("cClampPrev").checked,
        }),
      });
      state.project = data.project;
      state.part = data.part;
      state.activeProfileId = null;
      $("profileApplyBar").classList.add("hidden");
      syncHeader(data);
      renderPartDropdown();
      updatePartUI(false);
      await runPreview();
      toast(`已套用声库档案：更新 ${data.result.changed_count} 个音符`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  // =========================================================================
  // Reference Audio Decode (Client-side Web Audio -> Waveform + RMS Envelope)
  // =========================================================================
  async function loadReferenceAudioFile(file) {
    if (!file) return;
    $("audioDropText").textContent = `⏳ 正在解析 ${file.name}...`;
    try {
      const arrayBuf = await file.arrayBuffer();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const audioBuf = await ctx.decodeAudioData(arrayBuf);
      const sr = audioBuf.sampleRate;
      const len = audioBuf.length;
      const chCount = audioBuf.numberOfChannels;

      // Mix to mono Float32Array
      const mono = new Float32Array(len);
      for (let c = 0; c < chCount; c++) {
        const ch = audioBuf.getChannelData(c);
        for (let i = 0; i < len; i++) mono[i] += ch[i] / chCount;
      }
      ctx.close();

      // Compute 20ms hop peaks + RMS dB envelope
      const hopMs = 20;
      const hop = Math.max(1, Math.round((sr * hopMs) / 1000));
      const nFrames = Math.max(1, Math.floor(len / hop));
      const peaks = new Array(nFrames);
      const envDb = new Array(nFrames);
      const activeDbs = [];

      for (let f = 0; f < nFrames; f++) {
        let pk = 0;
        let sumSq = 0;
        const base = f * hop;
        for (let k = 0; k < hop; k++) {
          const v = mono[base + k];
          const av = Math.abs(v);
          if (av > pk) pk = av;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / hop + 1e-12);
        const db = 20 * Math.log10(Math.max(rms, 1e-5));
        peaks[f] = Number(pk.toFixed(4));
        envDb[f] = Number(db.toFixed(2));
        if (db > -45) activeDbs.push(db);
      }

      activeDbs.sort((a, b) => a - b);
      const refDb = activeDbs.length > 10 ? activeDbs[Math.floor(activeDbs.length * 0.65)] : -18;
      const durationMs = Math.round((len / sr) * 1000);

      // Also compute 10ms multi-band spectral features (low 180-1700Hz, high >2500Hz, ZCR, RMS)
      // using fast 1st-order cascaded digital filters in a single linear pass!
      const hopSpecMs = 10;
      const hopSpec = Math.max(1, Math.round((sr * hopSpecMs) / 1000));
      const nSpec = Math.max(1, Math.floor(len / hopSpec));
      const spRms = new Array(nSpec);
      const spLow = new Array(nSpec);
      const spHigh = new Array(nSpec);
      const spZcr = new Array(nSpec);

      const dt = 1.0 / sr;
      const aHpLow = 1.0 / (1.0 + 2 * Math.PI * 180 * dt);
      const aLpLow = (2 * Math.PI * 1700 * dt) / (1.0 + 2 * Math.PI * 1700 * dt);
      const aHpHi = 1.0 / (1.0 + 2 * Math.PI * 2500 * dt);

      let lp1 = 0, hpLowPrev = 0, xPrev = 0;
      let hpHi1 = 0, hpHi2 = 0, hpHiPrev1 = 0;

      for (let f = 0; f < nSpec; f++) {
        let sAll = 0, sLo = 0, sHi = 0, zc = 0;
        const base = f * hopSpec;
        for (let k = 0; k < hopSpec; k++) {
          const x = mono[base + k];
          sAll += x * x;
          if (k > 0 && (x >= 0) !== (mono[base + k - 1] >= 0)) zc++;
          // Low-mid vowel band (180..1700 Hz)
          const hpL = aHpLow * (hpLowPrev + x - xPrev);
          hpLowPrev = hpL;
          lp1 = lp1 + aLpLow * (hpL - lp1);
          sLo += lp1 * lp1;
          // High consonant band (>2500 Hz, 2-stage HPF for sharper rejection of vowels)
          const h1 = aHpHi * (hpHi1 + x - xPrev);
          const h2 = aHpHi * (hpHi2 + h1 - hpHiPrev1);
          hpHiPrev1 = h1;
          hpHi1 = h1;
          hpHi2 = h2;
          sHi += h2 * h2;
          xPrev = x;
        }
        spRms[f] = Number((20 * Math.log10(Math.max(Math.sqrt(sAll / hopSpec + 1e-12), 1e-5))).toFixed(2));
        spLow[f] = Number((20 * Math.log10(Math.max(Math.sqrt(sLo / hopSpec + 1e-12), 1e-5))).toFixed(2));
        spHigh[f] = Number((20 * Math.log10(Math.max(Math.sqrt(sHi / hopSpec + 1e-12), 1e-5))).toFixed(2));
        spZcr[f] = Number((zc / hopSpec).toFixed(4));
      }

      const envelope = {
        name: file.name,
        sample_rate: sr,
        duration_ms: durationMs,
        hop_ms: hopMs,
        ref_db: Number(refDb.toFixed(2)),
        peaks,
        env_db: envDb,
        spectral: { hop_ms: hopSpecMs, rms_db: spRms, low_db: spLow, high_db: spHigh, zcr: spZcr },
      };
      state.refAudio = envelope;
      state.showWave = true;
      state.alignMarkers = [];
      $("btnDetectConsApply").classList.add("hidden");

      // Sync envelope to backend for imprinting
      await api("/api/audio/set-envelope", {
        method: "POST",
        body: JSON.stringify({ envelope }),
      });

      $("audioDropText").textContent = `${file.name} (${(durationMs / 1000).toFixed(1)}s)`;
      $("audioControls").classList.remove("hidden");
      $("btnToggleWave").classList.remove("hidden");
      $("btnToggleWave").textContent = "波形: 开";
      drawCanvas();
      toast(`已加载参考波形：${file.name}`, "ok");
    } catch (e) {
      $("audioDropText").textContent = "选择或拖入参考干声 (.wav / .mp3 / .flac)";
      toast(`音频解码失败：${e.message}`, "err");
    }
  }

  // =========================================================================
  // Full-Track Health Audit (B2) & One-Click Polyphone Switcher
  // =========================================================================
  function renderAudit(audit) {
    if (!audit) return;
    const c = audit.counts || {};
    const otherCnt = (c.overlap || 0) + (c.pitch_range || 0);
    $("acAll").textContent = audit.total || 0;
    $("acPoly").textContent = c.polyphone || 0;
    $("acMiss").textContent = c.missing_dict || 0;
    $("acSwal").textContent = c.short_swallow || 0;
    $("acOther").textContent = otherCnt;

    const badge = $("auditBadge");
    const urgent = (c.polyphone || 0) + (c.missing_dict || 0) + (c.overlap || 0);
    badge.textContent = urgent;
    badge.classList.toggle("hidden", urgent === 0);

    $("auditSummaryText").textContent = audit.total ? `${audit.total} 项待确认` : "无异常";

    const list = $("auditList");
    const filtered = (audit.issues || []).filter((iss) => {
      if (state.auditFilter === "all") return true;
      if (state.auditFilter === "other") return iss.type === "overlap" || iss.type === "pitch_range";
      return iss.type === state.auditFilter;
    });

    if (!filtered.length) {
      list.innerHTML = `<div class="empty-soft">当前分类下没有发现问题</div>`;
      return;
    }

    list.innerHTML = filtered
      .slice(0, 120)
      .map((iss) => {
        const candsHtml =
          iss.candidates && iss.candidates.length
            ? `<div class="poly-pills">${iss.candidates
                .map(
                  (py) =>
                    `<button class="poly-btn ${py === iss.current_reading ? "cur" : ""}" data-idx="${iss.idx}" data-py="${escHtml(
                      py
                    )}">${escHtml(py)}</button>`
                )
                .join("")}</div>`
            : "";
        return `
          <div class="audit-item" data-idx="${iss.idx}">
            <div class="audit-top">
              <span>#${iss.idx + 1} ${escHtml(iss.title)}</span>
              <span class="sev-dot ${iss.severity === "error" ? "sev-err" : iss.severity === "warn" ? "sev-warn" : "sev-info"}"></span>
            </div>
            <div class="audit-sub">${escHtml(iss.detail)}</div>
            ${candsHtml}
          </div>`;
      })
      .join("");

    list.querySelectorAll(".audit-item").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.classList.contains("poly-btn")) return;
        scrollToNote(parseInt(el.dataset.idx, 10));
      });
    });

    list.querySelectorAll(".poly-btn").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const noteIdx = parseInt(btn.dataset.idx, 10);
        const py = btn.dataset.py;
        await quickUpdateNoteLyric(noteIdx, py);
      });
    });
  }

  async function quickUpdateNoteLyric(noteIdx, newLyric) {
    try {
      const data = await api("/api/note/update", {
        method: "POST",
        body: JSON.stringify({
          part_idx: state.partIdx,
          note_idx: noteIdx,
          lang: state.langOverride,
          payload: { lyric: newLyric },
        }),
      });
      state.project = data.project;
      state.part = data.part;
      syncHeader(data);
      renderPartDropdown();
      updatePartUI(false);
      await runPreview();
      toast(`已将音符 #${noteIdx + 1} 读音改为「${newLyric}」`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  // =========================================================================
  // Interactive Piano Roll Canvas + Background Waveform Overlay (C1)
  // =========================================================================
  function getNoteMatchesFilter(n) {
    if (state.filter === "untuned") return n.offset0 === null;
    if (state.filter === "tuned") return n.offset0 !== null;
    if (state.filter === "phrase_start") return n.is_phrase_start;
    if (state.filter === "changed") return state.previewMap.has(n.idx);
    return true;
  }

  function getCanvasMetrics() {
    const canvas = $("pianoCanvas");
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, rect.width);
    const h = Math.max(220, rect.height);
    const headerH = 24;
    const laneH = Math.max(82, Math.round(h * 0.28));
    const rollH = h - headerH - laneH;
    const notes = state.part ? state.part.notes : [];

    let minTone = 52;
    let maxTone = 76;
    if (notes.length) {
      let lo = 127;
      let hi = 0;
      for (const n of notes) {
        if (n.tone < lo) lo = n.tone;
        if (n.tone > hi) hi = n.tone;
      }
      minTone = Math.max(24, lo - 2);
      maxTone = Math.min(108, hi + 2);
      if (maxTone - minTone < 12) {
        minTone -= 4;
        maxTone += 4;
      }
    }
    const rowH = Math.max(11, Math.min(24, rollH / (maxTone - minTone + 1)));
    return { w, h, headerH, rollH, laneH, minTone, maxTone, rowH };
  }

  function tickToX(tick) {
    return (tick - state.scrollTick) * state.pxPerTick + 44;
  }
  function xToTick(x) {
    return (x - 44) / state.pxPerTick + state.scrollTick;
  }
  function toneToY(tone, m) {
    return m.headerH + (m.maxTone - tone) * m.rowH;
  }

  function drawCanvas() {
    const canvas = $("pianoCanvas");
    const dpr = window.devicePixelRatio || 1;
    const m = getCanvasMetrics();
    if (canvas.width !== Math.round(m.w * dpr) || canvas.height !== Math.round(m.h * dpr)) {
      canvas.width = Math.round(m.w * dpr);
      canvas.height = Math.round(m.h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Canvas bg
    ctx.fillStyle = "#090b10";
    ctx.fillRect(0, 0, m.w, m.h);

    const blackKeys = new Set([1, 3, 6, 8, 10]);
    for (let t = m.minTone; t <= m.maxTone; t++) {
      const y = toneToY(t, m);
      if (y + m.rowH < m.headerH || y > m.headerH + m.rollH) continue;
      ctx.fillStyle = blackKeys.has(((t % 12) + 12) % 12) ? "#0c1018" : "#101521";
      ctx.fillRect(44, y, m.w - 44, m.rowH);
      ctx.strokeStyle = t % 12 === 0 ? "rgba(56,189,248,0.16)" : "rgba(255,255,255,0.035)";
      ctx.beginPath();
      ctx.moveTo(44, y + m.rowH);
      ctx.lineTo(m.w, y + m.rowH);
      ctx.stroke();

      ctx.fillStyle = blackKeys.has(((t % 12) + 12) % 12) ? "#131926" : "#192132";
      ctx.fillRect(0, y, 44, m.rowH - 0.5);
      if (t % 12 === 0 || m.rowH >= 14) {
        ctx.fillStyle = t % 12 === 0 ? "#7dd3fc" : "#5e6d88";
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(midiToName(t), 5, y + m.rowH - 3);
      }
    }

    // Bar & Beat grid
    const barTicks = (state.project ? state.project.beat_per_bar : 4) * 480;
    const visStart = Math.max(0, Math.floor(xToTick(44) / 480) * 480);
    const visEnd = xToTick(m.w) + 480;

    ctx.fillStyle = "#10141f";
    ctx.fillRect(0, 0, m.w, m.headerH);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.beginPath();
    ctx.moveTo(0, m.headerH);
    ctx.lineTo(m.w, m.headerH);
    ctx.stroke();

    for (let tk = visStart; tk <= visEnd; tk += 480) {
      const x = tickToX(tk);
      if (x < 44) continue;
      const isBar = tk % barTicks === 0;
      ctx.strokeStyle = isBar ? "rgba(255,255,255,0.12)" : "rgba(255,255,255,0.035)";
      ctx.beginPath();
      ctx.moveTo(x, m.headerH);
      ctx.lineTo(x, m.h);
      ctx.stroke();
      if (isBar) {
        ctx.fillStyle = "#8291ac";
        ctx.font = "10.5px Consolas, monospace";
        ctx.fillText(`${Math.floor(tk / barTicks) + 1}`, x + 5, 16);
      }
    }

    // C1: Translucent Reference Vocal Waveform Overlay behind Piano Roll!
    if (state.refAudio && state.showWave && state.part) {
      const bpm = state.part.bpm || 120;
      const partPos = state.project ? (state.project.voice_parts[state.partIdx]?.position || 0) : 0;
      const peaks = state.refAudio.peaks;
      const hopMs = state.refAudio.hop_ms || 20;
      const centerY = m.headerH + m.rollH * 0.5;
      const maxH = m.rollH * 0.42;

      ctx.save();
      ctx.fillStyle = "rgba(167, 139, 250, 0.16)";
      ctx.strokeStyle = "rgba(167, 139, 250, 0.32)";
      for (let px = 44; px < m.w; px += 2) {
        const tk = xToTick(px);
        const ms = ticksToMs(partPos + tk, bpm) - state.audioOffsetMs;
        const fIdx = Math.round(ms / hopMs);
        if (fIdx >= 0 && fIdx < peaks.length) {
          const amp = peaks[fIdx] * maxH;
          if (amp > 0.8) {
            ctx.fillRect(px, centerY - amp, 1.8, amp * 2);
          }
        }
      }
      ctx.restore();
    }

    // Detected Consonant Onset Markers (from Spectral Detector or TextGrid)
    if (state.alignMarkers && state.alignMarkers.length) {
      ctx.save();
      for (const mk of state.alignMarkers) {
        const mx = tickToX(mk.tick);
        if (mx < 44 || mx > m.w) continue;
        ctx.strokeStyle = mk.conf === "high" ? "rgba(52, 211, 153, 0.72)" : mk.conf === "medium" ? "rgba(56, 189, 248, 0.55)" : "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = mk.conf === "high" ? 1.4 : 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(mx, m.headerH);
        ctx.lineTo(mx, m.headerH + m.rollH);
        ctx.stroke();
        ctx.setLineDash([]);
        // Small top triangle marker
        ctx.fillStyle = mk.conf === "high" ? "#34d399" : "#38bdf8";
        ctx.beginPath();
        ctx.moveTo(mx, m.headerH + 6);
        ctx.lineTo(mx - 3, m.headerH + 1);
        ctx.lineTo(mx + 3, m.headerH + 1);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }

    // Lower Phoneme Offset Lane
    const laneTop = m.headerH + m.rollH;
    ctx.fillStyle = "#0c1019";
    ctx.fillRect(0, laneTop, m.w, m.laneH);
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
    ctx.beginPath();
    ctx.moveTo(0, laneTop);
    ctx.lineTo(m.w, laneTop);
    ctx.stroke();

    const midY = laneTop + m.laneH * 0.5;
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(44, midY);
    ctx.lineTo(m.w, midY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#131926";
    ctx.fillRect(0, laneTop, 44, m.laneH);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "9.5px Consolas, monospace";
    ctx.fillText("-提前", 5, laneTop + 14);
    ctx.fillStyle = "#7a89a6";
    ctx.fillText("0", 18, midY + 3);
    ctx.fillStyle = "#f59e0b";
    ctx.fillText("+延后", 5, laneTop + m.laneH - 22);

    if (!state.part || !state.part.notes.length) return;

    const notes = state.part.notes;
    let maxAbsOff = 150;
    for (const n of notes) {
      if (n.offset0 !== null) maxAbsOff = Math.max(maxAbsOff, Math.abs(n.offset0));
      const ch = state.previewMap.get(n.idx);
      if (ch && ch.new_offset !== null) maxAbsOff = Math.max(maxAbsOff, Math.abs(ch.new_offset));
    }
    maxAbsOff = Math.min(800, Math.max(120, maxAbsOff));
    const halfLane = m.laneH * 0.42;

    for (const n of notes) {
      const x = tickToX(n.position);
      const nw = Math.max(4, n.duration * state.pxPerTick);
      if (x + nw < 44 || x > m.w) continue;

      const matched = getNoteMatchesFilter(n);
      const isSel = state.selected.has(n.idx);
      const isActive = state.activeNoteIdx === n.idx;
      const isHover = state.hoverNoteIdx === n.idx;
      const ch = state.previewMap.get(n.idx);
      const y = toneToY(n.tone, m) + 1;
      const nh = Math.max(9, m.rowH - 2);

      ctx.save();
      if (!matched) ctx.globalAlpha = 0.2;

      if (n.is_phrase_start) {
        ctx.strokeStyle = "rgba(167,139,250,0.3)";
        ctx.beginPath();
        ctx.moveTo(x, m.headerH);
        ctx.lineTo(x, laneTop);
        ctx.stroke();
      }

      let fill = "#233049";
      if (n.group === "special") fill = "#1e2230";
      else if (n.offset0 !== null && n.offset0 < 0) fill = "#0c567a";
      else if (n.offset0 !== null && n.offset0 > 0) fill = "#74440d";
      if (ch) fill = "#0d5742";
      if (isSel || isActive) fill = "#0284c7";

      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.roundRect(x, y, nw, nh, 4);
      ctx.fill();

      ctx.strokeStyle = isActive
        ? "#ffffff"
        : isSel
        ? "#7dd3fc"
        : isHover
        ? "#e2e8f0"
        : ch
        ? "#10b981"
        : n.is_phrase_start
        ? "#a78bfa"
        : "rgba(255,255,255,0.16)";
      ctx.lineWidth = isActive || isSel ? 1.8 : 1;
      ctx.stroke();

      const visOff = ch ? ch.new_offset : n.offset0;
      if (visOff !== null && visOff !== 0) {
        const shiftPx = Math.max(-28, Math.min(28, visOff * state.pxPerTick * 0.6));
        ctx.strokeStyle = ch ? "#34d399" : visOff < 0 ? "#38bdf8" : "#f59e0b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x, y + nh / 2);
        ctx.lineTo(x + shiftPx, y + nh / 2);
        ctx.stroke();
      }

      if (nw >= 14) {
        ctx.fillStyle = "#f8fafc";
        ctx.font = "11px 'Microsoft YaHei UI', sans-serif";
        ctx.save();
        ctx.beginPath();
        ctx.rect(x + 2, y, nw - 4, nh);
        ctx.clip();
        ctx.fillText(n.lyric, x + 4, y + nh - Math.max(2, (nh - 10) / 2));
        ctx.restore();
      }

      const barW = Math.max(3, Math.min(10, nw * 0.45));
      if (n.offset0 !== null && n.offset0 !== 0) {
        const frac = Math.max(-1, Math.min(1, n.offset0 / maxAbsOff));
        const barH = frac * halfLane;
        ctx.fillStyle = n.offset0 < 0 ? "#38bdf8" : "#f59e0b";
        ctx.fillRect(x, barH < 0 ? midY + barH : midY, barW, Math.abs(barH));
      }
      if (ch && ch.new_offset !== null && ch.new_offset !== 0) {
        const frac = Math.max(-1, Math.min(1, ch.new_offset / maxAbsOff));
        const barH = frac * halfLane;
        ctx.fillStyle = "rgba(16, 185, 129, 0.72)";
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1;
        const bx = x + (n.offset0 !== null ? barW + 1 : 0);
        ctx.fillRect(bx, barH < 0 ? midY + barH : midY, barW, Math.abs(barH));
        ctx.strokeRect(bx, barH < 0 ? midY + barH : midY, barW, Math.abs(barH));
      }

      ctx.restore();
    }

    if (state.dragBox) {
      const b = state.dragBox;
      ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1;
      ctx.fillRect(Math.min(b.x0, b.x1), Math.min(b.y0, b.y1), Math.abs(b.x1 - b.x0), Math.abs(b.y1 - b.y0));
      ctx.strokeRect(Math.min(b.x0, b.x1), Math.min(b.y0, b.y1), Math.abs(b.x1 - b.x0), Math.abs(b.y1 - b.y0));
    }
  }

  function hitTestNote(mx, my) {
    if (!state.part) return null;
    const m = getCanvasMetrics();
    const notes = state.part.notes;
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i];
      const x = tickToX(n.position);
      const nw = Math.max(6, n.duration * state.pxPerTick);
      const y = toneToY(n.tone, m);
      if (mx >= x && mx <= x + nw && my >= y && my <= y + m.rowH) return n;
    }
    return null;
  }

  function scrollToNote(idx) {
    if (!state.part || !state.part.notes[idx]) return;
    const n = state.part.notes[idx];
    const m = getCanvasMetrics();
    const visibleTicks = (m.w - 44) / state.pxPerTick;
    state.scrollTick = Math.max(0, n.position - visibleTicks * 0.35);
    state.activeNoteIdx = idx;
    state.selected.clear();
    state.selected.add(idx);
    updateSelectionChip();
    renderInspector();
    drawCanvas();
  }

  function updateSelectionChip() {
    const cnt = state.selected.size;
    $("selCnt").textContent = cnt;
    $("selChip").classList.toggle("hidden", cnt === 0);
    if ($("cScope").value === "selected") schedulePreview();
  }

  // =========================================================================
  // Bottom Collapsible Table & Inspector
  // =========================================================================
  function renderTable() {
    const tbody = $("dataTableBody");
    if (!state.part) {
      tbody.innerHTML = "";
      return;
    }
    $("tblNotesCnt").textContent = state.part.notes.length;
    const q = state.searchQuery.trim().toLowerCase();

    if (state.tableTab === "preview") {
      const rows = (state.preview ? state.preview.changes : []).filter(
        (c) => !q || c.lyric.toLowerCase().includes(q) || (c.reading || "").includes(q) || (c.initial || "").includes(q)
      );
      tbody.innerHTML = rows.length
        ? rows
            .slice(0, 350)
            .map((c) => {
              const n = state.part.notes[c.idx];
              return `<tr class="${state.activeNoteIdx === c.idx ? "row-selected" : ""}" data-idx="${c.idx}">
                <td>${c.idx + 1}</td>
                <td><strong>${escHtml(c.lyric)}</strong>${c.is_phrase_start ? '<span class="tag-phrase">句首</span>' : ""}</td>
                <td>${escHtml(c.reading || "-")}</td>
                <td>${escHtml(c.initial || "-")} / ${escHtml(c.group)}</td>
                <td>${n ? n.duration : "-"}</td>
                <td class="${c.old_offset < 0 ? "c-adv-t" : c.old_offset > 0 ? "c-del-t" : ""}">${fmtOffset(c.old_offset)}</td>
                <td class="tag-new">${fmtOffset(c.new_offset)}${c.new_ms !== null ? ` (${c.new_ms}ms)` : ""}</td>
                <td>${escHtml(c.reason)}</td>
              </tr>`;
            })
            .join("")
        : `<tr><td colspan="8" class="empty-soft">当前没有待应用变更</td></tr>`;
    } else {
      const rows = state.part.notes.filter(
        (n) => getNoteMatchesFilter(n) && (!q || n.lyric.toLowerCase().includes(q) || (n.reading || "").includes(q) || (n.initial || "").includes(q))
      );
      tbody.innerHTML = rows.length
        ? rows
            .slice(0, 350)
            .map((n) => {
              const ch = state.previewMap.get(n.idx);
              return `<tr class="${state.activeNoteIdx === n.idx ? "row-selected" : ""}" data-idx="${n.idx}">
                <td>${n.idx + 1}</td>
                <td><strong>${escHtml(n.lyric)}</strong>${n.is_phrase_start ? '<span class="tag-phrase">句首</span>' : ""}</td>
                <td>${escHtml(n.reading || "-")}</td>
                <td>${escHtml(n.initial || "-")} / ${escHtml(n.group)}</td>
                <td>${n.duration}</td>
                <td class="${n.offset0 < 0 ? "c-adv-t" : n.offset0 > 0 ? "c-del-t" : ""}">${fmtOffset(n.offset0)}</td>
                <td class="tag-new">${ch ? fmtOffset(ch.new_offset) : "—"}</td>
                <td>gap ${n.gap} · ${midiToName(n.tone)}</td>
              </tr>`;
            })
            .join("")
        : `<tr><td colspan="8" class="empty-soft">没有匹配的音符</td></tr>`;
    }

    tbody.querySelectorAll("tr[data-idx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        scrollToNote(parseInt(tr.dataset.idx, 10));
        switchPanelTab("inspector");
      });
    });
  }

  function renderInspector() {
    if (!state.part || state.activeNoteIdx === null || !state.part.notes[state.activeNoteIdx]) {
      $("inspectorEmpty").classList.remove("hidden");
      $("inspectorContent").classList.add("hidden");
      return;
    }
    const n = state.part.notes[state.activeNoteIdx];
    $("inspectorEmpty").classList.add("hidden");
    $("inspectorContent").classList.remove("hidden");

    $("inspTitle").textContent = `#${n.idx + 1} / ${state.part.notes.length} · ${n.lyric}`;
    $("inspMeta").innerHTML = `
      <div>读音: ${escHtml(n.reading || "-")}</div>
      <div>声母: ${escHtml(n.initial || "无")}</div>
      <div>音高: ${midiToName(n.tone)}</div>
      <div>时长: ${n.duration}t · gap ${n.gap}</div>
    `;
    $("inspLyric").value = n.lyric;

    const polyBox = $("inspPolyPills");
    if (n.polyphone_candidates && n.polyphone_candidates.length >= 2) {
      polyBox.classList.remove("hidden");
      polyBox.innerHTML =
        `<span style="font-size:11px;color:var(--amber);margin-right:4px">多音字切换:</span>` +
        n.polyphone_candidates
          .map(
            (py) =>
              `<button class="poly-btn ${py === n.reading ? "cur" : ""}" data-py="${escHtml(py)}">${escHtml(py)}</button>`
          )
          .join("");
      polyBox.querySelectorAll(".poly-btn").forEach((b) => {
        b.addEventListener("click", () => quickUpdateNoteLyric(n.idx, b.dataset.py));
      });
    } else {
      polyBox.classList.add("hidden");
    }

    const o0 = n.offset0 ?? 0;
    $("inspOff0Range").value = Math.max(-400, Math.min(800, o0));
    $("inspOff0Num").value = o0;
    $("inspOff0Ms").textContent = `${ticksToMs(o0, n.bpm).toFixed(1)} ms`;
    $("inspPh0").value = n.phoneme0 || "";

    const o1 = n.offset1 ?? 0;
    $("inspOff1Range").value = Math.max(-300, Math.min(400, o1));
    $("inspOff1Num").value = o1;
    $("inspOff1Ms").textContent = `${ticksToMs(o1, n.bpm).toFixed(1)} ms`;
    $("inspPh1").value = n.phoneme1 || "";

    const ex = n.expressions || {};
    $("inspVel").value = ex.vel ?? "";
    $("inspVol").value = ex.vol ?? "";
    $("inspAtk").value = ex.atk ?? "";
    $("inspDec").value = ex.dec ?? "";
    $("inspBre").value = ex.bre ?? "";
    $("inspGen").value = ex.gen ?? "";
  }

  async function saveInspectorNote() {
    if (!state.part || state.activeNoteIdx === null) return;
    const o0 = Number($("inspOff0Num").value || 0);
    const o1 = Number($("inspOff1Num").value || 0);
    const payload = {
      lyric: $("inspLyric").value,
      offset0: o0 === 0 ? null : o0,
      offset1: o1 === 0 ? null : o1,
      phoneme0: $("inspPh0").value.trim() || null,
      phoneme1: $("inspPh1").value.trim() || null,
      expressions: {
        vel: $("inspVel").value,
        vol: $("inspVol").value,
        atk: $("inspAtk").value,
        dec: $("inspDec").value,
        bre: $("inspBre").value,
        gen: $("inspGen").value,
      },
    };
    try {
      const data = await api("/api/note/update", {
        method: "POST",
        body: JSON.stringify({ part_idx: state.partIdx, note_idx: state.activeNoteIdx, lang: state.langOverride, payload }),
      });
      state.project = data.project;
      state.part = data.part;
      syncHeader(data);
      renderPartDropdown();
      updatePartUI(false);
      await runPreview();
      toast(`已保存音符 #${state.activeNoteIdx + 1}`, "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  // =========================================================================
  // Presets, Undo/Redo, Save & Backups
  // =========================================================================
  async function loadPresets() {
    try {
      const data = await api("/api/presets");
      state.presets = data.presets || [];
      renderPresets();
    } catch (_) {}
  }

  function renderPresets() {
    const box = $("presetsList");
    box.innerHTML = state.presets
      .map(
        (p) => `
      <div class="prof-item" data-id="${escHtml(p.id)}">
        <div>
          <div style="font-weight:600;font-size:12px">${escHtml(p.name)}</div>
          <div class="prof-meta">${escHtml(p.desc || "自定义预设")}</div>
        </div>
        ${p.builtin ? `<span class="mono muted">${(p.lang || "zh").toUpperCase()}</span>` : `<button class="icon-mini btn-del-pre" data-id="${escHtml(p.id)}">✕</button>`}
      </div>`
      )
      .join("");
    box.querySelectorAll(".prof-item").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.classList.contains("btn-del-pre")) return;
        const p = state.presets.find((x) => x.id === el.dataset.id);
        if (!p) return;
        applyParamsToUI(p.params);
        toast(`已载入预设：${p.name}`, "ok");
      });
    });
    box.querySelectorAll(".btn-del-pre").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const data = await api(`/api/presets/${encodeURIComponent(btn.dataset.id)}`, { method: "DELETE" });
        state.presets = data.presets || [];
        renderPresets();
      });
    });
  }

  async function doUndoRedo(dir) {
    try {
      const data = await api(`/api/${dir}`, {
        method: "POST",
        body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride }),
      });
      state.project = data.project;
      state.part = data.part;
      syncHeader(data);
      renderPartDropdown();
      updatePartUI(false);
      await runPreview();
      toast(`${dir === "undo" ? "已撤销" : "已重做"}：${data.label}`, "info");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function saveLocal(targetPath = "") {
    try {
      const data = await api("/api/save-local", {
        method: "POST",
        body: JSON.stringify({ path: targetPath, backup: true }),
      });
      syncHeader(data);
      state.hotReloadDismissed = false;
      $("hotReloadBar").classList.add("hidden");
      document.body.classList.remove("has-hotbar");
      toast(data.save.backup_path ? "保存成功（已自动备份原文件）" : "保存成功", "ok");
    } catch (e) {
      toast(e.message, "err");
    }
  }

  async function openBackupsModal() {
    $("backupsModal").classList.remove("hidden");
    const box = $("backupsList");
    box.innerHTML = `<div class="empty-soft">加载中...</div>`;
    try {
      const data = await api("/api/backups");
      if (!data.backups.length) {
        box.innerHTML = `<div class="empty-soft">暂无自动备份（首次点击“保存”时自动生成）</div>`;
        return;
      }
      box.innerHTML = data.backups
        .map(
          (b) => `
        <div class="backup-row">
          <div>
            <div class="mono" style="font-size:12px;font-weight:600">${escHtml(b.name)}</div>
            <div class="muted" style="font-size:11px">${escHtml(b.mtime)} · ${(b.size / 1024).toFixed(1)} KB</div>
          </div>
          <button class="btn btn-soft btn-xs btn-restore" data-path="${escHtml(b.path)}">恢复</button>
        </div>`
        )
        .join("");
      box.querySelectorAll(".btn-restore").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const res = await api("/api/backups/restore", {
            method: "POST",
            body: JSON.stringify({ backup_path: btn.dataset.path, part_idx: state.partIdx, lang: state.langOverride }),
          });
          state.project = res.project;
          state.part = res.part;
          syncHeader(res);
          renderPartDropdown();
          updatePartUI(false);
          await runPreview();
          $("backupsModal").classList.add("hidden");
          toast("已恢复备份到工作区", "ok");
        });
      });
    } catch (e) {
      box.innerHTML = `<div class="empty-soft">${escHtml(e.message)}</div>`;
    }
  }

  // =========================================================================
  // Bind Events
  // =========================================================================
  function switchPanelTab(name) {
    document.querySelectorAll(".ptab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".ptab-body").forEach((b) => b.classList.toggle("active", b.id === `tab-${name}`));
  }

  function bindEvents() {
    // Header & Drawer
    $("btnOpenDrawer").addEventListener("click", () => openDrawer(true));
    $("btnWelcomeDrawer").addEventListener("click", () => openDrawer(true));
    $("btnCloseDrawer").addEventListener("click", () => openDrawer(false));
    $("projectDrawer").addEventListener("click", (e) => {
      if (e.target === $("projectDrawer")) openDrawer(false);
    });
    $("btnWelcomePick").addEventListener("click", () => $("fileUploadInput").click());
    $("btnRefreshFiles").addEventListener("click", refreshDiscovered);

    // Drag & Drop .ustx on both Welcome Card & Drawer Dropzone
    const wireUstxDrop = (el) => {
      el.addEventListener("dragover", (e) => {
        e.preventDefault();
        el.classList.add("dragover");
      });
      el.addEventListener("dragleave", () => el.classList.remove("dragover"));
      el.addEventListener("drop", (e) => {
        e.preventDefault();
        el.classList.remove("dragover");
        const f = e.dataTransfer.files[0];
        if (f) {
          openDrawer(false);
          loadUploadedFile(f);
        }
      });
    };
    wireUstxDrop($("dropzone"));
    wireUstxDrop($("welcomeDrop"));
    $("dropzone").addEventListener("click", () => $("fileUploadInput").click());
    $("fileUploadInput").addEventListener("change", (e) => {
      openDrawer(false);
      loadUploadedFile(e.target.files[0]);
      e.target.value = "";
    });
    $("btnLoadPath").addEventListener("click", () => {
      openDrawer(false);
      loadLocalPath($("localPathInput").value);
    });
    $("localPathInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        openDrawer(false);
        loadLocalPath($("localPathInput").value);
      }
    });

    // Part & Lang switcher
    $("partSelect").addEventListener("change", (e) => {
      state.selected.clear();
      state.activeNoteIdx = null;
      loadPart(parseInt(e.target.value, 10), true);
    });
    $("langOverride").addEventListener("change", (e) => {
      state.langOverride = e.target.value;
      state.groupOffsets = {};
      state.enabledGroups.clear();
      if (state.project) loadPart(state.partIdx, false);
    });

    // Header actions & more menu
    $("btnUndo").addEventListener("click", () => doUndoRedo("undo"));
    $("btnRedo").addEventListener("click", () => doUndoRedo("redo"));
    $("btnSaveLocal").addEventListener("click", () => saveLocal(""));
    $("btnBackups").addEventListener("click", openBackupsModal);
    $("btnCloseBackups").addEventListener("click", () => $("backupsModal").classList.add("hidden"));
    $("backupsModal").addEventListener("click", (e) => {
      if (e.target === $("backupsModal")) $("backupsModal").classList.add("hidden");
    });

    $("btnMoreMenu").addEventListener("click", (e) => {
      e.stopPropagation();
      $("moreMenu").classList.toggle("hidden");
    });
    window.addEventListener("click", () => $("moreMenu").classList.add("hidden"));
    $("btnSaveAs").addEventListener("click", () => {
      const def = state.filePath ? state.filePath.replace(/\.ustx$/i, "_tuned.ustx") : "";
      const dest = window.prompt("请输入另存为的完整 .ustx 路径：", def);
      if (dest && dest.trim()) saveLocal(dest.trim());
    });
    $("btnExport").addEventListener("click", () => (window.location.href = "/api/export-download"));
    $("btnExportUst").addEventListener("click", () => {
      window.location.href = `/api/export-ust?part_idx=${state.partIdx}`;
    });
    $("btnSaveUstLocal").addEventListener("click", async () => {
      const def = state.filePath ? state.filePath.replace(/\.ustx$/i, ".ust") : "";
      const dest = window.prompt("请输入要保存的 .ust 文件路径：", def);
      if (!dest || !dest.trim()) return;
      try {
        const res = await api("/api/save-ust-local", {
          method: "POST",
          body: JSON.stringify({ part_idx: state.partIdx, path: dest.trim() }),
        });
        toast(`已导出 .ust 到：${res.saved_path}`, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    });

    // Hot-reload buttons
    $("btnHotReload").addEventListener("click", () => {
      if (state.filePath) loadLocalPath(state.filePath);
    });
    $("btnHotDismiss").addEventListener("click", () => {
      state.hotReloadDismissed = true;
      $("hotReloadBar").classList.add("hidden");
      document.body.classList.remove("has-hotbar");
    });

    // Panel tabs
    document.querySelectorAll(".ptab").forEach((b) =>
      b.addEventListener("click", () => switchPanelTab(b.dataset.tab))
    );

    // Stage bar filters, zoom & bottom tray
    $("filterPills").querySelectorAll(".seg").forEach((b) =>
      b.addEventListener("click", () => {
        $("filterPills").querySelectorAll(".seg").forEach((x) => x.classList.toggle("active", x === b));
        state.filter = b.dataset.filter;
        drawCanvas();
        renderTable();
      })
    );
    $("btnClearSel").addEventListener("click", () => {
      state.selected.clear();
      updateSelectionChip();
      drawCanvas();
    });
    $("btnToggleWave").addEventListener("click", () => {
      state.showWave = !state.showWave;
      $("btnToggleWave").textContent = `波形: ${state.showWave ? "开" : "关"}`;
      drawCanvas();
    });
    const setZoom = (v) => {
      state.pxPerTick = Math.max(0.03, Math.min(0.8, v));
      $("zoomLabel").textContent = `${Math.round((state.pxPerTick / 0.14) * 100)}%`;
      drawCanvas();
    };
    $("btnZoomIn").addEventListener("click", () => setZoom(state.pxPerTick * 1.25));
    $("btnZoomOut").addEventListener("click", () => setZoom(state.pxPerTick / 1.25));
    $("btnZoomFit").addEventListener("click", () => {
      if (state.part && state.part.notes.length) {
        state.scrollTick = Math.max(0, state.part.notes[0].position - 480);
        setZoom(0.14);
      }
    });

    // Collapsible bottom tray
    const toggleTray = () => {
      const tray = $("bottomTray");
      const collapsed = tray.classList.toggle("collapsed");
      $("btnToggleTray").textContent = collapsed ? "▲" : "▼";
      setTimeout(drawCanvas, 200);
    };
    $("btnToggleTray").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleTray();
    });
    document.querySelectorAll(".tray-tab").forEach((b) =>
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        document.querySelectorAll(".tray-tab").forEach((x) => x.classList.toggle("active", x === b));
        state.tableTab = b.dataset.table;
        if ($("bottomTray").classList.contains("collapsed")) toggleTray();
        renderTable();
      })
    );
    $("noteSearchInput").addEventListener("click", (e) => e.stopPropagation());
    $("noteSearchInput").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      if ($("bottomTray").classList.contains("collapsed") && state.searchQuery) toggleTray();
      renderTable();
    });

    // TAB 1: Consonant controls
    $("btnLearnManual").addEventListener("click", learnFromManual);
    $("btnOpenProfileBox").addEventListener("click", () => {
      $("profileBox").classList.toggle("hidden");
      if (!$("profileBox").classList.contains("hidden")) loadProfiles();
    });
    $("btnCloseProfileBox").addEventListener("click", () => $("profileBox").classList.add("hidden"));
    $("btnSaveProfile").addEventListener("click", saveCurrentAsProfile);
    $("profStrength").addEventListener("input", (e) => {
      $("profStrengthVal").textContent = `${e.target.value}%`;
      runProfilePreview();
    });
    $("profAdaptBpm").addEventListener("change", runProfilePreview);
    $("btnApplyProfile").addEventListener("click", applySelectedProfile);

    document.querySelectorAll(".mood-btn").forEach((b) =>
      b.addEventListener("click", () => applyQuickMood(b.dataset.mood))
    );
    $("unitBtnMs").addEventListener("click", () => setUnit("ms", true));
    $("unitBtnTick").addEventListener("click", () => setUnit("ticks", true));

    $("cProtectTuned").addEventListener("change", (e) => {
      $("cScope").value = e.target.checked ? "untuned_only" : "all";
      schedulePreview();
    });
    $("cScope").addEventListener("change", (e) => {
      $("cProtectTuned").checked = e.target.value === "untuned_only";
      schedulePreview();
    });
    ["cMode", "cTargetIdx", "cUseGroups", "cPhraseMode", "cScaleShort", "cShortThresh", "cClampPrev", "cIncludeVowel"].forEach(
      (id) =>
        $(id).addEventListener("change", () => {
          state.activeProfileId = null;
          syncConsonantVisibility();
          schedulePreview();
        })
    );

    // Master slider shifts either global offset OR proportionally nudges all groups when grouped mode is on
    let lastMasterVal = Number($("cGlobalNum").value || -30);
    const onMasterChange = (newVal) => {
      const delta = newVal - lastMasterVal;
      lastMasterVal = newVal;
      state.activeProfileId = null;
      if ($("cUseGroups").checked && delta !== 0) {
        Object.keys(state.groupOffsets).forEach((k) => {
          state.groupOffsets[k] = Number(state.groupOffsets[k] || 0) + delta;
        });
        if (state.part) rebuildGroupSliders(state.part.groups, state.part.stats.group_counts);
      }
      schedulePreview();
    };
    $("cGlobalRange").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("cGlobalNum").value = v;
      onMasterChange(v);
    });
    $("cGlobalNum").addEventListener("input", (e) => {
      const v = Number(e.target.value || 0);
      $("cGlobalRange").value = Math.max(Number($("cGlobalRange").min), Math.min(Number($("cGlobalRange").max), v));
      onMasterChange(v);
    });
    $("cPhraseRange").addEventListener("input", (e) => {
      $("cPhraseNum").value = e.target.value;
      schedulePreview();
    });
    $("cPhraseNum").addEventListener("input", (e) => {
      $("cPhraseRange").value = e.target.value;
      schedulePreview();
    });

    const nudgeAll = (d) => {
      const nv = Number($("cGlobalNum").value || 0) + d;
      $("cGlobalNum").value = nv;
      $("cGlobalRange").value = Math.max(Number($("cGlobalRange").min), Math.min(Number($("cGlobalRange").max), nv));
      onMasterChange(nv);
    };
    $("btnNudgeLeft").addEventListener("click", () => nudgeAll(-10));
    $("btnNudgeRight").addEventListener("click", () => nudgeAll(10));
    $("btnFlipSign").addEventListener("click", () => {
      const nv = -Number($("cGlobalNum").value || 0);
      $("cGlobalNum").value = nv;
      $("cGlobalRange").value = nv;
      lastMasterVal = nv;
      Object.keys(state.groupOffsets).forEach((k) => (state.groupOffsets[k] = -Number(state.groupOffsets[k] || 0)));
      if (state.part) rebuildGroupSliders(state.part.groups, state.part.stats.group_counts);
      schedulePreview();
    });

    $("btnApplyConsonant").addEventListener("click", applyConsonant);
    $("btnSavePreset").addEventListener("click", async () => {
      const name = $("pName").value.trim();
      if (!name) return toast("请输入预设名", "err");
      const data = await api("/api/presets", {
        method: "POST",
        body: JSON.stringify({ name, lang: state.part ? state.part.lang : "zh", params: gatherConsonantParams() }),
      });
      state.presets = data.presets || [];
      $("pName").value = "";
      renderPresets();
      toast(`已保存预设「${name}」`, "ok");
    });

    // TAB 2: Style Brush, Audio Imprint, Groove & Curve Post
    $("brushGrid").querySelectorAll(".brush-card").forEach((c) =>
      c.addEventListener("click", () => {
        $("brushGrid").querySelectorAll(".brush-card").forEach((x) => x.classList.toggle("active", x === c));
        state.activeRecipe = c.dataset.recipe;
      })
    );
    $("brushIntensity").addEventListener("input", (e) => ($("brushIntVal").textContent = `${e.target.value}%`));
    $("btnApplyBrush").addEventListener("click", async () => {
      if (!state.part) return toast("请先加载工程", "err");
      const scope = $("brushScope").value;
      if (scope === "selected" && state.selected.size === 0 && state.activeRecipe !== "phrase_tail_release") {
        return toast("请先在钢琴卷帘拖拽框选要修改的段落（或将上方范围改为“整条轨道”）", "err");
      }
      try {
        const data = await api("/api/style-brush", {
          method: "POST",
          body: JSON.stringify({
            part_idx: state.partIdx,
            lang: state.langOverride,
            recipe_id: state.activeRecipe,
            intensity: Number($("brushIntensity").value || 100) / 100,
            scope,
            selected_indices: Array.from(state.selected),
            apply: true,
          }),
        });
        state.project = data.project;
        state.part = data.part;
        syncHeader(data);
        const curvesStr = Object.entries(data.result.curves || {})
          .map(([k, v]) => `${k.toUpperCase()} ${fmtOffset(v)}`)
          .join(" · ");
        $("fbBrush").textContent = `已写入 ${data.result.spans} 段 (${curvesStr})`;
        toast(`已应用「${data.result.recipe_name}」`, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    });

    // Audio dropzone (C1 + A2)
    const ad = $("audioDrop");
    ad.addEventListener("click", () => $("audioFileInput").click());
    ad.addEventListener("dragover", (e) => {
      e.preventDefault();
      ad.classList.add("dragover");
    });
    ad.addEventListener("dragleave", () => ad.classList.remove("dragover"));
    ad.addEventListener("drop", (e) => {
      e.preventDefault();
      ad.classList.remove("dragover");
      if (e.dataTransfer.files[0]) loadReferenceAudioFile(e.dataTransfer.files[0]);
    });
    $("audioFileInput").addEventListener("change", (e) => {
      if (e.target.files[0]) loadReferenceAudioFile(e.target.files[0]);
      e.target.value = "";
    });
    const setAudioOff = (v) => {
      state.audioOffsetMs = Number(v || 0);
      $("audioOffsetVal").textContent = `${state.audioOffsetMs} ms`;
      $("audioOffsetRange").value = Math.max(-5000, Math.min(5000, state.audioOffsetMs));
      $("audioOffsetNum").value = state.audioOffsetMs;
      drawCanvas();
    };
    $("audioOffsetRange").addEventListener("input", (e) => setAudioOff(e.target.value));
    $("audioOffsetNum").addEventListener("input", (e) => setAudioOff(e.target.value));

    $("btnImprintAudio").addEventListener("click", async () => {
      if (!state.part) return toast("请先加载工程", "err");
      try {
        const data = await api("/api/audio/imprint", {
          method: "POST",
          body: JSON.stringify({
            part_idx: state.partIdx,
            lang: state.langOverride,
            apply: true,
            params: {
              audio_offset_ms: state.audioOffsetMs,
              dyn_gain: parseFloat($("impDyn").value || "0.7"),
              voic_gain: parseFloat($("impVoic").value || "0.4"),
              tenc_gain: parseFloat($("impTenc").value || "0.35"),
              brec_inverse_gain: parseFloat($("impBrec").value || "0.25"),
              scope: state.selected.size > 0 ? "selected" : "all",
              selected_indices: Array.from(state.selected),
            },
          }),
        });
        state.project = data.project;
        state.part = data.part;
        syncHeader(data);
        const cw = (data.result.curves_written || []).map((x) => x.toUpperCase()).join(" + ");
        $("fbImprint").textContent = `已拓印 ${data.result.notes_covered} 字包络 (${cw})`;
        toast(`原唱响度拓印完成 (${cw})`, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    });

    // Spectral Consonant Detection from Dry Vocal
    const runSpectralDetect = async (apply) => {
      if (!state.part) return toast("请先加载工程", "err");
      try {
        const data = await api("/api/audio/detect-consonants", {
          method: "POST",
          body: JSON.stringify({
            part_idx: state.partIdx,
            lang: state.langOverride,
            apply,
            params: {
              audio_offset_ms: state.audioOffsetMs,
              min_confidence: $("detMinConf").value,
              max_shift_ms: parseFloat($("detMaxShift").value || "95"),
              align_vowels: $("detAlignVowels").checked,
              scope: state.selected.size > 0 ? "selected" : "all",
              selected_indices: Array.from(state.selected),
            },
          }),
        });
        const r = data.result;
        state.alignMarkers = r.markers || [];
        if (apply) {
          state.project = data.project;
          state.part = data.part;
          syncHeader(data);
          renderPartDropdown();
          updatePartUI(false);
          $("btnDetectConsApply").classList.add("hidden");
          $("fbImprint").textContent = `已按干声频谱对齐 ${r.changed_count} 个声母（高 ${r.stats.high} · 中 ${r.stats.medium}）`;
          toast(`干声声母对齐完成：更新 ${r.changed_count} 个音符`, "ok");
        } else {
          setPreviewData(r);
          $("btnDetectConsApply").classList.toggle("hidden", r.changed_count === 0);
          $("fbImprint").textContent = `检测到 ${r.changed_count} 个可对齐声母（高 ${r.stats.high} · 中 ${r.stats.medium} · 跳过低信度 ${r.stats.skipped_conf}）`;
          toast(`干声声母预览就绪：${r.changed_count} 个音符`, "info");
        }
        drawCanvas();
      } catch (e) {
        toast(e.message, "err");
      }
    };
    $("btnDetectConsPreview").addEventListener("click", () => runSpectralDetect(false));
    $("btnDetectConsApply").addEventListener("click", () => runSpectralDetect(true));

    // Praat .TextGrid Forced Alignment Importer (SOFA / HubertFA)
    const loadTgFile = async (file) => {
      if (!file) return;
      state.tgText = await file.text();
      state.tgName = file.name;
      $("tgDropText").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      $("btnTgPreview").disabled = false;
      $("btnTgApply").disabled = false;
      toast(`已载入 TextGrid：${file.name}`, "info");
    };
    const tgd = $("tgDrop");
    tgd.addEventListener("click", () => $("tgFileInput").click());
    tgd.addEventListener("dragover", (e) => { e.preventDefault(); tgd.classList.add("dragover"); });
    tgd.addEventListener("dragleave", () => tgd.classList.remove("dragover"));
    tgd.addEventListener("drop", (e) => {
      e.preventDefault();
      tgd.classList.remove("dragover");
      if (e.dataTransfer.files[0]) loadTgFile(e.dataTransfer.files[0]);
    });
    $("tgFileInput").addEventListener("change", (e) => {
      if (e.target.files[0]) loadTgFile(e.target.files[0]);
      e.target.value = "";
    });

    const runTgAlign = async (apply) => {
      if (!state.part) return toast("请先加载工程", "err");
      if (!state.tgText) return toast("请先拖入 .TextGrid 文件", "err");
      try {
        const data = await api("/api/align/textgrid", {
          method: "POST",
          body: JSON.stringify({
            part_idx: state.partIdx,
            lang: state.langOverride,
            textgrid_text: state.tgText,
            apply,
            params: {
              tg_offset_ms: parseFloat($("tgOffsetMs").value || "0"),
              align_vowels: $("tgAlignVowels").checked,
              scope: $("tgScope").value,
              selected_indices: Array.from(state.selected),
            },
          }),
        });
        const r = data.result;
        state.alignMarkers = r.markers || [];
        if (apply) {
          state.project = data.project;
          state.part = data.part;
          syncHeader(data);
          renderPartDropdown();
          updatePartUI(false);
          $("fbTg").textContent = `已从 ${r.tier_name} 层对齐 ${r.changed_count} 个音符（匹配 ${r.matched_notes} 字）`;
          toast(`TextGrid 精准对齐完成：更新 ${r.changed_count} 字`, "ok");
        } else {
          setPreviewData(r);
          $("fbTg").textContent = `预览：解析 ${r.tier_name} 层 ${r.total_phones} 音素，匹配 ${r.matched_notes} 字，预计更新 ${r.changed_count} 字`;
          toast(`TextGrid 预览完成：匹配 ${r.matched_notes} 字`, "info");
        }
        drawCanvas();
      } catch (e) {
        toast(e.message, "err");
      }
    };
    $("btnTgPreview").addEventListener("click", () => runTgAlign(false));
    $("btnTgApply").addEventListener("click", () => runTgAlign(true));

    // Groove & Curve postprocess (A4)
    $("grooveAmt").addEventListener("input", (e) => ($("grooveAmtVal").textContent = e.target.value));
    $("btnApplyGroove").addEventListener("click", async () => {
      if (!state.part) return toast("请先加载工程", "err");
      try {
        const data = await api("/api/tools/groove", {
          method: "POST",
          body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride, amount: parseInt($("grooveAmt").value, 10), apply: true }),
        });
        state.project = data.project;
        state.part = data.part;
        syncHeader(data);
        const gcw = (data.result.curves_written || ["dyn"]).map((x) => x.toUpperCase()).join(" + ");
        $("fbGroove").textContent = `已为 ${data.result.count} 个音符生成拍点律动 (${gcw})`;
        toast(`已生成强弱拍律动 (${gcw})`, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    });

    const runCurvePost = async (action) => {
      if (!state.part) return toast("请先加载工程", "err");
      try {
        const data = await api("/api/curves/postprocess", {
          method: "POST",
          body: JSON.stringify({
            part_idx: state.partIdx,
            lang: state.langOverride,
            abbr: $("cpAbbr").value,
            action,
            scale_factor: parseFloat($("cpScale").value || "0.75"),
            scope: state.selected.size > 0 ? "selected" : "all",
            selected_indices: Array.from(state.selected),
            apply: true,
          }),
        });
        state.project = data.project;
        state.part = data.part;
        syncHeader(data);
        $("fbCurvePost").textContent = `已处理 ${data.result.affected_points} 个 ${data.result.abbr.toUpperCase()} 控制点`;
        toast(`曲线处理完成 (${data.result.abbr.toUpperCase()})`, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    };
    $("btnCurveSmooth").addEventListener("click", () => runCurvePost("smooth"));
    $("btnCurveScale").addEventListener("click", () => runCurvePost("scale"));
    $("btnCurveClear").addEventListener("click", () => runCurvePost("clear"));
    $("btnResetLoudness").addEventListener("click", async () => {
      if (!state.part) return toast("请先加载工程", "err");
      try {
        await api("/api/curves/postprocess", {
          method: "POST",
          body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride, abbr: "voic", action: "clear", scope: "all", apply: true }),
        });
        const data = await api("/api/curves/postprocess", {
          method: "POST",
          body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride, abbr: "dyn", action: "clear", scope: "all", apply: true }),
        });
        state.project = data.project;
        state.part = data.part;
        syncHeader(data);
        $("fbCurvePost").textContent = "已清空 voic 与 dyn 曲线，响度已恢复默认";
        toast("已恢复默认响度！", "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    });

    // TAB 3: Audit filter tiles & 3 Quick Cleaners (B2 + B3)
    $("auditTiles").querySelectorAll(".atile").forEach((t) =>
      t.addEventListener("click", () => {
        $("auditTiles").querySelectorAll(".atile").forEach((x) => x.classList.toggle("active", x === t));
        state.auditFilter = t.dataset.atype;
        if (state.part) renderAudit(state.part.audit);
      })
    );

    const runQuickClean = async (url, body, okMsgFn) => {
      if (!state.part) return toast("请先加载工程", "err");
      try {
        const data = await api(url, {
          method: "POST",
          body: JSON.stringify({ part_idx: state.partIdx, lang: state.langOverride, apply: true, ...body }),
        });
        state.project = data.project;
        state.part = data.part;
        syncHeader(data);
        renderPartDropdown();
        updatePartUI(false);
        await runPreview();
        const msg = okMsgFn(data.result);
        $("fbQuickTools").textContent = msg;
        toast(msg, "ok");
      } catch (e) {
        toast(e.message, "err");
      }
    };

    $("btnQuickBreath").addEventListener("click", () =>
      runQuickClean(
        "/api/tools/breath",
        {
          breath_lyric: $("tBreathLyric").value || "AP",
          auto_duration: true,
          suppress_ap_vol: parseInt($("tBreathVol").value, 10) || 65,
        },
        (r) => `已插入 ${r.count} 个换气音符`
      )
    );
    $("btnQuickVibrato").addEventListener("click", () =>
      runQuickClean(
        "/api/tools/vibrato",
        {
          min_duration: parseInt($("tVibMinDur").value, 10) || 480,
          depth_cents: parseFloat($("tVibDepth").value || "24"),
          scope: state.selected.size > 0 ? "selected" : "all",
          selected_indices: Array.from(state.selected),
        },
        (r) => `已为 ${r.count} 个长音添加尾颤`
      )
    );
    $("btnQuickLegato").addEventListener("click", () =>
      runQuickClean(
        "/api/tools/legato",
        { fix_overlap: true, snap_micro_gap_ticks: 20 },
        (r) => `已修复 ${r.overlap_count} 处重叠、衔接 ${r.legato_count} 处微缝`
      )
    );
    $("btnLyricApply").addEventListener("click", () =>
      runQuickClean(
        "/api/tools/lyrics",
        {
          action: $("tLyricAction").value,
          scope: state.selected.size > 0 ? "selected" : "all",
          selected_indices: Array.from(state.selected),
        },
        (r) => `已转换 ${r.count} 个歌词`
      )
    );
    $("btnExprApply").addEventListener("click", () =>
      runQuickClean(
        "/api/tools/expression",
        {
          abbr: $("tExprAbbr").value,
          value: $("tExprVal").value === "" ? null : Number($("tExprVal").value),
          scope: state.selected.size > 0 ? "selected" : "all",
          selected_indices: Array.from(state.selected),
        },
        (r) => `已更新 ${r.count} 个音符的 ${r.abbr} 表情`
      )
    );

    // TAB 4: Inspector
    const syncInspMs = () => {
      const bpm = state.part && state.activeNoteIdx !== null ? state.part.notes[state.activeNoteIdx].bpm : 120;
      $("inspOff0Ms").textContent = `${ticksToMs(Number($("inspOff0Num").value || 0), bpm).toFixed(1)} ms`;
      $("inspOff1Ms").textContent = `${ticksToMs(Number($("inspOff1Num").value || 0), bpm).toFixed(1)} ms`;
    };
    $("inspOff0Range").addEventListener("input", (e) => {
      $("inspOff0Num").value = e.target.value;
      syncInspMs();
    });
    $("inspOff0Num").addEventListener("input", (e) => {
      $("inspOff0Range").value = e.target.value;
      syncInspMs();
    });
    $("inspOff1Range").addEventListener("input", (e) => {
      $("inspOff1Num").value = e.target.value;
      syncInspMs();
    });
    $("inspOff1Num").addEventListener("input", (e) => {
      $("inspOff1Range").value = e.target.value;
      syncInspMs();
    });
    $("btnSaveNote").addEventListener("click", saveInspectorNote);
    $("btnPrevNote").addEventListener("click", () => {
      if (state.part && state.activeNoteIdx > 0) scrollToNote(state.activeNoteIdx - 1);
    });
    $("btnNextNote").addEventListener("click", () => {
      if (state.part && state.activeNoteIdx !== null && state.activeNoteIdx + 1 < state.part.notes.length) {
        scrollToNote(state.activeNoteIdx + 1);
      }
    });

    // Canvas mouse interactions
    const canvas = $("pianoCanvas");
    const tooltip = $("canvasTooltip");

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (e.ctrlKey) {
          const rect = canvas.getBoundingClientRect();
          const mx = e.clientX - rect.left;
          const anchor = xToTick(mx);
          state.pxPerTick = Math.max(0.03, Math.min(0.8, state.pxPerTick * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
          state.scrollTick = Math.max(0, anchor - (mx - 44) / state.pxPerTick);
          $("zoomLabel").textContent = `${Math.round((state.pxPerTick / 0.14) * 100)}%`;
        } else {
          const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
          state.scrollTick = Math.max(0, state.scrollTick + (delta * 1.4) / state.pxPerTick);
        }
        drawCanvas();
      },
      { passive: false }
    );

    canvas.addEventListener("mousedown", (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (e.button === 1 || (e.button === 0 && e.altKey)) {
        state.isPanning = true;
        state.panStartX = mx;
        state.panStartTick = state.scrollTick;
        return;
      }
      if (e.button !== 0) return;

      const hit = hitTestNote(mx, my);
      if (hit) {
        if (e.ctrlKey || e.metaKey) {
          if (state.selected.has(hit.idx)) state.selected.delete(hit.idx);
          else state.selected.add(hit.idx);
        } else if (e.shiftKey && state.activeNoteIdx !== null) {
          for (let i = Math.min(state.activeNoteIdx, hit.idx); i <= Math.max(state.activeNoteIdx, hit.idx); i++) {
            state.selected.add(i);
          }
        } else {
          state.selected.clear();
          state.selected.add(hit.idx);
        }
        state.activeNoteIdx = hit.idx;
        updateSelectionChip();
        renderInspector();
        drawCanvas();
      } else {
        state.dragBox = { x0: mx, y0: my, x1: mx, y1: my, shift: e.shiftKey };
      }
    });

    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (state.isPanning) {
        state.scrollTick = Math.max(0, state.panStartTick - (mx - state.panStartX) / state.pxPerTick);
        drawCanvas();
        return;
      }
      if (state.dragBox) {
        state.dragBox.x1 = mx;
        state.dragBox.y1 = my;
        drawCanvas();
        return;
      }
      const hit = hitTestNote(mx, my);
      const nh = hit ? hit.idx : null;
      if (nh !== state.hoverNoteIdx) {
        state.hoverNoteIdx = nh;
        drawCanvas();
      }
      if (hit) {
        const ch = state.previewMap.get(hit.idx);
        tooltip.classList.remove("hidden");
        tooltip.style.left = `${Math.min(rect.width - 210, mx + 14)}px`;
        tooltip.style.top = `${Math.max(8, my - 10)}px`;
        tooltip.innerHTML = `
          <div><strong>#${hit.idx + 1} ${escHtml(hit.lyric)}</strong> <span class="muted">(${escHtml(hit.reading || "-")})</span></div>
          <div>声母: <b>${escHtml(hit.initial || "无")}</b> · ${escHtml(hit.group)}${hit.is_phrase_start ? ' · <span style="color:#a78bfa">句首</span>' : ""}</div>
          <div>当前: <b style="color:${hit.offset0 < 0 ? "#38bdf8" : "#f59e0b"}">${fmtOffset(hit.offset0)}</b>${hit.offset0_ms !== null ? ` (${hit.offset0_ms}ms)` : ""}</div>
          ${ch ? `<div style="color:#34d399">预览: <b>${fmtOffset(ch.new_offset)}</b> (${ch.new_ms ?? 0}ms) · ${escHtml(ch.reason)}</div>` : ""}
        `;
      } else {
        tooltip.classList.add("hidden");
      }
    });

    window.addEventListener("mouseup", () => {
      if (state.isPanning) state.isPanning = false;
      if (state.dragBox && state.part) {
        const b = state.dragBox;
        const rx0 = Math.min(b.x0, b.x1);
        const rx1 = Math.max(b.x0, b.x1);
        const ry0 = Math.min(b.y0, b.y1);
        const ry1 = Math.max(b.y0, b.y1);
        if (rx1 - rx0 > 5 || ry1 - ry0 > 5) {
          if (!b.shift) state.selected.clear();
          const m = getCanvasMetrics();
          state.part.notes.forEach((n) => {
            const x = tickToX(n.position);
            const nw = Math.max(4, n.duration * state.pxPerTick);
            const y = toneToY(n.tone, m);
            if (x + nw >= rx0 && x <= rx1 && y + m.rowH >= ry0 && y <= ry1) state.selected.add(n.idx);
          });
          updateSelectionChip();
        }
        state.dragBox = null;
        drawCanvas();
      }
    });

    canvas.addEventListener("mouseleave", () => {
      tooltip.classList.add("hidden");
      if (state.hoverNoteIdx !== null) {
        state.hoverNoteIdx = null;
        drawCanvas();
      }
    });

    window.addEventListener("resize", drawCanvas);

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !inInput) {
        e.preventDefault();
        if (state.undoCount > 0) doUndoRedo("undo");
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y" && !inInput) {
        e.preventDefault();
        if (state.redoCount > 0) doUndoRedo("redo");
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (state.project) saveLocal("");
      }
    });
  }

  // =========================================================================
  // Init
  // =========================================================================
  async function init() {
    bindEvents();
    syncConsonantVisibility();
    await Promise.all([refreshDiscovered(), loadPresets(), loadProfiles()]);
    setInterval(pollFileWatch, 3200);
    try {
      const proj = await api("/api/project");
      if (proj.loaded && proj.project) {
        state.project = proj.project;
        syncHeader(proj);
        renderPartDropdown();
        await loadPart(0, true);
      } else {
        drawCanvas();
      }
    } catch (_) {
      drawCanvas();
    }
  }

  init();
})();
