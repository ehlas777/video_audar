from __future__ import annotations

import io
import json
import mimetypes
import os
import re
import shutil
import threading
import webbrowser
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote
from uuid import uuid4

from .media import cut_audio_segment
from .models import CanonicalTranscriptDocument, CanonicalTranscriptSegment, RawTranscriptDocument, RawTranscriptSegment
from .pipeline import DIRTY_ASSET_HASH, PipelineRunner, RunSettings, _call_transcribe_audio
from .timecode import ms_to_tc
from .transcript import (
    DEFAULT_VOICE_CYCLE,
    MOOD_TAGS,
    NONVERBAL_TAGS,
    append_translated_segments,
    build_append_translation_prompt_segments,
    build_emotion_tags,
    build_tts_text,
    inject_long_non_speech_segments,
    sanitize_segments,
    sanitize_tag,
)

EMOTION_OPTIONS = ("amused", "serious", "curious", "excited", "sad", "angry", "tired", "panicked")
EFFECT_OPTIONS = ("", "laughs", "sighs", "whispers", "shouting", "gasp", "giggles")
VIDEO_FILE_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
TRANSCRIPTION_CHUNK_MS = 90_000


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VideoAudar Editor</title>
  <style>
    :root {
      --bg: #f2ede3;
      --panel: #fffaf3;
      --panel-2: #fff;
      --text: #231d18;
      --muted: #6e6255;
      --line: #d9ccb8;
      --accent: #ab5c2b;
      --accent-2: #2e7d61;
      --danger: #ab3f3f;
      --shadow: 0 18px 40px rgba(35, 29, 24, 0.08);
      --radius: 18px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(171, 92, 43, 0.14), transparent 30%),
        radial-gradient(circle at top right, rgba(46, 125, 97, 0.12), transparent 28%),
        linear-gradient(180deg, #f7f1e7 0%, var(--bg) 100%);
    }
    .shell {
      width: min(1400px, calc(100vw - 32px));
      margin: 20px auto 56px;
    }
    .hero {
      background: linear-gradient(140deg, rgba(255,255,255,0.96), rgba(255,247,236,0.92));
      border: 1px solid rgba(217, 204, 184, 0.9);
      border-radius: 28px;
      box-shadow: var(--shadow);
      padding: 24px;
      display: grid;
      gap: 16px;
    }
    .hero-top {
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: flex-start;
      flex-wrap: wrap;
    }
    .hero h1 {
      margin: 0;
      font-size: clamp(28px, 4vw, 46px);
      line-height: 1.05;
      letter-spacing: -0.03em;
    }
    .subtle {
      color: var(--muted);
      font-size: 14px;
    }
    .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .config-strip {
      display: grid;
      gap: 10px;
      padding: 16px 18px;
      background: rgba(255,255,255,0.72);
      border: 1px solid rgba(217, 204, 184, 0.92);
      border-radius: 18px;
    }
    .config-row {
      display: grid;
      gap: 12px;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: end;
    }
    button {
      appearance: none;
      border: 0;
      border-radius: 999px;
      padding: 11px 16px;
      background: var(--text);
      color: #fff;
      font: inherit;
      cursor: pointer;
      transition: transform 120ms ease, opacity 120ms ease, background 120ms ease;
    }
    button:hover { transform: translateY(-1px); }
    button.secondary {
      background: rgba(35, 29, 24, 0.08);
      color: var(--text);
    }
    button.success { background: var(--accent-2); }
    button.warning { background: var(--accent); }
    button:disabled { opacity: 0.5; cursor: wait; transform: none; }
    .stats {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
    }
    .stat {
      padding: 10px 14px;
      border-radius: 14px;
      background: rgba(255,255,255,0.7);
      border: 1px solid rgba(217, 204, 184, 0.8);
      min-width: 150px;
    }
    .stat .label {
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .stat .value {
      display: block;
      margin-top: 4px;
      font-weight: 700;
      font-size: 18px;
    }
    #segments {
      margin-top: 24px;
      display: grid;
      gap: 18px;
    }
    .segment {
      background: rgba(255,255,255,0.92);
      border: 1px solid rgba(217, 204, 184, 0.95);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .segment-head {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      padding: 18px 20px 12px;
      flex-wrap: wrap;
    }
    .segment-title {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    .badge {
      padding: 6px 10px;
      border-radius: 999px;
      background: rgba(171, 92, 43, 0.12);
      color: var(--accent);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .badge.ok {
      background: rgba(46, 125, 97, 0.12);
      color: var(--accent-2);
    }
    .badge.warn {
      background: rgba(171, 63, 63, 0.12);
      color: var(--danger);
    }
    .segment-meta {
      color: var(--muted);
      font-size: 13px;
    }
    .segment-body {
      padding: 0 20px 20px;
      display: grid;
      gap: 16px;
    }
    .grid {
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(12, minmax(0, 1fr));
    }
    .field {
      display: grid;
      gap: 7px;
    }
    .field label {
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }
    textarea, select, input {
      width: 100%;
      border: 1px solid var(--line);
      background: var(--panel-2);
      border-radius: 14px;
      padding: 12px 14px;
      font: inherit;
      color: var(--text);
      resize: vertical;
      min-height: 48px;
    }
    textarea.readonly {
      background: var(--panel);
    }
    .span-12 { grid-column: span 12; }
    .span-6 { grid-column: span 6; }
    .span-4 { grid-column: span 4; }
    .span-3 { grid-column: span 3; }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    .save-note {
      color: var(--muted);
      font-size: 13px;
      min-height: 18px;
    }
    .media-grid {
      display: grid;
      gap: 16px;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    }
    .media-box {
      background: rgba(255,250,243,0.72);
      border: 1px solid rgba(217, 204, 184, 0.9);
      border-radius: 18px;
      padding: 14px;
      display: grid;
      gap: 10px;
    }
    .media-box img, .media-box video, .final-box video {
      width: 100%;
      display: block;
      border-radius: 14px;
      background: #ddd1bd;
    }
    .media-box audio {
      width: 100%;
    }
    .hidden {
      display: none;
    }
    .final-box {
      margin-top: 20px;
      background: rgba(255,255,255,0.82);
      border: 1px solid rgba(217, 204, 184, 0.95);
      border-radius: 24px;
      box-shadow: var(--shadow);
      padding: 18px;
      display: none;
      gap: 12px;
    }
    .final-box.visible { display: grid; }
    .empty {
      padding: 28px;
      text-align: center;
      color: var(--muted);
      background: rgba(255,255,255,0.72);
      border: 1px dashed rgba(171, 92, 43, 0.35);
      border-radius: 20px;
    }
    .busy {
      position: fixed;
      inset: 0;
      background: rgba(35, 29, 24, 0.2);
      backdrop-filter: blur(2px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 999;
    }
    .busy.visible { display: flex; }
    .busy-card {
      background: rgba(255,255,255,0.95);
      border-radius: 20px;
      border: 1px solid rgba(217, 204, 184, 0.95);
      padding: 18px 22px;
      box-shadow: var(--shadow);
      min-width: 260px;
      text-align: center;
    }
    @media (max-width: 900px) {
      .config-row { grid-template-columns: 1fr; }
      .span-6, .span-4, .span-3 { grid-column: span 12; }
      .shell { width: min(100vw - 18px, 1400px); margin-top: 10px; }
      .hero, .segment { border-radius: 22px; }
    }
  </style>
</head>
<body>
  <div class="busy" id="busy">
    <div class="busy-card">
      <div id="busy-text">Working...</div>
    </div>
  </div>
  <div class="shell">
    <section class="hero">
      <div class="hero-top">
        <div>
          <div class="subtle">Transcript editor with autosave, TTS refresh, and image-backed segments</div>
          <h1 id="title">Loading...</h1>
          <div class="subtle" id="paths"></div>
        </div>
        <div class="actions">
          <input id="video-file-input" type="file" accept="video/*,.mp4,.mov,.mkv,.avi,.webm,.m4v" hidden />
          <button class="secondary" id="choose-video-btn">Choose video</button>
          <button class="secondary" id="choose-movie-btn">Choose movie</button>
          <button class="secondary" id="reload-btn">Reload</button>
          <button class="secondary" id="continue-transcription-btn">Continue transcription</button>
          <button class="warning" id="add-end-btn">Add image segment</button>
          <button class="success" id="render-final-btn">Render final video</button>
        </div>
      </div>
      <div class="config-strip">
        <div class="field">
          <label>GEMINI_API_KEY</label>
          <div class="config-row">
            <input id="gemini-key-input" type="password" placeholder="Paste Gemini API key once, it will be saved locally" />
            <button class="secondary" id="save-keys-btn">Save keys</button>
          </div>
        </div>
        <div class="field">
          <label>VERTEX_API_KEY</label>
          <div class="config-row">
            <input id="vertex-key-input" type="password" placeholder="Optional: Vertex key for automatic TTS fallback" />
          </div>
          <div class="subtle">If Gemini TTS times out, the app will switch to Vertex automatically when this key is set.</div>
        </div>
        <div class="save-note" id="config-note"></div>
      </div>
      <div class="stats" id="stats"></div>
      <div class="final-box" id="final-box"></div>
    </section>
    <section id="segments"></section>
  </div>
  <script>
    const state = {
      project: null,
      pendingFocusSegmentId: null,
      saveTimers: new Map(),
      saveNotes: new Map(),
      configSaveTimer: null,
      uploadMode: "video",
    };

    function setBusy(isBusy, text = "Working...") {
      const busy = document.getElementById("busy");
      const busyText = document.getElementById("busy-text");
      busyText.textContent = text;
      busy.classList.toggle("visible", isBusy);
    }

    async function api(path, options = {}) {
      const init = { ...options, cache: "no-store", headers: { "Content-Type": "application/json", ...(options.headers || {}) } };
      if (!init.body) {
        delete init.headers["Content-Type"];
      }
      const response = await fetch(path, init);
      if (!response.ok) {
        let detail = response.statusText;
        try {
          const payload = await response.json();
          detail = payload.error || detail;
        } catch (_) {}
        throw new Error(detail);
      }
      if (response.status === 204) {
        return null;
      }
      return response.json();
    }

    async function uploadVideo(file, projectType = "video") {
      const formData = new FormData();
      formData.append("video", file);
      formData.append("projectType", projectType);
      const response = await fetch("/api/select-video", {
        method: "POST",
        cache: "no-store",
        body: formData,
      });
      if (!response.ok) {
        let detail = response.statusText;
        try {
          const payload = await response.json();
          detail = payload.error || detail;
        } catch (_) {}
        throw new Error(detail);
      }
      return response.json();
    }

    function setConfigNote(text) {
      const node = document.getElementById("config-note");
      if (node) {
        node.textContent = text;
      }
    }

    async function saveConfigKeys() {
      const geminiInput = document.getElementById("gemini-key-input");
      const vertexInput = document.getElementById("vertex-key-input");
      const geminiValue = geminiInput.value.trim();
      const vertexValue = vertexInput.value.trim();
      if (!geminiValue && !vertexValue) {
        setConfigNote("Enter at least one API key first");
        return;
      }
      try {
        setConfigNote("Saving keys...");
        const body = {};
        if (geminiValue) {
          body.geminiApiKey = geminiValue;
        }
        if (vertexValue) {
          body.vertexApiKey = vertexValue;
        }
        const payload = await api("/api/config", {
          method: "PATCH",
          body: JSON.stringify(body),
        });
        if (state.project) {
          state.project.config = payload;
        }
        geminiInput.value = "";
        vertexInput.value = "";
        geminiInput.placeholder = payload.geminiApiKeyMask
          ? `Saved locally (${payload.geminiApiKeyMask})`
          : "Paste Gemini API key once, it will be saved locally";
        vertexInput.placeholder = payload.vertexApiKeyMask
          ? `Saved locally (${payload.vertexApiKeyMask})`
          : "Optional: Vertex key for automatic TTS fallback";
        setConfigNote("Saved locally");
      } catch (error) {
        setConfigNote(`Save failed: ${error.message}`);
      }
    }

    function scheduleConfigSave() {
      setConfigNote("Saving keys...");
      if (state.configSaveTimer) {
        clearTimeout(state.configSaveTimer);
      }
      state.configSaveTimer = setTimeout(() => {
        saveConfigKeys();
        state.configSaveTimer = null;
      }, 500);
    }

    function formatBadge(segment) {
      const badges = [];
      const kindLabel = segment.segmentKind === "generated_image"
        ? "image segment"
        : (segment.segmentKind === "original_audio" ? "original audio" : "source video");
      const kindClass = segment.segmentKind === "generated_image" ? "" : "ok";
      badges.push(`<span class="badge ${kindClass}">${kindLabel}</span>`);
      if (segment.ttsDirty) {
        badges.push('<span class="badge warn">tts needs refresh</span>');
      } else if (segment.hasTts) {
        badges.push('<span class="badge ok">tts ready</span>');
      }
      if (segment.segmentKind === "generated_image") {
        if (segment.imageDirty) {
          badges.push('<span class="badge warn">image needs refresh</span>');
        } else if (segment.hasImage) {
          badges.push('<span class="badge ok">image ready</span>');
        }
      }
      return badges.join("");
    }

    function formatDurationMs(value) {
      const totalSeconds = Math.max(0, Math.round(Number(value || 0) / 1000));
      const minutes = Math.floor(totalSeconds / 60);
      const seconds = totalSeconds % 60;
      return `${minutes}:${String(seconds).padStart(2, "0")}`;
    }

    function renderProject() {
      const project = state.project;
      if (!project) {
        return;
      }
      const keyInput = document.getElementById("gemini-key-input");
      const vertexInput = document.getElementById("vertex-key-input");
      const config = project.config || {};
      keyInput.placeholder = config.hasGeminiApiKey
        ? `Saved locally (${config.geminiApiKeyMask || "configured"})`
        : "Paste Gemini API key once, it will be saved locally";
      vertexInput.placeholder = config.hasVertexApiKey
        ? `Saved locally (${config.vertexApiKeyMask || "configured"})`
        : "Optional: Vertex key for automatic TTS fallback";
      if (!keyInput.value && !vertexInput.value) {
        setConfigNote(
          (config.hasGeminiApiKey || config.hasVertexApiKey)
            ? "Saved locally"
            : "API keys not set"
        );
      }
      const ready = !!project.ready;
      document.getElementById("title").textContent = project.title;
      document.getElementById("paths").textContent = ready
        ? `${project.inputVideo} -> ${project.outputDir}`
        : (project.message || "");
      const continueButton = document.getElementById("continue-transcription-btn");
      continueButton.disabled = !ready || !project.canContinueTranscription;
      continueButton.textContent = project.canContinueTranscription ? "Continue transcription" : "Transcription complete";
      continueButton.title = project.continuationMessage || "";
      document.getElementById("add-end-btn").disabled = !ready;
      document.getElementById("render-final-btn").disabled = !ready;

      const stats = document.getElementById("stats");
      stats.innerHTML = "";
      if (!ready) {
        const finalBox = document.getElementById("final-box");
        finalBox.className = "final-box";
        finalBox.innerHTML = "";
        document.getElementById("segments").innerHTML = '<div class="empty">Choose a video from this page. It will be uploaded locally and the editor will open automatically when the transcript is ready.</div>';
        return;
      }
      const statItems = [
        ["Profile", project.projectType === "movie" ? "Movie clip" : "Video"],
        ["Segments", String(project.segments.length)],
        ["Format", `${project.video.width}x${project.video.height} (${project.video.aspectRatio})`],
        ["Speakers", String(project.speakerProfiles.length)],
        ["Remaining", project.canContinueTranscription ? formatDurationMs(project.remainingTranscriptionMs || 0) : "Fully covered"],
        ["Final video", project.finalVideoUrl ? "Ready" : "Not rendered"],
      ];
      for (const [label, value] of statItems) {
        const node = document.createElement("div");
        node.className = "stat";
        node.innerHTML = `<span class="label">${label}</span><span class="value">${value}</span>`;
        stats.appendChild(node);
      }

      const finalBox = document.getElementById("final-box");
      if (project.finalVideoUrl) {
        finalBox.className = "final-box visible";
        finalBox.innerHTML = `
          <div style="display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap;">
            <strong>Final video</strong>
            <a href="${project.finalVideoUrl}" target="_blank" rel="noreferrer">Open media</a>
          </div>
          <video controls preload="none" src="${project.finalVideoUrl}?v=${Date.now()}"></video>
        `;
      } else {
        finalBox.className = "final-box";
        finalBox.innerHTML = "";
      }

      const container = document.getElementById("segments");
      if (!project.segments.length) {
        container.innerHTML = '<div class="empty">No segments available.</div>';
        return;
      }

      const speakerOptions = project.speakerProfiles.map((speaker) => {
        const selected = speaker.id === project.defaultSpeakerId ? " selected" : "";
        return `<option value="${speaker.id}"${selected}>${speaker.label}</option>`;
      }).join("");
      const voiceOptions = project.voiceOptions.map((voice) => `<option value="${voice}">${voice}</option>`).join("");
      const emotionOptions = project.emotionOptions.map((emotion) => `<option value="${emotion}">${emotion}</option>`).join("");
      const effectOptions = project.effectOptions.map((effect) => {
        const label = effect || "none";
        return `<option value="${effect}">${label}</option>`;
      }).join("");

      container.innerHTML = project.segments.map((segment) => {
        const speakerMarkup = project.speakerProfiles.map((speaker) => {
          const selected = speaker.id === segment.speakerId ? " selected" : "";
          return `<option value="${speaker.id}"${selected}>${speaker.label}</option>`;
        }).join("") || speakerOptions;
        const voiceMarkup = project.voiceOptions.map((voice) => {
          const selected = voice === segment.voiceName ? " selected" : "";
          return `<option value="${voice}"${selected}>${voice}</option>`;
        }).join("") || voiceOptions;
        const emotionMarkup = project.emotionOptions.map((emotion) => {
          const selected = emotion === segment.emotion ? " selected" : "";
          return `<option value="${emotion}"${selected}>${emotion}</option>`;
        }).join("") || emotionOptions;
        const effectMarkup = project.effectOptions.map((effect) => {
          const selected = effect === segment.effect ? " selected" : "";
          const label = effect || "none";
          return `<option value="${effect}"${selected}>${label}</option>`;
        }).join("") || effectOptions;

        return `
          <article class="segment" id="card-${segment.id}">
            <div class="segment-head">
              <div class="segment-title">
                <strong>${segment.id}</strong>
                ${formatBadge(segment)}
              </div>
              <div class="segment-meta">${segment.startTc} -> ${segment.endTc}</div>
            </div>
            <div class="segment-body">
              ${segment.segmentKind === "original_audio" ? `
                <div class="empty">This non-speech segment keeps the original source audio because the silence or ambient-only stretch lasts longer than 3 seconds.</div>
              ` : `
              <div class="grid">
                <div class="field span-12">
                  <label>Source text</label>
                  <textarea class="readonly" data-segment-id="${segment.id}" data-field="sourceText" placeholder="Edit source transcript here">${escapeHtml(segment.sourceText || "")}</textarea>
                </div>
                <div class="field span-12">
                  <label>Kazakh dub text</label>
                  <textarea data-segment-id="${segment.id}" data-field="kkText" placeholder="Edit translation here">${escapeHtml(segment.kkText || "")}</textarea>
                </div>
                <div class="field span-3">
                  <label>Emotion</label>
                  <select data-segment-id="${segment.id}" data-field="emotion">${emotionMarkup}</select>
                </div>
                <div class="field span-3">
                  <label>Effect</label>
                  <select data-segment-id="${segment.id}" data-field="effect">${effectMarkup}</select>
                </div>
                <div class="field span-3">
                  <label>Speaker</label>
                  <select data-segment-id="${segment.id}" data-field="speakerId">${speakerMarkup}</select>
                </div>
                <div class="field span-3">
                  <label>Voice</label>
                  <select data-segment-id="${segment.id}" data-field="voiceName">${voiceMarkup}</select>
                </div>
                ${segment.segmentKind === "generated_image" ? `
                  <div class="field span-12">
                    <label>Image prompt</label>
                    <textarea data-segment-id="${segment.id}" data-field="imagePrompt" placeholder="Prompt for generated image">${escapeHtml(segment.imagePrompt || "")}</textarea>
                  </div>
                ` : ""}
              </div>
                <div class="toolbar">
                <button class="secondary" data-action="add-after" data-segment-id="${segment.id}">Add image segment after</button>
                ${segment.segmentKind === "source_video" ? `<button class="secondary" data-action="retranscribe-tail" data-segment-id="${segment.id}">Retranscribe tail</button>` : ""}
                ${segment.segmentKind === "generated_image" ? `<button class="warning" data-action="generate-image" data-segment-id="${segment.id}">Generate image</button>` : ""}
                <button class="success" data-action="regenerate" data-segment-id="${segment.id}">Refresh TTS + segment</button>
                <span class="save-note" id="save-note-${segment.id}">${state.saveNotes.get(segment.id) || ""}</span>
              </div>
              <div class="media-grid">
                ${segment.segmentKind === "generated_image" ? `
                  <div class="media-box">
                    <strong>Generated image</strong>
                    ${segment.imageUrl ? `<img loading="lazy" src="${segment.imageUrl}?v=${Date.now()}" alt="${segment.id}" />` : '<div class="subtle">No image generated yet.</div>'}
                  </div>
                ` : ""}
                <div class="media-box">
                  <strong>TTS audio</strong>
                  ${segment.ttsUrl ? `
                    <button class="secondary" data-action="load-media" data-target-id="audio-${segment.id}" data-media-kind="audio" data-media-url="${segment.ttsUrl}?v=${Date.now()}">Load audio</button>
                    <audio id="audio-${segment.id}" class="hidden" controls preload="none"></audio>
                  ` : '<div class="subtle">No audio yet.</div>'}
                </div>
                <div class="media-box">
                  <strong>Rendered segment</strong>
                  ${segment.renderedVideoUrl ? `
                    <button class="secondary" data-action="load-media" data-target-id="video-${segment.id}" data-media-kind="video" data-media-url="${segment.renderedVideoUrl}?v=${Date.now()}">Load video</button>
                    <video id="video-${segment.id}" class="hidden" controls preload="none"></video>
                  ` : '<div class="subtle">No rendered segment yet.</div>'}
                </div>
              </div>
              `}
            </div>
          </article>
        `;
      }).join("");

      bindInteractiveHandlers();

      if (state.pendingFocusSegmentId) {
        const target = document.querySelector(`textarea[data-segment-id="${state.pendingFocusSegmentId}"][data-field="kkText"]`);
        if (target) {
          target.focus();
        }
        state.pendingFocusSegmentId = null;
      }
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function bindInteractiveHandlers() {
      document.querySelectorAll("textarea[data-field='sourceText'], textarea[data-field='kkText'], textarea[data-field='imagePrompt']").forEach((node) => {
        node.addEventListener("input", () => scheduleSave(node.dataset.segmentId, node.dataset.field, node.value));
      });
      document.querySelectorAll("select[data-field]").forEach((node) => {
        node.addEventListener("change", () => saveField(node.dataset.segmentId, node.dataset.field, node.value, false));
      });
      document.querySelectorAll("button[data-action]").forEach((node) => {
        node.addEventListener("click", (event) => handleAction(event, node.dataset.action, node.dataset.segmentId));
      });
    }

    function setSaveNote(segmentId, text) {
      state.saveNotes.set(segmentId, text);
      const node = document.getElementById(`save-note-${segmentId}`);
      if (node) {
        node.textContent = text;
      }
    }

    function scheduleSave(segmentId, field, value) {
      setSaveNote(segmentId, "Saving...");
      const key = `${segmentId}:${field}`;
      if (state.saveTimers.has(key)) {
        clearTimeout(state.saveTimers.get(key));
      }
      const timer = setTimeout(() => {
        saveField(segmentId, field, value, true);
        state.saveTimers.delete(key);
      }, 500);
      state.saveTimers.set(key, timer);
    }

    async function saveField(segmentId, field, value, silent) {
      try {
        const payload = await api(`/api/segments/${segmentId}`, {
          method: "PATCH",
          body: JSON.stringify({ [field]: value }),
        });
        const index = state.project.segments.findIndex((item) => item.id === payload.segment.id);
        if (index >= 0) {
          state.project.segments[index] = payload.segment;
        }
        state.project.finalVideoUrl = "";
        const finalBox = document.getElementById("final-box");
        if (finalBox) {
          finalBox.className = "final-box";
          finalBox.innerHTML = "";
        }
        setSaveNote(segmentId, "Saved");
        if (!silent) {
          renderProject();
        }
      } catch (error) {
        setSaveNote(segmentId, `Save failed: ${error.message}`);
      }
    }

    async function handleAction(event, action, segmentId) {
      if (action === "load-media") {
        const button = event.currentTarget;
        const targetId = button.dataset.targetId;
        const mediaUrl = button.dataset.mediaUrl;
        const target = document.getElementById(targetId);
        if (!target) {
          return;
        }
        if (!target.getAttribute("src")) {
          target.setAttribute("src", mediaUrl);
          target.classList.remove("hidden");
          target.load();
          button.textContent = button.dataset.mediaKind === "audio" ? "Reload audio" : "Reload video";
        } else {
          target.setAttribute("src", mediaUrl);
          target.load();
        }
        return;
      }
      try {
        if (action === "add-after") {
          setBusy(true, "Adding segment...");
          const project = await api("/api/segments", {
            method: "POST",
            body: JSON.stringify({ afterId: segmentId }),
          });
          state.project = project;
          state.pendingFocusSegmentId = project.lastAddedSegmentId || null;
          renderProject();
          return;
        }
        if (action === "generate-image") {
          setBusy(true, "Generating image...");
          state.project = await api(`/api/segments/${segmentId}/generate-image`, {
            method: "POST",
          });
          renderProject();
          return;
        }
        if (action === "retranscribe-tail") {
          setBusy(true, "Retranscribing tail...");
          state.project = await api(`/api/segments/${segmentId}/retranscribe-tail`, {
            method: "POST",
          });
          renderProject();
          return;
        }
        if (action === "regenerate") {
          setBusy(true, "Refreshing segment TTS and video...");
          state.project = await api(`/api/segments/${segmentId}/regenerate`, {
            method: "POST",
          });
          renderProject();
          return;
        }
      } catch (error) {
        alert(error.message);
      } finally {
        setBusy(false);
      }
    }

    async function loadProject() {
      try {
        setBusy(true, "Loading project...");
        state.project = await api("/api/project");
        renderProject();
      } catch (error) {
        alert(error.message);
      } finally {
        setBusy(false);
      }
    }

    document.getElementById("choose-video-btn").addEventListener("click", () => {
      state.uploadMode = "video";
      document.getElementById("video-file-input").click();
    });
    document.getElementById("choose-movie-btn").addEventListener("click", () => {
      state.uploadMode = "movie";
      document.getElementById("video-file-input").click();
    });
    document.getElementById("save-keys-btn").addEventListener("click", () => saveConfigKeys());
    document.getElementById("gemini-key-input").addEventListener("input", () => scheduleConfigSave());
    document.getElementById("vertex-key-input").addEventListener("input", () => scheduleConfigSave());
    document.getElementById("video-file-input").addEventListener("change", async (event) => {
      const file = event.target.files && event.target.files[0];
      if (!file) {
        return;
      }
      try {
        setBusy(true, "Uploading video and preparing project...");
        state.project = await uploadVideo(file, state.uploadMode || "video");
        state.saveNotes.clear();
        state.pendingFocusSegmentId = null;
        renderProject();
      } catch (error) {
        alert(error.message);
      } finally {
        event.target.value = "";
        setBusy(false);
      }
    });
    document.getElementById("reload-btn").addEventListener("click", () => loadProject());
    document.getElementById("continue-transcription-btn").addEventListener("click", async () => {
      try {
        setBusy(true, "Continuing transcription...");
        state.project = await api("/api/continue-transcription", { method: "POST" });
        renderProject();
      } catch (error) {
        alert(error.message);
      } finally {
        setBusy(false);
      }
    });
    document.getElementById("add-end-btn").addEventListener("click", async () => {
      try {
        setBusy(true, "Adding segment...");
        const project = await api("/api/segments", {
          method: "POST",
          body: JSON.stringify({}),
        });
        state.project = project;
        state.pendingFocusSegmentId = project.lastAddedSegmentId || null;
        renderProject();
      } catch (error) {
        alert(error.message);
      } finally {
        setBusy(false);
      }
    });
    document.getElementById("render-final-btn").addEventListener("click", async () => {
      try {
        setBusy(true, "Rendering final video...");
        state.project = await api("/api/render-final", { method: "POST" });
        renderProject();
      } catch (error) {
        alert(error.message);
      } finally {
        setBusy(false);
      }
    });

    loadProject();
  </script>
</body>
</html>
"""


class EditorProjectService:
    def __init__(
        self,
        *,
        input_video: Path | None,
        output_dir: Path,
        settings: RunSettings,
    ) -> None:
        self.workspace_dir = output_dir.resolve()
        self._input_video = input_video.resolve() if input_video is not None else None
        self._output_dir = self.workspace_dir if input_video is not None else None
        self.settings = settings
        self._project_type = str(settings.project_type or "video").strip().lower() or "video"
        self._lock = threading.RLock()
        self._video_props: dict[str, Any] | None = None
        self._last_added_segment_id = ""
        self._config_path = self.workspace_dir / "editor-config.json"
        self._config = self._load_config()
        self._apply_runtime_config()
        self._restore_last_project()
        if self.has_project:
            self._remember_current_project()

    @property
    def has_project(self) -> bool:
        return self._input_video is not None and self._output_dir is not None

    @property
    def input_video(self) -> Path:
        if self._input_video is None:
            raise RuntimeError("Select a video first")
        return self._input_video

    @property
    def output_dir(self) -> Path:
        if self._output_dir is None:
            raise RuntimeError("Select a video first")
        return self._output_dir

    def ensure_project(self) -> CanonicalTranscriptDocument:
        with self._lock:
            if not self.has_project:
                raise RuntimeError("Select a video first")
            prepared = self._runner().prepare_project(self.input_video, self.output_dir)
            self._video_props = dict(prepared.video_props)
            return prepared.document

    def load_document(self) -> CanonicalTranscriptDocument:
        if not self.has_project:
            raise RuntimeError("Select a video first")
        document = self.ensure_project()
        transcription_path = self.output_dir / "transcription.json"
        if transcription_path.exists():
            loaded = CanonicalTranscriptDocument.load(transcription_path)
            self._project_type = str(loaded.project_type or self._project_type).strip().lower() or self._project_type
            return loaded
        return document

    def save_document(self, document: CanonicalTranscriptDocument) -> None:
        (self.output_dir / "transcription.json").write_text(
            json.dumps(document.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def project_payload(self) -> dict[str, Any]:
        with self._lock:
            if not self.has_project:
                return {
                    "ready": False,
                    "title": "Select a video",
                    "message": "Choose a local video file from this page to start the dubbing editor.",
                    "inputVideo": "",
                    "outputDir": "",
                    "video": {
                        "width": 0,
                        "height": 0,
                        "aspectRatio": "",
                    },
                    "speakerProfiles": [],
                    "defaultSpeakerId": self._default_speaker_profile()["id"],
                    "voiceOptions": list(self.settings.voice_cycle or DEFAULT_VOICE_CYCLE),
                    "emotionOptions": list(EMOTION_OPTIONS),
                    "effectOptions": list(EFFECT_OPTIONS),
                    "segments": [],
                    "projectType": self._project_type,
                    "canContinueTranscription": False,
                    "continuationMessage": "Choose a video first.",
                    "remainingTranscriptionMs": 0,
                    "finalVideoUrl": "",
                    "config": self.config_payload(),
                }
            document = self.load_document()
            payload = self._serialize_project(document)
            payload["ready"] = True
            return payload

    def config_payload(self) -> dict[str, Any]:
        key = self._current_gemini_api_key()
        vertex_key = self._current_vertex_api_key()
        return {
            "hasGeminiApiKey": bool(key),
            "geminiApiKeyMask": self._mask_secret(key),
            "hasVertexApiKey": bool(vertex_key),
            "vertexApiKeyMask": self._mask_secret(vertex_key),
        }

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "geminiApiKey" in payload:
                gemini_api_key = str(payload["geminiApiKey"]).strip()
                if gemini_api_key:
                    self._config["gemini_api_key"] = gemini_api_key
                else:
                    self._config.pop("gemini_api_key", None)
            if "vertexApiKey" in payload:
                vertex_api_key = str(payload["vertexApiKey"]).strip()
                if vertex_api_key:
                    self._config["vertex_api_key"] = vertex_api_key
                else:
                    self._config.pop("vertex_api_key", None)
            if "geminiApiKey" in payload or "vertexApiKey" in payload:
                self._save_config()
                self._apply_runtime_config()
            return self.config_payload()

    def select_uploaded_video(self, filename: str, source_stream: Any, *, project_type: str = "video") -> dict[str, Any]:
        with self._lock:
            suffix = Path(filename or "").suffix.lower()
            if suffix not in VIDEO_FILE_EXTENSIONS:
                raise RuntimeError("Unsupported video file type")
            token = self._project_token(Path(filename).stem)
            uploads_dir = self.workspace_dir / "uploads"
            projects_dir = self.workspace_dir / "projects"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            projects_dir.mkdir(parents=True, exist_ok=True)
            upload_path = uploads_dir / f"{token}{suffix}"
            with upload_path.open("wb") as handle:
                shutil.copyfileobj(source_stream, handle)
            self._input_video = upload_path.resolve()
            self._output_dir = (projects_dir / token).resolve()
            self._project_type = "movie" if str(project_type).strip().lower() == "movie" else "video"
            self._video_props = None
            self._last_added_segment_id = ""
            self._remember_current_project()
            self.ensure_project()
            payload = self._serialize_project(self.load_document())
            payload["ready"] = True
            return payload

    def update_segment(self, segment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            document = self.load_document()
            speaker_profiles = self._speaker_profiles(document)
            segments: list[CanonicalTranscriptSegment] = []
            updated_segment: CanonicalTranscriptSegment | None = None
            for segment in document.segments:
                if segment.id != segment_id:
                    segments.append(segment)
                    continue
                updated_segment = self._apply_segment_patch(segment, payload, speaker_profiles)
                segments.append(updated_segment)
            if updated_segment is None:
                raise KeyError(f"Unknown segment id: {segment_id}")
            document = replace(document, segments=segments)
            self.save_document(document)
            self._invalidate_final_outputs()
            return {"segment": self._serialize_segment(updated_segment, document)}

    def continue_transcription(self) -> dict[str, Any]:
        with self._lock:
            document = self.load_document()
            last_end_ms = self._transcription_end_ms(document)
            if last_end_ms >= document.duration_ms:
                raise RuntimeError("Current transcription already reaches the end of the video.")

            return self._append_transcription_tail(
                document=document,
                start_ms=last_end_ms,
                preserved_document=document,
            )

    def retranscribe_tail(self, segment_id: str) -> dict[str, Any]:
        with self._lock:
            document = self.load_document()
            start_segment = self._find_segment(document, segment_id)
            start_ms = int(start_segment.start_ms)
            preserved_segments = [segment for segment in document.segments if segment.start_ms < start_ms]
            preserved_document = replace(document, segments=preserved_segments)
            removed_segments = [segment for segment in document.segments if segment.start_ms >= start_ms]
            self._clear_segment_artifacts(removed_segments)
            return self._append_transcription_tail(
                document=document,
                start_ms=start_ms,
                preserved_document=preserved_document,
            )

    def add_segment(self, after_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            document = self.load_document()
            speaker_profiles = self._speaker_profiles(document)
            insert_at = len(document.segments)
            if after_id:
                for index, segment in enumerate(document.segments, start=1):
                    if segment.id == after_id:
                        insert_at = index
                        break
            segment_id = self._next_segment_id(document)
            start_ms, end_ms = self._suggest_segment_bounds(document, insert_at)
            speaker = speaker_profiles[0] if speaker_profiles else self._default_speaker_profile()
            new_segment = CanonicalTranscriptSegment(
                id=segment_id,
                speaker_id=speaker["id"],
                speaker_label=speaker["label"],
                voice_name=speaker["voiceName"],
                speaker_tag=speaker["tag"],
                speaker_gender="unknown",
                start_ms=start_ms,
                end_ms=end_ms,
                start_tc=ms_to_tc(start_ms),
                end_tc=ms_to_tc(end_ms),
                source_text="",
                kk_text="",
                emotion_tags=["serious"],
                tts_text="",
                tts_audio_file=str((Path("tts") / f"{segment_id}.wav").as_posix()),
                tts_source_hash=DIRTY_ASSET_HASH,
                source_video_file="",
                segment_kind="generated_image",
                image_prompt="",
                image_file=str((Path("images") / f"{segment_id}.png").as_posix()),
                image_source_hash=DIRTY_ASSET_HASH,
                rendered_video_file=str((Path("segments") / "rendered" / f"{segment_id}.mp4").as_posix()),
            )
            segments = list(document.segments)
            segments.insert(insert_at, new_segment)
            document = replace(document, segments=segments)
            self.save_document(document)
            self._invalidate_final_outputs()
            self._last_added_segment_id = segment_id
            payload = self._serialize_project(document)
            payload["lastAddedSegmentId"] = segment_id
            return payload

    def generate_image(self, segment_id: str) -> dict[str, Any]:
        with self._lock:
            document = self.load_document()
            segment = self._find_segment(document, segment_id)
            if segment.segment_kind != "generated_image":
                raise RuntimeError(f"Segment {segment_id} is not image-backed")
            prompt = (segment.image_prompt or segment.kk_text or segment.source_text).strip()
            if not prompt:
                raise RuntimeError("Image prompt is empty")
            image_path = self.output_dir / segment.image_file
            enhanced_prompt = self._runner()._service().generate_image_to_file(  # noqa: SLF001
                prompt=prompt,
                aspect_ratio=self._video_aspect_ratio(),
                model=self.settings.image_model,
                output_path=image_path,
            )
            final_prompt = enhanced_prompt or prompt
            image_hash = self._image_source_hash(prompt=final_prompt)
            updated_segment = replace(
                segment,
                image_prompt=final_prompt,
                image_source_hash=image_hash,
            )
            document = self._replace_segment(document, updated_segment)
            self.save_document(document)
            self._invalidate_final_outputs()
            return self._serialize_project(document)

    def regenerate_segment(self, segment_id: str) -> dict[str, Any]:
        with self._lock:
            document = self.load_document()
            segment = self._find_segment(document, segment_id)
            if segment.segment_kind == "original_audio":
                raise RuntimeError(f"Segment {segment_id} keeps original audio and does not use TTS")
            if not segment.tts_text.strip():
                raise RuntimeError(f"Segment {segment_id} has empty TTS text")
            if segment.segment_kind == "generated_image":
                image_path = self.output_dir / segment.image_file
                if not image_path.exists():
                    raise RuntimeError(f"Generate an image for {segment_id} before rendering")
            self._runner(segment_ids=(segment_id,)).run(self.input_video, self.output_dir)
            refreshed = self.load_document()
            return self._serialize_project(refreshed)

    def render_final(self) -> dict[str, Any]:
        with self._lock:
            self._runner().run(self.input_video, self.output_dir)
            return self._serialize_project(self.load_document())

    def media_path(self, relative_path: str) -> Path:
        candidate = (self.output_dir / relative_path).resolve()
        root = self.output_dir.resolve()
        if root != candidate and root not in candidate.parents:
            raise PermissionError("Invalid media path")
        return candidate

    def _runner(self, **overrides: Any) -> PipelineRunner:
        return PipelineRunner(settings=replace(self.settings, project_type=self._project_type, **overrides))

    def _serialize_project(self, document: CanonicalTranscriptDocument) -> dict[str, Any]:
        video_props = self._video_props or {}
        speaker_profiles = self._speaker_profiles(document)
        payload = {
            "title": self.input_video.name,
            "inputVideo": str(self.input_video),
            "outputDir": str(self.output_dir),
            "projectType": self._project_type,
            "video": {
                "width": int(video_props.get("width", 0)),
                "height": int(video_props.get("height", 0)),
                "aspectRatio": self._video_aspect_ratio(video_props),
            },
            "speakerProfiles": speaker_profiles,
            "defaultSpeakerId": speaker_profiles[0]["id"] if speaker_profiles else self._default_speaker_profile()["id"],
            "voiceOptions": self._voice_options(document),
            "emotionOptions": list(EMOTION_OPTIONS),
            "effectOptions": list(EFFECT_OPTIONS),
            "canContinueTranscription": self._remaining_transcription_ms(document) > 0,
            "continuationMessage": (
                "Continue transcription from the current end of the transcript."
                if self._remaining_transcription_ms(document) > 0
                else "This transcript already reaches the end of the video."
            ),
            "remainingTranscriptionMs": self._remaining_transcription_ms(document),
            "segments": [self._serialize_segment(segment, document) for segment in document.segments],
            "finalVideoUrl": self._media_url("final.mp4") if (self.output_dir / "final.mp4").exists() else "",
            "config": self.config_payload(),
        }
        if self._last_added_segment_id:
            payload["lastAddedSegmentId"] = self._last_added_segment_id
        return payload

    def _serialize_segment(
        self,
        segment: CanonicalTranscriptSegment,
        document: CanonicalTranscriptDocument,
    ) -> dict[str, Any]:
        tts_path = self.output_dir / segment.tts_audio_file if segment.tts_audio_file else None
        image_path = self.output_dir / segment.image_file if segment.image_file else None
        rendered_path = self.output_dir / segment.rendered_video_file
        return {
            "id": segment.id,
            "segmentKind": segment.segment_kind,
            "speakerGender": segment.speaker_gender,
            "speakerId": segment.speaker_id,
            "speakerLabel": segment.speaker_label,
            "speakerTag": segment.speaker_tag,
            "voiceName": segment.voice_name,
            "sourceText": segment.source_text,
            "kkText": segment.kk_text,
            "emotionTags": list(segment.emotion_tags),
            "emotion": self._lead_emotion(segment),
            "effect": self._effect_tag(segment),
            "ttsText": segment.tts_text,
            "ttsDirty": self._tts_dirty(segment, tts_path),
            "hasTts": bool(tts_path and tts_path.exists()),
            "ttsUrl": self._media_url(segment.tts_audio_file) if tts_path and tts_path.exists() else "",
            "startTc": segment.start_tc,
            "endTc": segment.end_tc,
            "imagePrompt": segment.image_prompt,
            "imageDirty": self._image_dirty(segment, image_path),
            "hasImage": bool(image_path and image_path.exists()),
            "imageUrl": self._media_url(segment.image_file) if image_path and image_path.exists() else "",
            "renderedVideoUrl": self._media_url(segment.rendered_video_file) if rendered_path.exists() else "",
            "hasRenderedVideo": rendered_path.exists(),
        }

    def _apply_segment_patch(
        self,
        segment: CanonicalTranscriptSegment,
        payload: dict[str, Any],
        speaker_profiles: list[dict[str, str]],
    ) -> CanonicalTranscriptSegment:
        updated = segment
        mark_tts_dirty = False
        mark_image_dirty = False

        if "kkText" in payload:
            kk_text = str(payload["kkText"]).strip()
            if kk_text != updated.kk_text:
                updated = replace(updated, kk_text=kk_text)
                mark_tts_dirty = True
        if "sourceText" in payload:
            source_text = str(payload["sourceText"]).strip()
            if source_text != updated.source_text:
                updated = replace(updated, source_text=source_text)
        if "emotion" in payload:
            lead = sanitize_tag(str(payload["emotion"]))
            if lead not in MOOD_TAGS:
                lead = "serious"
            extra = self._effect_tag(updated)
            tags = [lead]
            if extra:
                tags.append(extra)
            updated = replace(updated, emotion_tags=tags)
            mark_tts_dirty = True
        if "effect" in payload:
            extra = sanitize_tag(str(payload["effect"]))
            lead = self._lead_emotion(updated)
            tags = [lead]
            if extra in NONVERBAL_TAGS:
                tags.append(extra)
            updated = replace(updated, emotion_tags=tags)
            mark_tts_dirty = True
        if "speakerId" in payload:
            selected = str(payload["speakerId"]).strip()
            profile = next((item for item in speaker_profiles if item["id"] == selected), None)
            if profile is not None:
                updated = replace(
                    updated,
                    speaker_id=profile["id"],
                    speaker_label=profile["label"],
                    speaker_tag=profile["tag"],
                    voice_name=profile["voiceName"],
                )
                mark_tts_dirty = True
        if "voiceName" in payload:
            voice_name = str(payload["voiceName"]).strip() or updated.voice_name
            if voice_name != updated.voice_name:
                updated = replace(
                    updated,
                    voice_name=voice_name,
                    speaker_label=self._speaker_label_with_voice(updated.speaker_label, updated.speaker_id, voice_name),
                )
                mark_tts_dirty = True
        if "imagePrompt" in payload and updated.segment_kind == "generated_image":
            image_prompt = str(payload["imagePrompt"]).strip()
            if image_prompt != updated.image_prompt:
                updated = replace(updated, image_prompt=image_prompt)
                mark_image_dirty = True

        if mark_tts_dirty:
            updated = replace(
                updated,
                tts_text=build_tts_text(updated.kk_text, updated.emotion_tags),
                tts_source_hash=DIRTY_ASSET_HASH,
            )
        if mark_image_dirty:
            updated = replace(updated, image_source_hash=DIRTY_ASSET_HASH)
        return updated

    def _replace_segment(
        self,
        document: CanonicalTranscriptDocument,
        updated_segment: CanonicalTranscriptSegment,
    ) -> CanonicalTranscriptDocument:
        return replace(
            document,
            segments=[updated_segment if segment.id == updated_segment.id else segment for segment in document.segments],
        )

    def _find_segment(self, document: CanonicalTranscriptDocument, segment_id: str) -> CanonicalTranscriptSegment:
        for segment in document.segments:
            if segment.id == segment_id:
                return segment
        raise KeyError(f"Unknown segment id: {segment_id}")

    def _tts_dirty(self, segment: CanonicalTranscriptSegment, tts_path: Path | None) -> bool:
        if segment.segment_kind == "original_audio" or tts_path is None:
            return False
        if not tts_path.exists():
            return True
        if segment.tts_source_hash == DIRTY_ASSET_HASH:
            return True
        if segment.tts_source_hash:
            return segment.tts_source_hash != self._runner()._segment_tts_source_hash(segment)  # noqa: SLF001
        return False

    def _image_dirty(self, segment: CanonicalTranscriptSegment, image_path: Path | None) -> bool:
        if segment.segment_kind != "generated_image":
            return False
        if image_path is None or not image_path.exists():
            return True
        if segment.image_source_hash == DIRTY_ASSET_HASH:
            return True
        if not segment.image_source_hash:
            return False
        prompt = (segment.image_prompt or segment.kk_text or segment.source_text).strip()
        return segment.image_source_hash != self._image_source_hash(prompt=prompt)

    def _image_source_hash(self, *, prompt: str) -> str:
        payload = {
            "prompt": prompt,
            "aspect_ratio": self._video_aspect_ratio(),
            "image_model": self.settings.image_model,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _lead_emotion(self, segment: CanonicalTranscriptSegment) -> str:
        for tag in segment.emotion_tags:
            if tag in MOOD_TAGS:
                return tag
        return "serious"

    def _effect_tag(self, segment: CanonicalTranscriptSegment) -> str:
        for tag in segment.emotion_tags:
            if tag in NONVERBAL_TAGS:
                return tag
        return ""

    def _speaker_profiles(self, document: CanonicalTranscriptDocument) -> list[dict[str, str]]:
        profiles: list[dict[str, str]] = []
        seen: set[str] = set()
        for segment in document.segments:
            if segment.segment_kind == "original_audio":
                continue
            if segment.speaker_id in seen:
                continue
            seen.add(segment.speaker_id)
            profiles.append(
                {
                    "id": segment.speaker_id,
                    "label": segment.speaker_label,
                    "tag": segment.speaker_tag,
                    "voiceName": segment.voice_name,
                }
            )
        if not profiles:
            profiles.append(self._default_speaker_profile())
        return profiles

    def _default_speaker_profile(self) -> dict[str, str]:
        voice_name = (self.settings.voice_cycle or DEFAULT_VOICE_CYCLE)[0]
        return {
            "id": "speaker_1",
            "label": f"Speaker 1 - {voice_name}",
            "tag": "narrator",
            "voiceName": voice_name,
        }

    def _voice_options(self, document: CanonicalTranscriptDocument) -> list[str]:
        values = list(self.settings.voice_cycle or DEFAULT_VOICE_CYCLE)
        for segment in document.segments:
            if segment.voice_name and segment.voice_name not in values:
                values.append(segment.voice_name)
        return values

    def _video_aspect_ratio(self, props: dict[str, Any] | None = None) -> str:
        props = props or self._video_props or {}
        width = int(props.get("width", 0))
        height = int(props.get("height", 0))
        return "16:9" if width >= height else "9:16"

    def _media_url(self, relative_path: str) -> str:
        return f"/media/{quote(relative_path)}"

    def _load_config(self) -> dict[str, Any]:
        if not self._config_path.exists():
            return {}
        try:
            payload = json.loads(self._config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _save_config(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._config_path.write_text(
            json.dumps(self._config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _restore_last_project(self) -> None:
        if self.has_project:
            return
        payload = self._config.get("last_project")
        if isinstance(payload, dict) and self._try_apply_project_record(payload):
            return
        discovered = self._discover_last_project()
        if discovered is None:
            return
        self._input_video = discovered["input_video"]
        self._output_dir = discovered["output_dir"]
        self._project_type = str(discovered.get("project_type", "video")).strip().lower() or "video"
        self._remember_current_project()

    def _try_apply_project_record(self, payload: dict[str, Any]) -> bool:
        input_video_raw = str(payload.get("input_video", "")).strip()
        output_dir_raw = str(payload.get("output_dir", "")).strip()
        if not input_video_raw or not output_dir_raw:
            return False
        input_video = Path(input_video_raw).expanduser()
        output_dir = Path(output_dir_raw).expanduser()
        if not input_video.exists() or not input_video.is_file():
            self._config.pop("last_project", None)
            self._save_config()
            return False
        self._input_video = input_video.resolve()
        self._output_dir = output_dir.resolve()
        self._project_type = "movie" if str(payload.get("project_type", "video")).strip().lower() == "movie" else "video"
        return True

    def _discover_last_project(self) -> dict[str, Path | str] | None:
        projects_dir = self.workspace_dir / "projects"
        if not projects_dir.exists():
            return None
        candidates: list[tuple[int, Path, Path, str]] = []
        for transcription_path in projects_dir.glob("*/transcription.json"):
            try:
                payload = json.loads(transcription_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            source_video = str(payload.get("source_video", "")).strip()
            if not source_video:
                continue
            project_dir = transcription_path.parent.resolve()
            input_video = (project_dir / source_video).resolve()
            if not input_video.exists() or not input_video.is_file():
                continue
            candidates.append(
                (
                    transcription_path.stat().st_mtime_ns,
                    input_video,
                    project_dir,
                    str(payload.get("project_type", "video")).strip().lower() or "video",
                )
            )
        if not candidates:
            return None
        _, input_video, output_dir, project_type = max(candidates, key=lambda item: item[0])
        return {
            "input_video": input_video,
            "output_dir": output_dir,
            "project_type": project_type,
        }

    def _remember_current_project(self) -> None:
        if not self.has_project:
            return
        self._config["last_project"] = {
            "input_video": str(self.input_video),
            "output_dir": str(self.output_dir),
            "project_type": self._project_type,
        }
        self._save_config()

    def _apply_runtime_config(self) -> None:
        key = str(self._config.get("gemini_api_key", "")).strip()
        if key:
            os.environ["GEMINI_API_KEY"] = key
        vertex_key = str(self._config.get("vertex_api_key", "")).strip()
        if vertex_key:
            os.environ["VERTEX_API_KEY"] = vertex_key

    def _current_gemini_api_key(self) -> str:
        return (
            str(self._config.get("gemini_api_key", "")).strip()
            or str(os.environ.get("GEMINI_API_KEY", "")).strip()
            or str(os.environ.get("GOOGLE_API_KEY", "")).strip()
        )

    def _current_vertex_api_key(self) -> str:
        return (
            str(self._config.get("vertex_api_key", "")).strip()
            or str(os.environ.get("VERTEX_API_KEY", "")).strip()
        )

    def _mask_secret(self, value: str) -> str:
        cleaned = str(value or "").strip()
        if len(cleaned) <= 8:
            return "*" * len(cleaned)
        return f"{cleaned[:4]}...{cleaned[-4:]}"

    def _invalidate_final_outputs(self) -> None:
        (self.output_dir / "final.mp4").unlink(missing_ok=True)
        (self.output_dir / "final.dry.mp4").unlink(missing_ok=True)

    def _clear_segment_artifacts(self, segments: list[CanonicalTranscriptSegment]) -> None:
        for segment in segments:
            for relative_path in (
                segment.tts_audio_file,
                segment.source_video_file,
                segment.rendered_video_file,
                segment.image_file,
            ):
                if not relative_path:
                    continue
                path = self.output_dir / relative_path
                path.unlink(missing_ok=True)

    def _mark_segments_tts_dirty(
        self,
        document: CanonicalTranscriptDocument,
        segment_ids: set[str],
    ) -> CanonicalTranscriptDocument:
        return replace(
            document,
            segments=[
                replace(segment, tts_source_hash=DIRTY_ASSET_HASH) if segment.id in segment_ids else segment
                for segment in document.segments
            ],
        )

    def _speaker_label_with_voice(self, current_label: str, speaker_id: str, voice_name: str) -> str:
        prefix = current_label.split(" - ", 1)[0].strip()
        if not prefix:
            prefix = speaker_id.replace("_", " ").title()
        return f"{prefix} - {voice_name}"

    def _project_token(self, stem: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]+", "-", stem.strip().lower()).strip("-")
        return f"{cleaned or 'video'}-{uuid4().hex[:8]}"

    def _append_transcription_tail(
        self,
        *,
        document: CanonicalTranscriptDocument,
        start_ms: int,
        preserved_document: CanonicalTranscriptDocument,
    ) -> dict[str, Any]:
        prepared = self._runner().prepare_project(self.input_video, self.output_dir)
        self._video_props = dict(prepared.video_props)
        service = self._runner()._service()  # noqa: SLF001
        raw_tail_document = self._transcribe_audio_range(
            service=service,
            source_audio_path=prepared.audio_path,
            start_ms=start_ms,
            end_ms=document.duration_ms,
        )

        appended_raw_segments = sanitize_segments(raw_tail_document.segments, duration_ms=document.duration_ms)
        appended_raw_segments = [
            segment
            for segment in appended_raw_segments
            if segment.end_ms > start_ms and (segment.segment_kind != "speech" or segment.source_text.strip())
        ]
        appended_raw_segments = inject_long_non_speech_segments(
            appended_raw_segments,
            range_start_ms=start_ms,
            range_end_ms=document.duration_ms,
        )
        if not appended_raw_segments:
            raise RuntimeError("No new transcript segments were produced for the selected tail range.")

        next_segment_number = self._next_segment_number(preserved_document)
        translation_payload = build_append_translation_prompt_segments(
            preserved_document,
            appended_raw_segments,
            start_index=next_segment_number,
        )
        translation_records = service.translate_segments(
            segments_payload=translation_payload,
            model=self.settings.translation_model,
            allowed_tags=tuple(EMOTION_OPTIONS) + tuple(tag for tag in EFFECT_OPTIONS if tag),
        )
        speech_segments = [segment for segment in appended_raw_segments if segment.segment_kind == "speech"]
        raw_by_id = {payload["id"]: raw_segment for payload, raw_segment in zip(translation_payload, speech_segments, strict=True)}
        translation_map: dict[str, tuple[str, list[str], str]] = {}
        for record in translation_records:
            resolved_id = self._runner()._resolve_translation_segment_id(record.id, raw_by_id)  # noqa: SLF001
            raw_segment = raw_by_id[resolved_id]
            translation_map[resolved_id] = (
                record.kk_text,
                build_emotion_tags(raw_segment.emotion, record.lead_tag, record.extra_tag),
                record.speaker_hint,
            )

        updated_document = append_translated_segments(
            preserved_document,
            appended_raw_segments,
            translation_map,
            start_index=next_segment_number,
            output_dir=self.output_dir,
            voice_cycle=self.settings.voice_cycle,
        )
        updated_document = self._mark_segments_tts_dirty(
            updated_document,
            {segment.id for segment in updated_document.segments[len(preserved_document.segments) :]},
        )
        self.save_document(updated_document)

        raw_document = self._load_raw_document(prepared.raw_transcription_path, document)
        raw_summary = raw_document.summary.strip() or raw_tail_document.summary.strip()
        existing_raw_segments = [segment for segment in raw_document.segments if int(segment.end_ms) <= start_ms]
        prepared.raw_transcription_path.write_text(
            json.dumps(
                RawTranscriptDocument(
                    summary=raw_summary,
                    segments=[*existing_raw_segments, *appended_raw_segments],
                    model=raw_document.model or raw_tail_document.model or self.settings.transcription_model,
                ).to_dict(),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        self._last_added_segment_id = updated_document.segments[-1].id
        self._invalidate_final_outputs()
        payload = self._serialize_project(updated_document)
        payload["lastAddedSegmentId"] = self._last_added_segment_id
        return payload

    def _transcribe_audio_range(
        self,
        *,
        service: Any,
        source_audio_path: Path,
        start_ms: int,
        end_ms: int,
    ) -> RawTranscriptDocument:
        total_duration_ms = max(0, int(end_ms) - int(start_ms))
        if total_duration_ms <= 0:
            return RawTranscriptDocument(summary="", segments=[], model=self.settings.transcription_model)

        summaries: list[str] = []
        collected_segments: list[RawTranscriptSegment] = []
        chunk_count = max(1, (total_duration_ms + TRANSCRIPTION_CHUNK_MS - 1) // TRANSCRIPTION_CHUNK_MS)
        for chunk_index in range(chunk_count):
            chunk_start_ms = start_ms + chunk_index * TRANSCRIPTION_CHUNK_MS
            chunk_end_ms = min(end_ms, chunk_start_ms + TRANSCRIPTION_CHUNK_MS)
            chunk_audio_path = self.output_dir / "audio" / f"continue_{chunk_start_ms:010d}.wav"
            cut_audio_segment(source_audio_path, chunk_start_ms, chunk_end_ms, chunk_audio_path)
            try:
                print(
                    f"[transcribe tail {chunk_index + 1}/{chunk_count}] {ms_to_tc(chunk_start_ms)} -> {ms_to_tc(chunk_end_ms)}",
                    flush=True,
                )
                raw_chunk = _call_transcribe_audio(
                    service,
                    audio_path=chunk_audio_path,
                    model=self.settings.transcription_model,
                    project_type=self._project_type,
                )
            finally:
                chunk_audio_path.unlink(missing_ok=True)
            if raw_chunk.summary.strip():
                summaries.append(raw_chunk.summary.strip())
            collected_segments.extend(
                RawTranscriptSegment(
                    speaker=segment.speaker,
                    start_ms=chunk_start_ms + int(segment.start_ms),
                    end_ms=chunk_start_ms + int(segment.end_ms),
                    source_text=segment.source_text,
                    emotion=segment.emotion,
                    speaker_gender=segment.speaker_gender,
                    segment_kind=segment.segment_kind,
                )
                for segment in raw_chunk.segments
            )
        return RawTranscriptDocument(
            summary=summaries[0] if summaries else "",
            segments=collected_segments,
            model=self.settings.transcription_model,
        )

    def _transcription_end_ms(self, document: CanonicalTranscriptDocument) -> int:
        source_segments = [
            segment.end_ms
            for segment in document.segments
            if segment.segment_kind in {"source_video", "original_audio"}
        ]
        if source_segments:
            return max(source_segments)
        return max((segment.end_ms for segment in document.segments), default=0)

    def _remaining_transcription_ms(self, document: CanonicalTranscriptDocument) -> int:
        return max(0, int(document.duration_ms) - self._transcription_end_ms(document))

    def _next_segment_number(self, document: CanonicalTranscriptDocument) -> int:
        numeric_ids = []
        for segment in document.segments:
            try:
                numeric_ids.append(int(segment.id.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
        return max(numeric_ids, default=0) + 1

    def _next_segment_id(self, document: CanonicalTranscriptDocument) -> str:
        return f"seg_{self._next_segment_number(document):04d}"

    def _load_raw_document(self, path: Path, document: CanonicalTranscriptDocument) -> RawTranscriptDocument:
        if path.exists():
            try:
                return RawTranscriptDocument.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass
        return RawTranscriptDocument(
            summary=document.summary,
            segments=[],
            model=document.transcription_model,
        )

    def _suggest_segment_bounds(
        self,
        document: CanonicalTranscriptDocument,
        insert_at: int,
    ) -> tuple[int, int]:
        max_start = max(0, document.duration_ms - 1)
        previous_segment = document.segments[insert_at - 1] if insert_at > 0 else None
        next_segment = document.segments[insert_at] if insert_at < len(document.segments) else None
        start_ms = previous_segment.end_ms if previous_segment else 0
        start_ms = min(max(0, start_ms), max_start)
        if next_segment is not None and next_segment.start_ms > start_ms + 1:
            end_ms = start_ms + max(1, (next_segment.start_ms - start_ms) // 2)
        else:
            end_ms = min(document.duration_ms, start_ms + 1)
        end_ms = max(start_ms + 1, min(document.duration_ms, end_ms))
        return start_ms, end_ms


def serve_editor(
    *,
    input_video: Path | None,
    output_dir: Path,
    settings: RunSettings,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    service = EditorProjectService(input_video=input_video, output_dir=output_dir, settings=settings)
    if input_video is not None:
        service.ensure_project()

    class EditorHandler(BaseHTTPRequestHandler):
        server_version = "VideoAudarEditor/1.0"

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._write_html(INDEX_HTML)
                return
            if self.path == "/api/project":
                self._write_json(service.project_payload())
                return
            if self.path.startswith("/media/"):
                self._serve_media()
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_PATCH(self) -> None:  # noqa: N802
            if self.path == "/api/config":
                try:
                    payload = self._read_json(optional=True)
                    self._write_json(service.update_config(payload))
                except Exception as exc:  # noqa: BLE001
                    self._write_error(exc)
                return
            if self.path.startswith("/api/segments/"):
                try:
                    segment_id = self.path.removeprefix("/api/segments/")
                    payload = self._read_json()
                    self._write_json(service.update_segment(segment_id, payload))
                except Exception as exc:  # noqa: BLE001
                    self._write_error(exc)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            try:
                if self.path == "/api/select-video":
                    filename, file_obj, fields = self._read_uploaded_video()
                    project_type = str(fields.get("projectType", "video")).strip().lower() or "video"
                    self._write_json(service.select_uploaded_video(filename, file_obj, project_type=project_type))
                    return
                if self.path == "/api/segments":
                    payload = self._read_json(optional=True)
                    after_id = str(payload.get("afterId", "")).strip() or None
                    self._write_json(service.add_segment(after_id=after_id))
                    return
                if self.path == "/api/render-final":
                    self._write_json(service.render_final())
                    return
                if self.path == "/api/continue-transcription":
                    self._write_json(service.continue_transcription())
                    return
                if self.path.endswith("/retranscribe-tail") and self.path.startswith("/api/segments/"):
                    segment_id = self.path.removeprefix("/api/segments/").removesuffix("/retranscribe-tail")
                    self._write_json(service.retranscribe_tail(segment_id))
                    return
                if self.path.endswith("/generate-image") and self.path.startswith("/api/segments/"):
                    segment_id = self.path.removeprefix("/api/segments/").removesuffix("/generate-image")
                    self._write_json(service.generate_image(segment_id))
                    return
                if self.path.endswith("/regenerate") and self.path.startswith("/api/segments/"):
                    segment_id = self.path.removeprefix("/api/segments/").removesuffix("/regenerate")
                    self._write_json(service.regenerate_segment(segment_id))
                    return
            except Exception as exc:  # noqa: BLE001
                if self._is_client_disconnect(exc):
                    return
                self._write_error(exc)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _serve_media(self) -> None:
            try:
                relative_path = unquote(self.path.removeprefix("/media/"))
                media_path = service.media_path(relative_path)
                if not media_path.exists() or not media_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                mime_type = mimetypes.guess_type(media_path.name)[0] or "application/octet-stream"
                body = media_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:  # noqa: BLE001
                if self._is_client_disconnect(exc):
                    return
                self._write_error(exc)

        def _read_uploaded_video(self) -> tuple[str, Any, dict[str, str]]:
            content_type = self.headers.get("Content-Type", "")
            match = re.search(r'boundary="?([^";]+)"?', content_type)
            if "multipart/form-data" not in content_type or match is None:
                raise RuntimeError("Expected multipart form upload")
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise RuntimeError("Video file is missing")
            body = self.rfile.read(content_length)
            boundary = f"--{match.group(1)}".encode("utf-8")
            fields: dict[str, str] = {}
            filename = ""
            file_payload = b""
            for part in body.split(boundary):
                part = part.strip()
                if not part or part == b"--":
                    continue
                if part.endswith(b"--"):
                    part = part[:-2].rstrip()
                headers_block, separator, payload = part.partition(b"\r\n\r\n")
                if not separator:
                    continue
                headers_text = headers_block.decode("utf-8", errors="replace")
                disposition = next(
                    (line for line in headers_text.split("\r\n") if line.lower().startswith("content-disposition:")),
                    "",
                )
                payload = payload.rstrip(b"\r\n")
                name_match = re.search(r'name="([^"]+)"', disposition)
                field_name = name_match.group(1).strip() if name_match else ""
                if field_name == "video":
                    filename_match = re.search(r'filename="([^"]+)"', disposition)
                    filename = filename_match.group(1).strip() if filename_match else ""
                    file_payload = payload
                    continue
                if field_name:
                    fields[field_name] = payload.decode("utf-8", errors="replace").strip()
            if not filename or not file_payload:
                raise RuntimeError("Video file is missing")
            return filename, io.BytesIO(file_payload), fields

        def _read_json(self, optional: bool = False) -> dict[str, Any]:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                return {} if optional else {}
            raw = self.rfile.read(content_length)
            if not raw:
                return {}
            return json.loads(raw.decode("utf-8"))

        def _write_html(self, body: str) -> None:
            data = body.encode("utf-8")
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:  # noqa: BLE001
                if not self._is_client_disconnect(exc):
                    raise

        def _write_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:  # noqa: BLE001
                if not self._is_client_disconnect(exc):
                    raise

        def _write_error(self, exc: Exception) -> None:
            if self._is_client_disconnect(exc):
                return
            try:
                self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as write_exc:  # noqa: BLE001
                if not self._is_client_disconnect(write_exc):
                    raise

        def _is_client_disconnect(self, exc: Exception) -> bool:
            return isinstance(exc, (BrokenPipeError, ConnectionResetError))

    server = ThreadingHTTPServer((host, port), EditorHandler)
    url = f"http://{host}:{port}"
    print(f"[editor] {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
