/**
 * 3006 — Multilingual Video-to-Text Portrait Engine
 *
 * Recreates the moving portrait in assets/suruthika.mp4 purely from
 * tens of thousands of properly shaped repetitions of her name across
 * 10 scripts — zero underlying video pixels appear outside letterforms.
 *
 * Architecture (GPU-first):
 * - Offscreen Canvas 2D renders all 10 scripts with native HarfBuzz
 *   shaping (including RTL Arabic joining) into a bold, ink-balanced,
 *   mipmapped Unicode texture atlas.
 * - Live video frame uploads to GPU once per decoded video frame.
 * - A compact 256×144 analysis texture encodes perceptual luminance,
 *   local facial contrast, and multi-scale Sobel edge magnitude.
 * - Vertex shader handles adaptive 3-tier density handoff (preventing
 *   muddy overlap), breathing drift, and organic anisotropic cursor
 *   flow across ~20,000+ static GPU instances with zero CPU trig loops.
 * - Fragment shader applies unsharp-mask facial sharpening (eyes, brows,
 *   nose, lips, hair) strictly inside each glyph stroke mask.
 * - Includes a full Canvas 2D fallback if WebGL2 is unavailable.
 */
(function (global) {
  "use strict";

  const TEXT_SOURCES = [
    {
      text: "SURUTHIKA",
      script: "Latin",
      dir: "ltr",
      font: '"Segoe UI Variable Display", "Segoe UI", "Noto Sans", system-ui, sans-serif',
      weight: 800,
      strokeBoost: 0.6,
    },
    {
      text: "சுருதிகா",
      script: "Tamil",
      dir: "ltr",
      font: '"Nirmala UI", "Nirmala Text", "Noto Sans Tamil", sans-serif',
      weight: 700,
      strokeBoost: 0.9,
    },
    {
      text: "सुरुथिका",
      script: "Devanagari",
      dir: "ltr",
      font: '"Nirmala UI", "Nirmala Text", "Noto Sans Devanagari", sans-serif',
      weight: 700,
      strokeBoost: 1.0,
    },
    {
      text: "수루티카",
      script: "Hangul",
      dir: "ltr",
      font: '"Malgun Gothic", "Noto Sans KR", sans-serif',
      weight: 700,
      strokeBoost: 1.6,
    },
    {
      text: "スルティカ",
      script: "Katakana",
      dir: "ltr",
      font: '"Yu Gothic UI", "Yu Gothic", "MS Gothic", "Noto Sans JP", sans-serif',
      weight: 700,
      strokeBoost: 1.7,
    },
    {
      text: "సురుతిక",
      script: "Telugu",
      dir: "ltr",
      font: '"Nirmala UI", "Nirmala Text", "Noto Sans Telugu", sans-serif',
      weight: 700,
      strokeBoost: 1.0,
    },
    {
      text: "സുരുതിക",
      script: "Malayalam",
      dir: "ltr",
      font: '"Nirmala UI", "Nirmala Text", "Noto Sans Malayalam", sans-serif',
      weight: 700,
      strokeBoost: 0.9,
    },
    {
      text: "سوروتيكا",
      script: "Arabic",
      dir: "rtl",
      font: '"Segoe UI", "Tahoma", "Arial", "Noto Naskh Arabic", sans-serif',
      weight: 700,
      strokeBoost: 1.7,
    },
    {
      text: "সুরুথিকা",
      script: "Bengali",
      dir: "ltr",
      font: '"Nirmala UI", "Nirmala Text", "Noto Sans Bengali", sans-serif',
      weight: 700,
      strokeBoost: 1.0,
    },
    {
      text: "Сурутика",
      script: "Cyrillic",
      dir: "ltr",
      font: '"Segoe UI", "Arial", "Noto Sans", sans-serif',
      weight: 800,
      strokeBoost: 0.7,
    },
  ];

  // GPU Vertex Shader: computes adaptive tier visibility, breathing drift,
  // and organic non-circular cursor flow in parallel for every word instance.
  const VERTEX_SHADER_SRC = `#version 300 es
  precision highp float;

  const vec2 QUAD[6] = vec2[6](
    vec2(-0.5, -0.5),
    vec2( 0.5, -0.5),
    vec2(-0.5,  0.5),
    vec2(-0.5,  0.5),
    vec2( 0.5, -0.5),
    vec2( 0.5,  0.5)
  );

  layout(location = 0) in vec2 aHome;       // Normalized [0..1] center
  layout(location = 1) in vec2 aSize;       // Normalized [0..1] width, height
  layout(location = 2) in vec4 aAtlasRect;  // u0, v0, u1, v1
  layout(location = 3) in vec2 aMeta;       // tier (0/1/2), random phase

  uniform sampler2D uAnalysisTex;           // R=luma, G=localContrast, B=edge
  uniform vec2 uCanvasSize;
  uniform float uAspect;
  uniform float uTime;
  uniform vec2 uPointer;
  uniform vec2 uWake;
  uniform vec2 uPointerVel;
  uniform float uPointerStrength;
  uniform float uReveal;

  out vec2 vAtlasUV;
  out vec2 vVideoUV;
  out vec2 vCenterUV;
  out float vAlpha;
  out float vBoost;
  out float vEdge;

  float hash21(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }

  void main() {
    vec2 home = aHome;
    float tier = aMeta.x;
    float phase = aMeta.y;

    // Read local facial luminance, contrast, and multi-scale Sobel edge density
    vec3 info = texture(uAnalysisTex, clamp(home, 0.0, 1.0)).rgb;
    float luma = info.r;
    float contrast = info.g;
    float edge = info.b;

    // Combined saliency emphasizes eyes, eyebrows, nose ridge, lips & hair strands
    float detail = clamp(edge * 0.72 + contrast * 0.65, 0.0, 1.0);

    // Subtle facial center prior keeps eyes/nose/lips rich even under soft lighting
    vec2 fc = (home - vec2(0.5, 0.44)) * vec2(1.0, 0.95);
    float facePrior = smoothstep(0.62, 0.14, length(fc));
    float saliency = clamp(detail + facePrior * 0.11, 0.0, 1.0);

    // Mutually-exclusive smooth adaptive density handoff:
    // Avoids muddy triple-overlap so ONLY the sharpest appropriate text scale
    // dominates each facial region.
    float midFade = smoothstep(0.14, 0.36, saliency);
    float fineFade = smoothstep(0.36, 0.62, saliency);

    float tierAlpha = 1.0;
    if (tier < 0.5) {
      // Base tier fills smooth skin/background cleanly, stepping aside on sharp contours
      tierAlpha = mix(1.0, 0.14, midFade) * mix(1.0, 0.35, fineFade);
    } else if (tier < 1.5) {
      // Detail tier owns mid-contour facial planes (brows, cheeks, jawline, hair flow)
      tierAlpha = midFade * (1.0 - fineFade * 0.78);
    } else {
      // Micro tier owns crispest high-resolution detail (eyes, lashes, lips, highlights)
      tierAlpha = fineFade;
    }

    // Subtle organic breathing motion
    float driftScale = (tier < 0.5) ? 0.00075 : (tier < 1.5 ? 0.00045 : 0.00025);
    vec2 pos = home + vec2(
      sin(uTime * 0.85 + phase + home.y * 10.0),
      cos(uTime * 0.68 + phase + home.x * 12.0) * 0.72
    ) * driftScale;

    float scale = 1.0;
    float angle = sin(uTime * 0.38 + phase) * 0.006;
    float boost = 0.0;

    // Organic anisotropic cursor field (NO circular magnifying glass)
    if (uPointerStrength > 0.005) {
      float invAspect = 1.0 / max(uAspect, 0.1);
      vec2 d = home - uPointer;
      vec2 dIso = vec2(d.x, d.y * invAspect);

      float vSpeed = length(uPointerVel);
      float vAng = vSpeed > 0.01 ? atan(uPointerVel.y, uPointerVel.x) : 0.0;
      float cv = cos(vAng);
      float sv = sin(vAng);
      vec2 rot = vec2(dIso.x * cv + dIso.y * sv, -dIso.x * sv + dIso.y * cv);
      float stretch = 1.0 + min(0.55, vSpeed * 0.42);
      float anisoDist = length(vec2(rot.x / stretch, rot.y));

      float ang = atan(dIso.y, dIso.x);
      float warp = 1.0
        + 0.22 * sin(ang * 3.0 + uTime * 0.72)
        + 0.14 * sin(ang * 5.0 - uTime * 0.48)
        + 0.10 * cos(ang * 2.0 + uTime * 0.36 + home.y * 3.2);
      float dNorm = anisoDist / (0.145 * warp);

      vec2 wd = home - uWake;
      vec2 wdIso = vec2(wd.x, wd.y * invAspect);
      float wNorm = length(wdIso) / (0.125 * (1.0 + 0.17 * cos(ang * 3.0 - uTime * 0.55)));

      float pInf = dNorm < 1.32 ? pow(max(0.0, 1.0 - dNorm / 1.32), 2.15) : 0.0;
      float wInf = wNorm < 1.24 ? pow(max(0.0, 1.0 - wNorm / 1.24), 2.4) * 0.52 : 0.0;
      float inf = clamp(max(pInf, wInf), 0.0, 1.0) * uPointerStrength;

      if (inf > 0.004) {
        vec2 nDir = dIso / max(anisoDist, 0.018);
        vec2 tDir = vec2(-nDir.y, nDir.x);
        float curlSign = sin(uTime * 0.5 + phase * 0.5) >= 0.0 ? 1.0 : -1.0;

        vec2 push = nDir * (0.013 * inf * (1.0 - inf * 0.35))
                  + tDir * (0.009 * inf * curlSign)
                  + clamp(uPointerVel, -1.0, 1.0) * (0.022 * inf);
        pos += vec2(push.x, push.y * uAspect);

        // Gentle clarity enlargement & swirl
        scale = 1.0 + inf * ((tier < 0.5) ? 0.24 : (tier < 1.5 ? 0.30 : 0.38));
        angle += sin(ang * 2.0 + uTime * 1.0) * 0.038 * inf;
        boost = inf;

        // Softly reveal readable detail names inside the organic wake
        if (tier > 0.5) {
          tierAlpha = max(tierAlpha, inf * ((tier < 1.5) ? 0.72 : 0.85));
        }
      }
    }

    // Smooth cinematic reveal wave radiating from the portrait center
    float revealDelay = length((home - vec2(0.5, 0.46)) * vec2(0.9, 1.0)) * 0.55
                      + hash21(home * 13.7) * 0.14;
    float revealAlpha = smoothstep(revealDelay, revealDelay + 0.36, uReveal * 1.22);

    float finalA = tierAlpha * revealAlpha;

    // Cull near-invisible instances cleanly by collapsing offscreen
    if (finalA < 0.025 || (luma < 0.018 && boost < 0.04)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vAlpha = 0.0;
      vBoost = 0.0;
      vEdge = 0.0;
      vAtlasUV = vec2(0.0);
      vVideoUV = vec2(0.0);
      vCenterUV = vec2(0.0);
      return;
    }

    vec2 corner = QUAD[gl_VertexID];
    vec2 pxSize = aSize * scale * uCanvasSize;
    vec2 localPx = corner * pxSize;
    float ca = cos(angle);
    float sa = sin(angle);
    vec2 rotPx = vec2(localPx.x * ca - localPx.y * sa, localPx.x * sa + localPx.y * ca);

    vec2 pxPos = pos * uCanvasSize + rotPx;
    vec2 ndc = (pxPos / uCanvasSize) * 2.0 - 1.0;
    ndc.y = -ndc.y;

    gl_Position = vec4(ndc, 0.0, 1.0);

    vec2 uv01 = corner + 0.5;
    vAtlasUV = vec2(
      mix(aAtlasRect.x, aAtlasRect.z, uv01.x),
      mix(aAtlasRect.y, aAtlasRect.w, uv01.y)
    );
    vVideoUV = clamp(pxPos / uCanvasSize, 0.0, 1.0);
    vCenterUV = clamp(pos, 0.0, 1.0);
    vAlpha = finalA;
    vBoost = boost;
    vEdge = detail;
  }
  `;

  // GPU Fragment Shader: renders ONLY crisp shaped glyph strokes colored by
  // unsharp-masked live portrait pixels for unmistakable facial recognition.
  const FRAGMENT_SHADER_SRC = `#version 300 es
  precision highp float;

  uniform sampler2D uAtlasTex;
  uniform sampler2D uVideoTex;
  uniform vec2 uVideoTexel;

  in vec2 vAtlasUV;
  in vec2 vVideoUV;
  in vec2 vCenterUV;
  in float vAlpha;
  in float vBoost;
  in float vEdge;

  out vec4 outColor;

  void main() {
    float a = texture(uAtlasTex, vAtlasUV).a;

    // Preserve bold crisp readability at micro scale while keeping clean letter separation
    float lowCut = mix(0.16, 0.10, vBoost);
    float highCut = mix(0.70, 0.54, vBoost);
    a = smoothstep(lowCut, highCut, a);
    if (a < 0.025) discard;

    // Per-pixel live video sample + gentle unsharp mask to crisp up eyes,
    // eyelashes, eyebrows, nose ridge, lip contours & hair strands
    vec3 liveCol = texture(uVideoTex, vVideoUV).rgb;
    vec2 off = uVideoTexel * 5.0;
    vec3 blur = (
      texture(uVideoTex, vVideoUV + vec2(off.x, 0.0)).rgb +
      texture(uVideoTex, vVideoUV - vec2(off.x, 0.0)).rgb +
      texture(uVideoTex, vVideoUV + vec2(0.0, off.y)).rgb +
      texture(uVideoTex, vVideoUV - vec2(0.0, off.y)).rgb
    ) * 0.25;

    float sharpAmt = mix(0.55, 0.95, vEdge);
    vec3 sharpCol = clamp(liveCol + (liveCol - blur) * sharpAmt, 0.0, 1.0);

    // Light blend with word center color keeps typography coherent
    vec3 centerCol = texture(uVideoTex, vCenterUV).rgb;
    vec3 col = mix(sharpCol, centerCol, 0.12);

    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));

    // Facial tone curve: preserve natural skin & rich midtones without blowing out
    // or drowning dark eyes/brows/hair in solid black void
    float lifted = pow(max(luma, 0.0001), mix(0.76, 0.68, vBoost));
    // Gentle S-curve contrast separates features (eyes/brows vs cheek skin vs lips)
    float sCurve = mix(lifted, lifted * lifted * (3.0 - 2.0 * lifted), 0.32);
    float targetLuma = clamp(sCurve * mix(1.16, 1.32, vBoost), 0.0, 1.0);

    float baseLuma = max(luma, 0.001);
    col = col * (targetLuma / baseLuma);

    // Preserve natural skin warmth & rich lip/hair color
    float sat = mix(1.06, 1.14, vBoost);
    col = clamp(mix(vec3(targetLuma), col, sat), 0.0, 1.0);

    // Subtle readability lift near cursor without washing out contrast
    col = mix(col, max(col, vec3(0.95, 0.88, 0.90) * (0.20 + 0.80 * targetLuma)), vBoost * 0.22);

    // Keep deep shadow regions velvety obsidian while retaining hair & eye contour shape
    float shadowKeep = smoothstep(0.015, 0.14, luma + vEdge * 0.07 + vBoost * 0.08);
    float finalAlpha = a * vAlpha * mix(shadowKeep, max(shadowKeep, 0.38), vBoost * 0.45);
    if (finalAlpha < 0.02) discard;

    // Gentle edge vignette blends the portrait organically into the black romantic stage
    vec2 vigD = (vVideoUV - vec2(0.5, 0.48)) * vec2(1.18, 1.12);
    float vig = 1.0 - smoothstep(0.56, 0.98, length(vigD)) * 0.42;
    col *= vig;

    // Premultiplied alpha output
    outColor = vec4(col * finalAlpha, finalAlpha);
  }
  `;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function compileShader(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error: ${info}`);
    }
    return shader;
  }

  function createProgram(gl, vertSrc, fragSrc) {
    const vert = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
    const frag = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vert);
    gl.attachShader(prog, frag);
    gl.linkProgram(prog);
    gl.deleteShader(vert);
    gl.deleteShader(frag);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const info = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`Program link error: ${info}`);
    }
    return prog;
  }

  function hash2D(x, y) {
    const h = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return h - Math.floor(h);
  }

  class MultilingualPortraitEngine {
    constructor(canvas, video, options = {}) {
      this.canvas = canvas;
      this.video = video;
      this.onReady = options.onReady || null;

      this.videoAspect = 16 / 9;
      this.rendererType = "uninitialized";
      this.fontsReady = false;
      this.hasFrameData = false;
      this.securityBlocked = false;
      this.running = false;
      this.rafId = null;

      // Higher-resolution analysis buffer for finer facial contour separation
      this.sampleW = 256;
      this.sampleH = 144;
      this.sampleCanvas = document.createElement("canvas");
      this.sampleCanvas.width = this.sampleW;
      this.sampleCanvas.height = this.sampleH;
      this.sampleCtx = this.sampleCanvas.getContext("2d", { willReadFrequently: true });
      this.lumaBuf = new Float32Array(this.sampleW * this.sampleH);
      this.contrastBuf = new Float32Array(this.sampleW * this.sampleH);
      this.edgeBuf = new Float32Array(this.sampleW * this.sampleH);
      this.colorBuf = new Uint8ClampedArray(this.sampleW * this.sampleH * 4);
      this.analysisRGBA = new Uint8Array(this.sampleW * this.sampleH * 4);
      this.forceAnalyze = true;
      this.lastVideoTime = -1;
      this.edgeScaleRef = 0.45;
      this.videoFrameReady = true;

      if (typeof this.video.requestVideoFrameCallback === "function") {
        const onVideoFrame = () => {
          this.videoFrameReady = true;
          this.video.requestVideoFrameCallback(onVideoFrame);
        };
        this.video.requestVideoFrameCallback(onVideoFrame);
      }

      // Atlas & layout state
      this.atlasCanvas = null;
      this.atlasEntries = [];
      this.tokenCount = 0;
      this.tierCounts = [0, 0, 0];
      this.scriptCounts = new Array(TEXT_SOURCES.length).fill(0);
      this.fallbackTokens = null;

      // WebGL2 objects
      this.gl = null;
      this.program = null;
      this.vao = null;
      this.atlasTex = null;
      this.videoTex = null;
      this.analysisTex = null;
      this.buffers = [];
      this.uniforms = {};

      // Canvas 2D fallback
      this.ctx2d = null;

      // Organic cursor interaction state
      this.pointer = {
        active: false,
        targetX: 0.5,
        targetY: 0.5,
        x: 0.5,
        y: 0.5,
        wakeX: 0.5,
        wakeY: 0.5,
        vx: 0,
        vy: 0,
        strength: 0,
      };

      // Cinematic reveal progress (0 -> 1 after envelope opens)
      this.revealTarget = 0;
      this.reveal = 0;

      this.lastTime = 0;
      this.elapsed = 0;
      this.renderFrames = 0;
      this.fpsAccum = 0;
      this.fpsFrames = 0;
      this.currentFps = 0;

      this._bindPointerEvents();
    }

    async init() {
      await this._loadFonts();
      this.fontsReady = true;

      this._buildAtlas();
      this._initRenderer();

      if (this.video.videoWidth > 0 && this.video.videoHeight > 0) {
        this.setVideoAspect(this.video.videoWidth, this.video.videoHeight);
      } else {
        this.resize();
        this._buildTokenLayout();
      }

      this.start();
      if (this.onReady) this.onReady();
    }

    /** Triggers the smooth radiating reveal wave when the envelope opens */
    triggerReveal() {
      this.revealTarget = 1;
      this.forceAnalyze = true;
    }

    /** Instantly reveals full portrait (useful for tests or reduced motion) */
    revealImmediate() {
      this.reveal = 1;
      this.revealTarget = 1;
    }

    /** Resets portrait reveal and pointer state cleanly for replay */
    resetReveal() {
      this.reveal = 0;
      this.revealTarget = 0;
      this.pointer.active = false;
      this.pointer.strength = 0;
      this.pointer.vx = 0;
      this.pointer.vy = 0;
      this.pointer.x = 0.5;
      this.pointer.y = 0.5;
      this.pointer.targetX = 0.5;
      this.pointer.targetY = 0.5;
      this.pointer.wakeX = 0.5;
      this.pointer.wakeY = 0.5;
      this.lastVideoTime = -1;
      this.forceAnalyze = true;
      if (this.gl) {
        this.gl.clear(this.gl.COLOR_BUFFER_BIT);
      } else if (this.ctx2d) {
        this.ctx2d.fillStyle = "#040306";
        this.ctx2d.fillRect(0, 0, this.canvas.width, this.canvas.height);
      }
    }

    async _loadFonts() {
      if (!document.fonts) return;

      const loadPromises = TEXT_SOURCES.map((src) => {
        const fontSpec = `${src.weight} 48px ${src.font}`;
        try {
          return document.fonts.load(fontSpec, src.text);
        } catch {
          return Promise.resolve([]);
        }
      });

      const timeout = new Promise((resolve) => setTimeout(resolve, 2500));
      await Promise.race([
        Promise.allSettled(loadPromises).then(() => document.fonts.ready),
        timeout,
      ]);
    }

    _buildAtlas() {
      const atlasW = 2048;
      const cellH = 96;
      const atlasH = Math.pow(2, Math.ceil(Math.log2(TEXT_SOURCES.length * cellH))); // 1024
      const fontSize = 58;
      const padX = 24;

      const atlasCanvas = document.createElement("canvas");
      atlasCanvas.width = atlasW;
      atlasCanvas.height = atlasH;
      const ctx = atlasCanvas.getContext("2d");

      ctx.clearRect(0, 0, atlasW, atlasH);
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#ffffff";
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";

      const entries = [];

      for (let i = 0; i < TEXT_SOURCES.length; i++) {
        const src = TEXT_SOURCES[i];
        const yTop = i * cellH;
        const fontStr = `${src.weight} ${fontSize}px ${src.font}`;

        ctx.font = fontStr;
        ctx.direction = src.dir;

        const m = ctx.measureText(src.text);
        const left = Math.ceil(Math.max(0, m.actualBoundingBoxLeft || 0));
        const right = Math.ceil(Math.max(m.width, m.actualBoundingBoxRight || m.width));
        const ascent = Math.ceil(m.actualBoundingBoxAscent || fontSize * 0.78);
        const descent = Math.ceil(m.actualBoundingBoxDescent || fontSize * 0.24);

        const glyphW = Math.min(atlasW - padX * 2, left + right + 16);
        const glyphH = Math.min(cellH - 10, ascent + descent + 12);

        const drawX = padX + left + 8;
        const boxCenterY = yTop + cellH / 2;
        const baselineY = boxCenterY + (ascent - descent) / 2;

        // Subtle ink-weight equalization so Katakana/Hangul/Arabic carry
        // the same rich facial tone density as Latin/Indic scripts
        ctx.lineWidth = src.strokeBoost || 0;
        if (src.dir === "rtl") {
          ctx.textAlign = "right";
          if (ctx.lineWidth > 0) ctx.strokeText(src.text, padX + glyphW - 8, baselineY);
          ctx.fillText(src.text, padX + glyphW - 8, baselineY);
          ctx.textAlign = "left";
        } else {
          if (ctx.lineWidth > 0) ctx.strokeText(src.text, drawX, baselineY);
          ctx.fillText(src.text, drawX, baselineY);
        }

        const cropLeft = padX;
        const cropRight = padX + glyphW;
        const cropTop = Math.max(yTop + 2, Math.floor(boxCenterY - glyphH / 2));
        const cropBottom = Math.min(yTop + cellH - 2, Math.ceil(boxCenterY + glyphH / 2));

        entries.push({
          ...src,
          fontStr,
          u0: cropLeft / atlasW,
          v0: cropTop / atlasH,
          u1: cropRight / atlasW,
          v1: cropBottom / atlasH,
          pxW: cropRight - cropLeft,
          pxH: cropBottom - cropTop,
          aspect: (cropRight - cropLeft) / Math.max(1, cropBottom - cropTop),
        });
      }

      this.atlasCanvas = atlasCanvas;
      this.atlasEntries = entries;
    }

    _initRenderer() {
      let gl = null;
      try {
        gl = this.canvas.getContext("webgl2", {
          alpha: false,
          antialias: true,
          depth: false,
          stencil: false,
          powerPreference: "high-performance",
          preserveDrawingBuffer: false,
        });
      } catch {
        gl = null;
      }

      if (gl) {
        try {
          this.gl = gl;
          this.program = createProgram(gl, VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC);

          this.uniforms = {
            uAnalysisTex: gl.getUniformLocation(this.program, "uAnalysisTex"),
            uAtlasTex: gl.getUniformLocation(this.program, "uAtlasTex"),
            uVideoTex: gl.getUniformLocation(this.program, "uVideoTex"),
            uCanvasSize: gl.getUniformLocation(this.program, "uCanvasSize"),
            uVideoTexel: gl.getUniformLocation(this.program, "uVideoTexel"),
            uAspect: gl.getUniformLocation(this.program, "uAspect"),
            uTime: gl.getUniformLocation(this.program, "uTime"),
            uPointer: gl.getUniformLocation(this.program, "uPointer"),
            uWake: gl.getUniformLocation(this.program, "uWake"),
            uPointerVel: gl.getUniformLocation(this.program, "uPointerVel"),
            uPointerStrength: gl.getUniformLocation(this.program, "uPointerStrength"),
            uReveal: gl.getUniformLocation(this.program, "uReveal"),
          };

          // Unicode atlas texture with premultiplied alpha + smooth mipmaps
          this.atlasTex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
          gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.atlasCanvas);
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);

          // Live video texture
          this.videoTex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.RGBA,
            1,
            1,
            0,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            new Uint8Array([0, 0, 0, 255])
          );
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

          // Compact analysis texture (R=luma, G=localContrast, B=edge)
          this.analysisTex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, this.analysisTex);
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.RGBA,
            this.sampleW,
            this.sampleH,
            0,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            this.analysisRGBA
          );
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

          gl.enable(gl.BLEND);
          gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          gl.clearColor(0.016, 0.011, 0.020, 1.0);

          this.rendererType = "WebGL2";
          return;
        } catch (err) {
          console.warn("WebGL2 init failed, using Canvas 2D fallback:", err);
          this.gl = null;
        }
      }

      this.ctx2d = this.canvas.getContext("2d", { alpha: false });
      this.rendererType = "Canvas2D";
    }

    setVideoAspect(width, height) {
      if (width > 0 && height > 0) {
        this.videoAspect = width / height;
        this.canvas.style.aspectRatio = `${width} / ${height}`;
      }
      this.sampleW = 256;
      this.sampleH = Math.max(96, Math.round(this.sampleW / this.videoAspect));
      this.sampleCanvas.width = this.sampleW;
      this.sampleCanvas.height = this.sampleH;
      this.lumaBuf = new Float32Array(this.sampleW * this.sampleH);
      this.contrastBuf = new Float32Array(this.sampleW * this.sampleH);
      this.edgeBuf = new Float32Array(this.sampleW * this.sampleH);
      this.colorBuf = new Uint8ClampedArray(this.sampleW * this.sampleH * 4);
      this.analysisRGBA = new Uint8Array(this.sampleW * this.sampleH * 4);
      this.forceAnalyze = true;

      if (this.gl && this.analysisTex) {
        const gl = this.gl;
        gl.bindTexture(gl.TEXTURE_2D, this.analysisTex);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          this.sampleW,
          this.sampleH,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          this.analysisRGBA
        );
      }

      this.resize();
      this._buildTokenLayout();
    }

    resize() {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = Math.max(320, Math.round(rect.width || window.innerWidth || 1280));
      const cssH = Math.max(180, Math.round(cssW / this.videoAspect));
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);

      if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
        this.canvas.width = targetW;
        this.canvas.height = targetH;
      }
      if (this.gl) {
        this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      }
    }

    /**
     * Generates a high-density, non-overlapping multi-scale typographic field.
     * - Tier 0 (72 rows): crisp readable foundation across smooth areas.
     * - Tier 1 (116 rows): fine contour typography across facial planes.
     * - Tier 2 (160 rows): micro-resolution typography sculpting eyes,
     *   eyebrows, nose bridge, lips, and hair strands.
     */
    _buildTokenLayout() {
      const isGL = this.rendererType === "WebGL2";
      const tiers = isGL
        ? [
            { tier: 0, rowCount: 72, heightScale: 1.08, gapX: 0.0010 },
            { tier: 1, rowCount: 116, heightScale: 1.12, gapX: 0.00055 },
            { tier: 2, rowCount: 160, heightScale: 1.12, gapX: 0.00035 },
          ]
        : [
            { tier: 0, rowCount: 44, heightScale: 1.04, gapX: 0.0018 },
            { tier: 1, rowCount: 70, heightScale: 1.08, gapX: 0.0010 },
          ];

      const homeArr = [];
      const sizeArr = [];
      const rectArr = [];
      const metaArr = [];
      const fallbackTokens = isGL ? null : [];
      const tierCounts = [0, 0, 0];
      const scriptCounts = new Array(TEXT_SOURCES.length).fill(0);

      let globalIdx = 0;

      for (const cfg of tiers) {
        const cellH = 1 / cfg.rowCount;
        const baseH = cellH * cfg.heightScale;

        for (let row = 0; row < cfg.rowCount; row++) {
          const baseY = (row + 0.5) * cellH;
          const staggerOffset = -((row * 0.0137 + cfg.tier * 0.011) % 0.04);
          let cursorX = staggerOffset;
          let scriptIdx = (row * 3 + cfg.tier * 7) % TEXT_SOURCES.length;

          while (cursorX < 1.03) {
            const entry = this.atlasEntries[scriptIdx];
            const seed = hash2D(row * 1.91 + cfg.tier * 13.7, cursorX * 97.3 + scriptIdx);
            const h = baseH * (0.94 + seed * 0.12);
            const w = (h * entry.aspect) / this.videoAspect;

            const cx = cursorX + w * 0.5;
            if (cx > -w * 0.35 && cx < 1.0 + w * 0.35) {
              const cy = clamp(baseY + (seed - 0.5) * cellH * 0.08, 0.003, 0.997);
              const phase = seed * Math.PI * 2;

              if (isGL) {
                homeArr.push(cx, cy);
                sizeArr.push(w, h);
                rectArr.push(entry.u0, entry.v0, entry.u1, entry.v1);
                metaArr.push(cfg.tier, phase);
              } else {
                fallbackTokens.push({
                  homeX: cx,
                  homeY: cy,
                  w,
                  h,
                  tier: cfg.tier,
                  phase,
                  entryIdx: scriptIdx,
                });
              }

              tierCounts[cfg.tier]++;
              scriptCounts[scriptIdx]++;
              globalIdx++;
            }

            cursorX += w + cfg.gapX * (0.75 + seed * 0.5);
            scriptIdx = (scriptIdx + 1 + (globalIdx % 4 === 0 ? 1 : 0)) % TEXT_SOURCES.length;
          }
        }
      }

      this.tokenCount = tierCounts[0] + tierCounts[1] + tierCounts[2];
      this.tierCounts = tierCounts;
      this.scriptCounts = scriptCounts;
      this.fallbackTokens = fallbackTokens;

      if (isGL) {
        this._uploadStaticGLBuffers(
          new Float32Array(homeArr),
          new Float32Array(sizeArr),
          new Float32Array(rectArr),
          new Float32Array(metaArr)
        );
      }
    }

    _uploadStaticGLBuffers(homeData, sizeData, rectData, metaData) {
      const gl = this.gl;

      if (this.vao) gl.deleteVertexArray(this.vao);
      for (const b of this.buffers) gl.deleteBuffer(b);
      this.buffers = [];

      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);

      const attach = (loc, data, comps) => {
        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, comps, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(loc, 1);
        this.buffers.push(buf);
      };

      attach(0, homeData, 2);
      attach(1, sizeData, 2);
      attach(2, rectData, 4);
      attach(3, metaData, 2);

      gl.bindVertexArray(null);
    }

    _bindPointerEvents() {
      const updatePos = (ev) => {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        this.pointer.targetX = clamp((ev.clientX - rect.left) / rect.width, 0, 1);
        this.pointer.targetY = clamp((ev.clientY - rect.top) / rect.height, 0, 1);
        this.pointer.active = true;
      };

      this.canvas.addEventListener("pointermove", updatePos);
      this.canvas.addEventListener("pointerdown", updatePos);
      this.canvas.addEventListener("pointerenter", updatePos);
      this.canvas.addEventListener("pointerleave", () => {
        this.pointer.active = false;
      });
    }

    markFrameDirty() {
      this.forceAnalyze = true;
    }

    setPointer(normX, normY, active = true) {
      this.pointer.targetX = clamp(normX, 0, 1);
      this.pointer.targetY = clamp(normY, 0, 1);
      this.pointer.active = active;
    }

    start() {
      if (this.running) return;
      this.running = true;
      this.lastTime = performance.now();
      const tick = (now) => {
        if (!this.running) return;
        this._frame(now);
        this.rafId = requestAnimationFrame(tick);
      };
      this.rafId = requestAnimationFrame(tick);
    }

    stop() {
      this.running = false;
      if (this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
    }

    _sampleVideoFrame() {
      if (this.video.readyState < 2 || this.video.videoWidth === 0) return;

      const timeChanged = Math.abs(this.video.currentTime - this.lastVideoTime) > 0.001;
      const shouldUpload = this.forceAnalyze || !this.hasFrameData || this.videoFrameReady || timeChanged;
      if (!shouldUpload) return;

      this.videoFrameReady = false;
      this.lastVideoTime = this.video.currentTime;
      const wasForced = this.forceAnalyze;
      this.forceAnalyze = false;

      const w = this.sampleW;
      const h = this.sampleH;

      try {
        if (this.gl) {
          const gl = this.gl;
          gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.video);
        }

        if (wasForced || !this.hasFrameData || timeChanged) {
          this.sampleCtx.drawImage(this.video, 0, 0, w, h);
          const img = this.sampleCtx.getImageData(0, 0, w, h).data;
          this.colorBuf.set(img);

          const luma = this.lumaBuf;
          for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
            luma[i] = (img[p] * 0.2126 + img[p + 1] * 0.7152 + img[p + 2] * 0.0722) / 255;
          }

          // Compute Sobel edge magnitude + local facial contrast (eyes, brows, nose, lips)
          const edge = this.edgeBuf;
          const contrast = this.contrastBuf;
          let sumEdge = 0;
          let edgeCount = 0;

          for (let y = 1; y < h - 1; y++) {
            const row = y * w;
            for (let x = 1; x < w - 1; x++) {
              const i = row + x;
              const tl = luma[i - w - 1];
              const tc = luma[i - w];
              const tr = luma[i - w + 1];
              const ml = luma[i - 1];
              const mc = luma[i];
              const mr = luma[i + 1];
              const bl = luma[i + w - 1];
              const bc = luma[i + w];
              const br = luma[i + w + 1];

              const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
              const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
              const mag = Math.hypot(gx, gy);
              edge[i] = mag;
              sumEdge += mag;
              edgeCount++;

              const avg = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;
              contrast[i] = Math.min(1, Math.abs(mc - avg) * 5.2);
            }
          }

          // Adaptive frame normalization so fine typography focuses sharply
          // on actual facial features regardless of overall scene brightness
          const meanEdge = edgeCount > 0 ? sumEdge / edgeCount : 0.12;
          const targetRef = Math.max(0.20, meanEdge * 2.85);
          this.edgeScaleRef += (targetRef - this.edgeScaleRef) * 0.22;
          const invRef = 1 / Math.max(0.18, this.edgeScaleRef);

          const out = this.analysisRGBA;
          for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
            const eNorm = Math.min(1, edge[i] * invRef);
            edge[i] = eNorm;
            out[p] = Math.round(clamp(luma[i], 0, 1) * 255);
            out[p + 1] = Math.round(clamp(contrast[i], 0, 1) * 255);
            out[p + 2] = Math.round(eNorm * 255);
            out[p + 3] = 255;
          }

          if (this.gl) {
            const gl = this.gl;
            gl.bindTexture(gl.TEXTURE_2D, this.analysisTex);
            gl.texSubImage2D(
              gl.TEXTURE_2D,
              0,
              0,
              0,
              w,
              h,
              gl.RGBA,
              gl.UNSIGNED_BYTE,
              out
            );
          }

          this.hasFrameData = true;
        }
      } catch (err) {
        if (err && err.name === "SecurityError") {
          this.securityBlocked = true;
        }
      }
    }

    _updatePointer(dt) {
      const p = this.pointer;
      const posEase = 1 - Math.exp(-dt * 11);
      const wakeEase = 1 - Math.exp(-dt * 3.6);
      const prevX = p.x;
      const prevY = p.y;

      p.x += (p.targetX - p.x) * posEase;
      p.y += (p.targetY - p.y) * posEase;
      p.wakeX += (p.x - p.wakeX) * wakeEase;
      p.wakeY += (p.y - p.wakeY) * wakeEase;

      const rawVx = (p.x - prevX) / Math.max(dt, 0.008);
      const rawVy = (p.y - prevY) / Math.max(dt, 0.008);
      const velEase = 1 - Math.exp(-dt * 10);
      p.vx += (rawVx - p.vx) * velEase;
      p.vy += (rawVy - p.vy) * velEase;

      const targetStrength = p.active ? 1 : 0;
      p.strength += (targetStrength - p.strength) * (1 - Math.exp(-dt * 5.0));

      // Smooth reveal easing after envelope opens
      this.reveal += (this.revealTarget - this.reveal) * (1 - Math.exp(-dt * 2.2));
      if (this.revealTarget === 1 && this.reveal > 0.996) this.reveal = 1;
    }

    _renderGL() {
      const gl = this.gl;
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (this.tokenCount === 0 || this.reveal < 0.004) return;

      gl.useProgram(this.program);

      const vw = this.video.videoWidth || 1280;
      const vh = this.video.videoHeight || 720;
      const u = this.uniforms;

      gl.uniform2f(u.uCanvasSize, this.canvas.width, this.canvas.height);
      gl.uniform2f(u.uVideoTexel, 1 / vw, 1 / vh);
      gl.uniform1f(u.uAspect, this.videoAspect);
      gl.uniform1f(u.uTime, this.elapsed);
      gl.uniform2f(u.uPointer, this.pointer.x, this.pointer.y);
      gl.uniform2f(u.uWake, this.pointer.wakeX, this.pointer.wakeY);
      gl.uniform2f(u.uPointerVel, this.pointer.vx, this.pointer.vy);
      gl.uniform1f(u.uPointerStrength, this.pointer.strength);
      gl.uniform1f(u.uReveal, this.reveal);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
      gl.uniform1i(u.uAtlasTex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
      gl.uniform1i(u.uVideoTex, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.analysisTex);
      gl.uniform1i(u.uAnalysisTex, 2);

      gl.bindVertexArray(this.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.tokenCount);
      gl.bindVertexArray(null);
    }

    _render2D() {
      const ctx = this.ctx2d;
      const cw = this.canvas.width;
      const ch = this.canvas.height;
      ctx.fillStyle = "#040306";
      ctx.fillRect(0, 0, cw, ch);

      if (!this.fallbackTokens || this.reveal < 0.01) return;

      const sw = this.sampleW;
      const sh = this.sampleH;
      const colorBuf = this.colorBuf;
      const lumaBuf = this.lumaBuf;
      const edgeBuf = this.edgeBuf;
      const contrastBuf = this.contrastBuf;

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (let i = 0; i < this.fallbackTokens.length; i++) {
        const tok = this.fallbackTokens[i];
        const sx = clamp(Math.floor(tok.homeX * sw), 0, sw - 1);
        const sy = clamp(Math.floor(tok.homeY * sh), 0, sh - 1);
        const idx = sy * sw + sx;
        const luma = lumaBuf[idx];
        if (luma < 0.025) continue;

        const detail = clamp(edgeBuf[idx] * 0.72 + contrastBuf[idx] * 0.65, 0, 1);
        const midFade = clamp((detail - 0.16) / 0.24, 0, 1);
        const alpha = (tok.tier === 0 ? 1 - midFade * 0.78 : midFade) * this.reveal;
        if (alpha < 0.08) continue;

        const pIdx = idx * 4;
        const r = colorBuf[pIdx];
        const g = colorBuf[pIdx + 1];
        const b = colorBuf[pIdx + 2];

        const entry = this.atlasEntries[tok.entryIdx];
        ctx.direction = entry.dir;
        ctx.font = `${entry.weight} ${Math.max(5, tok.h * ch).toFixed(1)}px ${entry.font}`;
        ctx.fillStyle = `rgba(${r},${g},${b},${alpha.toFixed(2)})`;
        ctx.fillText(entry.text, tok.homeX * cw, tok.homeY * ch);
      }
    }

    _frame(now) {
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
      this.lastTime = now;
      this.elapsed += dt;

      this._sampleVideoFrame();
      this._updatePointer(dt);

      if (this.gl) {
        this._renderGL();
      } else if (this.ctx2d) {
        this._render2D();
      }

      this.renderFrames++;
      this.fpsAccum += dt;
      this.fpsFrames++;
      if (this.fpsAccum >= 0.4) {
        this.currentFps = Math.round(this.fpsFrames / this.fpsAccum);
        this.fpsAccum = 0;
        this.fpsFrames = 0;
      }
    }

    /** Diagnostics helper (internal testing only — never shown in UI) */
    getDiagnostics() {
      let edgeActive = 0;
      let maxLuma = 0;
      let meanContrast = 0;
      if (this.hasFrameData) {
        for (let i = 0; i < this.lumaBuf.length; i++) {
          if (this.lumaBuf[i] > maxLuma) maxLuma = this.lumaBuf[i];
          if (this.edgeBuf[i] > 0.36) edgeActive++;
          meanContrast += this.contrastBuf[i];
        }
        meanContrast /= this.lumaBuf.length;
      }
      return {
        renderer: this.rendererType,
        fontsReady: this.fontsReady,
        hasFrameData: this.hasFrameData,
        securityBlocked: this.securityBlocked,
        tokenCount: this.tokenCount,
        tierCounts: this.tierCounts.slice(),
        scriptsCount: TEXT_SOURCES.length,
        scriptCounts: this.scriptCounts.slice(),
        canvasSize: [this.canvas.width, this.canvas.height],
        sampleSize: [this.sampleW, this.sampleH],
        maxLuma: Number(maxLuma.toFixed(3)),
        edgeActiveRatio: this.hasFrameData
          ? Number((edgeActive / this.edgeBuf.length).toFixed(4))
          : 0,
        meanContrast: Number(meanContrast.toFixed(4)),
        reveal: Number(this.reveal.toFixed(3)),
        fps: this.currentFps,
        renderFrames: this.renderFrames,
      };
    }
  }

  global.MultilingualPortraitEngine = MultilingualPortraitEngine;
  global.PORTRAIT_TEXT_SOURCES = TEXT_SOURCES;
})(window);
