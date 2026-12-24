(function () {
  "use strict";

  const SONG_START_SECONDS = 123;
  const REVEAL_DELAY_MS = 680;
  const INTRO_LEAVE_MS = 1050;
  // Duration the visitor enjoys the moving multilingual portrait before
  // transitioning smoothly into the final romantic message (~2 loops of the video)
  const PORTRAIT_DURATION_MS = 15500;

  const intro = document.getElementById("intro");
  const experience = document.getElementById("experience");
  const finalLetter = document.getElementById("final-letter");
  const envelopeTrigger = document.getElementById("envelope-trigger");
  const openBtn = document.getElementById("open-btn");
  const replayBtn = document.getElementById("replay-btn");
  const audioRetryBtn = document.getElementById("audio-retry");
  const stageCanvas = document.getElementById("stage-canvas");
  const ambientCanvas = document.getElementById("ambient-canvas");
  const video = document.getElementById("bg-video");
  const audio = document.getElementById("bg-audio");

  // Always enforce permanently muted looping video
  function enforceVideoMuted() {
    if (!video.muted) video.muted = true;
    if (video.volume !== 0) video.volume = 0;
    if (!video.loop) video.loop = true;
  }
  video.muted = true;
  video.defaultMuted = true;
  video.volume = 0;
  video.loop = true;
  video.addEventListener("volumechange", enforceVideoMuted);

  // ============================================================
  // Ambient floating rose-gold particles & opening burst
  // ============================================================
  const ambientCtx = ambientCanvas.getContext("2d");
  let particles = [];
  let ambientW = 0;
  let ambientH = 0;
  let ambientDpr = 1;
  let ambientTime = 0;
  let lastAmbientNow = performance.now();

  function resizeAmbient() {
    ambientDpr = Math.min(window.devicePixelRatio || 1, 2);
    ambientW = window.innerWidth;
    ambientH = window.innerHeight;
    ambientCanvas.width = Math.round(ambientW * ambientDpr);
    ambientCanvas.height = Math.round(ambientH * ambientDpr);
    ambientCtx.setTransform(ambientDpr, 0, 0, ambientDpr, 0, 0);
  }

  function initAmbientParticles() {
    resizeAmbient();
    const count = Math.min(54, Math.max(26, Math.round((ambientW * ambientH) / 26000)));
    particles = [];
    for (let i = 0; i < count; i++) {
      particles.push({
        x: Math.random() * ambientW,
        y: Math.random() * ambientH,
        r: 0.9 + Math.random() * 2.1,
        vy: -(8 + Math.random() * 14),
        vx: (Math.random() - 0.5) * 6,
        alpha: 0.14 + Math.random() * 0.42,
        phase: Math.random() * Math.PI * 2,
        warm: Math.random() > 0.4,
        burst: false,
      });
    }
  }

  function spawnOpeningBurst() {
    const cx = ambientW * 0.5;
    const cy = ambientH * 0.5;
    for (let i = 0; i < 34; i++) {
      const ang = (Math.PI * 2 * i) / 34 + (Math.random() - 0.5) * 0.25;
      const speed = 45 + Math.random() * 135;
      particles.push({
        x: cx,
        y: cy,
        r: 1.4 + Math.random() * 2.8,
        vx: Math.cos(ang) * speed,
        vy: Math.sin(ang) * speed - 24,
        alpha: 0.85,
        phase: Math.random() * Math.PI * 2,
        warm: Math.random() > 0.25,
        burst: true,
        life: 1.0,
      });
    }
  }

  let hasOpened = false;
  let inFinalScreen = false;
  let sessionId = 0;
  let transitionTimers = [];

  function scheduleTimer(fn, delayMs) {
    const id = setTimeout(fn, delayMs);
    transitionTimers.push(id);
    return id;
  }

  function clearTransitionTimers() {
    for (const id of transitionTimers) {
      clearTimeout(id);
    }
    transitionTimers = [];
  }

  function renderAmbient(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - lastAmbientNow) / 1000));
    lastAmbientNow = now;
    ambientTime += dt;

    ambientCtx.clearRect(0, 0, ambientW, ambientH);
    const ambientScale = hasOpened && !inFinalScreen ? 0.5 : 1;

    for (let i = particles.length - 1; i >= 0; i--) {
      const p = particles[i];
      if (p.burst) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vx *= 0.965;
        p.vy = p.vy * 0.965 - 6 * dt;
        p.life -= dt * 0.52;
        if (p.life <= 0) {
          particles.splice(i, 1);
          continue;
        }
        const a = p.alpha * p.life;
        ambientCtx.fillStyle = p.warm
          ? `rgba(244, 196, 188, ${a.toFixed(3)})`
          : `rgba(242, 140, 166, ${a.toFixed(3)})`;
        ambientCtx.beginPath();
        ambientCtx.arc(p.x, p.y, p.r * (0.6 + 0.5 * p.life), 0, Math.PI * 2);
        ambientCtx.fill();
        continue;
      }

      p.x += (p.vx + Math.sin(ambientTime * 0.6 + p.phase) * 7) * dt;
      p.y += p.vy * dt;
      if (p.y < -12) {
        p.y = ambientH + 12;
        p.x = Math.random() * ambientW;
      }
      if (p.x < -12) p.x = ambientW + 12;
      if (p.x > ambientW + 12) p.x = -12;

      const twinkle = 0.65 + 0.35 * Math.sin(ambientTime * 1.4 + p.phase);
      const a = p.alpha * twinkle * ambientScale;
      ambientCtx.fillStyle = p.warm
        ? `rgba(244, 210, 199, ${a.toFixed(3)})`
        : `rgba(242, 140, 166, ${a.toFixed(3)})`;
      ambientCtx.beginPath();
      ambientCtx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ambientCtx.fill();
    }

    requestAnimationFrame(renderAmbient);
  }

  // ============================================================
  // Initialize multilingual portrait engine
  // ============================================================
  const engine = new window.MultilingualPortraitEngine(stageCanvas, video);

  let lastAspectKey = "";
  function syncVideoAspect() {
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      const key = `${video.videoWidth}x${video.videoHeight}`;
      if (key !== lastAspectKey) {
        lastAspectKey = key;
        if (engine.fontsReady) {
          engine.setVideoAspect(video.videoWidth, video.videoHeight);
        } else {
          engine.videoAspect = video.videoWidth / video.videoHeight;
        }
      }
    }
  }

  video.addEventListener("loadedmetadata", syncVideoAspect);
  video.addEventListener("loadeddata", () => {
    syncVideoAspect();
    engine.markFrameDirty();
  });
  video.addEventListener("resize", syncVideoAspect);
  video.addEventListener("seeked", () => engine.markFrameDirty());

  window.addEventListener("resize", () => {
    resizeAmbient();
    engine.resize();
  });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => engine.resize()).observe(stageCanvas);
  }

  // ============================================================
  // Reliable audio playback starting at exactly 123 seconds
  // ============================================================
  function seekAudioTo123() {
    if (audio.readyState >= 1) {
      const dur = audio.duration;
      if (Number.isFinite(dur) && dur > SONG_START_SECONDS) {
        try {
          audio.currentTime = SONG_START_SECONDS;
          return true;
        } catch {
          return false;
        }
      }
    }
    return false;
  }

  function waitForAudioMetadata() {
    if (audio.readyState >= 1) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const onReady = () => {
        cleanup();
        resolve();
      };
      const onErr = () => {
        cleanup();
        reject(new Error("Audio metadata failed to load"));
      };
      const cleanup = () => {
        audio.removeEventListener("loadedmetadata", onReady);
        audio.removeEventListener("error", onErr);
      };
      audio.addEventListener("loadedmetadata", onReady);
      audio.addEventListener("error", onErr);
      audio.load();
    });
  }

  function startAudioAt123(activeSession) {
    // If metadata is already loaded, seek synchronously BEFORE play() inside
    // the exact user click gesture so autoplay policies allow playback.
    if (audio.readyState >= 1) {
      seekAudioTo123();
      let playPromise;
      try {
        playPromise = audio.play();
      } catch {
        if (activeSession === sessionId) audioRetryBtn.hidden = false;
        return;
      }

      if (playPromise && typeof playPromise.then === "function") {
        playPromise
          .then(() => {
            if (activeSession !== sessionId) {
              audio.pause();
              return;
            }
            if (audio.currentTime < SONG_START_SECONDS - 1.5) {
              seekAudioTo123();
            }
            audioRetryBtn.hidden = true;
          })
          .catch(() => {
            if (activeSession === sessionId) {
              audioRetryBtn.hidden = false;
            }
          });
      }
      return;
    }

    // Otherwise wait for metadata first, seek to 123s, then call play()
    waitForAudioMetadata()
      .then(() => {
        if (activeSession !== sessionId) return null;
        seekAudioTo123();
        return audio.play();
      })
      .then((res) => {
        if (activeSession !== sessionId || res === null) return;
        if (audio.currentTime < SONG_START_SECONDS - 1.5) {
          seekAudioTo123();
        }
        audioRetryBtn.hidden = true;
      })
      .catch(() => {
        if (activeSession === sessionId) {
          audioRetryBtn.hidden = false;
        }
      });
  }

  audio.addEventListener("playing", () => {
    if (hasOpened) audioRetryBtn.hidden = true;
  });

  audio.addEventListener("error", () => {
    if (hasOpened) audioRetryBtn.hidden = false;
  });

  audioRetryBtn.addEventListener("click", () => {
    startAudioAt123(sessionId);
  });

  // ============================================================
  // Permanently muted looping portrait video
  // ============================================================
  function startPortraitVideo(activeSession) {
    enforceVideoMuted();
    const p = video.play();
    if (p && typeof p.catch === "function") {
      p.catch(() => {
        video.addEventListener(
          "canplay",
          () => {
            if (activeSession !== sessionId) return;
            enforceVideoMuted();
            video.play().catch(() => {});
          },
          { once: true }
        );
      });
    }
  }

  // ============================================================
  // Act Transitions: Intro -> Portrait -> Final Letter -> Replay
  // ============================================================
  function showFinalLetter(activeSession) {
    if (activeSession !== sessionId || inFinalScreen) return;
    inFinalScreen = true;

    experience.classList.add("is-fading-out");
    experience.setAttribute("aria-hidden", "true");

    finalLetter.classList.add("is-visible");
    finalLetter.setAttribute("aria-hidden", "false");
  }

  function openSurprise() {
    if (hasOpened) return;
    hasOpened = true;
    inFinalScreen = false;
    sessionId++;
    const activeSession = sessionId;
    clearTransitionTimers();

    // 1. Trigger muted looping video & audio from 123s directly in click gesture
    startPortraitVideo(activeSession);
    startAudioAt123(activeSession);

    // 2. Animate 3D envelope opening + delicate particle burst
    intro.classList.add("is-opening");
    spawnOpeningBurst();

    // 3. Reveal multilingual portrait smoothly
    scheduleTimer(() => {
      if (activeSession !== sessionId) return;
      experience.classList.remove("is-fading-out");
      experience.classList.add("is-visible");
      experience.setAttribute("aria-hidden", "false");
      engine.resize();
      engine.triggerReveal();
    }, REVEAL_DELAY_MS);

    scheduleTimer(() => {
      if (activeSession !== sessionId) return;
      intro.classList.add("is-leaving");
      intro.setAttribute("aria-hidden", "true");
    }, INTRO_LEAVE_MS);

    // 4. Transition smoothly from portrait into the final romantic message
    //    (audio keeps playing seamlessly throughout!)
    scheduleTimer(() => {
      showFinalLetter(activeSession);
    }, REVEAL_DELAY_MS + PORTRAIT_DURATION_MS);
  }

  function replayExperience() {
    sessionId++;
    clearTransitionTimers();
    hasOpened = false;
    inFinalScreen = false;

    // Reset video to beginning (paused & permanently muted)
    video.pause();
    enforceVideoMuted();
    try {
      video.currentTime = 0;
    } catch {
      // Ignore if metadata is not yet ready
    }

    // Pause and reset audio
    audio.pause();
    try {
      audio.currentTime = 0;
    } catch {
      // Ignore if metadata is not yet ready
    }
    audioRetryBtn.hidden = true;

    // Reset portrait engine animation
    engine.resetReveal();

    // Hide final letter & portrait, restore sealed introduction envelope
    finalLetter.classList.remove("is-visible");
    finalLetter.setAttribute("aria-hidden", "true");

    experience.classList.remove("is-visible", "is-fading-out");
    experience.setAttribute("aria-hidden", "true");

    intro.classList.remove("is-opening", "is-leaving");
    intro.setAttribute("aria-hidden", "false");
  }

  openBtn.addEventListener("click", openSurprise);
  envelopeTrigger.addEventListener("click", openSurprise);
  envelopeTrigger.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      openSurprise();
    }
  });
  replayBtn.addEventListener("click", replayExperience);

  // Start ambient layer & initialize portrait engine (audio stays paused until click)
  initAmbientParticles();
  requestAnimationFrame(renderAmbient);
  engine.init().then(() => {
    syncVideoAspect();
  });
})();
