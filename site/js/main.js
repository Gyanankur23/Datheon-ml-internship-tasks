/* =========================================================
   Datheon ML Demo — UI logic + Three.js hero + live sentiment
   ========================================================= */
(function () {
  "use strict";

  /* ---------------- scroll progress ---------------- */
  var progress = document.getElementById("progress");
  window.addEventListener("scroll", function () {
    var h = document.documentElement;
    var pct = (h.scrollTop / (h.scrollHeight - h.clientHeight)) * 100;
    progress.style.width = pct + "%";
  }, { passive: true });

  /* ---------------- typing effect ---------------- */
  var phrases = [
    "Classification · Regression · Imbalanced ensembles · NLP",
    "Trained on real datasets — evaluated with real metrics.",
    "Scroll down and try the live sentiment model at the bottom."
  ];
  var typedEl = document.getElementById("typed");
  var pi = 0, ci = 0, deleting = false;
  (function type() {
    var p = phrases[pi];
    typedEl.textContent = p.slice(0, ci);
    if (!deleting && ci === p.length) { deleting = true; return setTimeout(type, 1800); }
    if (deleting && ci === 0) { deleting = false; pi = (pi + 1) % phrases.length; return setTimeout(type, 400); }
    ci += deleting ? -1 : 1;
    setTimeout(type, deleting ? 28 : 55);
  })();

  /* ---------------- reveal + counters ---------------- */
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) {
        e.target.classList.add("visible");
        e.target.querySelectorAll("[data-count]").forEach(animateCount);
        io.unobserve(e.target);
      }
    });
  }, { threshold: 0.18 });
  document.querySelectorAll(".reveal, .metric, .hero-stats").forEach(function (el) {
    io.observe(el);
  });

  function animateCount(el) {
    if (el.dataset.done) return;
    el.dataset.done = "1";
    var target = parseFloat(el.dataset.count);
    var dec = parseInt(el.dataset.dec || "0", 10);
    var suffix = el.dataset.suffix || "";
    var t0 = performance.now(), dur = 1400;
    (function tick(now) {
      var p = Math.min((now - t0) / dur, 1);
      var eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (target * eased).toFixed(dec) + suffix;
      if (p < 1) requestAnimationFrame(tick);
    })(t0);
  }

  /* ---------------- lightbox ---------------- */
  var lb = document.getElementById("lightbox");
  var lbImg = document.getElementById("lbImg");
  var lbCap = document.getElementById("lbCap");
  document.querySelectorAll("figure img").forEach(function (img) {
    img.addEventListener("click", function () {
      lbImg.src = img.dataset.full || img.src;
      lbCap.textContent = img.closest("figure").querySelector("figcaption").textContent;
      lb.classList.remove("hidden");
    });
  });
  function closeLb() { lb.classList.add("hidden"); }
  document.getElementById("lbClose").addEventListener("click", closeLb);
  lb.addEventListener("click", function (e) { if (e.target === lb) closeLb(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeLb(); });

  /* =========================================================
     LIVE SENTIMENT MODEL
     Replicates: clean -> tokenize -> stopword filter -> 1-2 grams
     -> tf*idf -> l2 norm -> coef·x + intercept -> sigmoid
     ========================================================= */
  var model = null;
  var input = document.getElementById("sentInput");
  var btn = document.getElementById("sentBtn");
  var status = document.getElementById("sentStatus");

  fetch("assets/sentiment_model.json")
    .then(function (r) { return r.json(); })
    .then(function (m) {
      model = m;
      model.stopSet = new Set(m.stop_words);
      status.textContent = "model loaded · " + Object.keys(m.vocab).length + " features · running locally in your browser";
    })
    .catch(function () {
      status.textContent = "couldn't load model.json — serve via http (e.g. `npx serve site`)";
    });

  function cleanText(t) {
    return t
      .replace(/<[^>]+>/g, " ")
      .replace(/[^a-zA-Z\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .toLowerCase();
  }

  function ngrams(tokens) {
    var out = [];
    for (var i = 0; i < tokens.length; i++) {
      out.push(tokens[i]);
      if (i + 1 < tokens.length) out.push(tokens[i] + " " + tokens[i + 1]);
    }
    return out;
  }

  function predict(text) {
    var cleaned = cleanText(text);
    var raw = cleaned.match(/[a-z]+/g) || [];
    var tokens = raw.filter(function (w) { return w.length >= 2 && !model.stopSet.has(w); });
    var counts = {};
    ngrams(tokens).forEach(function (g) {
      var idx = model.vocab[g];
      if (idx !== undefined) counts[idx] = (counts[idx] || 0) + 1;
    });

    // tf-idf + l2 normalize
    var vec = {}, norm = 0;
    Object.keys(counts).forEach(function (idx) {
      var v = counts[idx] * model.idf[idx];
      vec[idx] = v;
      norm += v * v;
    });
    norm = Math.sqrt(norm) || 1;

    var score = model.intercept;
    var contrib = [];
    Object.keys(vec).forEach(function (idx) {
      var i = +idx;
      var x = vec[idx] / norm;
      score += model.coef[i] * x;
      contrib.push({ idx: i, c: model.coef[i] * x });
    });
    var prob = 1 / (1 + Math.exp(-score));
    contrib.sort(function (a, b) { return Math.abs(b.c) - Math.abs(a.c); });

    // map top indices back to terms
    var idxToTerm = {};
    Object.keys(model.vocab).forEach(function (t) { idxToTerm[model.vocab[t]] = t; });
    var top = contrib.slice(0, 5).map(function (c) {
      return { term: idxToTerm[c.idx] || ("f" + c.idx), dir: c.c >= 0 ? "up" : "down" };
    });
    return { prob: prob, top: top };
  }

  function showResult(text) {
    if (!model) { status.textContent = "model still loading…"; return; }
    var r = predict(text);
    var res = document.getElementById("sentResult");
    var badge = document.getElementById("sentBadge");
    var isPos = r.prob >= 0.5;
    badge.textContent = isPos ? "POSITIVE" : "NEGATIVE";
    badge.className = "sent-badge " + (isPos ? "pos" : "neg");
    document.getElementById("sentConf").textContent = r.prob.toFixed(2) + " (pos) / " + (1 - r.prob).toFixed(2) + " (neg)";
    document.getElementById("probPos").style.left = (r.prob * 100) + "%";
    var topEl = document.getElementById("sentTop");
    topEl.innerHTML = "";
    if (r.top.length) {
      var lbl = document.createElement("span");
      lbl.style.cssText = "color:var(--muted);font-size:.8rem;margin-right:8px";
      lbl.textContent = "top signals:";
      topEl.appendChild(lbl);
      r.top.forEach(function (t) {
        var s = document.createElement("span");
        s.className = "tw " + t.dir;
        s.textContent = t.term;
        topEl.appendChild(s);
      });
    } else {
      topEl.innerHTML = '<span style="color:var(--muted);font-size:.85rem">no known features in this text — try a longer review</span>';
    }
    res.classList.remove("hidden");
  }

  btn.addEventListener("click", function () {
    if (input.value.trim()) showResult(input.value.trim());
  });
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && input.value.trim()) showResult(input.value.trim());
  });
  document.querySelectorAll(".demo-chip").forEach(function (chip) {
    chip.addEventListener("click", function () {
      input.value = chip.dataset.text;
      showResult(input.value);
    });
  });

  /* =========================================================
     THREE.JS — hero particle scene
     ========================================================= */
  (function initThree() {
    var canvas = document.getElementById("bg3d");
    var renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
    } catch (e) { return; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

    var scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0b0f1a, 0.045);
    var camera = new THREE.PerspectiveCamera(60, 1, 0.1, 100);
    camera.position.set(0, 0, 9);

    /* particles */
    var N = 1400;
    var pos = new Float32Array(N * 3);
    var colors = new Float32Array(N * 3);
    var cA = new THREE.Color(0x6c8cff), cB = new THREE.Color(0x43e0c0);
    for (var i = 0; i < N; i++) {
      var r = 4 + Math.random() * 7;
      var theta = Math.random() * Math.PI * 2;
      var phi = Math.acos(2 * Math.random() - 1);
      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi);
      var c = Math.random() < 0.5 ? cA : cB;
      colors[i * 3] = c.r; colors[i * 3 + 1] = c.g; colors[i * 3 + 2] = c.b;
    }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    var points = new THREE.Points(geo, new THREE.PointsMaterial({
      size: 0.06, vertexColors: true, transparent: true, opacity: 0.85,
      blending: THREE.AdditiveBlending, depthWrite: false
    }));
    scene.add(points);

    /* wireframe knot */
    var knot = new THREE.Mesh(
      new THREE.TorusKnotGeometry(1.6, 0.45, 180, 24),
      new THREE.MeshBasicMaterial({ color: 0x6c8cff, wireframe: true, transparent: true, opacity: 0.14 })
    );
    knot.position.x = -4.5;
    scene.add(knot);

    var knot2 = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.1, 1),
      new THREE.MeshBasicMaterial({ color: 0x43e0c0, wireframe: true, transparent: true, opacity: 0.18 })
    );
    knot2.position.set(4.8, 1.4, -2);
    scene.add(knot2);

    /* mouse parallax */
    var mx = 0, my = 0;
    window.addEventListener("mousemove", function (e) {
      mx = (e.clientX / window.innerWidth - 0.5) * 2;
      my = (e.clientY / window.innerHeight - 0.5) * 2;
    });

    function resize() {
      var w = canvas.clientWidth, h = canvas.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    window.addEventListener("resize", resize);
    resize();

    var scrollY = 0;
    window.addEventListener("scroll", function () { scrollY = window.scrollY; }, { passive: true });

    var clock = new THREE.Clock();
    (function loop() {
      requestAnimationFrame(loop);
      var t = clock.getElapsedTime();
      var fade = Math.max(0, 1 - scrollY / (window.innerHeight * 0.9));

      points.rotation.y = t * 0.04;
      points.rotation.x = Math.sin(t * 0.1) * 0.15;
      knot.rotation.x = t * 0.25; knot.rotation.y = t * 0.35;
      knot2.rotation.x = -t * 0.3; knot2.rotation.y = t * 0.2;

      camera.position.x += (mx * 1.4 - camera.position.x) * 0.04;
      camera.position.y += (-my * 1.0 - camera.position.y) * 0.04;
      camera.lookAt(0, 0, 0);
      points.material.opacity = 0.85 * fade;

      renderer.render(scene, camera);
    })();
  })();
})();
