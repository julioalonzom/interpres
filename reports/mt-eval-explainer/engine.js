// The clock and the parts of an explainer video.
// Every frame is seek(T): a pure function of time, so build.py can screenshot it frame by frame.
// A video's own page ends with <script>start()</script>, or start({sceneId(t, cue, end) {…}}) for custom drawing.
const TL = window.TIMELINE, NS = 'http://www.w3.org/2000/svg', $ = id => document.getElementById(id);
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = x => { x = clamp(x); return x * x * (3 - 2 * x); };
const prog = (t, t0, d = 0.6) => ease((t - t0) / d);          // 0 → 1, eased, starting at t0 and lasting d seconds
const lin = (t, t0, t1) => clamp((t - t0) / (t1 - t0));       // 0 → 1, linear, between two times
const CSS = name => `var(--${name})`;
function el(tag, attrs, parent, text) {                        // an SVG element, for custom drawing
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function rng(seed) { let s = seed; return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296; }  // repeatable randomness
let scenes = [];

// A time inside a scene, in seconds from the scene's start:
//   "2"        when cue 2 starts          "2+1.5"   1.5 s after that
//   "2$"       when cue 2 ends            "2$-1"    1 s before that
//   "2~word"   when that word of cue 2 is spoken (by its position in the cue's text)
function when(s, spec) {
  const m = String(spec).trim().match(/^(\d+)(?:~(.+)|(\$)?([+-]\d*\.?\d+)?)$/), c = m && s.cues[+m[1]];
  if (!c) throw new Error(`scene "${s.id}": no such time "${spec}" (it has ${s.cues.length} cues, numbered from 0)`);
  if (m[2] != null) {
    const at = c.text.indexOf(m[2]);
    if (at < 0) throw new Error(`scene "${s.id}": "${m[2]}" is not in the text of cue ${m[1]}`);
    return c.start + (c.end - c.start) * at / c.text.length - s.start;
  }
  return (m[3] ? c.end : c.start) - s.start + (+m[4] || 0);
}

function parts(s, T, at) {
  const all = sel => [...s.el.querySelectorAll(sel)], add = f => s.parts.push(f);
  all('.compare').forEach(c => {
    const bars = [...c.querySelectorAll('.bar')], max = +c.dataset.max || Math.max(...bars.map(b => +b.dataset.value));
    bars.forEach(b => {
      if (!b.querySelector('i')) b.insertBefore(document.createElement('i'), b.querySelector('b'));
      add(t => b.style.setProperty('--w', b.dataset.value / max * prog(t, at(b) + .3, 1.2)));
    });
  });
  all('.split').forEach(c => [...c.children].forEach(i => {
    i.style.flex = `${+i.dataset.value} 0 0`;
    i.innerHTML = `<span>${i.innerHTML}</span>`;
    if (i.firstChild.offsetWidth > i.clientWidth - 12) i.classList.add('out');
    if (i.dataset.hl) { const t0 = T(i.dataset.hl); add(t => i.classList.toggle('dim', t < t0)); }
  }));
  all('.columns').forEach(c => {
    const cols = [...c.querySelectorAll(':scope > i')], max = +c.dataset.max || Math.max(...cols.map(i => +i.dataset.value));
    const plot = document.createElement('div'), step = +c.dataset.step || .5;
    plot.className = 'plot'; cols[0].before(plot);
    const t0 = at(c) + .3 + (+c.dataset.delay || 0);
    cols.forEach((i, k) => {
      i.innerHTML = `<b>${i.textContent.trim() || i.dataset.value}</b><span>${i.dataset.x ?? ''}</span>`; plot.append(i);
      add(t => { i.style.setProperty('--h', i.dataset.value / max * prog(t, t0 + k * step, .7)); i.firstChild.style.opacity = prog(t, t0 + .4 + k * step, .4); });
    });
  });
  all('.lanes').forEach(L => {
    const span = +L.dataset.span, unit = L.dataset.unit ? ' ' + L.dataset.unit : '', tick = +L.dataset.tick || span / 6;
    const [a, b] = (L.dataset.sweep || '0 0$').trim().split(/\s+/).map(T), track = document.createElement('div');
    track.className = 'track'; track.append(...L.children); L.append(track);
    [...track.children].forEach(r => { r.classList.add('lane'); if (r.dataset.label) { L.classList.add('named'); r.insertAdjacentHTML('afterbegin', `<span>${r.dataset.label}</span>`); } });
    const blocks = [...track.querySelectorAll('.lane > i')].map(i => { i.style.left = i.dataset.at / span * 100 + '%'; return [i, +i.dataset.at, +i.dataset.len]; });
    let ticks = ''; for (let v = 0; v <= span + 1e-9; v += tick) ticks += `<span style="left:${v / span * 100}%">${Math.round(v)}${unit}</span>`;
    track.insertAdjacentHTML('beforeend', `<div class="head"></div><div class="ticks">${ticks}</div>`);
    const head = track.querySelector('.head');
    add(t => { const clock = span * lin(t, a, b); head.style.left = clock / span * 100 + '%';
      for (const [i, t0, len] of blocks) i.style.width = clamp(clock - t0, 0, len) / span * 100 + '%'; });
  });
  all('.typed[data-type]').forEach(e => {
    const words = e.textContent.trim().match(/\s*\S+/g), [a, b] = e.dataset.type.trim().split(/\s+/).map(T), esc = x => x.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    e.textContent = words.join(''); e.style.minHeight = e.offsetHeight + 'px';
    add(t => { const n = Math.round(words.length * lin(t, a, b)); e.innerHTML = esc(words.slice(0, Math.max(0, n - 1)).join('')) + (n ? `<b>${esc(words[n - 1])}</b>` : ''); });
  });
  all('.units').forEach(e => {
    const n = +e.dataset.n, ok = +(e.dataset.ok ?? n);
    e.style.gridTemplateColumns = `repeat(${+e.dataset.row || 24}, 46px)`;
    for (let i = 0; i < n; i++) e.insertAdjacentHTML('beforeend', i < ok ? '<span class="ok">✓</span>' : '<span>≈</span>');
    add(t => [...e.children].forEach((u, i) => { u.style.opacity = prog(t, at(e) + i * 1.5 / n, .3); }));
  });
}

function seek(T) {
  scenes.forEach((s, k) => {
    const last = k === scenes.length - 1, shown = Math.min(k ? prog(T, s.start, .5) : 1, last ? 1 : 1 - prog(T, s.end - .45, .45));
    s.el.style.opacity = shown; s.el.style.visibility = shown > 0 && T >= s.start && (last || T < s.end) ? 'visible' : 'hidden';
    if (s.el.style.visibility === 'hidden') return;
    const t = T - s.start;
    for (const e of s.marks) { const p = prog(t, e._at, .5); e.style.opacity = p; if (e.tagName !== 'TR') e.style.transform = `translateY(${(1 - p) * 14}px)`; }
    for (const f of s.parts) f(t);
    if (s.anim) s.anim(t, i => s.cues[i].start - s.start, i => s.cues[i].end - s.start);
  });
  $('bar').firstElementChild.style.width = T / TL.duration * 1920 + 'px';
}

// What `build.py check` asks at each still: text that leaves the frame, overlaps other text or is too small to read on a phone.
function audit(last) {   // last: the scene's final still, where the whole picture is up
  const scene = scenes.find(s => s.el.style.visibility === 'visible'), boxes = [], problems = new Set(), texts = [];
  const shown = e => { let o = 1; for (; e && e.id !== 'stage'; e = e.parentElement) { const c = getComputedStyle(e); if (c.visibility === 'hidden' || c.display === 'none') return 0; o *= +c.opacity; } return o; };
  const walker = document.createTreeWalker(scene.el, NodeFilter.SHOW_TEXT);
  for (let n; (n = walker.nextNode());) {
    const text = n.nodeValue.trim(), e = n.parentElement;
    if (!text || shown(e) < .6) continue;
    const short = text.length > 44 ? text.slice(0, 44) + '…' : text;
    texts.push({text, free: !!e.closest('.code, .kicker, .typed, .chip i, .ticks, .plot span, [data-free]')});
    if (parseFloat(getComputedStyle(e).fontSize) < 20) problems.add(`type under 20 px: "${short}"`);
    const range = document.createRange(); range.selectNodeContents(n);
    for (const r of e.closest('svg') ? [e.getBoundingClientRect()] : range.getClientRects()) {
      if (r.width < 1) continue;
      if (r.left < 40 || r.top < 30 || r.right > 1880 || r.bottom > 1046) problems.add(`outside the frame: "${short}"`);
      boxes.push({n, r, short});
    }
  }
  boxes.forEach((a, i) => boxes.slice(i + 1).forEach(b => {
    if (a.n !== b.n && Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left) > 4 && Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top) > 6)
      problems.add(`text overlaps: "${a.short}" and "${b.short}"`);
  }));
  const body = scene.el.querySelector('.body');
  if (last && body) {   // a scene that fills a third of the frame reads as unfinished
    const b = body.getBoundingClientRect(), spans = boxes.map(x => [x.r.top, x.r.bottom]);
    for (const e of body.querySelectorAll('*')) { const r = e.getBoundingClientRect(); if (!e.childElementCount && r.width > 2 && r.height > 2 && shown(e) >= .6) spans.push([r.top, r.bottom]); }
    let at = b.top;
    for (const [top, bottom] of [...spans.sort((x, y) => x[0] - y[0]), [b.bottom, b.bottom]]) {
      if (top - at > 300) problems.add(`${Math.round(top - at)} px of the scene stay empty, from y=${Math.round(at)} to y=${Math.round(top)}`);
      at = Math.max(at, bottom);
    }
  }
  return {scene: scene.id, problems: [...problems], texts};
}

function start(anims = {}) {
  try {
    if (!TL) throw new Error('timeline.js is not loaded: keep <script src="timeline.js"></script> before engine.js, and run tts (or tts --draft) first');
    $('stage').insertAdjacentHTML('beforeend', `<svg width="0" height="0" style="position:absolute"><defs>
      <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#9c9c9c"/></marker>
      <marker id="arr-aqua" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#00a888"/></marker>
    </defs></svg><div id="bar"><i></i></div>`);
    scenes = TL.scenes.map(s => {
      if (!$(s.id)) throw new Error(`narration.json has a scene "${s.id}" but the page has no <section class="scene" id="${s.id}">`);
      return {...s, el: $(s.id), parts: [], anim: anims[s.id]};
    });
    for (const e of document.querySelectorAll('.scene')) if (!scenes.some(s => s.el === e)) throw new Error(`<section id="${e.id}"> is not a scene of narration.json`);
    for (const id in anims) if (!scenes.some(s => s.id === id)) throw new Error(`start() got an animation for "${id}", which is not a scene`);
    for (const s of scenes) {
      s.marks = [...s.el.querySelectorAll('[data-cue]')];
      for (const e of s.marks) e._at = when(s, e.dataset.cue);
      parts(s, spec => when(s, spec), e => { const m = e.closest('[data-cue]'); return m ? m._at : 0; });
    }
    for (const s of scenes.slice(1)) $('bar').insertAdjacentHTML('beforeend', `<b style="left:${s.start / TL.duration * 1920}px"></b>`);
    seek(0);
  } catch (e) { window.ERROR = e.message; throw e; }
  if (!location.search.includes('capture')) {   // opened by a person: play it with the narration (click or space: pause; arrows: scenes)
    const stage = $('stage'), audio = new Audio('narration.wav');
    const fit = () => { const k = Math.min(innerWidth / 1920, innerHeight / 1080); stage.style.transform = `translate(${(innerWidth - 1920 * k) / 2}px,${(innerHeight - 1080 * k) / 2}px) scale(${k})`; };
    addEventListener('resize', fit); fit();
    const toggle = () => audio.paused ? audio.play() : audio.pause();
    addEventListener('click', toggle);
    addEventListener('keydown', e => { const k = scenes.findIndex(s => audio.currentTime < s.end);
      if (e.key === ' ') toggle(); if (e.key === 'ArrowRight' && scenes[k + 1]) audio.currentTime = scenes[k + 1].start; if (e.key === 'ArrowLeft') audio.currentTime = scenes[Math.max(0, k - 1)].start; });
    (function frame() { seek(audio.currentTime); requestAnimationFrame(frame); })();
  }
  window.READY = true;
}
