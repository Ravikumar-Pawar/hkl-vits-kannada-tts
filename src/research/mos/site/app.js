// Blind MOS + CMOS listening test. Reads stimuli.json (built by build_test.py); never sees system names.
(function () {
  const $ = (id) => document.getElementById(id);
  const MOS_LABELS = ["1 Bad · ಕೆಟ್ಟದು", "2 Poor · ಕಳಪೆ", "3 Fair · ಸಾಧಾರಣ", "4 Good · ಉತ್ತಮ", "5 Excellent · ಅತ್ಯುತ್ತಮ"];
  const CMOS_LABELS = ["-3 B much worse", "-2", "-1", "0 same", "+1", "+2", "+3 B much better"];
  const state = { listener: rand(10), started: new Date().toISOString(), about: {}, group: null, mos: [], cmos: [] };
  let S, mosItems = [], cmosItems = [], mi = 0, ci = 0;

  function rand(n) { const a = new Uint8Array(n); crypto.getRandomValues(a); return Array.from(a, b => (b % 36).toString(36)).join(""); }
  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  function show(id) { ["consent", "about", "mos", "cmos", "done"].forEach(s => $(s).classList.toggle("hidden", s !== id)); window.scrollTo(0, 0); }
  function scale(el, labels, values, name, onPick) {
    el.innerHTML = "";
    labels.forEach((lab, i) => {
      const l = document.createElement("label");
      l.innerHTML = `<input type="radio" name="${name}" value="${values[i]}">${lab}`;
      l.querySelector("input").addEventListener("change", e => onPick(Number(e.target.value)));
      el.appendChild(l);
    });
  }

  fetch("stimuli.json").then(r => r.json()).then(data => {
    S = data;
    state.group = Math.floor(Math.random() * S.groups.length);
    mosItems = shuffle(S.groups[state.group].concat(S.anchors).slice());
    cmosItems = shuffle(S.cmos.map(p => (Math.random() < 0.5 ? { a: p[0], b: p[1] } : { a: p[1], b: p[0] })));
  });

  $("agree").onclick = () => { state.consent = new Date().toISOString(); show("about"); };
  ["native", "age", "headphones"].forEach(id => $(id).onchange = () => { $("start").disabled = !["native", "age", "headphones"].every(k => $(k).value); });
  $("start").onclick = () => {
    state.about = { native: $("native").value, age: $("age").value, headphones: $("headphones").value, region: $("region").value.slice(0, 60) };
    show("mos"); loadMos();
  };

  let mosPick = null, played = false;
  function loadMos() {
    const it = mosItems[mi];
    $("count").textContent = `${mi + 1} / ${mosItems.length}`;
    $("bar").style.width = `${100 * mi / mosItems.length}%`;
    $("player").src = `audio/${it}.wav`;
    mosPick = null; played = false; $("nextMos").disabled = true;
    scale($("mosScale"), MOS_LABELS, [1, 2, 3, 4, 5], "mos", v => { mosPick = v; $("nextMos").disabled = !played; });
  }
  $("player").addEventListener("ended", () => { played = true; if (mosPick !== null) $("nextMos").disabled = false; });
  $("nextMos").onclick = () => {
    state.mos.push({ id: mosItems[mi], score: mosPick, t: new Date().toISOString() });
    mi++;
    if (mi < mosItems.length) loadMos();
    else if (cmosItems.length) { show("cmos"); loadCmos(); }
    else finish();
  };

  let cPick = null, pa = false, pb = false;
  function loadCmos() {
    const it = cmosItems[ci];
    $("count2").textContent = `${ci + 1} / ${cmosItems.length}`;
    $("bar2").style.width = `${100 * ci / cmosItems.length}%`;
    $("pa").src = `audio/${it.a}.wav`; $("pb").src = `audio/${it.b}.wav`;
    cPick = null; pa = pb = false; $("nextCmos").disabled = true;
    scale($("cmosScale"), CMOS_LABELS, [-3, -2, -1, 0, 1, 2, 3], "cmos", v => { cPick = v; $("nextCmos").disabled = !(pa && pb); });
  }
  $("pa").addEventListener("ended", () => { pa = true; if (cPick !== null && pb) $("nextCmos").disabled = false; });
  $("pb").addEventListener("ended", () => { pb = true; if (cPick !== null && pa) $("nextCmos").disabled = false; });
  $("nextCmos").onclick = () => {
    const it = cmosItems[ci];
    state.cmos.push({ a: it.a, b: it.b, score: cPick, t: new Date().toISOString() });
    ci++;
    if (ci < cmosItems.length) loadCmos(); else finish();
  };

  function finish() {
    state.finished = new Date().toISOString();
    show("done");
    if (S.response_url) {
      fetch(S.response_url, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain" }, body: JSON.stringify(state) })
        .then(() => { $("sendMsg").textContent = "Your answers were submitted. You may also download a copy."; })
        .catch(() => {});
    }
  }
  $("download").onclick = () => {
    const blob = new Blob([JSON.stringify(state, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `mos_${state.listener}.json`; a.click();
  };
})();
