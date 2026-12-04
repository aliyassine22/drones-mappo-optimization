// Builds presentation/drone_search_mappo.pptx (24 slides, speaker notes, animated GIF clips,
// fade transitions). Run: NODE_PATH=<dir with pptxgenjs> node presentation/build_deck.cjs
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require("jszip");

const HERE = __dirname;
const MEDIA = path.join(HERE, "media");
const OUT = path.join(HERE, "drone_search_mappo.pptx");
const curves = JSON.parse(fs.readFileSync(path.join(HERE, "build", "curves.json"), "utf8"));

// ---------- palette & theme ----------
const HEX = {
  ink: "0F2A33", teal: "1B8A7A", coral: "FF7A45", mist: "EEF6F5", white: "FFFFFF",
  grey: "5B6B70", line: "C9D8D6", sun: "FFD166", pink: "F25C9A", deep: "0B4B45",
};
const THEME = {
  name: "Drone Search",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.deep, lt2: HEX.mist,
    accent1: HEX.teal, accent2: HEX.coral, accent3: HEX.sun, accent4: HEX.pink,
    accent5: HEX.grey, accent6: HEX.line, hlink: HEX.teal, folHlink: HEX.grey,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Teaching drone teams to search";
pres.subject = "Credit-aware MAPPO for cooperative multi-drone search";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.ink },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.2, w: 8.2, h: 2.0,
      fontFace: THEME.headFontFace, fontSize: 40, bold: true, color: C.background1, valign: "bottom",
      align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.4, w: 8.2, h: 1.4,
      fontFace: THEME.bodyFontFace, fontSize: 18, color: C.accent6, valign: "top", align: "left", margin: 0 },
      text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: HEX.white },
  slideNumber: { x: W - 1.0, y: 7.0, w: 0.5, h: 0.3, fontFace: "Calibri", fontSize: 10, color: HEX.grey,
    align: "right" },
  objects: [
    { text: { text: "Credit-aware MAPPO for multi-drone search", options: { x: M, y: 7.0, w: 6, h: 0.3,
      fontFace: "Calibri", fontSize: 10, color: HEX.grey, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.4, w: W - 2 * M, h: 0.95,
      fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.text1, valign: "middle",
      align: "left", margin: 0 }, text: "" } },
  ],
});

// ---------- helpers ----------
const ON = (o) => Object.assign({ isTextBox: true, fontFace: "Calibri", margin: 0 }, o);
function dot(s, x, y, d, color, name) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color: HEX.ink, width: 1.25 },
    objectName: name || "dot" });
}
function bullets(s, items, opt) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: { indent: 18 },
    breakLine: i < items.length - 1 } })),
    ON(Object.assign({ fontSize: 18, color: C.text1, paraSpaceAfter: 10, valign: "top" }, opt)));
}
function card(s, x, y, w, h, fill, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
    line: { color: fill }, objectName: name || "card",
    shadow: { type: "outer", color: "000000", opacity: 0.10, blur: 6, offset: 2, angle: 90 } });
}
function title(s, t) { s.addText(t, { placeholder: "title" }); }

// =====================================================================================
// 1. Title
pres.addSection({ title: "Motivation" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Motivation" });
s.addText("Teaching drone teams to search by rewarding what they expect to find", { placeholder: "title" });
s.addText("Credit-aware MAPPO for cooperative multi-drone search under lossy communication",
  { placeholder: "body" });
s.addImage({ path: path.join(MEDIA, "belief_panel.png"), x: 9.35, y: 1.45, w: 3.4, h: 3.37,
  objectName: "hero belief map", altText: "Belief map with three drones and the hidden target" });
s.addText("Three drones · one hidden, drifting target · a lossy radio", ON({ x: 9.35, y: 4.95, w: 3.4, h: 0.5,
  fontSize: 12, color: HEX.line, italic: true }));
s.addNotes(
  "Good morning. This talk is about teaching a team of drones to search for a lost target, using " +
  "multi-agent reinforcement learning. The picture on the right is what the problem looks like from " +
  "the inside: the shading is the team's belief of where the target is, the cross is the reported " +
  "position, the coloured dots are our three drones, and the red star is the real target, which the " +
  "drones cannot see. The standard algorithm for this kind of cooperative problem is MAPPO. The one-line " +
  "message of the talk is in the title: if you reward the drones for what they expect to find, instead " +
  "of for the lucky moment they actually find it, MAPPO goes from performing like a simple greedy rule " +
  "to beating carefully tuned hand-written search policies. I'll walk through the problem, why the " +
  "obvious reward fails, our two fixes, a short video of the drones, the results, and what did not work.");

// 1b. Agenda
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Motivation" });
title(s, "Roadmap: from the search problem to what learning adds");
const agenda = [
  ["Problem", "multi-drone search with a lossy radio"],
  ["MAPPO", "how the standard multi-agent learner works"],
  ["Our method", "G1 expected-detection reward, G1-T time cost"],
  ["Results", "demo, main table, ablation, stress tests"],
  ["Next steps", "what is owed before submission"],
];
s.addShape(pres.shapes.LINE, { x: M + 0.35, y: 2.75, w: W - 2 * M - 0.7, h: 0, line: { color: HEX.line, width: 3 },
  objectName: "timeline" });
agenda.forEach(([h, b], i) => {
  const x = M + i * 2.45;
  dot(s, x + 0.1, 2.4, 0.7, [HEX.coral, HEX.teal, HEX.sun, HEX.pink, HEX.teal][i], "step");
  s.addText(String(i + 1), ON({ x: x + 0.1, y: 2.4, w: 0.7, h: 0.7, fontSize: 20, bold: true,
    color: HEX.ink, align: "center", valign: "middle" }));
  s.addText(h, ON({ x, y: 3.4, w: 2.3, h: 0.5, fontSize: 20, bold: true, color: HEX.ink }));
  s.addText(b, ON({ x, y: 3.95, w: 2.2, h: 1.0, fontSize: 15, color: HEX.grey, valign: "top" }));
});
card(s, M, 5.35, W - 2 * M, 1.15, HEX.mist, "one idea");
s.addText("One idea throughout: reward the drones for what they expect to find, not for the lucky hit",
  ON({ x: M + 0.35, y: 5.45, w: W - 2 * M - 0.7, h: 0.95, fontSize: 19, bold: true, color: HEX.deep,
    valign: "middle" }));
s.addNotes(
  "Here is the plan for the talk. First the search problem and the belief map that every method shares. " +
  "Then a short but complete explanation of MAPPO, the multi-agent reinforcement learning algorithm we " +
  "build on: what the networks see, how the critic is used, and how the PPO update works. Then our two " +
  "changes, G1 the expected-detection reward and G1-T the time cost, including the equations. Then the " +
  "results: a video of the trained drones, the main comparison with seven baselines, an ablation that " +
  "explains where the G1-T gain comes from, the hard task and the robustness checks, and what did not " +
  "work. I will finish with how we kept the experiments honest and what is still owed. If you remember " +
  "one thing: we reward the drones for what they expect to find, not for the lucky moment of finding it.");

// 2. Problem
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Motivation" });
title(s, "Three drones must find a drifting target fast, over a lossy radio");
// scene
s.addShape(pres.shapes.RECTANGLE, { x: M, y: 1.75, w: 4.9, h: 4.9, fill: { color: HEX.mist },
  line: { color: HEX.ink, width: 1.5 }, objectName: "search area" });
s.addShape(pres.shapes.OVAL, { x: 2.0, y: 2.6, w: 2.6, h: 2.6, fill: { color: HEX.teal, transparency: 82 },
  line: { color: HEX.teal, width: 1.25, dashType: "dash" }, objectName: "uncertainty" });
s.addText("✕", ON({ x: 3.05, y: 3.6, w: 0.5, h: 0.5, fontSize: 24, bold: true, color: HEX.ink, align: "center" }));
s.addText("★", ON({ x: 4.2, y: 2.45, w: 0.5, h: 0.5, fontSize: 26, color: "E63946", align: "center" }));
dot(s, 1.2, 5.6, 0.36, HEX.coral, "drone 1"); dot(s, 1.9, 5.85, 0.36, HEX.sun, "drone 2");
dot(s, 2.6, 5.6, 0.36, HEX.pink, "drone 3");
s.addText("42 × 42 m", ON({ x: M + 0.15, y: 1.85, w: 2, h: 0.3, fontSize: 12, color: HEX.grey }));
s.addText("✕ report   ★ true target   ● drones", ON({ x: M, y: 6.7, w: 4.9, h: 0.3, fontSize: 12,
  color: HEX.grey }));
// facts
const facts = [
  ["Noisy start", "Only a reported position, off by about 7 m"],
  ["Moving target", "It drifts; each scan finds it 75% of the time"],
  ["Lossy radio", "Scan reports get delayed or dropped"],
  ["Score", "Seconds until found; misses count as 50 s"],
];
facts.forEach(([h, b], i) => {
  const y = 1.8 + i * 1.2;
  dot(s, 6.2, y + 0.08, 0.42, [HEX.coral, HEX.sun, HEX.pink, HEX.teal][i], "marker");
  s.addText(h, ON({ x: 6.85, y, w: 5.8, h: 0.4, fontSize: 20, bold: true, color: C.text1 }));
  s.addText(b, ON({ x: 6.85, y: y + 0.42, w: 5.8, h: 0.4, fontSize: 16, color: HEX.grey }));
});
s.addNotes(
  "Here is the task. A target is lost somewhere in a 42 by 42 metre area. We only get a noisy report of " +
  "where it was, typically about seven metres off, and the target keeps drifting. Three drones can fly or " +
  "scan. A scan only sees a small circle, and even when the target is inside it, it is found three times " +
  "out of four. The drones share what they scanned over a radio that can delay or drop messages; we test " +
  "five radio conditions from perfect to completely off. The score is simple: how many seconds until the " +
  "team finds the target, with a mission that fails counted as 50 seconds. Lower is better. This is a " +
  "small, controlled version of search and rescue, built so we can compare methods fairly on the same " +
  "1000 validation missions.");

// 3. Belief
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Motivation" });
title(s, "Each drone keeps a probability map of where the target could be");
s.addImage({ path: path.join(MEDIA, "belief_panel.png"), x: 7.4, y: 1.55, w: 5.1, h: 5.06,
  objectName: "belief map", altText: "Belief map: dark = likely target location" });
bullets(s, [
  "2048 particles = 2048 guesses of the target's path",
  "Every empty scan erases the guesses it covers",
  "Radio messages update teammates' maps when they arrive",
  "The map is exact Bayes, not learned",
], { x: M, y: 1.9, w: 6.3, h: 2.6, fontSize: 20 });
card(s, M, 4.75, 6.3, 1.25, HEX.mist, "key point");
s.addText("RL only decides where to fly and when to scan, using this map", ON({ x: M + 0.3, y: 4.85, w: 5.8,
  h: 1.05, fontSize: 18, bold: true, color: HEX.deep, valign: "middle" }));
s.addNotes(
  "Before any learning, each drone needs to know what it knows. We use a particle filter: 2048 guesses " +
  "of where the target started and how it drifts. When a drone scans and finds nothing, the guesses " +
  "inside that circle become less likely. When a teammate's scan report arrives over the radio, the " +
  "drone applies it too, so with a bad radio the drones' maps disagree. The picture shows one such map: " +
  "dark means likely. Note the red star, the real target, sits in a light area here, which is exactly " +
  "the hard case. This belief is exact Bayesian bookkeeping, identical for every method we compare, " +
  "scripted or learned. So reinforcement learning has one job: given this map, decide where each drone " +
  "flies and when it scans.");

// 4a. Problem as a Dec-POMDP
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "We cast search as a cooperative game with partial views");
const pomdp = [
  ["Agents", "3 drones, one shared policy network", HEX.coral],
  ["Observation", "own belief map (14 × 14), own position, scan recency, time, drone ID", HEX.sun],
  ["Actions", "fly in 8 directions or scan (9 choices, every 0.5 s)", HEX.pink],
  ["Team reward", "+1 on detection, −0.001 per step, −1 on a crash", HEX.teal],
  ["Episode", "ends on detection, crash or 100 steps (50 s)", HEX.coral],
  ["Goal", "maximise expected return = find the target fast", HEX.sun],
];
pomdp.forEach(([h, b, col], i) => {
  const x = M + (i % 2) * 6.15, y = 1.7 + Math.floor(i / 2) * 1.55;
  card(s, x, y, 5.9, 1.3, HEX.mist, "pomdp");
  dot(s, x + 0.3, y + 0.42, 0.45, col, "marker");
  s.addText(h, ON({ x: x + 1.0, y: y + 0.15, w: 4.7, h: 0.45, fontSize: 19, bold: true, color: HEX.ink }));
  s.addText(b, ON({ x: x + 1.0, y: y + 0.6, w: 4.75, h: 0.6, fontSize: 15, color: HEX.grey, valign: "top" }));
});
s.addText("Formally a Dec-POMDP: each drone sees only its own belief; the team shares one reward",
  ON({ x: M, y: 6.45, w: W - 2 * M, h: 0.4, fontSize: 15, italic: true, color: HEX.teal, align: "center" }));
s.addNotes(
  "To use reinforcement learning we write the task as a decentralised partially observable Markov " +
  "decision process. There are three agents, the drones, and they all use one shared policy network; a " +
  "one-hot drone ID lets them still behave differently. Each drone observes only its own belief map, " +
  "rendered as a 14 by 14 grid, plus its own position, where it scanned recently, the time and its ID. " +
  "Every half second it picks one of nine actions: fly in one of eight directions or scan. The team gets " +
  "one shared reward: plus one when a scan detects the target, a tiny cost per step, and minus one for a " +
  "crash. An episode ends on detection, a crash, or after 100 steps, which is 50 seconds. Maximising the " +
  "expected return is the same as finding the target fast. This is the standard vanilla MAPPO setup, B4.");

// 4b. MAPPO architecture
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "MAPPO: a shared actor acts locally, a central critic judges globally");
card(s, M, 1.65, 5.6, 3.5, HEX.mist, "actor");
card(s, 7.13, 1.65, 5.6, 3.5, HEX.deep, "critic");
s.addText("Actor π_θ (used in flight)", ON({ x: M + 0.35, y: 1.85, w: 5.0, h: 0.5, fontSize: 21, bold: true,
  color: HEX.ink }));
bullets(s, [
  "Input: one drone's own view only",
  "Shared weights for all 3 drones",
  "3 conv layers (32 ch) → 128 → 9 action probabilities",
  "About 0.8 M parameters",
], { x: M + 0.35, y: 2.55, w: 5.0, h: 3.2, fontSize: 16, color: HEX.ink });
s.addText("Critic V_φ (training only)", ON({ x: 7.48, y: 1.85, w: 5.0, h: 0.5, fontSize: 21, bold: true,
  color: HEX.white }));
bullets(s, [
  "Input: team belief, all 3 drone beliefs, all positions, time",
  "Never sees the true target",
  "Predicts the expected return V(s)",
  "Used to compute advantages, then discarded",
], { x: 7.48, y: 2.55, w: 5.0, h: 3.2, fontSize: 16, color: HEX.white });
s.addText("Centralised training, decentralised execution (CTDE): extra information only during learning",
  ON({ x: M, y: 5.55, w: W - 2 * M, h: 0.45, fontSize: 16, italic: true, color: HEX.teal, align: "center" }));
s.addNotes(
  "MAPPO, multi-agent PPO, from Yu and colleagues in 2022, is the standard strong baseline for cooperative " +
  "teams. It has two networks. The actor is the policy that flies the drone. It sees only that drone's own " +
  "view, the weights are shared by all three drones, and it is a small convolutional network that outputs " +
  "probabilities over the nine actions, about 0.8 million parameters. The critic is used only during " +
  "training. It sees more: the team belief that combines everyone's scans, every drone's own belief, all " +
  "positions and the time, but never the true target. It predicts how good the current situation is, and " +
  "that prediction is used to judge each action. After training the critic is thrown away. This pattern " +
  "is called centralised training with decentralised execution: extra information helps learning, but the " +
  "deployed drones only use what they can actually know.");

// 4c. PPO update
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "PPO improves the policy in small, clipped steps");
card(s, M, 1.65, 7.3, 4.25, HEX.ink, "equations");
s.addText([
  { text: "Advantage (GAE)", options: { bold: true, color: HEX.sun, breakLine: true } },
  { text: "δ_t = r_t + γ V(s_t+1) − V(s_t)", options: { color: HEX.white, breakLine: true } },
  { text: "Â_t = δ_t + γλ Â_t+1", options: { color: HEX.white, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Clipped policy loss", options: { bold: true, color: HEX.sun, breakLine: true } },
  { text: "ρ = π_θ(a|o) / π_old(a|o)", options: { color: HEX.white, breakLine: true } },
  { text: "L = −E[ min(ρ Â, clip(ρ, 1−ε, 1+ε) Â) ]", options: { color: HEX.white, breakLine: true } },
  { text: "      + c_v (V − R̂)² − c_e · entropy", options: { color: HEX.line } },
], ON({ x: M + 0.4, y: 1.85, w: 6.6, h: 4.4, fontSize: 19, fontFace: "Cambria", valign: "top" }));
const hp = [["γ discount", "0.995"], ["λ (GAE)", "0.95"], ["ε clip", "0.2"], ["epochs × minibatches", "5 × 4"],
  ["learning rate", "1e-3"], ["entropy c_e", "0.01 → 0.001"], ["missions per rollout", "256"],
  ["budget", "2 × 10⁶ steps"]];
s.addTable([[{ text: "Setting (all learned methods)", options: { bold: true, color: HEX.white, fill: { color: HEX.teal },
  colspan: 2 } }], ...hp.map(([k, v]) => [{ text: k, options: { color: HEX.ink } },
  { text: v, options: { color: HEX.ink, bold: true, align: "right" } }])],
  { x: 8.2, y: 1.65, w: 4.53, colW: [2.9, 1.63], rowH: 0.47, fontSize: 14, fontFace: "Calibri",
    border: { type: "solid", color: "DCE6E4", pt: 0.75 }, fill: { color: HEX.white }, valign: "middle",
    margin: [0.04, 0.1, 0.04, 0.1] });
s.addText("One setting tuned once for vanilla MAPPO and reused unchanged for every method",
  ON({ x: 8.2, y: 6.05, w: 4.53, h: 0.6, fontSize: 13, italic: true, color: HEX.grey }));
s.addNotes(
  "How does MAPPO learn? It collects 256 missions with the current policy, then updates. For each step " +
  "it computes an advantage: did things go better or worse than the critic expected? Generalised " +
  "advantage estimation blends these one-step surprises over time with gamma 0.995 and lambda 0.95. PPO " +
  "then raises the probability of actions with positive advantage and lowers the others, but it clips the " +
  "probability ratio at plus or minus 20 percent so one batch cannot change the policy too much. The loss " +
  "also trains the critic and adds a small entropy bonus to keep exploring. We use five passes over each " +
  "batch in four minibatches. The table shows the settings. They were tuned once for vanilla MAPPO and " +
  "reused unchanged for every learned method, including ours, so our method gets no tuning advantage. Note " +
  "that the reward r_t enters only through the advantage: that is the piece we change.");

// 4d. MAPPO loop
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "MAPPO learns one shared flying policy by trial and error");
const steps4 = [
  ["Observe", "own belief map, position, time"],
  ["Act", "shared policy network: fly 8 ways or scan"],
  ["Reward", "the team gets a score each step"],
  ["Learn", "central critic + PPO update"],
];
steps4.forEach(([h, b], i) => {
  const x = M + i * 3.1;
  card(s, x, 2.2, 2.7, 2.4, i === 2 ? HEX.coral : HEX.mist, "step");
  s.addText(String(i + 1), ON({ x: x + 0.25, y: 2.35, w: 0.6, h: 0.6, fontSize: 28, bold: true,
    fontFace: "Cambria", color: i === 2 ? HEX.white : HEX.teal }));
  s.addText(h, ON({ x: x + 0.25, y: 3.0, w: 2.3, h: 0.5, fontSize: 22, bold: true,
    color: i === 2 ? HEX.white : HEX.ink }));
  s.addText(b, ON({ x: x + 0.25, y: 3.55, w: 2.25, h: 0.9, fontSize: 15,
    color: i === 2 ? HEX.white : HEX.grey, valign: "top" }));
  if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.75, y: 3.2, w: 0.3, h: 0.4,
    fill: { color: HEX.ink }, line: { color: HEX.ink }, objectName: "arrow" });
});
s.addShape(pres.shapes.U_TURN_ARROW, { x: 4.5, y: 4.85, w: 4.3, h: 0.9, rotate: 180,
  fill: { color: HEX.line }, line: { color: HEX.line }, objectName: "loop arrow" });
s.addText("repeat for about 2 million simulated steps", ON({ x: M, y: 5.95, w: W - 2 * M, h: 0.4,
  fontSize: 16, italic: true, color: HEX.grey, align: "center" }));
s.addText("Step 3 is where we change things", ON({ x: 6.8, y: 1.55, w: 5.9, h: 0.45, fontSize: 16,
  bold: true, color: HEX.coral, align: "right" }));
s.addNotes(
  "The learner is MAPPO, multi-agent proximal policy optimisation, the standard strong baseline for " +
  "cooperative teams. All three drones share one policy network. Each step, a drone looks at its own " +
  "belief map, its position and the time, and chooses to fly in one of eight directions or to scan. " +
  "During training only, a central critic sees the whole team's situation and estimates how good it is; " +
  "PPO then nudges the policy toward actions that turned out better than expected. Repeat for about " +
  "two million simulated steps. At test time only the policy runs, on each drone's own map. Steps one, " +
  "two and four are completely standard. Our work is about step three, the reward, because that turned " +
  "out to be the bottleneck.");

// 4e. Baselines
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "Seven baselines: three scripted families and four learned variants");
const bh = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.ink }, fontSize: 14 } });
const bc = (t, o) => ({ text: t, options: Object.assign({ fontSize: 13, color: HEX.ink }, o || {}) });
const scr = { color: HEX.teal, bold: true }, lrn = { color: HEX.grey, bold: true };
s.addTable([
  [bh("Code"), bh("Name"), bh("Type"), bh("Idea")],
  [bc("B1"), bc("Sweep"), bc("scripted", scr), bc("each drone sweeps its own sector")],
  [bc("B2 / B2r"), bc("Greedy / Radio-aware Greedy"), bc("scripted", scr), bc("fly to the most likely unsearched cell")],
  [bc("B3"), bc("CEM-tuned scripted (3 variants)"), bc("scripted, tuned", scr), bc("6 rule parameters tuned offline by the cross-entropy method")],
  [bc("B4"), bc("Vanilla MAPPO"), bc("learned", lrn), bc("shared actor, central critic, +1 on detection")],
  [bc("B5"), bc("IPPO"), bc("learned", lrn), bc("each drone's critic sees only its own view")],
  [bc("B6"), bc("MAPPO + Entropy Shaping"), bc("learned", lrn), bc("bonus for shrinking belief uncertainty")],
  [bc("B7"), bc("MAPPO + COMA baseline"), bc("learned", lrn), bc("counterfactual per-drone baseline")],
], { x: M, y: 1.6, w: W - 2 * M, colW: [1.3, 3.6, 2.1, 5.133], rowH: 0.5, border: { type: "solid",
  color: "DCE6E4", pt: 0.75 }, fill: { color: HEX.white }, fontFace: "Calibri", valign: "middle",
  margin: [0.04, 0.12, 0.04, 0.12] });
s.addText("Same belief, same 1000 validation missions × 5 radio conditions; learned methods: 4 seeds, 2 × 10⁶ steps",
  ON({ x: M, y: 6.3, w: W - 2 * M, h: 0.4, fontSize: 14, italic: true, color: HEX.grey }));
s.addNotes(
  "We compare against seven baselines. Three are scripted. Sweep splits the area into sectors. Greedy flies " +
  "to the most likely cell that has not been searched, and its radio-aware version also uses teammates' " +
  "scans. The strongest scripted reference, B3, is a set of local search rules whose six parameters were " +
  "tuned offline with the cross-entropy method; there are three variants. Four are learned: vanilla MAPPO, " +
  "IPPO where each critic only sees its own drone, MAPPO with an entropy-reduction shaping bonus, and " +
  "MAPPO with a COMA-style counterfactual baseline. All of them use exactly the same belief map, the same " +
  "missions and the same radio conditions. Learned methods all get four seeds and the same two-million-step " +
  "budget with the same PPO settings.");

// 5. The luck problem
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "Vanilla MAPPO's reward is mostly luck, so learning is noisy");
s.addText("+1", ON({ x: M, y: 1.7, w: 3.6, h: 1.5, fontSize: 96, bold: true, fontFace: "Cambria",
  color: HEX.coral }));
s.addText("only on the step a scan happens to detect the target", ON({ x: M, y: 3.25, w: 3.8, h: 0.9,
  fontSize: 18, color: HEX.ink }));
// timeline of identical good scans with random outcome
s.addText("Four equally good scans of the right spot:", ON({ x: 5.0, y: 1.8, w: 7.5, h: 0.4, fontSize: 18,
  bold: true, color: HEX.ink }));
const outcomes = ["0", "0", "+1", "0"];
outcomes.forEach((o, i) => {
  const x = 5.0 + i * 1.9;
  dot(s, x + 0.45, 2.45, 0.8, [HEX.coral, HEX.sun, HEX.pink, HEX.coral][i], "scan");
  s.addText(o, ON({ x, y: 3.4, w: 1.7, h: 0.6, fontSize: 30, bold: true, align: "center",
    color: o === "0" ? HEX.grey : HEX.coral }));
});
s.addText("Same decision, different rewards: the coin flip is noise", ON({ x: 5.0, y: 4.1, w: 7.6, h: 0.4,
  fontSize: 16, italic: true, color: HEX.grey }));
card(s, M, 4.9, W - 2 * M, 1.6, HEX.mist, "result");
s.addText([
  { text: "Result: ", options: { bold: true, color: HEX.deep } },
  { text: "vanilla MAPPO and three standard fixes (IPPO, entropy shaping, COMA baseline) all end at " +
    "greedy-heuristic level, about 22 s", options: { color: HEX.ink } },
], ON({ x: M + 0.35, y: 5.0, w: W - 2 * M - 0.7, h: 1.4, fontSize: 18, valign: "middle" }));
s.addNotes(
  "Here is the problem with the obvious reward. Vanilla MAPPO gives the team plus one on the step a scan " +
  "detects the target, and zero otherwise. But detection is a coin flip: a perfect scan of the right spot " +
  "still misses one time in four, and an early scan of a likely spot may simply be empty. So four equally " +
  "good decisions get rewards of zero, zero, one, zero. The learner has to average out that luck over " +
  "many episodes before it can tell good flying from bad. In our baselines this shows: vanilla MAPPO, and " +
  "three standard improvements, independent critics, entropy-based shaping and a COMA counterfactual " +
  "baseline, all end up around 22 seconds, the same as a simple greedy rule, and far from tuned " +
  "scripted search at 14 seconds. Our hypothesis was that the reward noise, not the network, is what " +
  "holds MAPPO back.");

// 6. G1
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "G1 rewards the chance of finding the target, not the lucky hit");
card(s, M, 1.65, 5.8, 4.3, HEX.mist, "before");
card(s, 6.93, 1.65, 5.8, 4.3, HEX.deep, "after");
s.addText("Vanilla MAPPO", ON({ x: M + 0.35, y: 1.85, w: 5.1, h: 0.5, fontSize: 22, bold: true, color: HEX.ink }));
s.addText("G1 Expected-Detection Reward", ON({ x: 7.28, y: 1.85, w: 5.2, h: 0.5, fontSize: 22, bold: true,
  color: HEX.white }));
// before bars: spikes
[0, 0, 0, 1, 0, 0].forEach((v, i) => s.addShape(pres.shapes.RECTANGLE, { x: M + 0.5 + i * 0.8, y: 4.6 - (v ? 1.7 : 0.05),
  w: 0.5, h: v ? 1.7 : 0.05, fill: { color: v ? HEX.coral : HEX.grey }, line: { color: v ? HEX.coral : HEX.grey },
  objectName: "reward bar" }));
[0.05, 0.12, 0.2, 0.32, 0.25, 0.3].forEach((v, i) => s.addShape(pres.shapes.RECTANGLE, { x: 7.43 + i * 0.8,
  y: 4.6 - v * 4.5, w: 0.5, h: v * 4.5, fill: { color: HEX.sun }, line: { color: HEX.sun }, objectName: "q bar" }));
s.addText("reward per step: 1 if detected, else 0", ON({ x: M + 0.35, y: 4.85, w: 5.2, h: 0.9, fontSize: 16,
  color: HEX.grey }));
s.addText("reward per step: probability this step's scans find it, computed from the belief map",
  ON({ x: 7.28, y: 4.85, w: 5.2, h: 0.9, fontSize: 16, color: HEX.line }));
s.addText("Same objective on average, far less noise  ·  training only: tests still count real detections",
  ON({ x: M, y: 6.25, w: W - 2 * M, h: 0.45, fontSize: 16, italic: true, color: HEX.teal, align: "center" }));
s.addNotes(
  "Our first change, G1, the Expected-Detection Reward. Instead of waiting for the coin to land, we " +
  "reward each step with the probability that the scans made at that step find the target, which we can " +
  "compute exactly from the belief map. On the left, vanilla MAPPO's reward is a single random spike. On " +
  "the right, G1 gives a smooth score every step: a scan of a likely, unsearched spot earns a lot, a " +
  "repeated or badly placed scan earns little. Mathematically this has the same expected value as the " +
  "lucky reward, so we are not changing what the team should do, only removing the noise. Training " +
  "episodes also no longer stop at a lucky detection; instead future rewards are weighted by the chance " +
  "the target is still unfound. Important for honesty: this is a training signal only. At test time we " +
  "count real detections. The idea of rewarding searched probability goes back to Manjanna and colleagues " +
  "in 2018; our contribution is the exact multi-agent version inside MAPPO and a controlled test of it.");

// 6b. G1 equations
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "G1 in equations: same objective, with the coin flip integrated out");
card(s, M, 1.65, 7.4, 4.2, HEX.ink, "g1 equations");
s.addText([
  { text: "Detection probability of step t (exact, from the particles)", options: { bold: true, color: HEX.sun, breakLine: true } },
  { text: "q_t = Σ_p w_p [ 1 − Π_i ( 1 − P_d · 1[‖x_p − z_i‖ ≤ R] ) ]", options: { color: HEX.white, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Reward, discount and survival", options: { bold: true, color: HEX.sun, breakLine: true } },
  { text: "r̃_t = q_t − c        γ̃_t = γ (1 − q_t)", options: { color: HEX.white, breakLine: true } },
  { text: "s_t = Π_k<t (1 − q_k)", options: { color: HEX.white, breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Identity (under the belief)", options: { bold: true, color: HEX.sun, breakLine: true } },
  { text: "E[ Σ γ^t r_t ] = E[ Σ γ^t s_t r̃_t ]", options: { color: HEX.white } },
], ON({ x: M + 0.4, y: 1.85, w: 6.7, h: 4.35, fontSize: 18, fontFace: "Cambria", valign: "top" }));
const g1n = [
  ["No early stop", "training missions continue after a lucky hit; s_t carries the stopping", HEX.coral],
  ["Survival weights", "PPO losses weighted by s_t, as under real termination", HEX.teal],
  ["Training only", "evaluation still counts real detections and real episode ends", HEX.sun],
];
g1n.forEach(([h, b, col], i) => {
  const y = 1.75 + i * 1.5;
  dot(s, 8.35, y + 0.05, 0.45, col, "marker");
  s.addText(h, ON({ x: 8.95, y, w: 3.8, h: 0.45, fontSize: 18, bold: true, color: HEX.ink }));
  s.addText(b, ON({ x: 8.95, y: y + 0.45, w: 3.8, h: 0.9, fontSize: 14, color: HEX.grey, valign: "top" }));
});
s.addText("Prior: Manjanna et al. 2018 (one searcher); ours is the exact multi-drone version inside MAPPO",
  ON({ x: M, y: 6.1, w: W - 2 * M, h: 0.35, fontSize: 13, italic: true, color: HEX.grey }));
s.addNotes(
  "For the technical audience, here is G1 precisely. q_t is the probability that the scans made at step t " +
  "find the target. We compute it exactly from the particles: for each particle, the chance that at least " +
  "one scanning drone detects it, using the product over drones so overlapping scans are not double " +
  "counted, weighted by the particle weights. The reward is q_t minus the small step cost. Because the " +
  "training mission no longer stops at a lucky detection, we move the stopping into the discount: gamma " +
  "times one minus q_t, and s_t, the survival probability, is the chance the target is still unfound. The " +
  "identity at the bottom says the expected return is unchanged: this is a Rao-Blackwellisation of the " +
  "detection coin flip. PPO losses are weighted by s_t so training sees states as often as real episodes " +
  "would. And to repeat: this is only the training signal; evaluation counts real detections.");

// 7. G1-T
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "G1-T trains on exactly what we measure: time to find");
card(s, M, 1.7, W - 2 * M, 1.9, HEX.ink, "identity");
s.addText([
  { text: "expected training return  =  ", options: { color: HEX.line } },
  { text: "− c × expected search time", options: { color: HEX.sun, bold: true } },
], ON({ x: M + 0.4, y: 1.8, w: W - 2 * M - 0.8, h: 1.7, fontSize: 30, fontFace: "Cambria", align: "center",
  valign: "middle" }));
const g1t = [
  ["Time cost", "a small penalty c every step the target is still unfound", HEX.coral],
  ["No time discount", "γ = 1, so a second lost late counts as much as one lost early", HEX.teal],
  ["Kept from G1", "expected detection, survival weighting, same budget", HEX.sun],
];
g1t.forEach(([h, b, col], i) => {
  const x = M + i * 4.1;
  dot(s, x, 4.05, 0.5, col, "marker");
  s.addText(h, ON({ x: x + 0.7, y: 4.0, w: 3.2, h: 0.6, fontSize: 20, bold: true, color: HEX.ink }));
  s.addText(b, ON({ x: x + 0.7, y: 4.6, w: 3.2, h: 1.2, fontSize: 16, color: HEX.grey, valign: "top" }));
});
s.addText("The ablation later shows the time cost is what gives the gain",
  ON({ x: M, y: 6.1, w: W - 2 * M, h: 0.45, fontSize: 16, italic: true, color: HEX.teal, align: "center" }));
s.addNotes(
  "G1 worked very well, which I'll show shortly, but its objective still differed slightly from our " +
  "score. Standard reinforcement learning discounts the future, so a second lost late in a mission counts " +
  "less than a second lost early. Our score does not care when the seconds are lost. G1-T, the " +
  "Time-Aligned Objective, fixes this with two small changes: a constant cost for every step the target " +
  "is still unfound, and no discounting. With those, the expected training return is exactly minus a " +
  "constant times the expected search time, the same quantity we evaluate. We have a unit test that " +
  "checks this identity. Everything else from G1 is kept. One honest caveat: we changed two things " +
  "together; the ablation later in the talk shows that the time cost is what gives the gain.");

// 8. Video typical
pres.addSection({ title: "Demo" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Demo" });
title(s, "Same mission, same start: our drones commit to the likely area");
s.addImage({ path: path.join(MEDIA, "search_side_by_side.gif"), x: 2.5, y: 1.45, w: 8.33, h: 4.5,
  objectName: "video typical mission", altText: "Animated side-by-side search: vanilla MAPPO vs G1-T" });
s.addText("Typical mission: the one whose time gap is the median of 40 validation missions (reliable radio).",
  ON({ x: M, y: 6.15, w: W - 2 * M, h: 0.4, fontSize: 14, color: HEX.grey, align: "center" }));
s.addText("Plays in Slide Show mode", ON({ x: M, y: 6.5, w: W - 2 * M, h: 0.35, fontSize: 12, italic: true,
  color: HEX.grey, align: "center" }));
s.addNotes(
  "Here are the trained networks in action. Left is vanilla MAPPO, right is our G1-T, on the same mission " +
  "with the same starting report. The shading is the belief map, the cross is the report, the star is " +
  "the real target, which the drones cannot see, and a circle appears whenever a drone scans. Notice how " +
  "our drones spread out in a line and sweep straight through the densest part of the belief, scanning " +
  "side by side without overlapping. Vanilla MAPPO's drones drift and scan more hesitantly. To avoid " +
  "cherry-picking, I did not choose this mission by eye: among 40 validation missions, I took the one " +
  "whose time difference equals the median difference. On those 40 missions the averages were about 21 " +
  "seconds for vanilla MAPPO and 14 for G1-T.");

// 9. Video far
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Demo" });
title(s, "When the report is far off, the gap grows: 13 s vs 19 s");
s.addImage({ path: path.join(MEDIA, "search_far_target.gif"), x: 2.5, y: 1.45, w: 8.33, h: 4.5,
  objectName: "video far target", altText: "Animated side-by-side search for a target far from the report" });
s.addText("Far-target mission (target ≥ 12 m from the report), chosen by the same median rule within that group.",
  ON({ x: M, y: 6.15, w: W - 2 * M, h: 0.4, fontSize: 14, color: HEX.grey, align: "center" }));
s.addText("Vanilla MAPPO network: 2 × 10⁶-step snapshot of the long training run", ON({ x: M, y: 6.5,
  w: W - 2 * M, h: 0.35, fontSize: 12, italic: true, color: HEX.grey, align: "center" }));
s.addNotes(
  "The harder case: the target is far from where it was reported, so the dark area of the belief is the " +
  "wrong place. Watch how the map changes as scans come back empty: the centre fades and the remaining " +
  "probability moves outward. Our drones clear the centre quickly and then fan out toward the remaining " +
  "mass; here they find the target at 13 seconds, versus 19 for vanilla MAPPO. This mission was again " +
  "picked by the median rule, within the far-target group. Across the full validation set, far and edge " +
  "targets are where learned policies beat the tuned scripted rules by the most, about four to five " +
  "seconds. Both clips use real trained networks; the only thing drawn for the viewer is the star.");

// 10. Results bar chart
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "With G1, learned search jumps from greedy level to the top");
const cats = ["G1-T Time-Aligned (ours)", "G1 Expected-Detection (ours)", "B3 CEM-tuned scripted (best)",
  "B2 Greedy (scripted)", "B7 MAPPO + COMA baseline", "B4 Vanilla MAPPO", "B5 IPPO",
  "B6 MAPPO + entropy shaping", "B1 Sweep (scripted)"];
const vals = [12.56, 13.05, 14.01, 21.72, 22.20, 22.37, 22.55, 23.10, 27.59];
const isOurs = [1, 1, 0, 0, 0, 0, 0, 0, 0], isScr = [0, 0, 1, 1, 0, 0, 0, 0, 1];
const ser = (mask) => vals.map((v, i) => (mask[i] ? v : 0));
const learned = vals.map((v, i) => (!isOurs[i] && !isScr[i] ? v : 0));
s.addChart(pres.charts.BAR, [
  { name: "Ours (learned)", labels: cats, values: ser(isOurs) },
  { name: "Scripted", labels: cats, values: ser(isScr) },
  { name: "Learned baselines", labels: cats, values: learned },
], {
  x: M, y: 1.5, w: 8.4, h: 5.3, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
  catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 30,
  chartColors: [HEX.coral, HEX.teal, "9AA8AB"],
  showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.0;;;", dataLabelColor: "FFFFFF",
  dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelFontBold: true,
  catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelColor: HEX.grey, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E3ECEB", size: 0.75 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.ink,
  showTitle: true, title: "Mean time to find (s), lower is better", titleFontSize: 14, titleColor: HEX.ink,
  titleFontFace: "+mn-lt", valAxisTitle: "seconds", showValAxisTitle: false,
});
card(s, 9.3, 1.75, 3.43, 4.8, HEX.mist, "callout");
s.addText("−9.3 s", ON({ x: 9.55, y: 1.95, w: 3.0, h: 1.0, fontSize: 48, bold: true, fontFace: "Cambria",
  color: HEX.coral }));
s.addText("G1 vs vanilla MAPPO, 95% CI [−10.5, −7.9], 4 of 4 seeds", ON({ x: 9.55, y: 2.95, w: 2.95,
  h: 0.9, fontSize: 15, color: HEX.ink }));
s.addText("0.96", ON({ x: 9.55, y: 4.0, w: 3.0, h: 0.9, fontSize: 44, bold: true, fontFace: "Cambria",
  color: HEX.teal }));
s.addText("targets found by G1, vs 0.75 for vanilla MAPPO", ON({ x: 9.55, y: 4.9, w: 2.95, h: 0.9,
  fontSize: 15, color: HEX.ink }));
s.addText("1000 missions × 5 radios, 4 seeds, 2×10⁶ steps", ON({ x: M, y: 6.75, w: 8.4, h: 0.25,
  fontSize: 10, color: HEX.grey }));
s.addNotes(
  "Now the main results, on 1000 validation missions, each played under all five radio conditions, with " +
  "four training seeds per learned method and the same two-million-step budget. Grey bars are the learned " +
  "baselines: vanilla MAPPO and its three standard variants all sit around 22 seconds, the same as the " +
  "greedy rule in teal. The best scripted method, with six parameters tuned offline by the cross-entropy " +
  "method, reaches 14 seconds. Our G1 reaches 13.05 seconds: 9.3 seconds faster than vanilla MAPPO, with " +
  "a 95 percent interval from minus 10.5 to minus 7.9, and all four seeds agreeing. It also finds the " +
  "target 96 percent of the time instead of 75. G1-T improves further to 12.56 seconds. We also checked " +
  "it is not just extra compute: a G1 snapshot with fewer simulated steps than vanilla MAPPO is still 8 " +
  "seconds better, and in a one-seed check vanilla MAPPO trained 2.5 times longer still stays about 7 seconds behind.");

// 11. Big stats
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "Each step forward holds on every training seed");
const stats = [
  ["−9.33 s", "G1 vs vanilla MAPPO", "standard task, 4/4 seeds", HEX.coral],
  ["−10.05 s", "G1 vs vanilla MAPPO", "hard task (smaller scans, noisier report), 4/4", HEX.coral],
  ["−0.48 s", "G1-T vs G1", "pre-registered claim, 4/4 seeds", HEX.teal],
  ["−1.45 s", "G1-T vs best tuned scripted", "exploratory, 4/4 seeds", HEX.teal],
];
stats.forEach(([n, h, b, col], i) => {
  const x = M + (i % 2) * 6.15, y = 1.65 + Math.floor(i / 2) * 2.55;
  card(s, x, y, 5.9, 2.25, i < 2 ? HEX.mist : "E8F3F1", "stat");
  s.addText(n, ON({ x: x + 0.35, y: y + 0.2, w: 2.9, h: 1.2, fontSize: 48, bold: true, fontFace: "Cambria",
    color: col, valign: "middle" }));
  s.addText(h, ON({ x: x + 3.25, y: y + 0.35, w: 2.5, h: 0.8, fontSize: 18, bold: true, color: HEX.ink,
    valign: "top" }));
  s.addText(b, ON({ x: x + 3.25, y: y + 1.2, w: 2.5, h: 0.8, fontSize: 14, color: HEX.grey, valign: "top" }));
});
s.addText("Claim rule: 95% interval on the improving side AND all seeds agree", ON({ x: M, y: 6.75,
  w: W - 2 * M, h: 0.3, fontSize: 12, italic: true, color: HEX.grey }));
s.addNotes(
  "Four numbers summarise the results, all as differences in seconds, negative meaning faster. G1 beats " +
  "vanilla MAPPO by 9.3 seconds on the standard task and by 10 seconds on a harder version with smaller " +
  "scans and a noisier report. G1-T beats G1 by about half a second; that was our pre-registered " +
  "hypothesis and it passed. And G1-T beats the best hand-tuned scripted policy by about 1.5 seconds. " +
  "I label that last one exploratory, because we did not pre-register that comparison, but it holds " +
  "against all three tuned scripted policies and for every seed. Throughout the project we only claim a " +
  "gain when the 95 percent two-level bootstrap interval is entirely on the improving side, and every " +
  "training seed agrees. Numbers that fail that rule are reported as inconclusive, not as wins.");

// 11b. Ablation
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "Ablation: the time cost, not removing the discount, gives G1-T's gain");
const abl = ["G1", "γ = 1 only", "time cost only", "G1-T (both)"];
const ablv = [13.05, 14.05, 12.51, 12.56];
s.addChart(pres.charts.BAR, [
  { name: "Parents", labels: abl, values: [13.05, 0, 0, 12.56] },
  { name: "Time cost only", labels: abl, values: [0, 0, 12.51, 0] },
  { name: "γ = 1 only", labels: abl, values: [0, 14.05, 0, 0] },
], {
  x: M, y: 1.5, w: 7.4, h: 5.1, barDir: "col", barGrouping: "stacked", barGapWidthPct: 60,
  valAxisMinVal: 10, valAxisMaxVal: 15, chartColors: ["9AA8AB", HEX.coral, HEX.pink],
  showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.00;;;", dataLabelColor: "FFFFFF",
  dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt", dataLabelFontBold: true,
  catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelColor: HEX.grey, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E3ECEB", size: 0.75 }, catGridLine: { style: "none" }, showLegend: false,
  showTitle: true, title: "Mean time to find (s), standard task, 4 seeds", titleFontSize: 14,
  titleColor: HEX.ink, titleFontFace: "+mn-lt",
});
const ablc = [
  ["−0.54 s", "time cost only vs G1", "[−0.94, −0.13], 4/4 seeds", HEX.coral],
  ["−0.06 s", "time cost only vs G1-T", "[−0.45, +0.34]: not detectably different", HEX.teal],
  ["+1.01 s", "γ = 1 only vs G1 (worse)", "[+0.54, +1.49], 0/4; still improving", HEX.pink],
];
ablc.forEach(([n, h, b, col], i) => {
  const y = 1.6 + i * 1.65;
  card(s, 8.3, y, 4.43, 1.45, HEX.mist, "ablation stat");
  s.addText(n, ON({ x: 8.5, y: y + 0.1, w: 1.9, h: 1.25, fontSize: 28, bold: true, fontFace: "Cambria",
    color: col, valign: "middle" }));
  s.addText(h, ON({ x: 10.4, y: y + 0.15, w: 2.25, h: 0.6, fontSize: 14, bold: true, color: HEX.ink }));
  s.addText(b, ON({ x: 10.4, y: y + 0.75, w: 2.25, h: 0.6, fontSize: 12, color: HEX.grey, valign: "top" }));
});
s.addText("Pre-registered ablation (EXP-010), 2 × 10⁶ steps; “not detectably different” is not equivalence",
  ON({ x: M, y: 6.7, w: W - 2 * M, h: 0.3, fontSize: 11, italic: true, color: HEX.grey }));
s.addNotes(
  "G1-T changed two things at once, so we ran a pre-registered ablation with four seeds per arm. Keeping " +
  "G1's discount and only adding the time cost gives 12.51 seconds: 0.54 seconds faster than G1, all four " +
  "seeds agree, and it is not detectably different from full G1-T. Removing the discount alone, with G1's " +
  "reward, is actually worse: 14.05 seconds, one second slower than G1, although that arm was still " +
  "improving when training stopped. So at this budget the gain comes from the time cost. Our reading, not " +
  "yet tested: G1's discount was what made the drones hurry; the time cost takes over that job, so " +
  "dropping the discount is harmless with the time cost and harmful without it. Careful wording: not " +
  "detectably different is not the same as equal; the interval is about as wide as the gain itself.");

// 11c. Hard task
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "Hard task: G1-T is not better than G1, so G1 stays the reference");
const hh = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.ink }, fontSize: 15 } });
const hc = (t, o) => ({ text: t, options: Object.assign({ fontSize: 14, color: HEX.ink }, o || {}) });
s.addTable([
  [hh("Hard task"), hh("G1"), hh("G1-T"), hh("G1-T − G1 [95%]")],
  [hc("Mean time to find (s)"), hc("26.33"), hc("26.71"), hc("+0.38 [−0.43, +1.21], 1/4", { bold: true })],
  [hc("Detection rate"), hc("0.730"), hc("0.689"), hc("−0.040 [−0.060, −0.022]")],
  [hc("Targets ≥ 12 m from report (38%)"), hc("35.78"), hc("37.03"), hc("+1.25 [+0.49, +2.00] *")],
  [hc("Final policy entropy (lower = more settled)"), hc("0.56–0.62"), hc("0.75–0.80"), hc("neither converged")],
], { x: M, y: 1.6, w: 8.2, colW: [3.5, 1.2, 1.2, 2.3], rowH: 0.62, border: { type: "solid", color: "DCE6E4", pt: 0.75 },
  fill: { color: HEX.white }, fontFace: "Calibri", valign: "middle", margin: [0.05, 0.12, 0.05, 0.12] });
card(s, 9.1, 1.6, 3.63, 3.1, HEX.mist, "verdict");
s.addText([
  { text: "Verdict", options: { bold: true, color: HEX.deep, fontSize: 20, breakLine: true } },
  { text: "Inconclusive by the pre-registered rule. G1-T loses on far targets, which are 38% of hard missions.",
    options: { color: HEX.ink, fontSize: 15 } },
], ON({ x: 9.35, y: 1.75, w: 3.2, h: 2.8, valign: "top" }));
s.addText("* post hoc, mission-level, ignores seed variance. G1 vs best CEM-tuned scripted on this task: a tie (26.33 vs 26.43 s).",
  ON({ x: M, y: 5.0, w: W - 2 * M, h: 0.6, fontSize: 12, italic: true, color: HEX.grey }));
s.addNotes(
  "We also asked whether G1-T carries over to the hard task, with smaller scans and a noisier report. It " +
  "does not show a gain: 26.71 seconds against G1's 26.33, a difference of plus 0.38 with an interval from " +
  "minus 0.43 to plus 1.21 and only one seed favouring G1-T, so inconclusive by our rule. It also finds " +
  "fewer targets. Looking post hoc, the loss is on far targets, which are 38 percent of hard missions; the " +
  "same weakness showed only as a hint on the standard task. Neither method had finished learning, and " +
  "G1-T less so. A plausible explanation is that with a constant time cost the detection probability only " +
  "reaches the learner through the discount, which is a weak signal when detections are rare. So G1 stays " +
  "our reference on the hard task, and longer training is owed.");

// 12. Why it works
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "Removing luck cuts training noise ~100× and speeds learning");
s.addText("100–200×", ON({ x: M, y: 1.65, w: 4.2, h: 1.2, fontSize: 54, bold: true, fontFace: "Cambria",
  color: HEX.coral }));
s.addText("lower variance of the training return, same average (measured, exploratory)",
  ON({ x: M, y: 2.85, w: 4.0, h: 0.9, fontSize: 16, color: HEX.ink }));
s.addText("≈3×", ON({ x: M, y: 4.0, w: 4.2, h: 1.1, fontSize: 54, bold: true, fontFace: "Cambria",
  color: HEX.teal }));
s.addText("fewer steps to reach vanilla MAPPO's final level (0.5–0.6 M vs 1.4–1.9 M)",
  ON({ x: M, y: 5.1, w: 4.0, h: 0.9, fontSize: 16, color: HEX.ink }));
s.addChart(pres.charts.LINE, [
  { name: "Vanilla MAPPO", labels: curves.x, values: curves["Vanilla MAPPO (B4)"] },
  { name: "G1", labels: curves.x, values: curves["G1"] },
  { name: "G1-T", labels: curves.x, values: curves["G1-T"] },
], {
  x: 5.0, y: 1.5, w: 7.73, h: 5.2, chartColors: ["9AA8AB", HEX.teal, HEX.coral], lineSize: 3,
  lineDataSymbol: "none", valAxisMinVal: 10, valAxisMaxVal: 40,
  catAxisLabelColor: HEX.grey, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelColor: HEX.grey, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E3ECEB", size: 0.75 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "t", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.ink,
  showTitle: true, title: "Training: time to find (s) vs million simulated steps, seed 0", titleFontSize: 14,
  titleColor: HEX.ink, titleFontFace: "+mn-lt", catAxisLabelFrequency: 2,
});
s.addNotes(
  "Why does such a small change matter so much? We measured it directly. Holding the trained policy " +
  "fixed and replaying the same missions, the training return under the lucky reward varies 100 to 200 " +
  "times more than under the expected-detection reward, while the averages agree. That is the noise the " +
  "learner no longer has to average away. This is a variance-of-return measurement; the full gradient " +
  "variance study is still on our list. The chart shows the consequence during training, for seed zero: " +
  "time to find against simulated steps. Grey is vanilla MAPPO, slowly creeping to about 23 seconds. Teal " +
  "G1 and coral G1-T drop below that level after only about half a million simulated steps, roughly three " +
  "times sooner, reach about 15 seconds by two million, and finish training near 13.");

// 13. Robustness table
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "The gains survive harder tasks and a wrong world model");
const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.ink }, fontSize: 15 } });
const cell = (t, o) => ({ text: t, options: Object.assign({ fontSize: 14, color: HEX.ink }, o || {}) });
const good = { color: HEX.deep, bold: true };
s.addTable([
  [hdr("Stress test"), hdr("What changes"), hdr("Result"), hdr("Verdict")],
  [cell("Hard task"), cell("Scan radius 2.4 m, report noise 9 m"), cell("G1 26.3 s vs vanilla 36.4 s"),
    cell("−10.05 s, 4/4", good)],
  [cell("Wrong detection rate"), cell("True 60%, model assumes 75%"), cell("G1 15.2 s vs scripted 15.6 s"),
    cell("not worse", good)],
  [cell("Wrong scan radius"), cell("True 3.0 m, model assumes 3.4 m"), cell("G1 15.9 s vs scripted 16.4 s"),
    cell("not worse", good)],
  [cell("Noisier report"), cell("True 9 m, model assumes 6.8 m"), cell("G1 17.9 s vs scripted 18.5 s"),
    cell("not worse", good)],
  [cell("Faster drift"), cell("Target drifts 2× faster"), cell("G1 13.2 s vs scripted 14.2 s"),
    cell("better: −0.96 s", good)],
  [cell("Radio off"), cell("No messages at all"), cell("barely matters on these tasks"),
    cell("honest null", { color: HEX.grey, bold: true })],
], { x: M, y: 1.6, w: W - 2 * M, colW: [2.4, 3.9, 3.6, 2.233], rowH: 0.62, border: { type: "solid",
  color: "DCE6E4", pt: 0.75 }, fill: { color: HEX.white }, fontFace: "Calibri", valign: "middle",
  margin: [0.05, 0.12, 0.05, 0.12] });
s.addText("“Not worse” = non-inferior: the upper 95% bound is within +1 s of the best tuned scripted policy",
  ON({ x: M, y: 6.6, w: W - 2 * M, h: 0.3, fontSize: 12, italic: true, color: HEX.grey }));
s.addNotes(
  "We stress-tested the result. On a harder task with smaller scans and a noisier report, the G1 gain is " +
  "just as large, 10 seconds. Then we made the world differ from the model the drones believe in: the " +
  "true detection rate, the scan radius, the report noise or the drift is changed, but nobody is told. " +
  "A learned policy could have over-fitted to the model; instead G1 is never worse than the best tuned " +
  "scripted policy, and when the target drifts twice as fast it is clearly better. One honest null: on " +
  "these tasks switching the radio off barely matters, because every drone gets the same report and the " +
  "belief already does most of the work. So we built a variant with private reports where communication " +
  "does matter, worth about 1.3 to 1.6 seconds, as the test bed for the communication part of the project.");

// 14. What did not work
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "Fancier credit tricks did not help; removing reward noise did");
card(s, M, 1.65, 5.8, 3.6, HEX.mist, "no gain");
card(s, 6.93, 1.65, 5.8, 3.6, "FFF1EA", "worked");
s.addText("Lesson: fix the signal before adding structure to credit assignment", ON({ x: M, y: 5.75,
  w: W - 2 * M, h: 0.6, fontSize: 20, bold: true, fontFace: "Cambria", color: HEX.deep, align: "center" }));
s.addText("No detectable gain", ON({ x: M + 0.35, y: 1.85, w: 5.1, h: 0.5, fontSize: 22, bold: true, color: HEX.grey }));
s.addText("Clear gain, every seed", ON({ x: 7.28, y: 1.85, w: 5.1, h: 0.5, fontSize: 22, bold: true, color: HEX.coral }));
bullets(s, [
  "IPPO: each drone's own critic",
  "Entropy shaping: reward shrinking uncertainty",
  "COMA: counterfactual per-drone baseline",
  "G2 Per-Drone Credit on top of G1: inconclusive",
  "No time discount alone (γ = 1): 1 s worse",
], { x: M + 0.35, y: 2.55, w: 5.2, h: 2.7, fontSize: 16, color: HEX.ink });
bullets(s, [
  "G1: reward the expected detection",
  "G1-T: align training with search time",
  "Ablation: the time cost alone carries G1-T's gain",
  "Both remove noise, not add structure",
], { x: 7.28, y: 2.55, w: 5.2, h: 2.7, fontSize: 16, color: HEX.ink });
s.addNotes(
  "It is just as important to say what did not work. Three well-known fixes for multi-agent credit " +
  "assignment, independent critics, entropy-based reward shaping and a COMA-style counterfactual " +
  "baseline, made no detectable difference over vanilla MAPPO. Our own second increment, G2 Per-Drone " +
  "Credit, which gives each drone its own marginal contribution on top of G1, was inconclusive: no " +
  "detectable gain, so we did not stack it. The pattern is clear. Adding more structure to credit " +
  "assignment did not help, while removing luck from the reward helped enormously. We think G1 already " +
  "discourages redundant scans, because a duplicate scan adds almost nothing to the detection " +
  "probability, so there is little left for per-drone credit to fix on this task. The ablation adds one " +
  "more negative: removing the discount alone made things a second worse.");

// 15. Process
pres.addSection({ title: "Wrap-up" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Wrap-up" });
title(s, "Every claim passed a pre-registered, independently checked gate");
const proc = [
  ["Pre-register", "hypothesis, metric, claim rule"],
  ["Build behind a flag", "flag off = bit-identical to the parent"],
  ["Test", "324 tests, golden fingerprints, mutants"],
  ["Train on cloud GPUs", "4 seeds, fixed budget, Modal"],
  ["Independent QA", "separate reviewer, PASS or FAIL"],
];
s.addShape(pres.shapes.LINE, { x: M + 0.35, y: 2.65, w: W - 2 * M - 0.7, h: 0, line: { color: HEX.line, width: 3 },
  objectName: "timeline" });
proc.forEach(([h, b], i) => {
  const x = M + i * 2.45;
  dot(s, x + 0.12, 2.35, 0.6, i === 4 ? HEX.coral : HEX.teal, "step");
  s.addText(String(i + 1), ON({ x: x + 0.12, y: 2.35, w: 0.6, h: 0.6, fontSize: 18, bold: true,
    color: HEX.white, align: "center", valign: "middle" }));
  s.addText(h, ON({ x, y: 3.25, w: 2.3, h: 0.7, fontSize: 18, bold: true, color: HEX.ink, valign: "top" }));
  s.addText(b, ON({ x, y: 3.95, w: 2.2, h: 1.0, fontSize: 15, color: HEX.grey, valign: "top" }));
});
card(s, M, 5.3, W - 2 * M, 1.2, HEX.mist, "test split");
s.addText("All numbers so far are on validation missions; the held-out test split is used once, at the end.",
  ON({ x: M + 0.35, y: 5.4, w: W - 2 * M - 0.7, h: 1.0, fontSize: 17, color: HEX.deep, valign: "middle" }));
s.addNotes(
  "A word on how we kept ourselves honest. Before each experiment we wrote down the hypothesis, the " +
  "metric and the rule for claiming a gain. Every change is behind a configuration flag, and a test proves " +
  "that with the flag off the code reproduces the previous method bit for bit, using stored fingerprints. " +
  "The suite has 324 tests, including deliberately broken versions of the code that the tests must catch. " +
  "Training ran on cloud GPUs with four seeds and a fixed budget. Then a separate reviewer agent checked " +
  "each step and could fail it; several steps did fail first and were fixed. Finally, every number here is " +
  "on the validation missions. The test missions have never been touched and will be used exactly once.");

// 16. Takeaways
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Wrap-up" });
s.addText("Reward what you expect, not what you get", { placeholder: "title" });
s.addText("Removing luck from the reward turned MAPPO from greedy-level into the best searcher we tested",
  { placeholder: "body" });
const next = [
  ["Next", "Longer hard-task training for G1 and G1-T"],
  ["Next", "Communication credit on the private-reports variant"],
  ["Then", "One final run on the untouched test missions"],
];
next.forEach(([h, b], i) => {
  const y = 1.7 + i * 1.35;
  dot(s, 9.3, y + 0.05, 0.45, [HEX.coral, HEX.sun, HEX.pink][i], "marker");
  s.addText(h, ON({ x: 9.95, y, w: 2.8, h: 0.4, fontSize: 14, bold: true, color: HEX.sun }));
  s.addText(b, ON({ x: 9.95, y: y + 0.38, w: 2.85, h: 0.85, fontSize: 15, color: HEX.white, valign: "top" }));
});
s.addNotes(
  "To wrap up. The one idea to take away: in sparse cooperative tasks, reward what you expect to achieve, " +
  "not the lucky outcome. Replacing a coin-flip detection reward with its exact expected value, and then " +
  "aligning the training objective with the real metric, turned standard MAPPO from greedy-level into the " +
  "best searcher we tested, beating hand-tuned scripted search, on every seed, on a harder task and under " +
  "a wrong world model, while fancier credit-assignment tricks did nothing. The ablation shows the time " +
  "cost is what drives G1-T, and G1-T is not shown to help on the hard task. Next: longer hard-task " +
  "training, communication credit on the private-reports variant, and finally the untouched test missions. Thank you, I'm happy to take questions.");

// ---------- write, theme, transitions ----------
(async () => {
  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.APPLY_THEME);
  await applyTheme(OUT, THEME);
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  const slides = Object.keys(zip.files).filter((f) => /^ppt\/slides\/slide\d+\.xml$/.test(f));
  for (const f of slides) {
    let x = await zip.file(f).async("string");
    if (!x.includes("<p:transition")) {
      x = x.replace("</p:clrMapOvr>", '</p:clrMapOvr><p:transition spd="med"><p:fade/></p:transition>');
      zip.file(f, x);
    }
  }
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT, slides.length, "slides");
})();
