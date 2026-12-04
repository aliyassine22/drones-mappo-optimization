"""One-off: splice the supervisor-level slides into build_deck.cjs (kept for the record)."""
from pathlib import Path

P = Path(__file__).with_name("build_deck.cjs")
s = P.read_text(encoding="utf-8")

AGENDA = r'''// 1b. Agenda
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

'''

METHOD = r'''// 4a. Problem as a Dec-POMDP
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
card(s, M, 1.65, 5.6, 4.3, HEX.mist, "actor");
card(s, 7.13, 1.65, 5.6, 4.3, HEX.deep, "critic");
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
  ON({ x: M, y: 6.2, w: W - 2 * M, h: 0.45, fontSize: 16, italic: true, color: HEX.teal, align: "center" }));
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
card(s, M, 1.65, 7.3, 4.75, HEX.ink, "equations");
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

'''

BASELINES = r'''// 4e. Baselines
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

'''

G1EQ = r'''// 6b. G1 equations
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Method" });
title(s, "G1 in equations: same objective, with the coin flip integrated out");
card(s, M, 1.65, 7.4, 4.7, HEX.ink, "g1 equations");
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
  ON({ x: M, y: 6.5, w: W - 2 * M, h: 0.35, fontSize: 13, italic: true, color: HEX.grey }));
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

'''

RESULTS = r'''// 11b. Ablation
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
title(s, "Ablation: the time cost, not removing the discount, gives G1-T's gain");
const abl = ["G1 (γ 0.995, reward q − c)", "γ = 1 only", "time cost only", "G1-T (both)"];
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
title(s, "On the hard task G1-T is not better than G1, so G1 stays the reference");
const hh = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.ink }, fontSize: 15 } });
const hc = (t, o) => ({ text: t, options: Object.assign({ fontSize: 14, color: HEX.ink }, o || {}) });
s.addTable([
  [hh("Hard task (scan 2.4 m, report noise 9 m)"), hh("G1"), hh("G1-T"), hh("G1-T − G1 [95%]")],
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

'''

# --- splice ------------------------------------------------------------------------------
def sub(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, 1)

sub("// 2. Problem\n", AGENDA + "// 2. Problem\n")
sub('// 4. MAPPO loop\npres.addSection({ title: "Method" });\n', METHOD + "// 4d. MAPPO loop\n")
sub("// 5. The luck problem\n", BASELINES + "// 5. The luck problem\n")
sub("// 7. G1-T\n", G1EQ + "// 7. G1-T\n")
sub("// 12. Why it works\n", RESULTS + "// 12. Why it works\n")
sub('s.addText("G1 still discounted the future, which quietly undervalues slow, far searches",',
    's.addText("The ablation later shows the time cost is what gives the gain",')
sub('"together, so we cannot yet say which one matters more; that ablation is planned.");',
    '"together; the ablation later in the talk shows that the time cost is what gives the gain.");')
sub('  "G2 Per-Drone Credit on top of G1: inconclusive",\n], { x: M + 0.35, y: 2.6, w: 5.2, h: 2.5, fontSize: 18,',
    '  "G2 Per-Drone Credit on top of G1: inconclusive",\n  "No time discount alone (γ = 1): 1 s worse",\n], { x: M + 0.35, y: 2.55, w: 5.2, h: 2.7, fontSize: 16,')
sub('  "Both remove noise, not add structure",\n], { x: 7.28, y: 2.6, w: 5.2, h: 2.5, fontSize: 18,',
    '  "Ablation: the time cost alone carries G1-T\'s gain",\n  "Both remove noise, not add structure",\n], { x: 7.28, y: 2.55, w: 5.2, h: 2.7, fontSize: 16,')
sub('"probability, so there is little left for per-drone credit to fix on this task.");',
    '"probability, so there is little left for per-drone credit to fix on this task. The ablation adds one " +\n  "more negative: removing the discount alone made things a second worse.");')
sub('["Test", "309 tests, golden fingerprints, mutants"]', '["Test", "324 tests, golden fingerprints, mutants"]')
sub('"The suite has 309 tests,', '"The suite has 324 tests,')
sub('["Next", "G1-T on the hard task, and which of its two changes matters"]',
    '["Next", "Longer hard-task training for G1 and G1-T"]')
sub('"a wrong world model, while fancier credit-assignment tricks did nothing. Next, we will test G1-T on the " +\n  "hard task and separate its two ingredients, then study communication credit on the private-reports " +\n  "variant, and finally run the untouched test missions once.',
    '"a wrong world model, while fancier credit-assignment tricks did nothing. The ablation shows the time " +\n  "cost is what drives G1-T, and G1-T is not shown to help on the hard task. Next: longer hard-task " +\n  "training, communication credit on the private-reports variant, and finally the untouched test missions.')
sub("(16 slides, speaker notes", "(24 slides, speaker notes")
P.write_text(s, encoding="utf-8")
print("spliced")
