"""One-off: splice the supervisor-level slides into deck_template.html, in the same order as the .pptx."""
from pathlib import Path

P = Path(__file__).with_name("deck_template.html")
s = P.read_text(encoding="utf-8")

AGENDA = '''<!-- 1b agenda -->
<section class="slide">
  <h1>Roadmap: from the search problem to what learning adds</h1>
  <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:1.6cqw;margin-top:3cqw;position:relative">
    <div style="position:absolute;left:2cqw;right:2cqw;top:1.9cqw;height:.3cqw;background:var(--line)"></div>
    <div class="r" style="position:relative"><div class="dot" style="width:3.8cqw;height:3.8cqw;background:var(--coral);display:grid;place-items:center;font-weight:700;font-size:1.6cqw">1</div><p style="margin-top:1cqw"><b>Problem</b></p><p class="muted small">multi-drone search with a lossy radio</p></div>
    <div class="r" style="position:relative"><div class="dot" style="width:3.8cqw;height:3.8cqw;background:var(--teal);display:grid;place-items:center;font-weight:700;font-size:1.6cqw">2</div><p style="margin-top:1cqw"><b>MAPPO</b></p><p class="muted small">how the standard multi-agent learner works</p></div>
    <div class="r" style="position:relative"><div class="dot" style="width:3.8cqw;height:3.8cqw;background:var(--sun);display:grid;place-items:center;font-weight:700;font-size:1.6cqw">3</div><p style="margin-top:1cqw"><b>Our method</b></p><p class="muted small">G1 expected-detection reward, G1-T time cost</p></div>
    <div class="r" style="position:relative"><div class="dot" style="width:3.8cqw;height:3.8cqw;background:var(--pink);display:grid;place-items:center;font-weight:700;font-size:1.6cqw">4</div><p style="margin-top:1cqw"><b>Results</b></p><p class="muted small">demo, main table, ablation, stress tests</p></div>
    <div class="r" style="position:relative"><div class="dot" style="width:3.8cqw;height:3.8cqw;background:var(--teal);display:grid;place-items:center;font-weight:700;font-size:1.6cqw">5</div><p style="margin-top:1cqw"><b>Next steps</b></p><p class="muted small">what is owed before submission</p></div>
  </div>
  <div class="card r" style="margin-top:4cqw"><p style="color:var(--deep);font-weight:700">One idea throughout: reward the drones for what they expect to find, not for the lucky hit</p></div>
</section>

'''

METHOD = '''<!-- 4a pomdp -->
<section class="slide">
  <h1>We cast search as a cooperative game with partial views</h1>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:1.4cqw">
    <div class="card r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--coral)"></div><div><p><b>Agents</b></p><p class="muted small">3 drones, one shared policy network</p></div></div>
    <div class="card r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--sun)"></div><div><p><b>Observation</b></p><p class="muted small">own belief map (14 × 14), own position, scan recency, time, drone ID</p></div></div>
    <div class="card r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--pink)"></div><div><p><b>Actions</b></p><p class="muted small">fly in 8 directions or scan (9 choices, every 0.5 s)</p></div></div>
    <div class="card r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--teal)"></div><div><p><b>Team reward</b></p><p class="muted small">+1 on detection, −0.001 per step, −1 on a crash</p></div></div>
    <div class="card r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--coral)"></div><div><p><b>Episode</b></p><p class="muted small">ends on detection, crash or 100 steps (50 s)</p></div></div>
    <div class="card r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--sun)"></div><div><p><b>Goal</b></p><p class="muted small">maximise expected return = find the target fast</p></div></div>
  </div>
  <p class="it r" style="text-align:center;color:var(--teal);margin-top:1.6cqw">Formally a Dec-POMDP: each drone sees only its own belief; the team shares one reward</p>
</section>

<!-- 4b mappo -->
<section class="slide">
  <h1>MAPPO: a shared actor acts locally, a central critic judges globally</h1>
  <div class="row" style="flex:none">
    <div class="card col r"><p style="font-size:1.8cqw"><b>Actor π<sub>θ</sub> (used in flight)</b></p>
      <ul><li>Input: one drone's own view only</li><li>Shared weights for all 3 drones</li><li>3 conv layers (32 ch) → 128 → 9 action probabilities</li><li>About 0.8 M parameters</li></ul></div>
    <div class="card deep col r"><p style="font-size:1.8cqw"><b>Critic V<sub>φ</sub> (training only)</b></p>
      <ul><li>Input: team belief, all 3 drone beliefs, all positions, time</li><li>Never sees the true target</li><li>Predicts the expected return V(s)</li><li>Used to compute advantages, then discarded</li></ul></div>
  </div>
  <p class="it r" style="text-align:center;color:var(--teal);margin-top:2cqw">Centralised training, decentralised execution (CTDE): extra information only during learning</p>
</section>

<!-- 4c ppo -->
<section class="slide">
  <h1>PPO improves the policy in small, clipped steps</h1>
  <div class="row" style="flex:none">
    <div class="card col r" style="background:var(--ink);color:#fff;flex:1.6;font-family:var(--serif)">
      <p style="color:var(--sun)"><b>Advantage (GAE)</b></p>
      <p>δ<sub>t</sub> = r<sub>t</sub> + γ V(s<sub>t+1</sub>) − V(s<sub>t</sub>)</p>
      <p>Â<sub>t</sub> = δ<sub>t</sub> + γλ Â<sub>t+1</sub></p>
      <p style="color:var(--sun);margin-top:1cqw"><b>Clipped policy loss</b></p>
      <p>ρ = π<sub>θ</sub>(a|o) / π<sub>old</sub>(a|o)</p>
      <p>L = −E[ min(ρÂ, clip(ρ, 1−ε, 1+ε) Â) ] + c<sub>v</sub>(V − R̂)² − c<sub>e</sub>·entropy</p>
    </div>
    <div class="col r">
      <table><thead><tr><th colspan="2">Setting (all learned methods)</th></tr></thead>
      <tbody><tr><td>γ discount</td><td><b>0.995</b></td></tr><tr><td>λ (GAE)</td><td><b>0.95</b></td></tr><tr><td>ε clip</td><td><b>0.2</b></td></tr><tr><td>epochs × minibatches</td><td><b>5 × 4</b></td></tr><tr><td>learning rate</td><td><b>1e-3</b></td></tr><tr><td>entropy c<sub>e</sub></td><td><b>0.01 → 0.001</b></td></tr><tr><td>missions per rollout</td><td><b>256</b></td></tr><tr><td>budget</td><td><b>2 × 10⁶ steps</b></td></tr></tbody></table>
      <p class="it muted small">One setting tuned once for vanilla MAPPO and reused unchanged for every method</p>
    </div>
  </div>
</section>

'''

BASELINES = '''<!-- 4e baselines -->
<section class="slide">
  <h1>Seven baselines: three scripted families and four learned variants</h1>
  <table>
    <thead><tr><th>Code</th><th>Name</th><th>Type</th><th>Idea</th></tr></thead>
    <tbody>
      <tr><td>B1</td><td>Sweep</td><td class="g">scripted</td><td>each drone sweeps its own sector</td></tr>
      <tr><td>B2 / B2r</td><td>Greedy / Radio-aware Greedy</td><td class="g">scripted</td><td>fly to the most likely unsearched cell</td></tr>
      <tr><td>B3</td><td>CEM-tuned scripted (3 variants)</td><td class="g">scripted, tuned</td><td>6 rule parameters tuned offline by the cross-entropy method</td></tr>
      <tr><td>B4</td><td>Vanilla MAPPO</td><td class="muted"><b>learned</b></td><td>shared actor, central critic, +1 on detection</td></tr>
      <tr><td>B5</td><td>IPPO</td><td class="muted"><b>learned</b></td><td>each drone's critic sees only its own view</td></tr>
      <tr><td>B6</td><td>MAPPO + Entropy Shaping</td><td class="muted"><b>learned</b></td><td>bonus for shrinking belief uncertainty</td></tr>
      <tr><td>B7</td><td>MAPPO + COMA baseline</td><td class="muted"><b>learned</b></td><td>counterfactual per-drone baseline</td></tr>
    </tbody>
  </table>
  <p class="it muted small" style="margin-top:1.2cqw">Same belief, same 1000 validation missions × 5 radio conditions; learned methods: 4 seeds, 2 × 10⁶ steps</p>
</section>

'''

G1EQ = '''<!-- 6b g1 equations -->
<section class="slide">
  <h1>G1 in equations: same objective, with the coin flip integrated out</h1>
  <div class="row" style="flex:none">
    <div class="card col r" style="background:var(--ink);color:#fff;flex:1.7;font-family:var(--serif)">
      <p style="color:var(--sun)"><b>Detection probability of step t (exact, from the particles)</b></p>
      <p>q<sub>t</sub> = Σ<sub>p</sub> w<sub>p</sub> [ 1 − Π<sub>i</sub> (1 − P<sub>d</sub> · 1[‖x<sub>p</sub> − z<sub>i</sub>‖ ≤ R]) ]</p>
      <p style="color:var(--sun);margin-top:1cqw"><b>Reward, discount and survival</b></p>
      <p>r̃<sub>t</sub> = q<sub>t</sub> − c &nbsp;&nbsp; γ̃<sub>t</sub> = γ (1 − q<sub>t</sub>) &nbsp;&nbsp; s<sub>t</sub> = Π<sub>k&lt;t</sub> (1 − q<sub>k</sub>)</p>
      <p style="color:var(--sun);margin-top:1cqw"><b>Identity (under the belief)</b></p>
      <p>E[ Σ γ<sup>t</sup> r<sub>t</sub> ] = E[ Σ γ<sup>t</sup> s<sub>t</sub> r̃<sub>t</sub> ]</p>
    </div>
    <div class="col" style="gap:2cqw;justify-content:center">
      <div class="r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--coral)"></div><div><p><b>No early stop</b></p><p class="muted small">training missions continue after a lucky hit; s<sub>t</sub> carries the stopping</p></div></div>
      <div class="r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--teal)"></div><div><p><b>Survival weights</b></p><p class="muted small">PPO losses weighted by s<sub>t</sub>, as under real termination</p></div></div>
      <div class="r" style="display:flex;gap:1.2cqw"><div class="dot" style="background:var(--sun)"></div><div><p><b>Training only</b></p><p class="muted small">evaluation still counts real detections and real episode ends</p></div></div>
    </div>
  </div>
  <p class="it muted small" style="margin-top:1.4cqw">Prior: Manjanna et al. 2018 (one searcher); ours is the exact multi-drone version inside MAPPO</p>
</section>

'''

RESULTS = '''<!-- 11b ablation -->
<section class="slide">
  <h1>Ablation: the time cost, not removing the discount, gives G1-T's gain</h1>
  <div class="row">
    <div class="col" style="flex:1.5">
      <p class="small muted">Mean time to find (s), standard task, 4 seeds (axis from 10 s)</p>
      <div class="vbars" style="display:flex;gap:3cqw;align-items:flex-end;height:24cqw;border-bottom:.15cqw solid var(--ink);padding:0 2cqw">
        <div style="flex:1;text-align:center"><div class="vfill" data-h="15.25" style="background:#9AA8AB"><b>13.05</b></div><p class="small">G1</p></div>
        <div style="flex:1;text-align:center"><div class="vfill" data-h="20.25" style="background:var(--pink)"><b>14.05</b></div><p class="small">γ = 1 only</p></div>
        <div style="flex:1;text-align:center"><div class="vfill" data-h="12.55" style="background:var(--coral)"><b>12.51</b></div><p class="small">time cost only</p></div>
        <div style="flex:1;text-align:center"><div class="vfill" data-h="12.8" style="background:#9AA8AB"><b>12.56</b></div><p class="small">G1-T (both)</p></div>
      </div>
    </div>
    <div class="col" style="gap:1.2cqw;justify-content:center">
      <div class="card r" style="display:flex;gap:1.4cqw;align-items:center"><p class="big" style="font-size:2.6cqw;color:var(--coral);min-width:9cqw"><span class="count" data-to="-0.54" data-dec="2">0</span> s</p><div><p class="small"><b>time cost only vs G1</b></p><p class="muted small">[−0.94, −0.13], 4/4 seeds</p></div></div>
      <div class="card r" style="display:flex;gap:1.4cqw;align-items:center"><p class="big" style="font-size:2.6cqw;color:var(--teal);min-width:9cqw"><span class="count" data-to="-0.06" data-dec="2">0</span> s</p><div><p class="small"><b>time cost only vs G1-T</b></p><p class="muted small">[−0.45, +0.34]: not detectably different</p></div></div>
      <div class="card r" style="display:flex;gap:1.4cqw;align-items:center"><p class="big" style="font-size:2.6cqw;color:var(--pink);min-width:9cqw">+<span class="count" data-to="1.01" data-dec="2">0</span> s</p><div><p class="small"><b>γ = 1 only vs G1 (worse)</b></p><p class="muted small">[+0.54, +1.49], 0/4; still improving</p></div></div>
    </div>
  </div>
  <p class="it muted small" style="margin-top:.8cqw">Pre-registered ablation (EXP-010), 2 × 10⁶ steps; “not detectably different” is not equivalence</p>
</section>

<!-- 11c hard task -->
<section class="slide">
  <h1>Hard task: G1-T is not better than G1, so G1 stays the reference</h1>
  <div class="row" style="flex:none">
    <div class="col" style="flex:2.3">
      <table>
        <thead><tr><th>Hard task</th><th>G1</th><th>G1-T</th><th>G1-T − G1 [95%]</th></tr></thead>
        <tbody>
          <tr><td>Mean time to find (s)</td><td>26.33</td><td>26.71</td><td><b>+0.38 [−0.43, +1.21], 1/4</b></td></tr>
          <tr><td>Detection rate</td><td>0.730</td><td>0.689</td><td>−0.040 [−0.060, −0.022]</td></tr>
          <tr><td>Targets ≥ 12 m from report (38%)</td><td>35.78</td><td>37.03</td><td>+1.25 [+0.49, +2.00] *</td></tr>
          <tr><td>Final policy entropy (lower = more settled)</td><td>0.56–0.62</td><td>0.75–0.80</td><td>neither converged</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card col r"><p style="font-size:1.8cqw;color:var(--deep)"><b>Verdict</b></p><p>Inconclusive by the pre-registered rule. G1-T loses on far targets, which are 38% of hard missions.</p></div>
  </div>
  <p class="it muted small" style="margin-top:1.4cqw">* post hoc, mission-level, ignores seed variance. G1 vs best CEM-tuned scripted on this task: a tie (26.33 vs 26.43 s).</p>
</section>

'''


def sub(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, 1)


sub("<!-- 2 -->\n", AGENDA + "<!-- 2 -->\n")
sub("<!-- 4 -->\n", METHOD + "<!-- 4 -->\n")
sub("<!-- 5 -->\n", BASELINES + "<!-- 5 -->\n")
sub("<!-- 7 -->\n", G1EQ + "<!-- 7 -->\n")
sub("<!-- 12 -->\n", RESULTS + "<!-- 12 -->\n")
sub("G1 still discounted the future, which quietly undervalues slow, far searches",
    "The ablation later shows the time cost is what gives the gain")
sub("<li>G2 Per-Drone Credit on top of G1: inconclusive</li></ul>",
    "<li>G2 Per-Drone Credit on top of G1: inconclusive</li><li>No time discount alone (γ = 1): 1 s worse</li></ul>")
sub("<li>G1-T: align training with search time</li><li>Both remove noise, not add structure</li>",
    "<li>G1-T: align training with search time</li><li>Ablation: the time cost alone carries G1-T's gain</li><li>Both remove noise, not add structure</li>")
sub("309 tests, golden fingerprints, mutants", "324 tests, golden fingerprints, mutants")
sub("G1-T on the hard task, and which of its two changes matters", "Longer hard-task training for G1 and G1-T")
# vertical bars: style + animation hook
sub(".legend{", ".vfill{height:0;border-radius:.4cqw .4cqw 0 0;color:#fff;font-size:1.2cqw;display:flex;align-items:flex-start;"
    "justify-content:center;padding-top:.5cqw;transition:height 1.1s cubic-bezier(.2,.7,.2,1)}\n.legend{")
sub("s.querySelectorAll('.spike,.qbar').forEach(b=>b.style.height=b.dataset.h+'cqw');",
    "s.querySelectorAll('.spike,.qbar').forEach(b=>b.style.height=b.dataset.h+'cqw');\n"
    " s.querySelectorAll('.vfill').forEach(b=>b.style.height=b.dataset.h+'cqw');")
sub("s.querySelectorAll('.qbar').forEach(b=>b.style.height=0);}",
    "s.querySelectorAll('.qbar').forEach(b=>b.style.height=0);s.querySelectorAll('.vfill').forEach(b=>b.style.height=0);}")
P.write_text(s, encoding="utf-8")
print("sections:", s.count('<section class="slide'))
