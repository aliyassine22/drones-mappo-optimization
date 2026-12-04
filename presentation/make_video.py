"""Record vanilla MAPPO (B4) vs G1-T Time-Aligned Objective on the same validation missions.

Presentation material only: not an evaluation, nothing is written to any eval ledger.
- Runs both trained actors on validation missions 0..N-1, radio "reliable", sampled actions.
- Picks the mission by a fixed rule: the one whose time gap (B4 - G1-T) is closest to the
  median gap over these missions (a typical mission, not the best one).
- Renders a side-by-side animated GIF plus a poster frame (PNG).

Usage: python presentation/make_video.py --b4 runs/present/b4_u0150.pt \
           --g1t runs/exp008/g1t/seed0/final.pt --out presentation/media
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

from algos.mappo import ActorPolicy
from belief.particles import GLOBAL
from eval.rl_eval import load_actor
from eval.splits import split_ids
from sim.constants import RADIUS, SIZE
from sim.env_core import VecSearch

INK, PAPER = "#0F2A33", "#FFFFFF"
DRONE_COLORS = ["#FF7A45", "#FFD166", "#F25C9A"]
BELIEF_CMAP = LinearSegmentedColormap.from_list("belief", ["#F4FAF9", "#8FD3C8", "#1B8A7A", "#0B4B45"])
RES = 84  # heat-map pixels per side (0.5 m)


def rollout(checkpoint, ids, radio="reliable"):
    actor = load_actor(checkpoint)
    env = VecSearch(ids, [radio] * len(ids), physics="fast")
    policy = ActorPolicy(actor, len(ids), greedy=False, seed=0)
    frames = []
    try:
        while env.active.any():
            act = policy(env)
            active = env.active.copy()
            _, _, _, info = env.step(act)
            policy.update(env, info)
            pos = policy.belief.positions(env.t)[:, GLOBAL].numpy()      # (M, N, 2)
            w = policy.belief.weights()[:, GLOBAL].numpy()
            heat = np.stack([np.histogram2d(pos[m, :, 1], pos[m, :, 0], bins=RES,
                                            range=[[0, SIZE], [0, SIZE]], weights=w[m])[0]
                             for m in range(len(ids))]).astype(np.float32)
            frames.append({"pos": info["positions"][:, :, :2].copy(), "scan": info["scans"].copy(),
                           "target": info["target"].copy(), "active": active,
                           "found": env.found.copy(), "heat": heat})
        return frames, env.time.copy(), env.found.copy(), env.report.copy()
    finally:
        env.close()


def mission_view(frames, m):
    out = []
    for f in frames:
        out.append({k: f[k][m] for k in ("pos", "scan", "target", "active", "found", "heat")})
    return out


def blur(h):
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.2) ** 2); k /= k.sum()
    h = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, h)
    return np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, h)


def render(left, right, report, labels, out_gif, out_png, fps=8):
    def end(seq):
        hit = [k for k, f in enumerate(seq) if f["found"]]
        return hit[0] + 1 if hit else len(seq)
    steps = max(end(left), end(right))   # stop once both teams are done
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.4), dpi=96)
    fig.patch.set_facecolor(PAPER)
    trails = [[[] for _ in range(3)] for _ in range(2)]
    done_at = [None, None]

    def draw(i):
        for p, (ax, seq, label) in enumerate(zip(axes, (left, right), labels)):
            ax.clear()
            j = min(i, len(seq) - 1)
            f = seq[j]
            h = blur(f["heat"])
            ax.imshow(h / (h.max() + 1e-12), origin="lower", extent=[0, SIZE, 0, SIZE],
                      cmap=BELIEF_CMAP, vmin=0, vmax=1, interpolation="bilinear")
            ax.plot(*report, marker="x", ms=11, mew=2.5, color=INK, zorder=4)
            ax.plot(*f["target"], marker="*", ms=17, color="#E63946", mec="white", mew=1.2, zorder=6)
            for d in range(3):
                if j == i:
                    trails[p][d].append(f["pos"][d].copy())
                tr = np.array(trails[p][d][-25:])
                ax.plot(tr[:, 0], tr[:, 1], "-", lw=1.6, color=DRONE_COLORS[d], alpha=0.75, zorder=5)
                ax.plot(*f["pos"][d], "o", ms=10, color=DRONE_COLORS[d], mec=INK, mew=1.5, zorder=7)
                if f["scan"][d]:
                    ax.add_patch(plt.Circle(f["pos"][d], RADIUS, fill=False, lw=2.2,
                                            color=DRONE_COLORS[d], zorder=6))
            if f["found"] and done_at[p] is None:
                done_at[p] = j
            secs = ((done_at[p] if done_at[p] is not None else j) + 1) * 0.5
            status = (f"FOUND in {secs:.1f} s" if done_at[p] is not None
                      else f"searching... {secs:.1f} s")
            ax.set_title(label, fontsize=15, fontweight="bold", color=INK, pad=8)
            ax.text(0.5, -0.07, status, transform=ax.transAxes, ha="center", va="top", fontsize=14,
                    fontweight="bold", color="#1B8A7A" if done_at[p] is not None else INK)
            ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(INK); s.set_linewidth(1.5)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.17, wspace=0.06)
        for t in list(fig.texts):
            t.remove()
        fig.text(0.5, 0.025, "x  reported position     *  true target (hidden from drones)     "
                 "o  scan     shading = belief of where the target is", ha="center", fontsize=11,
                 color=INK)
        return []

    hold = 14
    anim = FuncAnimation(fig, lambda i: draw(min(i, steps - 1)), frames=steps + hold, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=fps))
    for t in trails:
        for d in t:
            d.clear()
    done_at[:] = [None, None]
    for i in range(min(steps, 9)):
        draw(i)
    fig.savefig(out_png, dpi=150, facecolor=PAPER)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b4", default="runs/present/b4_u0150.pt")
    ap.add_argument("--g1t", default="runs/exp008/g1t/seed0/final.pt")
    ap.add_argument("--missions", type=int, default=40)
    ap.add_argument("--out", default="presentation/media")
    a = ap.parse_args()
    torch.manual_seed(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = list(split_ids("validation"))[: a.missions]
    fb, tb, found_b, report = rollout(a.b4, ids)
    fg, tg, found_g, _ = rollout(a.g1t, ids)
    tb = np.where(found_b, tb, 100); tg = np.where(found_g, tg, 100)
    gap = (tb - tg) * 0.5
    m = int(np.argmin(np.abs(gap - np.median(gap))))
    info = {"missions": len(ids), "mission_index": m, "mission_id": ids[m],
            "b4_mean_capped_s": float(tb.mean() * 0.5), "g1t_mean_capped_s": float(tg.mean() * 0.5),
            "median_gap_s": float(np.median(gap)), "chosen_gap_s": float(gap[m]),
            "b4_s": float(tb[m] * 0.5), "g1t_s": float(tg[m] * 0.5),
            "rule": "mission whose B4 - G1-T gap is closest to the median gap",
            "b4_checkpoint": a.b4, "g1t_checkpoint": a.g1t, "radio": "reliable", "actions": "sampled"}
    print(json.dumps(info, indent=1))
    (out / "video_info.json").write_text(json.dumps(info, indent=1))
    left, right = mission_view(fb, m), mission_view(fg, m)
    render(left, right, report[m], ("Vanilla MAPPO", "G1-T (ours)"),
           out / "search_side_by_side.gif", out / "search_poster.png")
    # Second clip: far targets (start >= 12 m from the report), same median rule inside that group.
    dist = np.linalg.norm(fb[0]["target"] - report, axis=1)
    far = np.flatnonzero(dist >= 12.0)
    if len(far):
        mf = int(far[np.argmin(np.abs(gap[far] - np.median(gap[far])))])
        far_info = {"group": "target >= 12 m from report", "group_size": int(len(far)),
                    "mission_id": ids[mf], "median_gap_s": float(np.median(gap[far])),
                    "chosen_gap_s": float(gap[mf]), "b4_s": float(tb[mf] * 0.5),
                    "g1t_s": float(tg[mf] * 0.5)}
        print(json.dumps(far_info, indent=1))
        info["far_clip"] = far_info
        (out / "video_info.json").write_text(json.dumps(info, indent=1))
        render(mission_view(fb, mf), mission_view(fg, mf), report[mf],
               ("Vanilla MAPPO", "G1-T (ours)"), out / "search_far_target.gif",
               out / "search_far_poster.png")


if __name__ == "__main__":
    main()
