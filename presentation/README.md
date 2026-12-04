# Talk: credit-aware MAPPO for multi-drone search

- `drone_search_mappo.pptx`: 24 slides (problem, MAPPO explained, our method with equations, demo, results, ablation, hard task, process, next steps), with speaker notes, two animated clips (they play in Slide Show) and native charts.
- `drone_search_mappo.html`: the same talk as an animated web page.
  - Open it from this folder, so the `media/` clips load.
  - Controls: arrow keys or swipe to move, N for the speaker notes, F for full screen.
- `drone_search_talk_html.zip`: the web page plus `media/`, for sharing.

## Rebuild
1. Clips (CPU, a few minutes): `python presentation/make_video.py`.
   - Uses the G1-T seed-0 checkpoint and a vanilla MAPPO (B4) snapshot at update 150 of the 5e6-step run. The snapshot comes from the Modal volume `drone-marl-runs`, file `exp005_b4_5e6/b4_seed0/b4/seed0/snapshots/u0150.pt`.
   - The mission is chosen by a fixed rule: the one whose time gap is the median of the first 40 validation missions. `media/video_info.json` records the choice.
   - This is not an evaluation; nothing is written to the eval ledger.
2. Deck (`new_slides.py` and `new_html_slides.py` record how the supervisor-level slides were added): `NODE_DIR=<folder with node_modules/pptxgenjs and apply_theme.cjs> bash presentation/build.sh`. This builds the .pptx, then the HTML.

All numbers come from `paper/FACTS.md` and `docs/notes/analysis-rl-provenance-and-contributions-2026-12-04.md`. They are labelled exploratory where the source says so.
