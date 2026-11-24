# Prior results from the old repository

Findings copied from the old project's own documents (commit 3f66910, folder `drone-radio-flight/`). They were not re-run here unless stated. They are context, not evidence for the new method. Source files: `RADIO_EXPERIMENTS.md` (event radio, packet, sender, age and recovery trials), `RQ_ASSESSMENT.md` (literature and protocol assessment), `LITERATURE_EXPERIMENT.md` (the four reproduction targets).

## Navigation policies (LITERATURE_EXPERIMENT.md)
- 300 PyBullet missions, seeds 2520000 to 2520299, one radio condition per mission. Lookahead 286/300 (14.49 s), miss-likelihood 289/300 (14.82 s), transit 284/300 (14.56 s), fixed scan 274/300 (19.64 s), no crashes. QA re-ran all four in Phase 1 and every row matched (docs/qa/QA-phase1-2026-11-24.md).
- Lookahead saved 5.15 s against fixed scan (95% interval 3.58 to 6.71 s). Against transit the detection and time intervals included zero.
- Training-seed replication was not done for these policies in the old repository.

## Communication (RADIO_EXPERIMENTS.md, RQ_ASSESSMENT.md)
- Sender holdout (140 scenarios under two loss patterns, 280 runs): full ring and always-send two-record policy both found 265/280 at 13.59 s; mean sent bytes 3665 and 1678. The trained schedule found 265/280 at 13.64 s with 1160 bytes. Event-only found 263/280 at 13.99 s with 623 bytes. Schedule minus full reference: +0.05 s (interval -0.15 to +0.34 s). No noninferiority margin was prespecified.
- Learned age decay showed no reproducible advantage over tuned fixed decay (five seeds, interaction -0.105 s, interval -0.271 to +0.047 s).
- Masking received evidence changed 12.54% of executed actions in the burst25 setting (150 scenarios). This is decision sensitivity, not a time saving.
- Independent fast-simulator controls (160 scenarios): silence found 152, reliable link with retries 149, burst25 with retries 152. Estimated time saving of burst25 against silence 0.43 s (interval -0.43 to +1.43 s).
- The old assessment therefore recommends including silence as a control and reporting that communication has limited demonstrated value where silence is competitive.

## Learning (README, FUTURE_AGENTS.md, RQ_ASSESSMENT.md)
- The old MAPPO was undertrained and built on hand-crafted features (audit section 2); it is not a reference for the new baselines. The old assessment also says extra MAPPO training increased crashes in an earlier trial.
- Protocol recommendations carried over: separate train, validation and test scenarios; replay identical missions under all radio conditions; resample missions as clusters; at least five training seeds; blackout and perfect link as mandatory controls.
