# Senior Capstone Project UTampa

Lung CT lesion segmentation research prototype. Current components include
NIfTI pair loading, expert annotation inspection, a small 3D U-Net, and a CPU
training/evaluation workflow. This is not a clinical diagnostic system.

**Results site: [Lung CT Lab — Milestone 3](https://rushing-walnut-vx922um-tarun-vigneswarans-projects.vercel.app/)**

Explore saved experiment metrics and training curves without installing the
project. The [interactive team viewer](https://rushing-walnut-vx922um-tarun-vigneswarans-projects.vercel.app/viewer.html)
also runs live inference on a fixed validation scan and requires a team access
key. CT data and weights are private function assets, outside the public site
files. The complete local viewer remains available separately.

- [Inspect an expert CT/mask pair](docs/inspect-pair.md)
- [Run the original one-patch mechanics demo](docs/unet-smoke-test.md)
- [Train, save checkpoints, and evaluate unseen patients](docs/training-evaluation.md)
- [Respond to professor feedback and plan model comparisons](docs/integration-plan.md)
- [One-patient training-fit diagnostic](docs/overfit-diagnostic.md)
- [Training-only hard-negative mining and crop variety](docs/hard-negative-training.md)
- [Launch the local CT viewer and prediction interface](docs/local-ui.md)
- [Configure the temporary Vercel results demo](docs/vercel-demo.md)
- [Deploy the live Python viewer on Vercel](docs/vercel-live-viewer.md)

An initial real pair and a six-patient tumor-only pilot are available locally.
The pilot uses four training patients, one validation patient and one reserved
test patient; that is insufficient to establish generalizable accuracy.
Three saved real-data runs are completed locally: the BCE baseline, a
foreground-aware follow-up, and hard-negative training. The last reaches
validation Dice 0.008429 on one patient versus 0.003449 previously, with extensive
remaining false positives; useful generalization is not established.
See [pilot results](docs/pilot-training.md). `python -m model.predict --help`
describes checkpoint-based mask export without an expert annotation input.
Automated synthetic tests verify software behavior, not medical performance.
Keep scans, manifests, model weights, and generated reports in ignored local
directories. No teammate's 2D model is included in this branch.

## Implemented architecture

```text
CT volume -> canonical orientation / HU normalization -> 3D U-Net
                                                       |
                                                       v
                                            Whole-volume binary mask
                                                       |
                                                       v
                                 Local viewer, export and expert comparison
```

The small two-level encoder/decoder uses skip connections and maps
`[B,1,D,H,W]` CT tensors to same-size voxel logits. Training uses 3D patches;
inference tiles the complete scan without requiring an expert mask.
Expert annotations are used separately for training, validation and scoring.
The local viewer can display the annotation and prediction errors.

Patient groups are kept separate across training, validation and testing.
The six-patient pilot has four training patients, one repeatedly consulted
validation patient and one reserved test patient. No independent test result
or completed 2D-versus-3D comparison is claimed. The Vercel site includes saved
results and an access-controlled live inference viewer for one validation scan.
Deployments currently use a manual upload; automatic GitHub deployments are
not configured.

See the linked guides above for environment setup, data conventions,
training commands, checkpoint resume, evaluation and demo instructions.
