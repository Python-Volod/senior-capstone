# Live Python viewer on Vercel

The results page remains public. The hosted viewer runs the selected 3D U-Net
against a fixed validation scan behind a team access key. It uses independent
requests rather than the local server's in-memory job/session state. Prediction
runs synchronously within the function duration limit; browser memory holds the
compressed binary prediction for slice overlays. Refreshing clears it.

## Prepare a manual deployment

From the repository root, with the local pilot dataset and selected checkpoint:

```powershell
python hosting/package_vercel.py
cd outputs/vercel-live
npx.cmd --yes vercel@latest login
npx.cmd --yes vercel@latest link
npx.cmd --yes vercel@latest env add DEMO_ACCESS_KEY preview
npx.cmd --yes vercel@latest deploy
```

Use a random access key of at least 24 characters. The function fails closed
without it. Set a separate production environment value before deploying with
`--prod`. Never put the access key in frontend source or commit it. Vercel's
deployment protection is an additional layer, not a replacement for this key.

The packager creates a separate ignored upload folder. It copies only one
validation CT/mask pair and the selected checkpoint into `private_assets/`,
outside `web/`. No test or training patients are uploaded. Do not change the
output directory to the repository root or move private assets under `web/`.
The GitHub repository does not contain these assets, so Git-based deployments
cannot reproduce this manual upload without a private asset provisioning step.

Open `/viewer.html`, enter the team key, inspect CT/expert slices, then select
**Run 3D U-Net**. Metrics are computed from that new prediction against the
expert annotation. No external patient uploads, training, full local checkpoint
catalog, or NIfTI download are provided by this hosted adapter.

## Checks before production

Verify unauthenticated API requests return 401, private asset URLs return 404,
and inference matches the local checkpoint. Check function memory and duration
on the actual account: local timing does not guarantee cloud performance. The
deployment uses CPU-only PyTorch and a 300-second function limit. A per-instance
lock prevents overlapping inference in one process; it is not a global queue or
a per-user session system. Share access only with the project team.

Vercel's large-functions support was automatically enabled during the preview
build for the CPU PyTorch bundle. The first cloud validation prediction returned
TP 1,040 / FP 243,420 / FN 1,257; the Windows reference has FP 243,419. A one-voxel
threshold difference across these runtimes leaves displayed scores unchanged
(Dice 0.84%, precision 0.43%, recall 45.28%). Do not require bit-identical masks
across different PyTorch/CPU environments without further determinism checks.

The held-out test patient is excluded. This is a research demo with substantial
false positives, not a diagnostic service.
