# Local CT viewer

From the repository directory, use the same Python environment as training:

```powershell
cd C:\UTampa\CSC401.402\senior-capstone
$py = 'C:\UTampa\CSC401.402\lung-ct-capstone\.venv\Scripts\python.exe'
& $py -m ui.server
```

Open <http://127.0.0.1:8765>. Stop the server with Ctrl+C in the terminal.
No additional Python packages are required beyond the project requirements.

1. Choose a scan and click **Load scan**. Scroll axial slices using the slider.
2. Choose `pilot6-hardneg-run1` (the default when available).
3. Click **Run 3D U-Net**. CPU inference may take several minutes; the page
   checks progress while the prediction command runs in a background process.
4. Use **View** to choose CT only, prediction (orange), expert annotation (blue),
   or prediction errors (green overlap, orange false positives, blue missed
   annotations). Download the predicted mask if needed.
5. Review whole-scan Dice, precision, recall, IoU and TP/FP/FN counts below the
   viewer. Training scores are marked as seen-patient results; validation scores
   still describe only the selected patient, not independent test performance.
6. The training-progress chart shows the selected checkpoint run's saved patch
   loss and validation Dice by epoch. Missing history is reported explicitly.

The viewer uses the same [prediction command](../model/predict.py), fixed
checkpoint threshold and preprocessing as the command-line workflow. Predictions
and their JSON provenance summaries remain in ignored `outputs/ui/<run>/` folders.
Original scans, expert masks and checkpoints are never overwritten. Expert masks
are read separately for display/scoring and never passed into model prediction.
Their shape and affine must match the CT. Before prediction, the expert view
shows all nonzero labels. After prediction, the checkpoint's explicit target
label IDs define the binary comparison; unselected nonzero labels are rejected.
Dice/F1, precision, recall and IoU are voxel segmentation metrics, not lesion
detection rates or diagnostic accuracy. Our best checkpoint still has substantial
false positives. No model retraining or threshold tuning is done by the viewer.

The selector reads training and validation rows from the local pilot manifest.
Test rows are excluded. The page uses generic scan numbers, not patient IDs.
Only `*/best.pt` checkpoints under the checkpoint root are offered; the separate
memorization diagnostic is not offered. To use a different local dataset:

```powershell
& $py -m ui.server --manifest 'data/my-dataset/manifest.csv' --checkpoint-root 'outputs/experiments' --port 8765
```

The manifest must satisfy the existing patient-disjoint manifest validation.
Dataset split provenance remains the user's responsibility. Keep scans and
weights local; they are not distributed with the repository. The server binds
only to loopback, rejects unexpected Host/Origin headers, and uses no external
assets or services. It is a single-user local demo, not a hosted application.
Reloading the page reconnects to the current scan/job. A running prediction
finishes before shutdown completes. Close the server when finished.
