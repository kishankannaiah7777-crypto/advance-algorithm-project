# Verified live-model demo images

Open `http://127.0.0.1:3210/analyze`, choose **Browse files**, and upload these files in order. They were checked against the calibrated full model (mock mode off):

| File | Source | Observed result |
| --- | --- | --- |
| `healthy-paddy-leaf.jpg` | Held-out Bangladesh healthy rice leaf | Accepted as healthy rice |
| `healthy-paddy.jpg` | Paddy Doctor field photo with visible grain heads | Grain heads recognized, health undetermined |
| `healthy-corn.jpg` | Held-out primary test split | Accepted: Corn · Healthy (99.5% softmax score) |
| `rice-blast.jpg` | Held-out primary test split | Accepted: Rice · Blast (77.0% softmax score) |
| `unfamiliar-apple-leaf.jpg` | PlantDoc unseen-class test split | Withheld: unfamiliar crop |

These are selected examples for demonstrating the accepted and withheld UI states. They are not a substitute for the measured evaluation on all held-out images shown on the performance page. The softmax score is not a calibrated probability of correctness.

Healthy paddy is supported for leaf photos. The earlier whole-plant cutout still receives a withheld result.
