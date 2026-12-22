# The withdrawn claim

## What was claimed

The first version of this repository defined "Zero-Lead-Time Irreversible Representation Loss". It said that dropping rare words during self-training causes an immediate and permanent failure, that no signal can precede it, and that retraining on clean text cannot repair it.

## Why it does not hold

| Claim | What the measurements show |
|---|---|
| The cutoff pushes self-training into a worse regime. | The run with the cutoff used alpha 0.5 and the run without it used alpha 0.8. At equal alpha, divergence after ten iterations is lower with the cutoff: 0.0389 against 0.0479 at alpha 0.5. |
| The failure is immediate, with no approach. | The plotted values were typed into the figure script. The measured curve rises over about eight iterations before it levels off. |
| Self-training with the cutoff destroys the rare words. | The cutoff removes 69% of the word types from the clean book in one pass, with no self-training. |
| Recovery fails. | The remaining gap falls from 0.0077 with one copy of clean text to 0.0004 with ten, with the cutoff kept. |
| The risk level jumps from SAFE to HIGH_RISK. | A sign error in the threshold calibration placed HIGH_RISK closer to normal than WARNING. |

## What is left of it

- With the cutoff kept and little clean text, repair is slower. With two copies the gap is 0.0097 with the cutoff and 0.0023 without it.
- As long as a cutoff is applied to too little text, the rare words stay missing. This is true of a clean model as well.

The commit history keeps the original pages and figures.
