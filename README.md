# Tiltscape: does data augmentation help a small CNN?

Does flipping and tilting training photos help a small neural network recognise outdoor scenes? Two identical networks start from the same weights, and only one sees altered photos.

![Original photos beside their flipped and tilted versions](figures/augmentation.png)

## What I found

**Not reliably.** The network trained on altered photos got five more test photos right out of 400, which could easily be chance (McNemar test, p = 0.63).

| Network | Correct on 400 test photos | Macro F1 |
|---|---|---|
| Original photos | 56.75% | 0.558 |
| Flipped and tilted photos | 58.00% | 0.573 |

Guessing would score 12.5%, because there are eight types of scene. The network is deliberately small, with 22,712 parameters.

![Three confident mistakes: a coast called a forest, open country and a street called highways](figures/mistakes.png)

## Run it

Open `tiltscape.ipynb` in Google Colab with a GPU, or run it locally:

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook tiltscape.ipynb
```

The notebook downloads the photos itself.

## Limits

This is one training run with one random seed and 1,280 training photos. Repeating it with several seeds would show whether the small gain is real.

The helpers that download the data, show images and time the training came from a starter notebook. The photos are a subset of the MIT eight scene categories dataset by Oliva and Torralba.
