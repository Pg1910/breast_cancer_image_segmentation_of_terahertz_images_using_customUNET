# Breast Image Segmentation

A custom U-Net that outlines regions in two kinds of breast images, with a small web app to look at the results.

- **Ultrasound:** outlines the lesion. Tested against outlines drawn by radiologists.
- **Terahertz:** outlines the area with a strong signal in scans of tissue samples.

![The app, showing an ultrasound image with the network's outline and the radiologist's outline](screenshot.png)

## Results

The network is always tested on patients or tissue samples that it did not see in training. The range in brackets is the 95% confidence interval.

| Test | Method | Dice | IoU |
| --- | --- | --- | --- |
| Ultrasound, 1,875 images of 1,064 patients | Threshold, no learning | 0.41 (0.39 to 0.42) | 0.31 (0.30 to 0.33) |
| | **This network** | **0.83 (0.82 to 0.84)** | **0.75 (0.73 to 0.76)** |
| Terahertz, 42 scans of 9 tissue samples | Colour rule of the first version | 0.56 (0.45 to 0.65) | 0.45 (0.36 to 0.53) |
| | **This network** | **0.73 (0.66 to 0.77)** | **0.61 (0.52 to 0.65)** |

Half of the ultrasound images score above 0.91. Benign lesions (0.86) are outlined better than malignant ones (0.77), and in 45 of the 1,875 images the network missed the lesion completely.

- **Ultrasound** uses the public [BUS-BRA](https://doi.org/10.1002/mp.16812) dataset and the five-part test split published with it. In each round, one eighth of the remaining patients is held back to choose the best weights. Images of one patient are never in two parts.
- **Terahertz** leaves out one tissue sample at a time. The reference is computed: the area where the signal is above 70% of the scan's own scale. No pathologist has marked these scans, so the score says how well the network finds strong signal, not cancer.
- The comparison methods use no learning. For ultrasound it is the largest dark area near the upper middle (Otsu threshold), with its settings tuned on 80 training images. For terahertz it is the colour rule that made the masks in the first version of this project.

## Run it

You need Python 3.10 or newer. A graphics card is not needed to use the app.

```
pip install -r requirements.txt
python -m breastseg
```

Then open http://127.0.0.1:8001. You can look through the examples or use your own image. Images stay on your computer and are not stored.

## Train it again

```
python -m breastseg.train terahertz --steps 1000
python -m breastseg.train ultrasound --busbra path/to/BUSBRA --epochs 40
python -m breastseg.samples --busbra path/to/BUSBRA
```

On a laptop with a 4 GB graphics card (RTX 3050) this took about 25 minutes for terahertz and 50 minutes for ultrasound. BUS-BRA can be downloaded from [Zenodo](https://zenodo.org/records/8231412). The terahertz scans are already in `data/terahertz`.

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

## How it works

The network is a U-Net with dilated convolutions in the middle, which let it see a wide area without losing detail. It has 5.6 million weights and takes a 256 x 256 picture. The loss is 0.4 cross-entropy + 0.4 Dice + 0.2 IoU.

| Path | What it holds |
| --- | --- |
| `breastseg/model.py` | The network and the loss |
| `breastseg/train.py` | Training and cross-validation |
| `breastseg/thz.py`, `ultrasound.py` | The two datasets |
| `breastseg/server.py`, `web/` | The app |
| `results/` | The measured scores, for every image |
| `docs/` | A copy of the app that needs no server |
| `notebooks/` | The original notebook and report |

## The terahertz scans

The original scan files are not public. The 42 scans here were recovered from the pictures in the notebook: each one was straightened and its colours were turned back into signal values with its own colour bar. The network is trained and scored on the pictures as they are in the notebook, which are turned and mirrored. The app shows them upright. They come from 9 tissue samples. Simulated scans are added in training, but never in testing.

The first version of this project reported a Dice score of 0.82. That number was too high, because turned and flipped copies of the same scan were in both the training and the test set. It is replaced by the results above. The first version is kept in the [`first-version`](../../tree/first-version) branch.

## Limits

This is a research demonstration, not a medical device. It has not been tested in a clinic and must not be used for diagnosis. The ultrasound images come from one country and four types of scanner, so results on other equipment may be lower.

## Credits

Ultrasound images: W. Gómez-Flores, M. J. Gregorio-Calas and W. C. de Albuquerque Pereira, "BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems", *Medical Physics*, 2024. The licence is in `data/ultrasound/LICENSE.txt`.
Headings are set in Libre Baskerville (SIL Open Font License, in `web/fonts`).
