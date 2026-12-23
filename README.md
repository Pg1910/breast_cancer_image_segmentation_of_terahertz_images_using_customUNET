# Breast Image Segmentation

This project trains a neural network to draw an outline around the part of a breast image that matters. It works on two kinds of images:

- **Ultrasound**, where it outlines the lesion.
- **Terahertz scans** of tissue samples, where it outlines the area with a strong signal. Terahertz waves sit between microwaves and infrared light, and are being studied as a way to look at tissue without X-rays.

**[Try it in your browser](https://pg1910.github.io/breast_cancer_image_segmentation_of_terahertz_images_using_customUNET/)**, there is nothing to install. You can look through the examples or use an image of your own. Your image stays on your device.

![The app with an ultrasound image. The network's outline and the radiologist's outline almost overlap.](screenshot.png)

## How well does it work?

I only count images the network had never seen. A patient whose images were used for training is never used for testing.

The score is called Dice. It compares two outlines: 1 means they are identical, 0 means they don't touch.

| | Simple method without learning | This network |
| --- | --- | --- |
| Ultrasound (1,875 images of 1,064 patients) | 0.41 | **0.83** |
| Terahertz (42 scans of 9 tissue samples) | 0.56 | **0.73** |

A few things the averages hide:

- Benign lesions (0.86) are outlined better than malignant ones (0.77).
- In 45 of the 1,875 ultrasound images, the network missed the lesion completely. Image 16 in the app is one of them.
- The ultrasound outlines were drawn by radiologists. Nobody has marked the terahertz scans, so there the reference is calculated: it is the area where the signal is above 70% of the scan's scale. That score says how well the network finds strong signal. It says nothing about cancer.
- Nine tissue samples is very little. The terahertz score could be anywhere from 0.66 to 0.77.

An earlier version of this project reported 0.82 for terahertz. That was too high, because turned and flipped copies of the same scan had ended up in both the training and the test images.

The Benchmark page of the app has the full tables.

## Run it on your computer

You need [Python](https://www.python.org/downloads/) 3.10 or newer. A graphics card is not needed.

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it.
2. On Windows, double-click `start.bat`. On a Mac or Linux, run `sh start.sh` in the folder.

The first start installs what the app needs, which takes a few minutes. After that it opens in your browser at http://127.0.0.1:8001.

If you prefer to do it by hand:

```
pip install -r requirements.txt
python -m breastseg
```

## How it works

The network is a U-Net, a design that is widely used for medical images. One half shrinks the image step by step to understand what is in it, and the other half builds it back up to decide, pixel by pixel, what belongs inside the outline. I added dilated convolutions in the middle, so that the network looks at a wider area at once. It has 5.6 million weights and works on images of 256 x 256 pixels.

The online version runs the same network inside your browser. In a check on 18 images, its outlines matched the Python version by 99.5% on average.

| Folder | What is in it |
| --- | --- |
| `breastseg/` | The network, the training and the app's server |
| `web/` | The page you see |
| `data/` | The terahertz scans and 16 ultrasound examples |
| `weights/` | The trained networks |
| `results/` | The scores, down to every single image |
| `notebooks/` | My first notebook and report, from February 2025 |
| `tests/` | Automatic checks |

## Train it yourself

The terahertz scans are included. The ultrasound images are a free download from [Zenodo](https://zenodo.org/records/8231412).

```
python -m breastseg.train terahertz --steps 1000
python -m breastseg.train ultrasound --busbra path/to/BUSBRA --epochs 40
python -m breastseg.samples --busbra path/to/BUSBRA
```

On my laptop (RTX 3050 with 4 GB) this took about 25 minutes for terahertz and 50 minutes for ultrasound.

To run the tests, and to update the online version:

```
pip install -r requirements-dev.txt ghp-import
python -m pytest
python -m breastseg.export
ghp-import --no-jekyll --push site
```

## About the data

The ultrasound images come from BUS-BRA, a public dataset by W. Gómez-Flores, M. J. Gregorio-Calas and W. C. de Albuquerque Pereira ([Medical Physics, 2024](https://doi.org/10.1002/mp.16812)). Its licence is in `data/ultrasound/LICENSE.txt`. The images come from one country and four types of scanner, so results on other equipment may be lower.

The original terahertz files are not public. I recovered 42 scans from the pictures in my notebook, by straightening each one and turning its colours back into signal values. Training also uses simulated scans, but testing never does.

The headings use the font Libre Baskerville (licence in `web/fonts`).

## Please note

This is a research project and not a medical device. It has not been tested in a clinic. Please don't use it to make decisions about anyone's health.
