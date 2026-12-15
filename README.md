# Which Program Made This PDF? A Robustness Study

Word, Google Docs and Python libraries each write PDF files in their own way. If you draw a file's raw bytes as a grayscale image, a model can tell which program made it. That is useful in digital forensics, where document metadata can be faked.

Four models get this right 98 to 99.8% of the time on clean images. This project asks what happens when the images are slightly damaged.

**They break easily, and each one breaks in a different way.** Cropping 1 to 3% from the edges drops three of the four models to about 60%.

![Accuracy of four models under five kinds of damage](figures/robustness.png)

*Mean and standard deviation over five train/test splits. Models are trained on clean images only.*

## What I found

- **High clean accuracy says little.** All four models look the same on clean images. Under damage they range from 55% to 99%.
- **The models have opposite weak spots.** The SVM handles cropping (93%) but fails at low resolution (55%). The linear model is the reverse (58% and 98%).
- **Noise and JPEG compression barely matter.**
- **One split can mislead.** On 4-bit images the neural network scored 64% on the first split but 89% on average, with large swings between splits.
- **File size alone gets 98%.** A tiny decision tree that sees only the image's width and height does almost as well as the full models, because these programs write files of different sizes. So the clean task is easier than it looks, and the score does not prove that the models learned a "signature".

## The data

894 images: 398 from Word, 396 from Google Docs and 100 from Python, made from Wikipedia articles. Each pixel is one byte of the PDF.

![Example images from Word, Google Docs and Python](figures/examples.png)

*The same kind of article saved by Word, Google Docs and Python. Images are stretched to one size here.*

## How it was tested

- Images are resized to 128 × 128 pixels and flattened.
- Models: SVM with an RBF kernel, a linear model trained with SGD, a random forest and a neural network. The last two are tuned with cross-validation on the training images.
- Five kinds of damage: noise, JPEG compression, low resolution, cropping and 4-bit color.
- 80/20 split, repeated five times. A damaged copy is tested only if its original was in the test set, so no model sees a test document in training.
- On the first split, exact McNemar tests found no significant difference between any two models on clean images.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./get_data.sh          # about 28 MB
python experiment.py   # about 5 minutes on a laptop
python -m pytest
```

| File | Contents |
|---|---|
| `data.py` | Loads the images and applies the damage |
| `experiment.py` | Trains, tests and draws the chart |
| `results/` | Scores for every split, confusion counts and McNemar tests |

## Limits

- One dataset, built from Wikipedia articles, with only 100 Python files.
- The damage is applied to the byte image, not to the PDF. It shows how fragile the models are, not how a real attacker would edit a file.
- A natural next step is to train on damaged images, or to use features that do not depend on exact pixel positions.

## Credits

The dataset and the idea of turning PDF bytes into images come from [ForensicsDetective](https://github.com/luquar3/ForensicsDetective) by Justin Del Vecchio (code under Apache 2.0, Wikipedia text under CC BY-SA 4.0). I did this study as a course assignment and later extended it. Compared with the course version, scaling is now learned from training images only, results are averaged over five splits, the McNemar test is exact, and the file size check is new.
