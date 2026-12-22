# Book Genre Classifier

Predicts a book's genre from its title and description. A fine-tuned [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) model is compared with a TF-IDF + linear SVM baseline on 33,594 Goodreads books in eight genres.

Everything is in one notebook: [`book_genre_classifier.ipynb`](book_genre_classifier.ipynb).

## Results

Scores on the held-out test set of 3,360 books:

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| **Fine-tuned DistilBERT** | **0.8789** | **0.8794** | **0.8779** |
| TF-IDF + LinearSVC | 0.8479 | 0.8473 | 0.8471 |

DistilBERT scores higher than the baseline in every genre:

| ID | Proposed genre | DistilBERT F1 | Baseline F1 |
|---|---|---|---|
| 1 | Graphic comics | 0.954 | 0.937 |
| 4 | Crime, mystery & thriller | 0.924 | 0.895 |
| 0 | Children | 0.922 | 0.876 |
| 5 | Poetry | 0.917 | 0.874 |
| 3 | History & biography | 0.870 | 0.826 |
| 7 | Young adult | 0.859 | 0.840 |
| 2 | Paranormal fantasy | 0.795 | 0.769 |
| 6 | Romance | 0.792 | 0.762 |

**Genre names are not confirmed.** The dataset lists the eight genres but not which numeric ID each one has. The notebook proposes a match based on each class's most distinctive words, and the evidence is weak for IDs 2 and 6. Predictions therefore show IDs until you set `MAPPING_CONFIRMED = True` in section 10.

## How it works

1. **Get the data:** download it from Zenodo and verify the checksums.
2. **Check quality:** look for blank rows, repeated texts, conflicting labels and class imbalance.
3. **Split 80/10/10:** keep the genre balance, and keep identical descriptions in the same split so they can't leak into the test set.
4. **Train the baseline:** TF-IDF features with a linear SVM, tuned on the validation set.
5. **Fine-tune DistilBERT:** 2 epochs, up to 256 tokens per book, keeping the epoch with the best validation macro-F1.
6. **Evaluate:** compare both models on the test set, with per-genre scores and a confusion matrix.
7. **Predict:** classify new descriptions with `predict_genre`.

## Getting started

You need Python with Jupyter. The saved run used Python 3.14 and an NVIDIA RTX 5050 Laptop GPU.

```bash
git clone https://github.com/janashams/Genre-classifier.git
cd Genre-classifier
pip install notebook pandas numpy scipy scikit-learn matplotlib torch transformers accelerate
jupyter notebook book_genre_classifier.ipynb
```

Use a recent version of `transformers`, because the training settings rely on newer options. To train on a GPU, install the [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA version.

Run the cells from top to bottom. The first run downloads about 53 MB of data plus the DistilBERT model. Training took about 24 minutes on the GPU above; the notebook estimates 80–90 minutes per epoch on a CPU.

The trained model isn't included because it is too large for GitHub (255 MB). Your first run saves it to `artifacts/`, and later runs reuse it.

### Settings

Set these environment variables before starting Jupyter:

| Variable | Default | Purpose |
|---|---|---|
| `BGC_MAX_LENGTH` | `256` | Maximum tokens read per book |
| `BGC_EPOCHS` | `2` | Number of training epochs |
| `BGC_TRAIN_SAMPLE` | not set | Train on only this many books, for a quick test |
| `BGC_FORCE_RETRAIN` | not set | Set to `1` to retrain instead of reusing the saved model |

If you change the length, epochs or sample size after a model has been saved, also set `BGC_FORCE_RETRAIN=1`.

## Predicting a genre

After running the notebook:

```python
predict_genre("a collection of spare, luminous poems on grief, migration and the sea.", top_k=3)
```

In the saved run, this returned genre ID 5 (proposed: poetry) with 0.995 confidence.

## Limitations

- About two-thirds of descriptions are longer than 256 tokens, so DistilBERT doesn't see the end of them. The baseline reads the full text.
- Each book gets exactly one genre, even when it could fit several.
- Romance and paranormal fantasy are the hardest genres for both models.
- DistilBERT was pretrained on English text, so don't expect it to work well in other languages.

## Dataset

Dheeraj Mekala. (2021). *Books* (Version v1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7555256. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
