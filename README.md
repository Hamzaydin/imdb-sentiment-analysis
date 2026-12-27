# Sentiment analysis on IMDB movie reviews

Is a movie review positive or negative? I compared nine models, from Naive Bayes to DeBERTa.

![Test accuracy of the nine models](images/accuracy_comparison.png)

## Results

| Model | Accuracy | F1 score | Notebook |
| --- | ---: | ---: | --- |
| DeBERTa-v3-base | **90.2%** | **0.899** | [bert_and_deberta](bert_and_deberta.ipynb) |
| BERT-base | 86.6% | 0.863 | same |
| Linear SVM | 82.3% | 0.813 | [classic_ml_vs_lstm](classic_ml_vs_lstm.ipynb) |
| Random forest | 82.3% | 0.809 | same |
| Logistic regression | 81.8% | 0.809 | same |
| Naive Bayes | 81.0% | 0.776 | same |
| XGBoost | 80.0% | 0.789 | same |
| LSTM | 79.0% | 0.775 | same |
| K-nearest neighbours | 71.0% | 0.690 | same |

BERT and DeBERTa results are after 3 epochs. They used 5,000 reviews (1,000 for testing), the other models 2,000 (400 for testing), so part of the gap may come from the extra data.

## What I learned

- **Simple models are a strong start.** With 1,600 training reviews, TF-IDF with a linear SVM beat an LSTM.
- **The LSTM overfitted.** It reached almost 100% accuracy on the training data but stayed near 79% on the test data.
- **More training did not help the transformers.** Test loss rose after the first 3 epochs while accuracy hardly changed.
- **Clustering did not find sentiment.** K-Means and agglomerative clustering gave silhouette scores close to zero.

The first notebook also translates a review to English before predicting, so it can be tried with Turkish text.

## Run it

1. Download [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and put `IMDB Dataset.csv` in this folder.
2. Run `pip install -r requirements.txt` and `jupyter lab`.

The transformer notebook needs a GPU. I used Google Colab.
