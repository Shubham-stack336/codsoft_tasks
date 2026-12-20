# Movie Genre Classification (CodSoft ML Internship, Task 1)

Predicts the genre of a movie from its plot description using TF-IDF and classical ML models.

## Dataset
Genre Classification Dataset (IMDb), linked in the CodSoft task PDF.
- `train_data.txt`: 54,214 movies (ID, title, genre, description)
- `test_data_solution.txt`: 54,200 movies with true genres, used for evaluation
- 27 genres, heavily imbalanced: drama (13,613) and documentary (13,096) are the largest, war (132) and news (181) the smallest

The dataset files are not included in this repo because of their size. Download them from the link above and place the `Genre Classification Dataset` folder next to `movie.py`.

## Steps
1. Loaded the files (separator ` ::: `).
2. Converted plot text to numbers with TF-IDF (50,000 features, English stop words removed).
3. Trained Naive Bayes as a baseline, then Linear SVM with balanced class weights.
4. Compared models using accuracy and macro F1 (macro F1 treats every genre equally, so it is not fooled by the large genres).

## Results (test set)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 0.46 | 0.06 |
| Linear SVM (balanced) | 0.55 | 0.37 |

Naive Bayes predicted almost everything as drama or documentary. Balancing class weights in the SVM
helped small genres a lot (for example western F1 0.80, game-show 0.68, war 0.31).
Genres such as biography and history stay hard because their plots overlap with other genres.

![F1 per genre](genre_f1_scores.png)

## How to run
```bash
pip install pandas scikit-learn matplotlib
python movie.py
```