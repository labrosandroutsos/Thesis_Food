# Model artifacts

The ignored `thesis/` directory on the audit machine contains 748 copied files. The `word2vec/` folder holds the original Gensim directory, including 508 Word2Vec files and 48 FastText files. Keep each `.model` with its corresponding NumPy arrays. The `autogluon/` folder preserves four predictor directories, including the original nested `scripts/` location. These include supporting metadata and serialized objects.

The main clustering programs load filtered embeddings directly. They do not require the saved training models. The Word2Vec scripts train new models, and some save them under the active run's `models/` directory. The AutoGluon scripts retain their original cleanup logic, with predictor paths confined to that new run. Historical predictors were copied as evidence and were never executed or modified.

No model files are included in the development commits. The private copy manifest records their original and current locations and hashes.
