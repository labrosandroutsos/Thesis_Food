from thesis import paths
from gensim.models import Word2Vec
import pandas as pd
import numpy as np
import ast

def concatenate_embeddings(row, vector_size, aggregation_method='sum'): # Default to sum for this version
    # Extract embeddings from the row
    bitter_embedding_list = row['compound_embeddings_bitter']
    sweet_embedding_list = row['compound_embeddings_sweet']
    umami_embedding_list = row['compound_embeddings_umami']
    other_embedding_list = row['compound_embeddings_other']

    # Initialize accumulators for each taste embedding
    food_bitter = np.zeros(vector_size)
    food_sweet = np.zeros(vector_size)
    food_umami = np.zeros(vector_size)
    food_other = np.zeros(vector_size)

    # --- Summation Aggregation ---
    if bitter_embedding_list.size > 0:
        if aggregation_method == 'sum':
            food_bitter = np.sum(bitter_embedding_list, axis=0)
        elif aggregation_method == 'average': # Kept for potential future use but not default
            food_bitter = np.mean(bitter_embedding_list, axis=0)
        elif aggregation_method == 'max': # Kept for potential future use
            food_bitter = np.max(bitter_embedding_list, axis=0)
        # Default to sum if somehow an invalid method is passed for this focused version
        else:
            food_bitter = np.sum(bitter_embedding_list, axis=0)

    if sweet_embedding_list.size > 0:
        if aggregation_method == 'sum':
            food_sweet = np.sum(sweet_embedding_list, axis=0)
        elif aggregation_method == 'average':
            food_sweet = np.mean(sweet_embedding_list, axis=0)
        elif aggregation_method == 'max':
            food_sweet = np.max(sweet_embedding_list, axis=0)
        else:
            food_sweet = np.sum(sweet_embedding_list, axis=0)

    if umami_embedding_list.size > 0:
        if aggregation_method == 'sum':
            food_umami = np.sum(umami_embedding_list, axis=0)
        elif aggregation_method == 'average':
            food_umami = np.mean(umami_embedding_list, axis=0)
        elif aggregation_method == 'max':
            food_umami = np.max(umami_embedding_list, axis=0)
        else:
            food_umami = np.sum(umami_embedding_list, axis=0)

    if other_embedding_list.size > 0:
        if aggregation_method == 'sum':
            food_other = np.sum(other_embedding_list, axis=0)
        elif aggregation_method == 'average':
            food_other = np.mean(other_embedding_list, axis=0)
        elif aggregation_method == 'max':
            food_other = np.max(other_embedding_list, axis=0)
        else:
            food_other = np.sum(other_embedding_list, axis=0)

    food_all = np.concatenate((food_bitter, food_sweet, food_umami, food_other), axis=None)
    return food_all


if __name__ == "__main__":
    df_food_dict_bitter = pd.read_csv(paths.read('data/processed/ordered_compounds/ordered_compounds_per_food_bitter.csv'), sep=';')
    df_food_dict_sweet = pd.read_csv(paths.read('data/processed/ordered_compounds/ordered_compounds_per_food_sweet.csv'), sep=';')
    df_food_dict_umami = pd.read_csv(paths.read('data/processed/ordered_compounds/ordered_compounds_per_food_umami.csv'), sep=';')
    df_food_dict_other = pd.read_csv(paths.read('data/processed/ordered_compounds/ordered_compounds_per_food_other.csv'), sep=';')
    # print(df_food_dict_other[['food_name', 'sorted_compounds']].head())

    # Prepare the data: List of lists (sentences) for each taste
    df_food_dict_bitter['sorted_compounds'] = df_food_dict_bitter['sorted_compounds'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    sentences_bitter = df_food_dict_bitter['sorted_compounds'].tolist()

    df_food_dict_sweet['sorted_compounds'] = df_food_dict_sweet['sorted_compounds'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    sentences_sweet = df_food_dict_sweet['sorted_compounds'].tolist()

    df_food_dict_umami['sorted_compounds'] = df_food_dict_umami['sorted_compounds'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    sentences_umami = df_food_dict_umami['sorted_compounds'].tolist()

    df_food_dict_other['sorted_compounds'] = df_food_dict_other['sorted_compounds'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    sentences_other = df_food_dict_other['sorted_compounds'].tolist()

    # Combine all sentences for a unified model
    all_sentences = sentences_bitter + sentences_sweet + sentences_umami + sentences_other
    print(f"Total number of sentences for unified model: {len(all_sentences)}")

# Step 2: Get embeddings for each compound in sorted_compounds using a single model
def get_compound_embeddings(model, compounds):
    embeddings = []
    for compound in compounds:
        if compound in model.wv:
            embeddings.append(model.wv[compound])
        else:
            # Optionally: Log missing compounds
            # print(f"Compound '{compound}' not in vocabulary.")
            embeddings.append(np.zeros(model.vector_size))
    return np.array(embeddings)

# Configuration for different models
if __name__ == "__main__":
    embedding_sizes = [50, 100, 150, 200, 250]
    window_sizes = [2, 3, 5, 7, 10]

    # Choose aggregation method: 'average', 'sum', 'max'
    current_aggregation_method = 'sum'
    # current_aggregation_method = 'average'

    # New Word2Vec hyperparameters to tune
    sg_val = 0  # 0 for CBOW, 1 for Skip-gram
    epochs_val = 20 # Number of training epochs
    min_count_val = 1 # Minimum frequency of a compound to be included

    # Train models with different configurations
    for embedding_size in embedding_sizes:
        for window_size in window_sizes:
            # Make copies of the original dataframes for this iteration
            df_bitter_tmp = df_food_dict_bitter.copy()
            df_sweet_tmp  = df_food_dict_sweet.copy()
            df_umami_tmp  = df_food_dict_umami.copy()
            df_other_tmp  = df_food_dict_other.copy()

            print(f"Training unified model with embedding_size={embedding_size}, window_size={window_size}, min_count={min_count_val}, sg={sg_val}, epochs={epochs_val}")

            # Train a single Word2Vec model on all combined sentences with new hyperparameters
            unified_model = Word2Vec(all_sentences,
                                     vector_size=embedding_size,
                                     window=window_size,
                                     sg=sg_val,
                                     epochs=epochs_val,
                                     min_count=min_count_val,
                                     workers=12)

            # Save the unified model (model itself is independent of this taste aggregation step)
            unified_model.save(paths.write(f"models/word2vec_unified_sg{sg_val}_ep{epochs_val}_mc{min_count_val}_{embedding_size}_{window_size}.model"))

            # Drop existing embedding columns if they exist (from previous runs or potential merges)
            # It's safer to work with copies within the loop
            if 'compound_embeddings_bitter' in df_bitter_tmp.columns:
                df_bitter_tmp = df_bitter_tmp.drop(columns='compound_embeddings_bitter')
            if 'compound_embeddings_sweet' in df_sweet_tmp.columns:
                df_sweet_tmp = df_sweet_tmp.drop(columns='compound_embeddings_sweet')
            if 'compound_embeddings_umami' in df_umami_tmp.columns:
                df_umami_tmp = df_umami_tmp.drop(columns='compound_embeddings_umami')
            if 'compound_embeddings_other' in df_other_tmp.columns:
                df_other_tmp = df_other_tmp.drop(columns='compound_embeddings_other')
            if 'taste_embedding' in df_bitter_tmp.columns: # Also remove intermediate column name
                 df_bitter_tmp = df_bitter_tmp.drop(columns='taste_embedding')
            if 'taste_embedding' in df_sweet_tmp.columns:
                 df_sweet_tmp = df_sweet_tmp.drop(columns='taste_embedding')
            if 'taste_embedding' in df_umami_tmp.columns:
                 df_umami_tmp = df_umami_tmp.drop(columns='taste_embedding')
            if 'taste_embedding' in df_other_tmp.columns:
                 df_other_tmp = df_other_tmp.drop(columns='taste_embedding')

            # Get embeddings for each taste using the *unified* model
            df_bitter_tmp['compound_embeddings_bitter'] = df_bitter_tmp['sorted_compounds'].apply(
                lambda x: get_compound_embeddings(unified_model, x))
            df_sweet_tmp['compound_embeddings_sweet'] = df_sweet_tmp['sorted_compounds'].apply(
                lambda x: get_compound_embeddings(unified_model, x))
            df_umami_tmp['compound_embeddings_umami'] = df_umami_tmp['sorted_compounds'].apply(
                lambda x: get_compound_embeddings(unified_model, x))
            df_other_tmp['compound_embeddings_other'] = df_other_tmp['sorted_compounds'].apply(
                lambda x: get_compound_embeddings(unified_model, x))

            # Merging the four DataFrames on 'food_name' using the temporary dataframes
            # Ensure we only merge the necessary columns to avoid duplicate data
            merged_df = pd.merge(df_bitter_tmp[['food_name', 'compound_embeddings_bitter']],
                                df_sweet_tmp[['food_name', 'compound_embeddings_sweet']],
                                on='food_name')

            merged_df = pd.merge(merged_df, df_umami_tmp[['food_name', 'compound_embeddings_umami']],
                                on='food_name')

            merged_df = pd.merge(merged_df, df_other_tmp[['food_name', 'compound_embeddings_other']],
                                on='food_name')

            # Apply the aggregation function, explicitly passing the chosen method
            merged_df['aggregated_compound_embedding'] = merged_df.apply(
                concatenate_embeddings,
                args=(embedding_size, current_aggregation_method),
                axis=1
            )

            # Rename the final embedding column for clarity
            food_embeddings = merged_df.rename(columns={'aggregated_compound_embedding': 'unified_embedding'})

            # Final DataFrame with food_name and unified embeddings
            final_df = food_embeddings[['food_name', 'unified_embedding']]

            # Print or Save the Final Unified DataFrame
            print(final_df.head())
            print(f"Final DataFrame shape: {final_df.shape}")

            # Save the final embeddings with a naming convention reflecting the aggregation method used and model params
            final_df.to_pickle(paths.write(f'data/processed/embeddings_data/final_unified_embeddings_unified_model_sg{sg_val}_ep{epochs_val}_mc{min_count_val}_{embedding_size}_{window_size}_{current_aggregation_method}_taste.pkl'))

# --- Rest of the script (commented out analysis/checks) can remain as is ---
# keep the first ten rows
# import ast
# df_food_dict_other['sorted_compounds'] = df_food_dict_other['sorted_compounds'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

# first_compound_abalone = df_food_dict_other.loc[df_food_dict_other['food_name'] == 'Abalone', 'sorted_compounds'].values[0][0]
# first_compound_acorn = df_food_dict_other.loc[df_food_dict_other['food_name'] == 'Acorn squash', 'sorted_compounds'].values[0][0]

# print("First compound for Abalone:", first_compound_abalone)
# print("First compound for Acorn squash:", first_compound_acorn)

# # Print their embeddings
# if first_compound_abalone in model_other.wv and first_compound_acorn in model_other.wv:
#     print("Embedding for first compound in Abalone:", model_other.wv[first_compound_abalone])
#     print("Embedding for first compound in Acorn squash:", model_other.wv[first_compound_acorn])
# else:
#     print("One or both compounds are not found in the Word2Vec vocabulary.")

# # Check the size of the Word2Vec vocabulary
# print(f"Vocabulary size: {len(model_other.wv.key_to_index)}")

# Check a few random compound embeddings
# random_compounds = list(model_other.wv.key_to_index.keys())[:5]  # Get 5 random compounds from the vocabulary
# for compound in random_compounds:
#     print(f"Embedding for {compound}: {model_other.wv[compound]}")

# df_food_dict_other = df_food_dict_other.head(10)
# df_food_dict_other['taste_embedding'] = df_food_dict_other['sorted_compounds'].apply(lambda x: get_compound_embeddings(model_other, x))

# check if the first 5 rows have the same value at taste_embedding column.. Use equator =
# print(df_food_dict_other['taste_embedding'][0] == df_food_dict_other['taste_embedding'][1] == df_food_dict_other['taste_embedding'][2] == df_food_dict_other['taste_embedding'][3] == df_food_dict_other['taste_embedding'][4])

# model_other.save("models/word2vec_other_correct_150.model")
# df_food_dict_other.to_csv('embeddings/df_food_dict_other_embeddings_correct.csv', index=False, sep=';')

# df_food_dict_other[['food_name', 'taste_embedding']].to_pickle('embedding_data_other_150.pkl')

# Save the Word2Vec models for each taste

# Save each DataFrame with embeddings to a CSV file

# Now each food has a list of embeddings (one for each compound)
# print(df_food_dict[['food_name', 'compound_embeddings']])
