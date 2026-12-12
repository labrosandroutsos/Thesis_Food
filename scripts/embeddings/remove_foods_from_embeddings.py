from thesis import paths
import pandas as pd
import numpy as np


def filter_path(size, window, *, filtered):
    """Choose matching input/output names without changing the historical filter."""
    folder, stem = {
        "master": ("embeddings_data", f"unified_embeddings_aggregated_{size}_{window}_sg0_neg15_ep10"),
        "local-averaged": ("embeddings_data", f"unified_embeddings_unified_model_{size}_{window}_averaged_taste"),
        "addition": ("embeddings", f"unified_embeddings_{size}_{window}"),
    }[paths.variant()]
    if filtered:
        return paths.write(f"data/processed/{folder}/filtered_embeddings/filtered_{stem}.pkl")
    return paths.read(f"data/processed/{folder}/final_{stem}.pkl")


if __name__ == "__main__":
    reorganized_clusters_path = paths.read('data/reference/clusters/filtered_reorganized_clusters.txt')

    # Load the presence-based clusters from the reorganized_clusters.txt file
    presence_clusters_dict = {}

    # with open(reorganized_clusters_path, 'r') as file:
    #     current_cluster = None
    #     for line in file:
    #         line = line.strip()
    #         if not line:  # Skip empty lines
    #             continue

    #         if line.startswith('Cluster'):
    #             current_cluster = line.split('Cluster ')[-1].strip(':')
    #             presence_clusters_dict[current_cluster] = []
    #         elif current_cluster is not None:  # Add food name to the current cluster
    #             presence_clusters_dict[current_cluster].append(line)

    with open(reorganized_clusters_path, 'r', encoding='utf-8') as file:
        current_cluster = None
        for line in file:
            if "Cluster" in line:
                current_cluster = int(line.strip().split(" ")[1].replace(":", ""))
                presence_clusters_dict[current_cluster] = []
            elif line.strip():  # Add food name to the current cluster
                presence_clusters_dict[current_cluster].append(line.strip())

    # Flatten the dictionary to get all food names
    all_foods_reorganized = {food for foods in presence_clusters_dict.values() for food in foods}
    print(all_foods_reorganized)
    print(len(all_foods_reorganized))

    df_foodb = pd.read_csv(paths.read('data/processed/compounds_presence/foodname_compound_presence_0_1.csv'), sep=';', index_col=0)

    print(df_foodb)

    final_df = df_foodb.rename(index={'Rosé wine': 'Rose wine'})

    filtered_df = final_df[final_df.index.isin(all_foods_reorganized)]

    print(filtered_df)

    # filtered_df.to_csv('compounds_presence/foodname_compound_presence_0_1_filtered.csv', sep=';', index=True)
    filtered_df_presence = pd.read_csv(paths.read('data/processed/compounds_presence/foodname_compound_presence_0_1_filtered.csv'), sep=';', index_col=0)
    print(filtered_df_presence)

    # Rename Dragée and Cupuaçu in the index if they exist
    if 'Dragée' in filtered_df_presence.index:
        filtered_df_presence = filtered_df_presence.rename(index={'Dragée': 'Dragee'})
    if 'Cupuaçu' in filtered_df_presence.index:
        filtered_df_presence = filtered_df_presence.rename(index={'Cupuaçu': 'Cupuacu'})

    print(final_df[final_df.index == 'Dragée'])
    print(final_df[final_df.index == 'Cupuaçu'])

    embedding_sizes = [50, 100, 150, 200, 250]
    window_sizes = [2, 3, 5, 7, 10]

    # Load the final unified embeddings and filter foods
    for size in embedding_sizes:
        for window in window_sizes:
            # final_df = pd.read_pickle(f'embeddings/final_unified_embeddings_{size}_{window}.pkl')
            final_df = pd.read_pickle(filter_path(size, window, filtered=False))

            print(final_df[final_df['food_name'] == 'Dragée'])
            print(final_df[final_df['food_name'] == 'Cupuaçu'])
            # # Replace 'Rosé wine' with 'Rose wine'
            final_df['food_name'] = final_df['food_name'].replace('Rosé wine', 'Rose wine')
            final_df['food_name'] = final_df['food_name'].replace('Dragée', 'Dragee')
            final_df['food_name'] = final_df['food_name'].replace('Cupuaçu', 'Cupuacu')

            print(final_df[final_df['food_name'] == 'Dragee'])
            print(final_df[final_df['food_name'] == 'Cupuacu'])
            all_foods_reorganized = set(filtered_df_presence.index)
            # Find missing foods
            missing_foods = all_foods_reorganized - set(final_df['food_name'])
            if missing_foods:
                print(f"\nFoods missing in {size} embeddings:")
                for food in missing_foods:
                    print(f"- {food}")

            # Keep only foods that are in all_foods_reorganized
            filtered_df = final_df[final_df['food_name'].isin(all_foods_reorganized)]

            print(filtered_df.shape)
            # Save the filtered dataframe
            filtered_df.to_pickle(filter_path(size, window, filtered=True))
            # filtered_df.to_pickle(f'embeddings/filtered_embeddings/filtered_unified_embeddings_{size}_{window}_sg0_neg15_ep10.pkl')
            print(f"\nSaved filtered embeddings for size {size}. Shape: {filtered_df.shape}")

    X_flat = np.array(final_df['unified_embedding'].tolist())
