import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv("spotify.csv", index_col=0)
print(f"Total songs loaded: {len(df)}")

# ── 2. Clean ──────────────────────────────────────────────────────────────────
df = df.dropna(subset=["artists", "track_name", "album_name"])
df["artists"] = df["artists"].str.strip()

# ── 3. Separate seed artists (keep ALL of these) ──────────────────────────────
mask_seeds = df["artists"].str.contains("The Strokes|Regina Spektor", case=False, na=False)
seeds_df   = df[mask_seeds].copy()
other_df   = df[~mask_seeds].copy()

print(f"Seed songs (Strokes + Spektor): {len(seeds_df)}")
print(f"Other songs available: {len(other_df)}")

# ── 4. Sample 1000 other songs ────────────────────────────────────────────────
SAMPLE_SIZE = 3000
sampled_df = other_df.sample(n=min(SAMPLE_SIZE, len(other_df)), random_state=42)
combined_df = pd.concat([seeds_df, sampled_df]).drop_duplicates(subset=["track_id"]).reset_index(drop=True)
combined_df["song_id"] = combined_df.index.astype(str)

print(f"Total songs in graph: {len(combined_df)}")

# ── 5. Scale audio features ───────────────────────────────────────────────────
FEATURE_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

combined_df = combined_df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
combined_df["song_id"] = combined_df.index.astype(str)

scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(combined_df[FEATURE_COLS])

# ── 6. Compute cosine similarity & build edge list ────────────────────────────
SIMILARITY_THRESHOLD = 0.99  

sim_matrix = cosine_similarity(features_scaled)

rows, cols = np.where(sim_matrix >= SIMILARITY_THRESHOLD)
edges = [
    {
        "song_id_1": str(i),
        "song_id_2": str(j),
        "similarity": round(float(sim_matrix[i, j]), 4)
    }
    for i, j in zip(rows, cols)
    if i < j
]

edges_df = pd.DataFrame(edges)
print(f"Total edges: {len(edges_df)}")

# ── 7. Export ─────────────────────────────────────────────────────────────────
node_cols = ["song_id", "artists", "track_name", "album_name"] + FEATURE_COLS
combined_df[node_cols].to_csv("songs.csv", index=False)
edges_df.to_csv("edges.csv", index=False)

print("✅ Done! songs.csv and edges.csv are ready.")