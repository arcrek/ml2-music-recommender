# Presentation Script: Clustering and Bi-clustering Approaches for Music Recommendation

- **Slides:** `report/slides.pdf` (12 slides, ~820 spoken words, comfortable 9-10 min pace)

## Slide 1 - Title (0:00 - 0:20)
Hello everyone. Today we present *Clustering and Bi-clustering Approaches for Music Recommendation*. We build a content-based system on 13,129 tracks from the Free Music Archive, using 155 audio features across 12 genres to retrieve Top-10 similar songs.

## Slide 2 - Introduction, Motivation, and Contributions (0:20 - 1:15)
Most music services rely on user listening history, which fails on new or independent cold-start songs. Content-based recommendation solves this by matching audio features directly.
A full Cosine KNN search scans the entire catalog for every query. Clustering narrows the search to one group of songs, while co-clustering groups songs and audio features together so we can explain each cluster.
Our main contributions are merging four FMA tables with full multi-genre label recovery, preparing three clean feature tables, and comparing Cosine KNN, Ward AHC, and Spectral Co-clustering across three evaluation layers.

## Slide 3 - Data Analysis: Catalog and Genre Structure (1:15 - 2:05)
Joining four FMA tables gives 13,129 tracks from 2,876 artists and 2,441 albums. Nearly 90% of tracks share an artist with another song, which causes 11.5% same-artist hits if unfiltered.
For labels, 9,355 tracks have a single primary genre across 12 classes, led by Rock at 41.6% and Electronic at 23.2%. The remaining 3,774 tracks span multiple genres, and we recover 100% of their root genres from the FMA genre tree.

## Slide 4 - Data Analysis: Feature Statistics and PCA (2:05 - 2:55)
Our statistical analysis reveals three key patterns. First, scales and outliers vary widely, from tempo up to 251 BPM down to speechiness near 0.05, so clipping and scaling are required.
Second, features are skewed: instrumentalness has a high median of 0.838, and play counts range from a median of 694 up to 543,000, showing that audio retrieval avoids popularity bias.
Third, 55 PCA components retain 90.24% of total variance, while the 2D scatter plot overlaps heavily, confirming that we need all 55 components.

## Slide 5 - Project Process: Feature Cleaning and Representations (2:55 - 3:45)
We start with 8 EchoNest descriptors and 148 Librosa mean and standard deviation statistics across 11 acoustic families.
We clean them in three steps: 1%-99% percentile clipping, a zero-variance check, and a 0.95 correlation filter that drops one redundant roll-off feature, leaving 155 clean descriptors.
From this label-free table, we build three matrices: Z-score standardized features for Cosine KNN, 55-D PCA features for Ward AHC, and 0-1 Min-Max features for Spectral Co-clustering.

## Slide 6 - Project Process: Cosine KNN and Ward AHC (3:45 - 4:35)
Cosine KNN normalizes all 155-feature vectors and compares the query against all 13,129 tracks.
Ward AHC groups songs bottom-up on the 55 PCA features while minimizing within-cluster variance growth. Unlike average-linkage clustering, which chained into one giant group, Ward creates 12 balanced clusters of 350 to 1,961 tracks, as shown in the dendrogram. At query time, we search only inside the query's cluster, using nearest-centroid fallback if needed.

## Slide 7 - Project Process: Spectral Co-Clustering (4:35 - 5:25)
Spectral Co-clustering treats the 0-1 feature table as a bipartite graph between tracks and features.
First, it balances weights by row and column totals. Second, it uses SVD to embed tracks and features into a shared low-dimensional space. Third, K-Means groups tracks and features together into 12 paired co-clusters, shown in the heatmap.
For retrieval, we rank songs inside the query's cluster using zero-centered Z-score Cosine similarity.

## Slide 8 - Experiments: Protocol and Cluster Selection (5:25 - 6:15)
We use FMA's artist-disjoint split, giving 886 validation queries from 175 artists and 849 test queries from 169 separate artists.
We evaluate both Standard Top-10 and Artist-Excluded Top-10, which removes all songs by the query's artist.
Sweeping 8 to 48 clusters on validation, both Ward AHC and Spectral Co-clustering peak naturally at 12 clusters, matching the 12 primary genres without supervision.

## Slide 9 - Experiments: Complexity and Running Time (6:15 - 7:10)
In training, Ward AHC is quadratic because it computes 86 million track pairs in 6.97 seconds. Spectral Co-clustering scales linearly via low-rank SVD and fits in 2.03 seconds - 3.44 times faster.
In retrieval, clustering shrinks the search pool roughly tenfold. Ward speeds up queries by 4.48 times and Spectral by 3.60 times, with zero fallback calls needed. Offline indexing pays back after about 17,100 queries for Spectral and 55,200 for Ward.

## Slide 10 - Evaluation: Core Test Results (7:10 - 8:10)
We evaluate six core metrics: Davies-Bouldin for internal compactness, Purity and NMI for genre alignment, and Standard P@10, Artist-Excluded P@10, and Coverage@10 for recommendations.
Spectral forms tighter clusters (DB 3.499), while Ward reaches slightly higher genre purity (55.15%).
In Standard P@10, full KNN leads slightly at 60.20%. Once same-artist shortcuts are excluded, Ward AHC reaches 55.43%, matching full KNN at 55.36%, with 39.48% catalog coverage and 4.48x faster queries.

## Slide 11 - Evaluation: Feature Ablation and Genre Analysis (8:10 - 9:05)
On the left, adding the 147 Librosa features to the 8 EchoNest features improves Artist-Excluded precision by 8.0 to 8.5 percentage points across all models.
On the right, accuracy is high on distinct or large genres like Old-Time (96%), Rock (67%), and Electronic (68%), but lower on Pop (19%) due to style overlap and on tiny test genres. Co-cluster profiles also separate bright electronic songs, high-energy rock, and acoustic folk clearly.

## Slide 12 - Limitations, Perspectives, and Takeaways (9:05 - 10:00)
Our current limits are a fixed catalog index, static mean/std summaries that lose song structure, and genre as a rough taste proxy. Future work includes fast centroid routing for new tracks, top-2 cluster probing near borders, scaling Spectral Co-clustering to 100K+ songs with CLAP embeddings, and hybrid playlist co-clustering.
To conclude: Cosine KNN suits small unindexed catalogs, Ward AHC gives the fastest queries and widest coverage, and Spectral Co-clustering trains 3.4x faster with clear Track-by-Feature explanations. Thank you, and we welcome your questions.

## Quick Q&A Notes
- **Why 13,129 tracks instead of 106K?** Only 13,129 FMA tracks have complete EchoNest descriptors (`tempo`, `energy`, `acousticness`, `instrumentalness`).
- **Why does Ward slightly beat KNN (55.43% vs. 55.36%) after artist exclusion?** 55-D PCA removes tail noise and Ward clusters filter out cross-genre false neighbors (a 6-hit difference means tied accuracy at 4.48x speed).
- **When choose Spectral over Ward?** On 100K+ catalogs (where Ward's quadratic distance matrix runs out of memory) or when feature-level cluster explanations are needed.
