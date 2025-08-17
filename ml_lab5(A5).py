import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# Function to perform K-Means
def perform_kmeans(X_train, k):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    kmeans.fit(X_train)
    return kmeans

# Function to calculate clustering scores
def clustering_scores(X_train, labels):
    return {
        "Silhouette_Score": silhouette_score(X_train, labels),
        "CH_Score": calinski_harabasz_score(X_train, labels),
        "DB_Index": davies_bouldin_score(X_train, labels)
    }

if __name__ == "__main__":
    # Load dataset
    df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")
    drop_cols = ['cardio']
    drop_cols = [col for col in drop_cols if col in df.columns]
    X_cluster = df.drop(columns=drop_cols)

    # Perform clustering with k=2
    kmeans_a5 = perform_kmeans(X_cluster, 2)

    # Get evaluation scores
    scores_a5 = clustering_scores(X_cluster, kmeans_a5.labels_)
    print("A5 Clustering Scores:", scores_a5)
