import pandas as pd
from sklearn.cluster import KMeans

# Function to perform K-Means clustering
def perform_kmeans(X_train, k):
    kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto")
    kmeans.fit(X_train)
    return kmeans

if __name__ == "__main__":
    # Load dataset
    df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")

    # Drop target if exists
    drop_cols = ['cardio']
    drop_cols = [col for col in drop_cols if col in df.columns]
    X_cluster = df.drop(columns=drop_cols)

    # Perform clustering with k=2
    kmeans_a4 = perform_kmeans(X_cluster, 2)

    print("Cluster Centers:\n", kmeans_a4.cluster_centers_)
    print("Labels:\n", kmeans_a4.labels_)
