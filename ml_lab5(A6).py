import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt

# Function to calculate clustering scores
def clustering_scores(X_train, labels):
    return {
        "Silhouette_Score": silhouette_score(X_train, labels),
        "CH_Score": calinski_harabasz_score(X_train, labels),
        "DB_Index": davies_bouldin_score(X_train, labels)
    }

# Function to evaluate clustering for multiple k values
def evaluate_k_range(X_train, k_values):
    results = {}
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto").fit(X_train)
        results[k] = clustering_scores(X_train, kmeans.labels_)
    return results

if __name__ == "__main__":
    # Load dataset
    df = pd.read_csv("Cardiovascular_Disease_Dataset.csv")
    drop_cols = ['cardio']
    drop_cols = [col for col in drop_cols if col in df.columns]
    X_cluster = df.drop(columns=drop_cols)

    k_values = range(2, 10)
    results_a6 = evaluate_k_range(X_cluster, k_values)

    # Plot silhouette scores
    silhouette_vals = [results_a6[k]['Silhouette_Score'] for k in k_values]
    plt.plot(k_values, silhouette_vals, marker='o')
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score vs k")
    plt.show()
