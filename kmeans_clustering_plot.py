import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

def generate_clustering_plot(products, filename="clustering_plot.png"):
    """
    Generate clustering visualization plot from products data.
    Saves the plot as an image file.
    """
    if not products:
        return None

    # Convert products to DataFrame
    data = []
    for product in products:
        if product.cluster is not None:
            data.append({
                'name': product.name,
                'price': product.price,
                'stock': product.stock,
                'cluster': product.cluster
            })

    if not data:
        return None

    df = pd.DataFrame(data)

    # Prepare features for plotting (original scale)
    features = df[['price', 'stock']].values

    # Tentukan n_clusters berdasarkan cluster yang ada di data
    n_clusters = df['cluster'].nunique()
    if n_clusters < 1:
        n_clusters = 1

    # Standardize for clustering (but plot original scale)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Perform K-Means clustering dengan n_clusters yang sesuai
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(features_scaled)

    # Get centroids in original scale
    centroids_scaled = kmeans.cluster_centers_
    centroids = scaler.inverse_transform(centroids_scaled)

    # Create plot with modern styling
    try:
        plt.style.use('seaborn-v0_8')
    except:
        try:
            plt.style.use('seaborn')
        except:
            # Fallback to default style if seaborn not available
            plt.style.use('default')

    fig, ax = plt.subplots(figsize=(14, 10), facecolor='#f8f9fa')

    # Modern color palette
    colors = ['#dc3545', '#fd7e14', '#28a745']  # Bootstrap danger, warning, success colors
    cluster_names = ['High Priority', 'Medium Priority', 'Low Priority']

    # Plot data points for each cluster with enhanced styling
    for i in range(3):
        cluster_points = features[clusters == i]
        if len(cluster_points) > 0:
            # Create gradient effect with scatter
            ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
                      c=colors[i], label=cluster_names[i],
                      alpha=0.8, s=100, edgecolors='white', linewidth=1.5,
                      marker='o', zorder=3)

            # Add subtle shadow effect
            ax.scatter(cluster_points[:, 0], cluster_points[:, 1],
                      c='black', alpha=0.1, s=120, marker='o', zorder=2)

    # Plot centroids with enhanced styling
    ax.scatter(centroids[:, 0], centroids[:, 1],
              c='#007bff', marker='X', s=400, linewidths=2,
              edgecolors='white', label='Cluster Centers',
              alpha=0.9, zorder=4)

    # Add product names as annotations (only if not too many products)
    if len(products) <= 30:  # Reduced limit for cleaner look
        for product in products:
            if product.cluster is not None:
                ax.annotate(product.name[:12] + ('...' if len(product.name) > 12 else ''),
                           (product.price, product.stock),
                           xytext=(8, 8), textcoords='offset points',
                           fontsize=9, alpha=0.85, fontweight='medium',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8,
                                   edgecolor='none'))

    # Enhanced title and labels
    ax.set_title('Product Clustering Analysis\nPrice vs Stock Distribution',
                fontsize=18, fontweight='bold', pad=30, color='#2c3e50',
                fontfamily='sans-serif')
    ax.set_xlabel('Price (IDR)', fontsize=14, fontweight='medium', labelpad=15)
    ax.set_ylabel('Stock Quantity', fontsize=14, fontweight='medium', labelpad=15)

    # Enhanced grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, color='gray', zorder=1)

    # Enhanced legend
    legend = ax.legend(fontsize=12, loc='upper right', frameon=True,
                      fancybox=True, shadow=True, framealpha=0.9)
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor('#cccccc')

    # Format price axis with better formatting
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'Rp{x/1000:.0f}K' if x >= 1000 else f'Rp{x:.0f}'))

    # Add subtle background pattern
    ax.set_facecolor('#ffffff')

    # Adjust layout
    plt.tight_layout()

    # Add some statistics as text
    total_products = len(products)
    stats_text = f'Total Products: {total_products}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           fontsize=11, verticalalignment='top',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8,
                   edgecolor='none'))

    # Ensure static directory exists
    static_dir = 'static'
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)

    # Save plot
    filepath = os.path.join(static_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filename

# Example usage (for testing)
if __name__ == "__main__":
    # This would be called from the Flask app
    print("This module is meant to be imported by the Flask application.")
