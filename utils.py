import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import os

def perform_clustering(products):
    """
    Perform K-Means clustering on products based on price and stock.
    Returns products with cluster assignments and clustering metrics.
    """
    if not products:
        return [], {'silhouette_score': None, 'davies_bouldin_score': None}

    # Validasi jumlah data
    n_samples = len(products)
    if n_samples < 2:
        # Jika data kurang dari 2, tidak bisa clustering
        for product in products:
            product.cluster = 0  # Assign to single cluster
        return products, {'silhouette_score': None, 'davies_bouldin_score': None}

    # Tentukan n_clusters berdasarkan jumlah data
    n_clusters = min(3, n_samples)  # Maksimal 3 cluster, tapi tidak lebih dari jumlah data

    # Convert products to DataFrame
    data = []
    for product in products:
        data.append({
            'id': product.id,
            'name': product.name,
            'category': product.category,
            'price': product.price,
            'stock': product.stock
        })

    df = pd.DataFrame(data)

    # Prepare features for clustering
    features = df[['price', 'stock']].values

    # Standardize the features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Perform K-Means clustering dengan n_clusters yang disesuaikan
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(features_scaled)

    # Calculate clustering metrics hanya jika memungkinkan
    silhouette_avg = None
    dbi_score = None
    if n_samples > n_clusters and n_clusters > 1:
        try:
            silhouette_avg = silhouette_score(features_scaled, clusters)
            dbi_score = davies_bouldin_score(features_scaled, clusters)
        except:
            pass  # Jika gagal hitung metrics, biarkan None

    # Assign clusters back to products
    for i, product in enumerate(products):
        product.cluster = int(clusters[i])

    # Sort products by cluster for better visualization
    products.sort(key=lambda x: x.cluster)

    metrics = {
        'silhouette_score': round(silhouette_avg, 4) if silhouette_avg is not None else None,
        'davies_bouldin_score': round(dbi_score, 4) if dbi_score is not None else None
    }

    return products, metrics

def get_cluster_centers(products):
    """
    Calculate cluster centers for visualization.
    Returns centers in original scale.
    """
    if not products:
        return []

    # Convert products to DataFrame
    data = []
    for product in products:
        if product.cluster is not None:
            data.append({
                'price': product.price,
                'stock': product.stock,
                'cluster': product.cluster
            })

    if not data:
        return []

    df = pd.DataFrame(data)

    # Calculate centroids for each cluster
    centers = []
    for cluster_id in range(3):
        cluster_data = df[df['cluster'] == cluster_id]
        if not cluster_data.empty:
            center = {
                'price': cluster_data['price'].mean(),
                'stock': cluster_data['stock'].mean(),
                'cluster': cluster_id
            }
            centers.append(center)

    return centers

def process_csv_upload(filepath):
    """
    Process uploaded CSV file and return product data.
    """
    try:
        # Try different encodings if UTF-8 fails
        encodings_to_try = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']
        df = None

        for encoding in encodings_to_try:
            try:
                df = pd.read_csv(filepath, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue

        if df is None:
            raise ValueError("Unable to read CSV file. Please ensure it's a valid CSV file with proper encoding.")

        # Check if file is empty
        if df.empty:
            raise ValueError("CSV file is empty. Please provide a file with product data.")

        # Validate required columns (case insensitive)
        df_columns = [col.lower().strip() for col in df.columns]
        required_columns = ['name', 'category', 'price', 'stock']

        missing_columns = []
        for req_col in required_columns:
            if req_col not in df_columns:
                missing_columns.append(req_col)

        if missing_columns:
            available_cols = ', '.join(f'"{col}"' for col in df.columns.tolist())
            raise ValueError(f"CSV must contain columns: {', '.join(required_columns)}. Available columns: {available_cols}")

        # Map column names to standard names (case insensitive)
        column_mapping = {}
        for req_col in required_columns:
            for df_col in df.columns:
                if df_col.lower().strip() == req_col:
                    column_mapping[req_col] = df_col
                    break

        # Convert data types and validate
        products_data = []
        for index, row in df.iterrows():
            row_num = index + 2  # +2 because pandas is 0-indexed and header is row 1

            try:
                # Handle missing values
                name_val = row[column_mapping['name']]
                category_val = row[column_mapping['category']]
                price_val = row[column_mapping['price']]
                stock_val = row[column_mapping['stock']]

                # Check for NaN/None values
                if pd.isna(name_val) or str(name_val).strip() == '':
                    raise ValueError(f"Product name is required (row {row_num})")

                if pd.isna(category_val) or str(category_val).strip() == '':
                    raise ValueError(f"Category is required (row {row_num})")

                if pd.isna(price_val):
                    raise ValueError(f"Price is required (row {row_num})")

                if pd.isna(stock_val):
                    raise ValueError(f"Stock is required (row {row_num})")

                # Convert and validate data types
                name = str(name_val).strip()
                category = str(category_val).strip()

                # Handle price conversion with various formats
                price_str = str(price_val).strip()
                try:
                    # Remove common separators and convert
                    price_clean = price_str.replace(',', '').replace(' ', '').replace('Rp', '').replace('IDR', '').replace('idr', '')
                    price = float(price_clean)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid price format '{price_str}' for product '{name}' (row {row_num}). Price must be a number.")

                # Handle stock conversion
                stock_str = str(stock_val).strip()
                try:
                    stock_clean = stock_str.replace(',', '').replace(' ', '')
                    stock = int(float(stock_clean))
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid stock format '{stock_str}' for product '{name}' (row {row_num}). Stock must be a whole number.")

                # Business logic validation
                if price < 0:
                    raise ValueError(f"Price must be non-negative for product '{name}' (row {row_num})")

                if stock < 0:
                    raise ValueError(f"Stock must be non-negative for product '{name}' (row {row_num})")

                if len(name) > 200:
                    raise ValueError(f"Product name too long for '{name[:50]}...' (row {row_num}). Maximum 200 characters.")

                if len(category) > 100:
                    raise ValueError(f"Category name too long for '{category[:50]}...' (row {row_num}). Maximum 100 characters.")

                product = {
                    'name': name,
                    'category': category,
                    'price': price,
                    'stock': stock
                }

                products_data.append(product)

            except Exception as e:
                error_msg = str(e)
                if "row" not in error_msg:
                    error_msg = f"Error processing row {row_num}: {error_msg}"
                raise ValueError(error_msg)

        if not products_data:
            raise ValueError("No valid products found in CSV file. Please check your data format.")

        return products_data

    except pd.errors.EmptyDataError:
        raise ValueError("CSV file appears to be empty or corrupted")
    except pd.errors.ParserError as e:
        raise ValueError(f"CSV parsing error: {str(e)}. Please ensure the file is a valid CSV format.")
    except Exception as e:
        error_msg = str(e)
        if not error_msg.startswith("Error processing CSV file:"):
            error_msg = f"Error processing CSV file: {error_msg}"
        raise ValueError(error_msg)

def export_to_csv(products, filename="products_export.csv"):
    """
    Export products data to CSV file.
    Returns the filepath of the exported file.
    """
    # Ensure exports directory exists
    os.makedirs('exports', exist_ok=True)

    filepath = os.path.join('exports', filename)

    # Convert products to DataFrame
    data = []
    for product in products:
        data.append({
            'ID': product.id,
            'Name': product.name,
            'Category': product.category,
            'Price': product.price,
            'Stock': product.stock,
            'Priority_Level': get_priority_label(product.cluster)
        })

    df = pd.DataFrame(data)

    # Export to CSV
    df.to_csv(filepath, index=False)

    return filepath

def get_priority_label(cluster):
    """
    Get human-readable priority label for cluster.
    """
    if cluster == 0:
        return "High Priority"
    elif cluster == 1:
        return "Medium Priority"
    elif cluster == 2:
        return "Low Priority"
    else:
        return "Not Clustered"

def get_dashboard_stats(products):
    """
    Calculate dashboard statistics from products.
    """
    if not products:
        return {
            'total_products': 0,
            'total_categories': 0,
            'avg_price': 0,
            'total_stock': 0,
            'products': []
        }

    # Convert to DataFrame for easier calculations
    data = []
    categories = set()

    for product in products:
        data.append({
            'id': product.id,
            'name': product.name,
            'category': product.category,
            'price': product.price,
            'stock': product.stock,
            'cluster': product.cluster
        })
        categories.add(product.category)

    df = pd.DataFrame(data)

    stats = {
        'total_products': len(products),
        'total_categories': len(categories),
        'avg_price': df['price'].mean() if not df.empty else 0,
        'total_stock': df['stock'].sum() if not df.empty else 0,
        'products': products
    }

    return stats

def validate_product_data(name, category, price, stock):
    """
    Validate product data before saving.
    """
    errors = []

    if not name or not name.strip():
        errors.append("Product name is required")

    if not category or not category.strip():
        errors.append("Category is required")

    try:
        price_val = float(price)
        if price_val < 0:
            errors.append("Price must be non-negative")
    except (ValueError, TypeError):
        errors.append("Price must be a valid number")

    try:
        stock_val = int(stock)
        if stock_val < 0:
            errors.append("Stock must be non-negative")
    except (ValueError, TypeError):
        errors.append("Stock must be a valid integer")

    return errors

def calculate_optimal_clusters(features_scaled, max_clusters=10):
    """
    Calculate optimal number of clusters using elbow method.
    Returns recommended number of clusters.
    """
    distortions = []
    silhouette_scores = []

    for k in range(2, min(max_clusters + 1, len(features_scaled) + 1)):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(features_scaled)

        distortions.append(kmeans.inertia_)

        if len(features_scaled) > k:
            silhouette_avg = silhouette_score(features_scaled, kmeans.labels_)
            silhouette_scores.append(silhouette_avg)

    # Simple heuristic: look for elbow in distortion
    # For this app, we fix at 3 clusters as per requirements
    return 3
