#!/usr/bin/env python3
"""
Test script to verify K-Means clustering fixes.
Tests the perform_clustering function with various scenarios.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import perform_clustering

class MockProduct:
    """Mock product class for testing"""
    def __init__(self, id, name, category, price, stock):
        self.id = id
        self.name = name
        self.category = category
        self.price = price
        self.stock = stock
        self.cluster = None

def test_clustering_scenarios():
    """Test various clustering scenarios"""

    print("Testing K-Means Clustering Fixes")
    print("=" * 40)

    # Test 1: Empty data
    print("\n1. Testing with empty data...")
    products, metrics = perform_clustering([])
    assert products == [], "Empty data should return empty list"
    assert metrics['silhouette_score'] is None, "Empty data should have None metrics"
    print("✓ Empty data test passed")

    # Test 2: Single product
    print("\n2. Testing with single product...")
    single_product = [MockProduct(1, "Test Product", "Test", 100.0, 10)]
    products, metrics = perform_clustering(single_product)
    assert len(products) == 1, "Should return 1 product"
    assert products[0].cluster == 0, "Single product should be in cluster 0"
    assert metrics['silhouette_score'] is None, "Single product should have None metrics"
    print("✓ Single product test passed")

    # Test 3: Two products
    print("\n3. Testing with two products...")
    two_products = [
        MockProduct(1, "Product A", "Cat A", 100.0, 10),
        MockProduct(2, "Product B", "Cat B", 200.0, 20)
    ]
    products, metrics = perform_clustering(two_products)
    assert len(products) == 2, "Should return 2 products"
    assert all(p.cluster is not None for p in products), "All products should have cluster assigned"
    assert metrics['silhouette_score'] is None, "Two products should have None silhouette score"
    print("✓ Two products test passed")

    # Test 4: Three products
    print("\n4. Testing with three products...")
    three_products = [
        MockProduct(1, "Product A", "Cat A", 100.0, 10),
        MockProduct(2, "Product B", "Cat B", 200.0, 20),
        MockProduct(3, "Product C", "Cat C", 150.0, 15)
    ]
    products, metrics = perform_clustering(three_products)
    assert len(products) == 3, "Should return 3 products"
    assert all(p.cluster is not None for p in products), "All products should have cluster assigned"
    assert metrics['silhouette_score'] is not None, "Three products should have silhouette score"
    print("✓ Three products test passed")

    # Test 5: Four products (should use max 3 clusters)
    print("\n5. Testing with four products...")
    four_products = [
        MockProduct(1, "Product A", "Cat A", 100.0, 10),
        MockProduct(2, "Product B", "Cat B", 200.0, 20),
        MockProduct(3, "Product C", "Cat C", 150.0, 15),
        MockProduct(4, "Product D", "Cat D", 300.0, 30)
    ]
    products, metrics = perform_clustering(four_products)
    assert len(products) == 4, "Should return 4 products"
    assert all(p.cluster is not None for p in products), "All products should have cluster assigned"
    assert metrics['silhouette_score'] is not None, "Four products should have silhouette score"
    print("✓ Four products test passed")

    print("\n" + "=" * 40)
    print("All tests passed! ✅")
    print("K-Means clustering fixes are working correctly.")

if __name__ == "__main__":
    test_clustering_scenarios()
