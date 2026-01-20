# TODO: Fix K-Means Clustering Error

## Tasks
- [ ] Modify `perform_clustering` in `utils.py` to dynamically adjust `n_clusters` based on number of samples
- [ ] Add validation in `perform_clustering` to handle cases with < 2 samples
- [ ] Modify `generate_clustering_plot` in `kmeans_clustering_plot.py` to use dynamic `n_clusters`
- [ ] Add validation in `/cluster` route in `app.py` for insufficient data
- [x] Test the changes to ensure no crashes
