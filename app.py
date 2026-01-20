from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from models import db, Product
from utils import perform_clustering, process_csv_upload, export_to_csv, get_dashboard_stats, get_cluster_centers
from kmeans_clustering_plot import generate_clustering_plot
import os
from werkzeug.utils import secure_filename

# Membuat folder instance jika belum ada
instance_path = os.path.join(os.getcwd(), 'instance')
os.makedirs(instance_path, exist_ok=True)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
# Path database yang aman untuk Windows
db_path = os.path.join(instance_path, 'products.db')
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{db_path}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'

db.init_app(app)

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('exports', exist_ok=True)

# Inisialisasi database
with app.app_context():
    db.create_all()
    print("Database dan tabel berhasil dibuat!")

@app.route('/')
def index():
    products = Product.query.all()
    stats = get_dashboard_stats(products)
    return render_template('index.html', stats=stats)

@app.route('/add_product', methods=['GET', 'POST'])
def add_product():
    if request.method == 'POST':
        name = request.form['name']
        category = request.form['category']
        price = float(request.form['price'])
        stock = int(request.form['stock'])

        product = Product(name=name, category=category, price=price, stock=stock)
        db.session.add(product)
        db.session.commit()

        flash('Product added successfully!', 'success')
        return redirect(url_for('index'))

    return render_template('add_product.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        print("Upload POST request received")  # Debug logging

        if 'file' not in request.files:
            print("No file in request.files")  # Debug logging
            flash('No file selected', 'error')
            return redirect(request.url)

        file = request.files['file']
        print(f"File received: {file.filename}")  # Debug logging

        if file.filename == '':
            print("Empty filename")  # Debug logging
            flash('No file selected', 'error')
            return redirect(request.url)

        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            print(f"Saving file to: {filepath}")  # Debug logging

            try:
                file.save(filepath)
                print("File saved successfully")  # Debug logging

                products_data = process_csv_upload(filepath)
                print(f"Processed {len(products_data)} products from CSV")  # Debug logging

                for product_data in products_data:
                    product = Product(**product_data)
                    db.session.add(product)

                db.session.commit()
                print("Products committed to database")  # Debug logging
                flash(f'Successfully uploaded {len(products_data)} products!', 'success')

                # Remove uploaded file
                os.remove(filepath)
                print("Uploaded file removed")  # Debug logging

            except Exception as e:
                print(f"Error processing file: {str(e)}")  # Debug logging
                import traceback
                traceback.print_exc()  # Print full traceback
                flash(f'Error processing file: {str(e)}', 'error')
                # Don't remove file if there was an error, so user can inspect it
                return redirect(request.url)

            return redirect(url_for('index'))

        else:
            print("File is not a CSV")  # Debug logging
            flash('Please upload a CSV file', 'error')

    return render_template('upload.html')

@app.route('/cluster')
def cluster():
    products = Product.query.all()

    if not products:
        flash('No products to cluster. Please add some products first.', 'warning')
        return redirect(url_for('index'))

    # Validasi jumlah produk
    if len(products) < 2:
        flash('Clustering requires at least 2 products. Please add more products.', 'error')
        return redirect(url_for('index'))

    try:
        # Perform clustering
        clustered_products, metrics = perform_clustering(products)

        # Update database with cluster assignments
        for product in clustered_products:
            db.session.merge(product)
        db.session.commit()

        # Get cluster centers for visualization
        centers = get_cluster_centers(clustered_products)

        # Generate clustering visualization plot
        plot_filename = generate_clustering_plot(clustered_products)

        return render_template('results.html', products=clustered_products, centers=centers, metrics=metrics, plot_filename=plot_filename)

    except Exception as e:
        # Tangani error yang tidak terduga
        flash(f'Error during clustering: {str(e)}. Please try again.', 'error')
        return redirect(url_for('index'))

@app.route('/export')
def export():
    products = Product.query.all()

    if not products:
        flash('No products to export.', 'warning')
        return redirect(url_for('index'))

    filename = 'products_export.csv'
    filepath = export_to_csv(products, filename)

    return send_file(filepath, as_attachment=True, download_name=filename)

@app.route('/edit/<int:id>', methods=['GET', 'POST'])
def edit_product(id):
    product = Product.query.get_or_404(id)

    if request.method == 'POST':
        product.name = request.form['name']
        product.category = request.form['category']
        product.price = float(request.form['price'])
        product.stock = int(request.form['stock'])

        db.session.commit()
        flash('Product updated successfully!', 'success')
        return redirect(url_for('index'))

    return render_template('edit_product.html', product=product)

@app.route('/delete/<int:id>')
def delete_product(id):
    product = Product.query.get_or_404(id)
    db.session.delete(product)
    db.session.commit()

    flash('Product deleted successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/api/products')
def api_products():
    products = Product.query.all()
    return jsonify([p.to_dict() for p in products])

@app.route('/api/cluster_data')
def api_cluster_data():
    products = Product.query.all()

    if not products:
        return jsonify({'error': 'No products found'})

    data = {
        'products': [p.to_dict() for p in products],
        'centers': get_cluster_centers(products)
    }

    return jsonify(data)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
