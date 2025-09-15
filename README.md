## Ecommerce Pipeline Project

End-to-end data science project for an ecommerce domain using the Olist dataset. The repository includes data, trained models, an interactive app, and scaffolding for orchestration.

### Features
- Data exploration and transformations on Olist datasets
- Pretrained models (`.joblib`) for price, delivery, order status, churn, segmentation, recommendations, and review prediction
- Interactive app (Streamlit-style entry `Home.py`) for demos and insights
- Optional orchestration folder for Airflow DAGs

### Project structure
```
ecommerce-pipeline-project/
  airflow_dags/                # Optional: DAGs for orchestration (if using Airflow)
  app/                         # App-specific assets (e.g., styles, components)
    models/
    style.css
  data/                        # Raw and transformed CSVs
  docs/                        # Documentation and images
  load/                        # (Optional) Loading/ETL helpers
  models/                      # Trained model artifacts (.joblib)
  notebooks/                   # Jupyter notebooks for EDA/prototyping
  src/                         # Source code (config, utils, pipeline code)
  Home.py                      # App entry point (Streamlit-compatible)
  README.md                    # You are here
  venv/                        # Local Python virtual environment (Windows, Python 3.9)
```

### Prerequisites
- Python 3.9 (recommended to match bundled `venv`)
- Windows PowerShell or Command Prompt

If you prefer your own environment instead of the bundled `venv`, create one and install dependencies with `pip install -r requirements.txt`. The bundled `venv` already contains key packages like numpy, pandas, scikit-learn, and scipy for Windows/Python 3.9.

### Quick start (Windows)
1) Clone or open the project directory.

2) Activate the bundled virtual environment:
```powershell
# From the project root
./venv/Scripts/Activate.ps1
```

If PowerShell execution policy blocks activation, run PowerShell as Administrator and:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

3) Install dependencies (if using a fresh environment):
```powershell
pip install -r requirements.txt
```

4) Launch the interactive app (if using Streamlit):
```powershell
streamlit run Home.py
```

This should open a browser window with the app. If `streamlit` is not found, install it into the active environment:
```powershell
pip install streamlit
```

5) Explore data and models
- Data CSVs are under `data/`. A transformed sample `transformed_data.csv` is provided.
- Trained models are under `models/` and `app/models/` and can be loaded with `joblib`.

### Loading models in Python
```python
import joblib

price_model = joblib.load('models/price_model.joblib')
scaler = joblib.load('models/scaler.joblib')

# Example: X should be a pandas DataFrame/ndarray with the expected schema
# y_pred = price_model.predict(scaler.transform(X))
```

### Data
The project uses the Olist ecommerce datasets (customers, orders, order items, products, sellers, geolocation, payments, and reviews). Place CSVs in `data/` with the provided filenames. A translation file for product categories is also included.

Key files currently present:
- `data/olist_orders_dataset.csv`
- `data/olist_order_items_dataset.csv`
- `data/olist_order_payments_dataset.csv`
- `data/olist_order_reviews_dataset.csv`
- `data/olist_products_dataset.csv`
- `data/olist_customers_dataset.csv`
- `data/olist_sellers_dataset.csv`
- `data/olist_geolocation_dataset.csv`
- `data/product_category_name_translation.csv`
- `data/transformed_data.csv`

### Configuration
Project configuration and utilities live in `src/` and `src/config/`. Adjust paths or parameters there if needed.

### Optional: Airflow
If you want to orchestrate ETL or model refreshes:
1) Install Airflow in a separate environment following official docs for Windows via WSL or containers.
2) Copy or symlink DAGs from `airflow_dags/` into your Airflow `dags/` folder.
3) Start the Airflow services and enable the DAGs from the UI.

### Development
- Notebooks for experimentation are in `notebooks/`.
- Keep large artifacts out of Git by updating `.gitignore` as needed.
- Prefer placing reusable code in `src/` and referencing it from notebooks and the app.

### Common issues
- Streamlit command not found: ensure the environment is activated and install `streamlit` (`pip install streamlit`).
- DLL load/runtime errors on Windows: ensure your Python matches the prebuilt wheels (Python 3.9 here) and reinstall packages in a clean venv if needed.
- Permissions on activation: set PowerShell execution policy as shown above.

### Suggested improvements
- Add data processing scripts under `src/` and a CLI entrypoint
- Add unit tests for data transforms and model loaders
- Containerize app and pipelines (Docker) and provide `docker-compose.yml`
- Flesh out `airflow_dags/` with scheduled ingestion and retraining jobs

### License
Specify your preferred license (e.g., MIT) in a `LICENSE` file.


