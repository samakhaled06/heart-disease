# heart-disease
 Heart Disease Project (auto-generated)

## Structure
- `data/` : contains the uploaded dataset `heart_disease.csv`
- `scripts/` : data preprocessing and training scripts
- `notebooks/` : placeholder for notebook files
- `models/` : trained model(s) will be saved here
- `ui/` : Streamlit app
- `results/` : place to save results and plots
- `deployment/` : ngrok notes

## Quickstart
1. Create a Python environment and install requirements:

   ```bash
   pip install -r requirements.txt
   ```

2. Preprocess data:

   ```bash
   python scripts/data_preprocessing.py
   ```

3. Train model (this will save to `models/final_model.pkl`):

   ```bash
   python scripts/train_models.py
   ```

4. Run Streamlit UI:

   ```bash
   cd ui
   streamlit run app.py
   ```
   App runs at http://localhost:8501 by default.

## Ngrok deployment (local expose)

1. Install ngrok and run the Streamlit app as above.

2. In a new terminal, run:

   ```bash
   ngrok http 8501
   ```
3. Ngrok will provide a public URL you can share.


