# Urban Heat Island (UHI) & Energy Demand Prediction System

A state-of-the-art AI system for sustainable urban planning, built for the Skills4Future Foundation context.

## Features
- **Multi-modal Synthetic Data Generation**: Simulates Landsat 8/9, Urban Morphology, and Weather data.
- **Advanced Machine Learning**: Stacking Ensemble (XGBoost, LightGBM, Random Forest) with Spatial Cross-Validation.
- **Explainable AI**: SHAP analysis for model transparency.
- **Interactive Dashboard**: Streamlit app for "What-If" scenario planning (Greening, Cool Roofs, Density reduction).
- **Physics-Guided**: Energy demand estimation based on thermal physics and ML predictions.

## Project Structure
```
uhi_prediction_system/
├── src/
│   ├── data/          # Ingestion & Generation
│   ├── features/      # Spatial & Environmental Indices
│   ├── models/        # Training, Stacking, Optuna
│   ├── simulation/    # What-If Logic
│   └── visualization/ # Streamlit App
├── main.py            # CLI Pipeline
└── requirements.txt
```

## How to Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Pipeline (Data Gen -> Train -> Evaluate)**
   ```bash
   python main.py --tune
   ```

3. **Launch the Dashboard**
   ```bash
   streamlit run src/visualization/app.py
   ```
   Navigate to the URL provided (usually http://localhost:8501).

## Sustainability & Skills4Future Alignment
This project demonstrates:
- **Green Skilling**: Application of coding for environmental impact.
- **AI Ethics**: Using explainable AI (SHAP) to understand black-box models.
- **Data Analytics**: Handling complex geospatial data structures.
