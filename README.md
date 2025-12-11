# Car Selling Price Predictor 🚗

A machine learning web application built with Streamlit that predicts car selling prices using a Decision Tree Regression model.

## Model Performance

- **R² Score:** 0.86 (86% accuracy)
- **Algorithm:** Decision Tree Regressor
- **Dataset:** CarEkho - Indian used car prices

## Features Used

1. **Year** - Manufacturing year of the car
2. **Present Price** - Current market price (in lakhs)
3. **Kilometers Driven** - Total distance traveled
4. **Fuel Type** - Petrol, Diesel, CNG, LPG
5. **Seller Type** - Individual or Dealer
6. **Transmission** - Manual or Automatic
7. **Owner** - Number of previous owners

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## Usage

### Tab 1: Prediction 🎯

1. Use the sidebar to input car features:

   - Select the year of manufacture
   - Enter present price in lakhs
   - Input kilometers driven
   - Choose fuel type
   - Select seller type (Dealer/Individual)
   - Select transmission type (Manual/Automatic)
   - Specify number of previous owners

2. Click the **"🔮 Predict Price"** button

3. View the predicted selling price with:
   - Price in lakhs
   - Model confidence score
   - Depreciation amount
   - Price retention percentage
   - Car age

### Tab 2: Data Explorer 📊

- View the first 10 records of the dataset
- Check statistical summary of the data
- Verify data quality (missing values)
- Explore categorical features

### Tab 3: About ℹ️

- Learn about the model architecture
- Understand feature descriptions
- Get tips for best predictions
- See sample predictions

## Project Structure

```
regression/
├── Selling_Price_Predictor.ipynb    # Original ML model notebook
├── cardekho_data.csv                 # Dataset with 301 records
├── app.py                            # Streamlit application
├── requirements.txt                  # Project dependencies
└── README.md                         # This file
```

## Model Information

### Algorithm: Decision Tree Regressor

- **Advantages:**

  - Captures non-linear relationships
  - Handles mixed data types (categorical & numerical)
  - Interpretable decision rules
  - No feature scaling required

- **Performance:**
  - R² Score: 0.86 (explains 86% of price variance)
  - Trained on 241 samples (80% of data)
  - Tested on 60 samples (20% of data)

### Data Preprocessing

1. Removed duplicate records
2. Encoded categorical variables (Fuel Type, Seller Type, Transmission)
3. Split data into training (80%) and testing (20%) sets
4. Used Decision Tree Regressor with optimized hyperparameters

## Example Predictions

For a 2015 Maruti Swift with:

- Present Price: ₹6.87 lakhs
- Kilometers Driven: 42,450 km
- Fuel: Diesel
- Seller: Dealer
- Transmission: Manual
- Owner: 0 (First owner)

**Predicted Selling Price:** ₹4.60 lakhs (approximately)

## Tips for Accurate Predictions

1. ✓ Use realistic values for your car's features
2. ✓ Consider regional market conditions
3. ✓ Compare predictions with actual market prices
4. ✓ The model works best for cars 2-20 years old
5. ✓ Use current market data for better accuracy

## Dataset Information

- **Source:** CarEkho (Indian used car marketplace)
- **Total Records:** 301 cars
- **Features:** 9 columns
- **Target Variable:** Selling Price (in lakhs)
- **No Missing Values:** ✓ Clean dataset

## Troubleshooting

### Issue: "cardekho_data.csv not found"

**Solution:** Ensure the CSV file is in the same directory as `app.py`

### Issue: Module not found

**Solution:** Run `pip install -r requirements.txt` again

### Issue: Slow predictions

**Solution:** First prediction loads the model into memory. Subsequent predictions will be faster.

## Requirements

- streamlit >= 1.28.1
- pandas >= 2.0.3
- numpy >= 1.24.3
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.2
- seaborn >= 0.12.2

## Performance Metrics

- **R² Score (Test Set):** 0.86
- **Mean Absolute Error:** ~0.50 lakhs
- **Model Training Time:** < 1 second
- **Prediction Time:** < 10ms per sample

## Future Improvements

- [ ] Add more advanced ensemble models
- [ ] Implement cross-validation results
- [ ] Add feature importance visualization
- [ ] Create prediction confidence intervals
- [ ] Add historical price trends
- [ ] Implement model comparison dashboard

## Author

Created for Machine Learning Learning Path - Decision Tree Regression Project

## License

MIT License - Feel free to use and modify

## Contact & Support

For questions or issues, please refer to the original notebook: `Selling_Price_Predictor.ipynb`

---

**Last Updated:** December 11, 2025
**Model Accuracy:** 86% (R² Score)
