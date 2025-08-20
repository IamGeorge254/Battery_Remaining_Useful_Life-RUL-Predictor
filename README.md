# Battery RUL Prediction  

This project predicts the **Remaining Useful Life (RUL)** of batteries using **machine learning**.  
The model was trained on features derived from battery cycling data, and an interactive **Streamlit app** was built to allow users to input sensor values and get RUL predictions in real time.  

👉 **Try the Web App here:** [Battery RUL Predictor](https://batteryremainingusefullife-rul-predictor-dqe72dmvivpvk8ocwywe8.streamlit.app/)  

---

## Project Workflow  

### 1. Data Collection & Preparation  
- **Dataset:** Cycling data from 14 NMC-LCO 18650 batteries (Hawaii Natural Energy Institute).  
- Extracted features from **voltage, current, and cycle behavior** (e.g., discharge time, charging time, voltage drops).  
- **Target variable:** Remaining Useful Life (RUL) in cycles.  

### 2. Model Building  
- Loaded dataset in **Google Colab** for preprocessing and modeling.  
- Performed **feature engineering** by dropping highly correlated features to reduce multicollinearity.  
- Applied **Robust Scaler** for feature scaling.  
- Split dataset into **training and testing sets**.  
- Trained multiple models:  
  - Linear Regression  
  - SVM  
  - **K-Nearest Neighbors (KNN)**  
- **KNN achieved the best performance** and was selected as the final model.  

### 3. Web Application  
- Built an interactive **Streamlit app**.  
- Users can input sensor values such as:  
  - Discharge time  
  - Voltage levels  
  - Charging time  
- The app **predicts Remaining Useful Life (RUL)** of the battery.  
- Results are displayed with **health indicators**:  
  - ✅ Healthy  
  - ⚠️ Warning  
  - ❌ Critical  

---
