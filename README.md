# Covid19_Project

## Overview
This project analyzes COVID-19 patient data from the Mexican government to predict patient risk levels using machine learning. The dataset contains over 1 million unique patients with 21 features including demographics, medical conditions, and outcomes.

## Author
Jake Laurie

## Project Goals
- Perform exploratory data analysis on COVID-19 patient data
- Build machine learning models to predict whether a patient is at high risk
- Evaluate model performance and identify areas for improvement
- Present findings through visualizations and statistical analysis

## Dataset
- **Source**: Mexican government COVID-19 dataset
- **Size**: 1,048,575 patient records
- **Features**: 21 variables including:
  - Patient demographics (age, sex)
  - Medical unit and patient type (hospitalized vs outpatient)
  - Pre-existing conditions (diabetes, hypertension, obesity, asthma, COPD, etc.)
  - COVID-19 outcomes (pneumonia, intubation, ICU admission, death)

## Methodology

### Data Preprocessing
- Converted date of death to binary death indicator
- Cleaned pregnancy variable for male patients
- Replaced null values (coded as 97, 98, 99) with NaN
- Removed rows with missing values
- Final dataset: 1,019,473 records

### Exploratory Data Analysis
Key findings from the analysis:
- **Age**: Strong correlation with mortality - older patients show significantly higher death rates
- **Patient Type**: Hospitalized patients have much higher mortality rates than outpatients
- **Pneumonia**: Patients with pneumonia show dramatically increased death rates
- **Correlation Analysis**: Identified patient type, intubation, pneumonia, and age as key predictors of mortality

### Machine Learning Models

#### Model 1: K-Nearest Neighbors (KNN)
- **Features**: All 20 variables
- **Test Size**: 20% of data
- **Optimal Neighbors**: 6
- **Accuracy**: 94.3%
- **Observations**:
  - Performance plateaus beyond k=15 (underfitting)
  - High precision (97%) and recall (97%) for predicting survivors
  - Lower performance for predicting deaths due to class imbalance
  - Confusion matrix shows better prediction of non-deaths than deaths

#### Model 2: Decision Tree Classifier
- **Features**: All 20 variables
- **Test Size**: 30% of data
- **Criterion**: Entropy (information gain)
- **Max Depth**: 3
- **Accuracy**: 94.7%
- **Observations**:
  - Slightly outperforms KNN model
  - High precision (82%) for death prediction
  - Lower recall (33%) for death prediction due to class imbalance
  - Many false negatives due to imbalanced dataset

### Model Comparison
Cross-validation with 6-fold splits shows that the KNN model demonstrates more consistent performance across different data subsets, making it the preferred model for this dataset.

## Key Findings

1. **Class Imbalance Challenge**: The dataset has significantly more survivors than deaths, leading to models that perform better at predicting survivors
2. **Risk Factors**: Patient type (hospitalization), pneumonia, intubation, and age are the strongest predictors of mortality
3. **Model Performance**: Both models achieve ~94% accuracy, with KNN showing more stable performance
4. **Improvement Opportunities**: Balancing the death-to-survival ratio could improve prediction of high-risk patients

## Technologies Used
- **Python Libraries**:
  - pandas: Data manipulation and analysis
  - numpy: Numerical operations
  - scikit-learn: Machine learning models and evaluation
  - seaborn & matplotlib: Data visualization

## Files
- `Code/Final_Laurie.ipynb`: Jupyter notebook containing all analysis and models

## Future Improvements
- Address class imbalance through oversampling/undersampling techniques
- Feature engineering to create more predictive variables
- Test additional algorithms (Random Forest, XGBoost, Neural Networks)
- Implement hyperparameter tuning for optimal model performance
- Create ensemble models combining multiple algorithms

## Visualizations
The project includes multiple visualizations:
- Age distribution by survival status
- Medical unit distribution with age and outcomes
- Patient type vs mortality rates
- Pneumonia impact on survival
- Correlation heatmap of all features
- Model performance comparison (training vs testing accuracy)

## Results Summary
Both machine learning models successfully predict COVID-19 patient risk with >94% accuracy. The KNN model is recommended due to its stability across different data splits. The analysis identifies hospitalization, pneumonia, intubation, and advanced age as critical risk factors for COVID-19 mortality.
