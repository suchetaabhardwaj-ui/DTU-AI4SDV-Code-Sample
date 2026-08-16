\# DTU-AI4SDV-Code-Sample



\## Hepatitis Patient Survival Prediction Using Machine Learning



This project demonstrates a machine learning approach to predict the survival outcome of a Hepatitis patient using clinical data.



The project includes data preprocessing, exploratory data analysis, feature scaling, machine learning model training, model evaluation, and patient outcome prediction.



\## Objective



The objective of this project is to develop a machine learning model that can classify a patient's outcome as:



\- Live

\- Die



The project is intended as an independent demonstration of my Python programming and machine learning fundamentals.



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- Streamlit

\- Pickle

\- VS Code



\## Data Processing



The dataset is loaded using Pandas.



The preprocessing includes:



\- Handling missing values

\- Checking duplicate records

\- Encoding categorical variables

\- Converting Boolean clinical features into numerical values

\- Encoding the target variable

\- Feature scaling using StandardScaler



\## Machine Learning Models



The project explores several classification algorithms:



\- Logistic Regression

\- Random Forest Classifier

\- Support Vector Machine (SVM)

\- Gradient Boosting Classifier



The models are evaluated using:



\- Accuracy

\- Precision

\- Recall

\- F1 Score



\## Model



The trained Logistic Regression model and feature scaler are saved using Pickle for later prediction.



The project also includes a Streamlit-based GUI for making predictions.



\## Project Structure



```text

DTU-AI4SDV-Code-Sample/

│

├── HepatitisDataManagement.py

├── app.py

├── model\_train.py

├── hepatitis\_model.pkl

├── scaler.pkl

├── hepatitis\_csv.csv

├── requirements.txt

└── README.md

