# Student Risk Prediction Using Decision Tree

## 📌 Overview
This project applies machine learning techniques to predict student academic performance and identify learners who are at risk of low academic achievement. The system uses a Decision Tree classifier to analyze student-related factors and classify learners into two categories: **“At Risk”** and **“Not At Risk.”**

The goal of this project is to support early identification of academically vulnerable students and enable timely, data-driven intervention in educational environments.

---

## 🎯 Problem Statement
Educational institutions often struggle to identify students at risk of poor academic performance in a timely and consistent manner. Traditional approaches rely on manual observation and periodic assessment, which may fail to uncover deeper patterns in student behavior.

This project addresses this challenge by developing a machine learning model that uses student data to classify learners into risk categories, supporting early intervention and improved learning outcomes.

---

## 🎯 Objectives
The main objectives of this project are:

- To clean and preprocess the student dataset  
- To transform categorical variables into machine-readable format  
- To train and test a Decision Tree classifier  
- To evaluate the performance of the model  
- To analyze the most important factors influencing student performance  

---

## 📊 Dataset Description
The dataset contains **6,607 student records** with **20 variables** representing different aspects of student life and academic engagement, including:

- Attendance  
- Hours studied  
- Previous scores  
- Sleep hours  
- Parental involvement  
- Access to resources  
- Extracurricular activities  
- Family income  
- Teacher quality  
- School type  
- Peer influence  
- Physical activity  
- Learning disabilities  
- Distance from home  
- Gender  

### 🎯 Target Variable
- Students with exam score **< 65 → “At Risk”**  
- Students with exam score **≥ 65 → “Not At Risk”**

---

## ⚙️ Methodology

### 1. Data Preprocessing
- Handling missing values in categorical variables  
- One-hot encoding for categorical features  
- Data cleaning and transformation  

### 2. Model Selection
A **Decision Tree classifier** was selected because:
- It handles both numerical and categorical data  
- It is easy to interpret  
- It provides clear decision rules  

### 3. Data Splitting
- Training/Test Split: **80:20**  
- Stratification applied to maintain class distribution  

### 4. Model Evaluation
The model was evaluated using:
- Accuracy  
- Classification Report  
- Confusion Matrix  
- Feature Importance Analysis  

---

## Results and Analysis

### 🔹 Key Relationships Identified
- **Attendance vs Exam Score** → Strong positive relationship  
- **Hours Studied vs Exam Score** → Increasing trend  
- **Sleep Hours vs Exam Score** → Optimal range (6–8 hours)  

### 🔹 Data Distribution
- Most exam scores fall between **60–75 marks**  
- Dataset shows **class imbalance** (more “Not At Risk” students)  

### 🔹 Model Performance
- **Accuracy:** 86.0%  

**At Risk Class:**
- Precision: 0.73  
- Recall: 0.57  
- F1-score: 0.64  

**Not At Risk Class:**
- Precision: 0.89  
- Recall: 0.94  
- F1-score: 0.91  

### Confusion Matrix Insights
- Correctly identified:
  - 166 At Risk students  
  - 971 Not At Risk students  
- Misclassified:
  - 125 At Risk students as Not At Risk  
  - 60 Not At Risk students as At Risk  

### Feature Importance
Top influencing factors:
1. Attendance  
2. Hours studied  
3. Previous scores  
4. Parental involvement  
5. Tutoring sessions  
6. Access to resources  

---

## Visualizations Included
The project includes the following visual outputs:

- Attendance vs Exam Score  
- Hours Studied vs Exam Score  
- Sleep vs Exam Score  
- Exam Score Distribution  
- Risk Level Distribution  
- Confusion Matrix  
- Feature Importance Chart  

---

## Limitations
- Class imbalance affects model sensitivity  
- Lower recall for “At Risk” students  
- Decision Tree may not generalize as well as advanced models  
- Study based on a single dataset  

---

## Recommendations
Future improvements include:

- Applying class balancing techniques (oversampling/undersampling)  
- Testing advanced models (Random Forest, Gradient Boosting, SVM)  
- Using larger and more diverse datasets  
- Improving detection of at-risk students  

---

## Conclusion
This project demonstrates that machine learning can effectively predict student academic risk using behavioral and academic data. The Decision Tree model achieved strong overall performance and identified key factors such as attendance and study habits as major predictors.

Although the model performs better for the majority class, it provides a strong foundation for building intelligent educational support systems aimed at early intervention and improved student outcomes.

---

## Technologies Used
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  
- Scikit-learn  

---

## 📁 Project Structure
