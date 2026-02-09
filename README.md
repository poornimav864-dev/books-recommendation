# Personalized Book Recommendation System

## Project Overview
SmartReads is a machine learning–powered book recommendation system that segments users into meaningful clusters and generates personalized suggestions.  
It combines **KMeans clustering**, **association rule mining (Apriori)**, and **PCA visualization** to deliver insights into user behavior and book preferences.

---

## Features
- **User Segmentation**: Groups readers into clusters based on age, publication year, and encoded publisher/author features.
- **Association Rules**: Identifies patterns in book choices using support, confidence, and lift metrics.
- **Dimensionality Reduction**: Applies PCA to visualize high-dimensional data in 2D for interpretability.
- **Evaluation Metrics**: Uses Elbow Method, Silhouette Score, and Accuracy Score to validate clustering quality.

---

## Tech Stack
- **Programming Language**: Python  
- **Libraries**:  
  - `pandas` (data manipulation)  
  - `scikit-learn` (clustering, PCA, metrics)  
  - `mlxtend` (association rules)  
  - `matplotlib` / `seaborn` (visualization)

---

## Workflow
1. **Data Preprocessing**  
   - Scaling numerical features  
   - Encoding categorical features  

2. **Clustering (KMeans)**  
   - Determine optimal k using Elbow Method & Silhouette Score  
   - Assign users to clusters  

3. **Association Rule Mining (Apriori)**  
   - Generate rules from user-book interactions  
   - Interpret support, confidence, and lift  

4. **Visualization (PCA)**  
   - Reduce dimensions for plotting clusters  
   - Create interpretable scatter plots  

---

## Results
- Optimal number of clusters: **4** (validated by Elbow & Silhouette).  
- Accuracy Score: ~0.66 (indicating reasonable predictive performance).  
- Clear cluster profiles (e.g., younger users with newer books vs. older users with classics).  

---

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/book-recommendation-system.git
   cd book-recommendation-system
