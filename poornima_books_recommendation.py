import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_selection import SelectKBest, chi2

#--------------------------
# Load dataset
#--------------------------
df = pd.read_csv("books.csv", low_memory=False)
pd.set_option('display.max_columns', None)   # show all columns
pd.set_option('display.width', None)         # don't wrap lines
print(df.head(10))
print("=========================================================")

#--------------------------
# Preprocessing
#--------------------------
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df['Book-Rating'] = pd.to_numeric(df['Book-Rating'], errors='coerce')
df['Year-Of-Publication'] = pd.to_numeric(df['Year-Of-Publication'], errors='coerce')

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Year-Of-Publication'].fillna(df['Year-Of-Publication'].median(), inplace=True)

df.dropna(subset=['Book-Title','Book-Author'], inplace=True)
df = df[(df['Age'] > 5) & (df['Age'] < 100)]

#--------------------------
# using slicing method for df['Book-Author'] - contains author names
#--------------------------
author_list = df['Book-Author'].unique().tolist()
print("Unique Authors:")
for a in author_list[:20]:   # print first 20 for readability
    print(a)
print("_________________________________")

#--------------------------
# Encode categorical columns
#--------------------------
le_pub = LabelEncoder()
df['Publisher_encoded'] = le_pub.fit_transform(df['Publisher'].astype(str))

le_auth = LabelEncoder()
df['Author_encoded'] = le_auth.fit_transform(df['Book-Author'].astype(str))

# Top 10 most rated books3
top_books = df['Book-Title'].value_counts().head(10)
print("------Top 10 most rated books:------\n\n", top_books)
print("______________________________________")

# Average rating per author
author_ratings = df.groupby('Book-Author')['Book-Rating'].mean().sort_values(ascending=False).head(10)
print("-------Top 10 authors by average rating:------\n\n", author_ratings)
print("______________________________________")

# Classification target
df['Liked'] = df['Book-Rating'].apply(lambda x: 1 if x >= 7 else 0)

#--------------------------
# Features and target
#--------------------------
X = df[['Age','Year-Of-Publication','Publisher_encoded','Author_encoded' ]].fillna(0)
y = df['Liked']

#--------------------------
# Scale features
#--------------------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

#--------------------------
# Keep top 2 components (dimensionality reduction technique )
#--------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("PCA Explained variance ratio:", pca.explained_variance_ratio_.sum())
print("______________________________________________")

#--------------------------
# Select top 2 features using Chi-Square (Feature selection)
#--------------------------
chi2_selector = SelectKBest(score_func=chi2, k=2)
X_chi2 = chi2_selector.fit_transform(X_scaled, y)

print("Chi2 scores:", chi2_selector.scores_)
print("Selected features:", chi2_selector.get_support(indices=True))
print("______________________________________________")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
model = RandomForestClassifier()
model.fit(X_train, y_train)

#--------------------------
# Evaluate results
#--------------------------
y_pred = model.predict(X_test)
print("Classification report:\n", classification_report(y_test, y_pred))
print("================================================================")

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy Score:", accuracy)
print("==========================")

#---------------------------------
# Function to clean book titles (remove parentheses, strip spaces)
#---------------------------------
def clean_title(title):
    return re.sub(r"\(.*?\)", "", title).strip()

#---------------------------------
# Function to suggest books by author
#---------------------------------
def suggest_books_by_author(author_name, n_suggestions=10):
    books = df[df['Book-Author'].str.lower() == author_name.lower()]['Book-Title']

    # Clean titles and remove duplicates
    books = books.apply(clean_title).str.strip().str.lower().unique()

    # Print line by line
    print(f"----------Books by {author_name}-----------:")
    for book in books[:n_suggestions]:
        print(book.title())  # capitalize nicely

# print book suggestions
suggest_books_by_author("Amy Tan")
print("**************************************")

# Let's assume your dataset has a 'Genre' column.
# If not, you can create one manually or map genres based on book titles/publishers.

# Create a dictionary mapping authors to genres
genre_map = {
    "J.K. Rowling": "Fantasy", "Mark P. O. Morford": "Classics",
    "Rick Riordan": "Fantasy", "Robert Cowley": "History", "Sheila Heti": "Contemporary Fiction",
    "C.S. Lewis": "Fantasy", "David Cordingly": "History", "David Adams Richards": "Literary Fiction",
    "Philip Pullman": "Fantasy", "Carlo D'Este": "History", "Julia Oliver": "Historical Fiction",
    "Cornelia Funke": "Fantasy", "Richard Bruce Wright": "Historical Fiction",
    "Agatha Christie": "Mystery", "Jack Canfield": "Self-Help", "Loren D. Estleman": "Mystery/Crime",
    "Arthur Conan Doyle": "Mystery", "Ann Beattie": "Literary Fiction",
    "Isaac Asimov": "Science Fiction", "Amy Tan": "Literary Fiction",
    "Stephen King": "Horror", "Toni Morrison": "Literary Fiction",
    "Jane Austen": "Romance", "Scott Turow": "Legal Thriller",  "E. J. W. Barber": "History",
    "John Grisham": "Legal Thriller",  "Robert Hendrickson": "Reference", "Adam Lebor": "Thriller"
}

# Add Genre column to dataframe
df['Genre'] = df['Book-Author'].map(genre_map)

# Function to suggest similar authors by genre
def suggest_similar_authors(author_name, n_authors=5):
    if author_name not in genre_map:
        return f"No genre mapping found for author: {author_name}"

    genre = genre_map[author_name]

    # Find authors in same genre
    similar_authors = [a for a, g in genre_map.items() if g == genre and a != author_name]

    return similar_authors[:n_authors]


# Example usage
print("----------Similar authors to Amy Tan----------:")
print(suggest_similar_authors("Amy Tan"))
print("**************************************")

# -------------------------------
# Bar Chart: Top 10 Most Rated Books
# -------------------------------
top_books = df['Book-Title'].value_counts().head(10)

plt.figure(figsize=(10,6))
sns.barplot(x=top_books.values, y=top_books.index, hue=top_books.index, palette='Set2')
plt.title("Top 10 Most Rated Books")
plt.xlabel("Number of Ratings")
plt.ylabel("Book Title")
plt.show()

# Count number of books per author
author_counts = df['Book-Author'].value_counts().head(10)

# Bar chart of top 10 authors by number of books
plt.figure(figsize=(10,6))
sns.barplot(x=author_counts.values, y=author_counts.index, hue=author_counts.index, palette='coolwarm')
plt.title("Top 10 Authors by Number of Books")
plt.xlabel("Number of Books")
plt.ylabel("Author")
plt.show()

# -------------------------------
# Histogram: Distribution of Ratings
# -------------------------------
plt.figure(figsize=(8,6))
sns.histplot(df['Book-Rating'], bins=10, kde=True, color="skyblue")
plt.title("Distribution of Book Ratings")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.show()

# -------------------------------
# Heatmap: Correlation Between Numeric Features
# -------------------------------
numeric_cols = ['Age','Year-Of-Publication','Book-Rating']
corr = df[numeric_cols].corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features")
plt.show()

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Not Liked","Liked"], yticklabels=["Not Liked","Liked"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -------------------------------
# Create pie chart for top 10 rated books
# -------------------------------
plt.figure(figsize=(8,8))
plt.pie(
    top_books.values,
    labels=top_books.index,
    autopct='%1.1f%%',
    startangle=140,
    colors=plt.cm.Set3.colors
)

plt.title("Top 10 Most Rated Books - Pie Chart")
plt.show()

#--------------------------
# Apply Kmeans - Unsupervised
#--------------------------
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters  # add cluster labels back to your dataframe

#--------------------------
# Elbow method
#--------------------------
inertia = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,6))
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()

#--------------------------
# Visualize Clusters
# #--------------------------
plt.figure(figsize=(8,6))
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=clusters, cmap='Set2', s=50)
plt.title("User Clusters (KMeans)")
plt.xlabel("Feature 1 (Age scaled)")
plt.ylabel("Feature 2 (Year scaled)")
plt.legend(handles=[
    plt.Line2D([0], [0], marker='o', color='w', label='Cluster 0', markerfacecolor='green', markersize=10),
    plt.Line2D([0], [0], marker='o', color='w', label='Cluster 1', markerfacecolor='orange', markersize=10),
    plt.Line2D([0], [0], marker='o', color='w', label='Cluster 2', markerfacecolor='blue', markersize=10),
    plt.Line2D([0], [0], marker='o', color='w', label='Cluster 3', markerfacecolor='purple', markersize=10)

], loc="upper right")
plt.show()

#--------------------------
# Silhoutte Score
#--------------------------

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, max_iter=300, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"For k={k}, silhouette score={score:.3f}")
    print("***************************************************")





