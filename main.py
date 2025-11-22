import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import networkx as nx
import matplotlib.pyplot as plt

# Generate synthetic data
data = {
    'article_id': range(1, 101),
    'likes': np.random.randint(10, 1000, 100),
    'shares': np.random.randint(5, 500, 100),
    'comments': np.random.randint(2, 200, 100),
    'reach': np.random.randint(100, 5000, 100),
    'source_credibility': np.random.rand(100), # Simulated source credibility score
    'label': np.random.choice([0, 1], 100, p=[0.6, 0.4])  # 0: credible, 1: fake
}
df = pd.DataFrame(data)

# Create a simple social network graph (optional, for network analysis)
G = nx.Graph()
for i in range(len(df)):
    G.add_node(df['article_id'][i])

# Add some random edges to simulate sharing between articles
for i in range(len(df)):
    for j in range(i + 1, len(df)):
        if np.random.rand() < 0.05:  # 5% chance of connection
            G.add_edge(df['article_id'][i], df['article_id'][j])

# Feature Engineering (example: create interaction features)
df['likes_shares'] = df['likes'] * df['shares']
df['comments_reach'] = df['comments'] / (df['reach'] + 1e-6) # Avoid division by zero

# Prepare data for model training
X = df[['likes', 'shares', 'comments', 'reach', 'source_credibility', 'likes_shares', 'comments_reach']]
y = df['label']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Example: Visualize the social network (optional)
# plt.figure(figsize=(10, 8))
# nx.draw(G, with_labels=True, node_color='skyblue', node_size=800, font_size=10, font_weight='bold')
# plt.title("Social Network of Articles")
# plt.show()