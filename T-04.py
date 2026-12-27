import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


DATA_PATH = r"D:\LUBDUB\PRODIGY_DS\twitter_training.csv"

# Dataset has no header row — define columns manually
df = pd.read_csv(DATA_PATH, header=None, names=['id', 'entity', 'sentiment', 'tweet'])

print("--- DATASET OVERVIEW ---")
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nSentiment distribution:\n", df['sentiment'].value_counts())
print("\nMissing values:\n", df.isnull().sum())


df_clean = df.copy()

df_clean.dropna(subset=['tweet'], inplace=True)

df_clean['sentiment'] = df_clean['sentiment'].str.strip().str.capitalize()


before = len(df_clean)
df_clean.drop_duplicates(subset=['tweet'], inplace=True)
print(f"\nRemoved {before - len(df_clean)} duplicate tweets.")


def clean_tweet(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)       
    text = re.sub(r'@\w+', '', text)                         
    text = re.sub(r'#\w+', '', text)                         
    text = re.sub(r'[^a-z\s]', '', text)                      
    text = re.sub(r'\s+', ' ', text).strip()                  
    return text

df_clean['cleaned_tweet'] = df_clean['tweet'].apply(clean_tweet)
df_clean = df_clean[df_clean['cleaned_tweet'].str.len() > 0]  # drop empty tweets

print("\nAfter text preprocessing:")
print(df_clean['sentiment'].value_counts())


plt.figure(figsize=(8, 5))
sentiment_counts = df_clean['sentiment'].value_counts()
sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette='coolwarm')
plt.title('Overall Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Number of Tweets')
for i, v in enumerate(sentiment_counts.values):
    plt.text(i, v + 50, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.show()


plt.figure(figsize=(7, 7))
plt.pie(sentiment_counts.values, labels=sentiment_counts.index,
        autopct='%1.1f%%', colors=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'],
        startangle=90, explode=(0.02, 0.02, 0.02, 0.02))
plt.title('Sentiment Share of Tweets')
plt.tight_layout()
plt.show()


top_entities = df_clean['entity'].value_counts().head(15).index
df_top = df_clean[df_clean['entity'].isin(top_entities)]

plt.figure(figsize=(14, 7))
sns.countplot(data=df_top, y='entity', hue='sentiment',
              order=top_entities, palette='coolwarm')
plt.title('Sentiment Breakdown by Entity (Top 15)')
plt.xlabel('Number of Tweets')
plt.ylabel('Entity')
plt.legend(title='Sentiment', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()


entity_sentiment = pd.crosstab(df_top['entity'], df_top['sentiment'])
plt.figure(figsize=(10, 8))
sns.heatmap(entity_sentiment, annot=True, fmt='d', cmap='YlOrRd')
plt.title('Heatmap: Sentiment Counts by Entity')
plt.xlabel('Sentiment')
plt.ylabel('Entity')
plt.tight_layout()
plt.show()


sentiments = df_clean['sentiment'].unique()[:4]
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for i, sent in enumerate(sentiments):
    text = ' '.join(df_clean[df_clean['sentiment'] == sent]['cleaned_tweet'])
    if len(text) > 0:
        wc = WordCloud(width=800, height=400, background_color='white',
                       colormap='coolwarm', max_words=100).generate(text)
        axes[i].imshow(wc, interpolation='bilinear')
        axes[i].set_title(f'Word Cloud: {sent}', fontsize=14)
    axes[i].axis('off')

plt.tight_layout()
plt.show()


X = df_clean['cleaned_tweet']
y = df_clean['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

print("\n--- SENTIMENT CLASSIFICATION MODEL ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Confusion Matrix: Sentiment Prediction')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()


print("\n--- KEY SENTIMENT PATTERNS ---")
print(f"Total tweets analyzed: {len(df_clean):,}")
print(f"Most common sentiment: {sentiment_counts.index[0]} ({sentiment_counts.values[0]:,} tweets)")
print(f"\nTop 5 entities by tweet volume:")
print(df_clean['entity'].value_counts().head(5))
print(f"\nSentiment by top entity:")
for entity in top_entities[:3]:
    sub = df_top[df_top['entity'] == entity]
    print(f"  {entity}: {sub['sentiment'].value_counts().to_dict()}")