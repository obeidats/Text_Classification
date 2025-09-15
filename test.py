import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Add much more data!
data = {
    'text': [
        # Positive (expanded)
        'The app is amazing and works perfectly',
        'I absolutely love this!',
        'This is a fantastic product, highly recommended.',
        'Excellent quality and fast shipping.',
        'I am so happy with this purchase, it\'s perfect!',
        'Wonderful experience from start to finish.',
        'The customer support was incredibly helpful.',
        'I\'m so impressed with how well this works!',
        'Best product I\'ve bought all year.',
        'Highly satisfied with my order.',
        'Couldn\'t be happier with this service.',
        'A truly great purchase.',
        'The quality exceeds my expectations.',
        'Super fast delivery and great product.',
        'This is exactly what I was looking for.',
        'I would definitely buy from this company again.',
        'Fantastic value for the price.',
        'Smooth and easy transaction.',
        'Five stars, no complaints!',
        'Totally worth every penny.',
        
        # Negative (expanded)
        'This is the worst service I have ever received',
        'The product broke after one day, very poor quality',
        'I am completely disappointed with the quality.',
        'This was a complete waste of money.',
        'The item arrived broken and customer service was useless.',
        'I will not be buying from here again.',
        'A truly terrible product, do not recommend.',
        'I am very unhappy with this purchase.',
        'The app is slow and buggy.',
        'Poor quality and a bad experience overall.',
        'Customer service was unhelpful and rude.',
        'The product did not match the description.',
        'It was a complete letdown.',
        'Regret buying this.',
        'Stay away from this product.',
        'Wish I could get a refund, it\'s useless.',
        'My order was wrong and they wouldn\'t fix it.',
        'Awful experience.',
        'Not what I expected at all.',
        'Absolute junk.'
    ],
    'category': [
        'positive'] * 20 + ['negative'] * 20
}

df = pd.DataFrame(data)

# Split data into training and testing sets
# We will use a more stable 80/20 split here.
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['category'], test_size=0.2, random_state=42, stratify=df['category'])

# Step 2: Use a more robust model
model = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(max_iter=10000)
)

# Train the model
model.fit(X_train, y_train)

# Make predictions on new data
predictions = model.predict(X_test)

# Evaluate the new, hopefully more accurate, model
print(f"New Model Accuracy: {accuracy_score(y_test, predictions):.2%}\n")
print("Classification Report:")
print(classification_report(y_test, predictions))

# Let's test it with a tricky sentence
new_sentence = ['Poor quality and a bad experience overall.']
probabilities = model.predict_proba(new_sentence)

print(f"\n--- Testing a new sentence ---")
print(f"Text: \"{new_sentence[0]}\"")
print("Probabilities:")
for category, probability in zip(model.classes_, probabilities[0]):
    print(f"  - {category.capitalize()}: {probability:.2%}")