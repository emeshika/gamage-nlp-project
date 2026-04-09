import pandas as pd
from sklearn.model_selection import train_test_split
from config import DATA_PATH, BATCH_SIZE, EPOCHS
from src.preprocess import prepare_data
from model import build_model
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv(DATA_PATH)

# Step 6: Split Data
X, y, tokenizer = prepare_data(df)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Train the Model
model = build_model(num_classes=y.shape[1])
history = model.fit(X_train, y_train, 
                    epochs=EPOCHS, 
                    batch_size=BATCH_SIZE, 
                    validation_split=0.1)

# Step 8 & 9: Evaluate and Visualize
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# Plot results
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Model Accuracy')
plt.legend()
plt.show()