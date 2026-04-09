import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from config import MAX_WORDS, MAX_LEN

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # Step 3: Clean and Preprocess
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters/numbers
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def prepare_data(df):
    # Clean the resume string column
    df['cleaned_resume'] = df['Resume_str'].apply(clean_text)
    
    # Step 4: Tokenization & Sequencing
    tokenizer = Tokenizer(num_words=MAX_WORDS)
    tokenizer.fit_on_texts(df['cleaned_resume'])
    
    sequences = tokenizer.texts_to_sequences(df['cleaned_resume'])
    X = pad_sequences(sequences, maxlen=MAX_LEN)
    
    # Encode Labels (Category)
    y = pd.get_dummies(df['Category']).values
    
    return X, y, tokenizer