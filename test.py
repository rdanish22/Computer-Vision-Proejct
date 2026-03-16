import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.inception_v3 import preprocess_input

# Constants
IMG_SIZE = (299, 299)  # Image size used for training
MODEL_PATH = 'saved_model.h5'  # Path to the trained model
TEST_DATASET_PATH = 'boneage-test-dataset.csv'  # Test dataset CSV file
TEST_IMAGE_DIR = 'boneage-test-dataset'  # Directory containing test images
BASE_DIR = 'rsna-bone-age'  # Base directory containing the dataset

# Load the model
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

# Load the test dataset
test_df = pd.read_csv(os.path.join(BASE_DIR, TEST_DATASET_PATH))

# Check if 'Case ID' and 'Sex' columns exist
if 'Case ID' not in test_df.columns or 'Sex' not in test_df.columns:
    raise ValueError("CSV file must contain 'Case ID' and 'Sex' columns.")

# Add paths to the DataFrame
test_df['path'] = test_df['Case ID'].map(
    lambda x: os.path.join(BASE_DIR, TEST_IMAGE_DIR, TEST_IMAGE_DIR, f"{x}.png")
)
test_df['exists'] = test_df['path'].map(os.path.exists)

if not test_df['exists'].all():
    missing_files = test_df[~test_df['exists']]['Case ID'].tolist()
    raise FileNotFoundError(f"Missing image files for Case IDs: {missing_files}")

# Convert 'Sex' to integer (1 for male, 0 for female)
test_df['Sex'] = test_df['Sex'].apply(lambda x: 1 if x.lower() == 'male' else 0)

# Prepare the test data
def prepare_test_data(df, img_size):
    images = np.zeros((len(df), *img_size, 3), dtype='float32')
    genders = np.zeros((len(df), 1), dtype='float32')

    for i, row in df.iterrows():
        # Load and preprocess image
        img = cv2.imread(row['path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        img = cv2.resize(img, img_size)
        img = preprocess_input(img)
        images[i] = img
        # Load gender
        genders[i] = row['Sex']

    return images, genders

images, genders = prepare_test_data(test_df, IMG_SIZE)

# Make predictions
predictions = model.predict({'input_img': images, 'input_gender': genders})
test_df['Predicted Bone Age'] = predictions

# Save results to a CSV file
test_df[['Case ID', 'Sex', 'Predicted Bone Age']].to_csv('test_results.csv', index=False)
print("Predictions saved to 'test_results.csv'!")

# Plot some predictions
def plot_predictions(df, num_images=5):
    plt.figure(figsize=(15, 5))
    for i in range(num_images):
        idx = np.random.randint(0, len(df))
        img_path = df.iloc[idx]['path']
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        predicted_age = df.iloc[idx]['Predicted Bone Age']

        plt.subplot(1, num_images, i + 1)
        plt.imshow(img)
        plt.title(f"Pred: {predicted_age:.2f}")
        plt.axis('off')
    plt.savefig('predictions.png')

plot_predictions(test_df)
