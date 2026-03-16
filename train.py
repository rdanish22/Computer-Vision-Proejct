import numpy as np
import pandas as pd
import os
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import Sequence
from tensorflow.keras.applications.inception_v3 import preprocess_input
from model import model


import cv2  # For image loading and processing

tstart = datetime.now()

# Hyperparameters
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
BATCH_SIZE_TRAIN = 16
BATCH_SIZE_VAL = 16
IMG_SIZE = (299, 299)  # Default size for InceptionV3

print('==================================================')
print('============ Preprocessing Image Data ============')
print('==================================================')
print('current time: %s' % str(datetime.now()))

# Data augmentation configurations
core_idg = ImageDataGenerator(
    zoom_range=0.2,
    fill_mode='nearest',
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    vertical_flip=False
)

val_idg = ImageDataGenerator(
    width_shift_range=0.25,
    height_shift_range=0.25,
    horizontal_flip=True
)

print('==================================================')
print('============ Creating Data Generators ============')
print('==================================================')
print('current time: %s' % str(datetime.now()))

print('==================================================')
print('========== Reading RSNA Boneage Dataset ==========')
print('==================================================')
print('current time: %s' % str(datetime.now()))

class_str_col = 'boneage'
gender_str_col = 'male'

base_bone_dir = os.path.join('rsna-bone-age')

original_dataset = False
if original_dataset:
    training_dataset_dir = "boneage-training-dataset"
    model_name = 'og_saved_model.h5'
else:
    training_dataset_dir = "augmented_train6"
    model_name = 'saved_model.h5'

boneage_df = pd.read_csv(os.path.join(base_bone_dir, f'{training_dataset_dir}.csv'))
boneage_df['path'] = boneage_df['id'].map(
    lambda x: os.path.join(
        base_bone_dir,
        training_dataset_dir,
        training_dataset_dir,
        f'{x}.png'
    )
)

boneage_df['exists'] = boneage_df['path'].map(os.path.exists)
print(boneage_df['exists'].sum(), 'images found of', boneage_df.shape[0], 'total')

# Convert gender column to integer (1 for male, 0 for female)
boneage_df[gender_str_col] = boneage_df[gender_str_col].astype(int)

boneage_mean = boneage_df['boneage'].mean()
boneage_div = 2*boneage_df['boneage'].std()
boneage_df['boneage_zscore'] = boneage_df['boneage'].map(lambda x: (x-boneage_mean)/boneage_div)
boneage_df.dropna(inplace = True)

train_df_boneage, valid_df_boneage = train_test_split(
    boneage_df,
    test_size=0.2,
    random_state=2018
)
print('train', train_df_boneage.shape[0], 'validation', valid_df_boneage.shape[0])


early = EarlyStopping(
    monitor="val_loss",
    mode="min",
    patience=10
)

reduceLROnPlat = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.8,
    patience=15,
    verbose=1,
    mode='auto',
    min_delta=0.0001,
    cooldown=5
)

# Custom data generator using Sequence

class BoneAgeSequence(Sequence):
    def __init__(self, df, batch_size, img_size, augmenter, shuffle=True, **kwargs):
        super().__init__(**kwargs)  # Call the superclass constructor
        self.df = df.reset_index(drop=True)
        self.batch_size = batch_size
        self.img_size = img_size
        self.augmenter = augmenter
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.df))
        self.on_epoch_end()
        self.batches = {}
        self.precompute()
        
    def __len__(self):
        # Number of batches per epoch
        return int(np.ceil(len(self.df) / self.batch_size))
    
    def on_epoch_end(self):
        # Shuffle indexes after each epoch if required
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def precompute(self):
        print('Precomputing batches...')
        print(len(self.df))
        print(int(len(self.df) / self.batch_size))
        
        for idx in range(int(len(self.df) / self.batch_size)):
            # Generate one batch of data
            batch_indexes = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
            batch_df = self.df.iloc[batch_indexes]
            
            images = np.zeros((len(batch_df), *self.img_size, 3), dtype='float32')
            genders = np.zeros((len(batch_df), 1), dtype='float32')
            labels = np.zeros((len(batch_df),), dtype='float32')
            
            for i, row in tqdm(enumerate(batch_df.itertuples()), desc=f'Processing batch {idx}', total=len(batch_df)):
                # Load image
                img = cv2.imread(row.path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert color space if needed
                img = cv2.resize(img, self.img_size)
                img = img.astype('float32')
                # Apply preprocessing (e.g., normalization)
                img = preprocess_input(img)
                # Apply augmentation
                img = self.augmenter.random_transform(img)
                images[i] = img
                # Get gender data
                genders[i] = row.male
                # Get label
                labels[i] = row.boneage
            
            self.batches[idx] = {'input_img': images, 'input_gender': genders}, labels
    
    def __getitem__(self, idx):
        return self.batches[idx]

if os.path.exists(model_name):
    model.load_weights(model_name)

    test_sequence = BoneAgeSequence(
        df=valid_df_boneage,
        batch_size=500,
        img_size=IMG_SIZE,
        augmenter=val_idg,
        shuffle=False
    )

    # Generate a single batch from test_sequence
    test_batch = test_sequence[0]  # Fetch the first and only batch (since batch_size == dataset size)

    test_X = test_batch[0]['input_img']  # Images
    test_gender = test_batch[0]['input_gender']  # Gender data
    test_Y = test_batch[1]  # True labels

    # Predict using the model
    pred_Y = boneage_div * model.predict([test_X, test_gender], verbose=True) + boneage_mean
    test_Y_months = boneage_div * test_Y + boneage_mean  # Convert z-scores back to months
    pred_Y = pred_Y / 100
    test_Y_months = test_Y_months / 100

    # Plot Predictions vs Actual Values
    fig, ax1 = plt.subplots(1, 1, figsize=(6, 6))
    ax1.plot(test_Y_months, pred_Y, 'r.', label='predictions')
    ax1.plot(test_Y_months, test_Y_months, 'b-', label='actual')
    ax1.legend()
    ax1.set_xlabel('Actual Age (Months)')
    ax1.set_ylabel('Predicted Age (Months)')
    ax1.set_title('Bone Age Prediction Performance')
    fig.savefig(f"{'og_' if original_dataset else ''}bone_age_predictions.png", dpi=300)

    # Randomly select and visualize a few samples
    rand_idx = np.random.choice(range(len(test_Y)), 8)
    fig, m_axs = plt.subplots(4, 2, figsize=(16, 32))

    for (idx, c_ax) in zip(rand_idx, m_axs.flatten()):
        c_ax.imshow(test_X[idx, :, :, 0], cmap='bone')  # Show the first channel of the grayscale image
        c_ax.set_title('Age: %2.1f\nPredicted Age: %2.1f' % (test_Y_months[idx], pred_Y[idx]))
        c_ax.axis('off')

    fig.savefig(f"{'og_' if original_dataset else ''}trained_img_predictions.png", dpi=300)
else:
    train_sequence = BoneAgeSequence(
        df=train_df_boneage,
        batch_size=BATCH_SIZE_TRAIN,
        img_size=IMG_SIZE,
        augmenter=core_idg,
        shuffle=True
    )

    valid_sequence = BoneAgeSequence(
        df=valid_df_boneage,
        batch_size=BATCH_SIZE_VAL,
        img_size=IMG_SIZE,
        augmenter=val_idg,
        shuffle=False
    )

    history = model.fit(
        train_sequence,
        validation_data=valid_sequence,
        epochs=NUM_EPOCHS,
        callbacks=[early, reduceLROnPlat]
    )

    model.save(f"{'og_' if original_dataset else ''}" + model_name)

    print('Model Saved! :) \n')
    print('Boneage dataset (final): val_mean_absolute_error: ', history.history['val_mean_absolute_error'][-1])
    
    plt.plot(history.history['mean_absolute_error'])
    plt.plot(history.history['val_mean_absolute_error'])
    plt.title('Model Mean Absolute Error')
    plt.ylabel('Mean Absolute Error')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.savefig(f"{'og_' if original_dataset else ''}mean_absolute_error.png")

    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.savefig(f"{'og_' if original_dataset else ''}loss.png")



print('==================================================')
print('================ Evaluating Model ================')
print('==================================================')

tend = datetime.now()
print('current time: %s' % str(datetime.now()))
print('elapsed time: %s' % str((tend - tstart)))
