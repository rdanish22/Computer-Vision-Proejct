from tensorflow.keras import Input
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import Dense, Flatten, AveragePooling2D, concatenate
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from datetime import datetime
import os
import pandas as pd


print('==================================================')
print('================= Building Model =================')
print('==================================================')
print('current time: %s' % str(datetime.now()))



# Model definition
i1 = Input(shape=(299, 299, 3), name='input_img')
i2 = Input(shape=(1,), name='input_gender')
base = InceptionV3(input_tensor=i1, include_top=False, weights=None)

feature_img = base.output
feature_img = AveragePooling2D((2, 2))(feature_img)
feature_img = Flatten()(feature_img)
feature_gender = Dense(32, activation='relu')(i2)
feature = concatenate([feature_img, feature_gender], axis=1)

o = Dense(1000, activation='relu')(feature)
o = Dense(1000, activation='relu')(o)
o = Dense(1)(o)
model = Model(inputs=[i1, i2], outputs=o)
optimizer = Adam(learning_rate=1e-3)
model.compile(loss='mean_absolute_error', optimizer=optimizer, metrics=['mean_absolute_error'])

print('==================================================')
print('======= Training Model on Boneage Dataset ========')
print('==================================================')
print('current time: %s' % str(datetime.now()))

model.summary()

base_bone_dir = os.path.join('rsna-bone-age')
age_df = pd.read_csv(os.path.join(base_bone_dir, 'boneage-training-dataset.csv'))
age_df['path'] = age_df['id'].map(lambda x: os.path.join(base_bone_dir,
                                                         'boneage-training-dataset', 
                                                         'boneage-training-dataset', 
                                                         '{}.png'.format(x)))
age_df['exists'] = age_df['path'].map(os.path.exists)
print(age_df['exists'].sum(), 'images found of', age_df.shape[0], 'total')
age_df['gender'] = age_df['male'].map(lambda x: 'male' if x else 'female')
boneage_mean = age_df['boneage'].mean()
boneage_div = 2*age_df['boneage'].std()
age_df['boneage_zscore'] = age_df['boneage'].map(lambda x: (x-boneage_mean)/boneage_div)
age_df.dropna(inplace = True)
age_df.sample(3)