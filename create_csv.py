import pandas as pd
import os

parent_dir = "rsna-bone-age"
og_training_dir = "boneage-training-dataset"
new_dir = "augmented_train6"

# Read the CSV file
boneage_df = pd.read_csv(os.path.join(parent_dir, f'{og_training_dir}.csv'))
print(boneage_df)

# get all filenames in the new_dir
new_dir_files = os.listdir(os.path.join(parent_dir, new_dir))

# filter where {id}.png is in new_dir_files
boneage_df = boneage_df[boneage_df['id'].map(lambda x: f'{x}.png' in new_dir_files)]
print(boneage_df)

# Save the new CSV file
boneage_df.to_csv(os.path.join(parent_dir, f'{new_dir}.csv'), index=False)