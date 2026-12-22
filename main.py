# %%
import os
import pandas as pd
from modules.dataset_loader import get_dataloader
from prepare_data import split_data
from pathlib import Path
from modules import *

# %% PREPARE DATASET (already split into train (70%), validation (15%) and test (15%) sets)
# it's safe to run this cell again since it won't split again if the split files exist

# paths to the main folders/files
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR/"dataset"
IMAGES_DIR = DATASET_DIR/"images"
MASKS_DIR = DATASET_DIR/"masks"
ORIGINAL_XLSX = DATASET_DIR/"five_fold_split.xlsx"
SPLIT_DIR = DATASET_DIR/"split_data"

train_path = SPLIT_DIR/"train.xlsx"

if os.path.exists(train_path):
    print(f"Dataset is already split. Loading...")
    train_df = pd.read_excel(train_path)
    val_df = pd.read_excel(SPLIT_DIR/"val.xlsx")
    test_df = pd.read_excel(SPLIT_DIR/"test.xlsx")
else:
    train_df, val_df, test_df = split_data(ORIGINAL_XLSX, save_dir=SPLIT_DIR)


# %% LOAD DATASET
train_loader,val_loader,test_loader = get_dataloader(SPLIT_DIR, IMAGES_DIR, MASKS_DIR, batch_size=32)

# just to check the first batch
images, masks = next(iter(train_loader))
print(f"Images batch shape: {images.shape}, Masks batch shape: {masks.shape}")
print(f"Train batches: {len(train_loader)}, Validation batches: {len(val_loader)}, Test batches: {len(test_loader)}")
print(f"Masks unique values: {masks.unique().tolist()}")

# %%
