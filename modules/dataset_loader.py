# Python file to load dataset
import glob
import os

from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import random

class DatasetLoader(Dataset):

    def __init__(self, xlsx_path, images_dir, masks_dir,img_size=(256,256),augment=False):
        self.df = pd.read_excel(xlsx_path)
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size
        self.augment = augment

        self.id_column = self.df.columns[2] #third column with patient ID

    # get the subfolder name for each index
    def _find_png(self, directory, subfolder):
        subfolder_path= os.path.join(directory, subfolder)
        png_files= glob.glob(os.path.join(subfolder_path, "*.png"))

        return png_files[0] if png_files else None


    
    def __getitem__(self, idx):

        # get subfolder ID
        subfolder = str(self.df.iloc[idx][self.id_column]).strip()
        
        # find the correct image and mask
        image_path = self._find_png(self.images_dir,subfolder)
        mask_path = self._find_png(self.masks_dir,subfolder)

        # load image and mask
        image = Image.open(image_path).convert("L").resize(self.img_size) # convert to grayscale and resize
        mask = Image.open(mask_path).convert("L").resize(self.img_size, resample=Image.NEAREST)

        # synchronized augmentation (same for a pair of image and mask)
        if self.augment:
            if random.random()>0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            if random.random()>0.5:
                angle = random.uniform(-15,15)
                image = TF.rotate(image,angle,interpolation=InterpolationMode.BILINEAR)
                mask = TF.rotate(mask,angle,interpolation=TF.InterpolationMode.NEAREST)


        # convert to tnesors for PyTorch
        image_tensor = TF.to_tensor(image)
        mask_tensor = (TF.to_tensor(mask) > 0.5).float() # convert to binary mask (0/1)

        return image_tensor, mask_tensor # to match the train funciton

    def __len__(self):
        return len(self.df)

# load the dataset and create data loaders for each set
def get_dataloader(split_dir, images_dir, masks_dir, batch_size=32, augment=False):
    train_ds= DatasetLoader(os.path.join(split_dir,"train.xlsx"), images_dir, masks_dir, augment=augment)
    val_ds= DatasetLoader(os.path.join(split_dir,"val.xlsx"), images_dir, masks_dir, augment=False)
    test_ds= DatasetLoader(os.path.join(split_dir,"test.xlsx"), images_dir, masks_dir, augment=False)

    train_dl=DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True) #need to drop the last image bcs 1929 / 4 gives one leftover image which rises an error
    val_dl=DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_dl=DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_dl,val_dl,test_dl