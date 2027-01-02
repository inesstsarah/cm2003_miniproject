# %%
import os
import pandas as pd
from modules.dataset_loader import get_dataloader
from prepare_data import split_data
from pathlib import Path
from modules.model import *
from modules.train import train
from modules.evaluation import evaluate

from monai.losses import DiceCELoss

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
# added augmentation -- turn off if not needed
train_loader,val_loader,test_loader = get_dataloader(SPLIT_DIR, IMAGES_DIR, MASKS_DIR, 
                                                     batch_size=16, augment=True)

# just to check the first batch
images, masks = next(iter(train_loader))
print(f"Images batch shape: {images.shape}, Masks batch shape: {masks.shape}")
print(f"Train batches: {len(train_loader)}, Validation batches: {len(val_loader)}, Test batches: {len(test_loader)}")
print(f"Masks unique values: {masks.unique().tolist()}")

# %% TRAIN

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")  # Apple-silicon Mac
else:
    device = torch.device("cpu")
print("using device:", device)

# deeplabv3
epochs = 20

model_deeplab = get_deeplabv3_model()
loss_fn = DiceCELoss(sigmoid=True)
#loss_fn = torch.nn.BCEWithLogitsLoss()
# optimizer = torch.optim.AdamW(model_deeplab.parameters(), lr=1e-3, weight_decay=1e-5) #checkpoints/deeplab_adamW_cosine_3epochs
optimizer = torch.optim.AdamW(model_deeplab.parameters(), lr=1e-4, weight_decay=1e-5) #checkpoints/deeplab_adamW_cosine_3epochs_lr1e-4
scheduler_cosine=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)

trained_model, history = train(
    model=model_deeplab,
    train_loader=train_loader, 
    val_loader=val_loader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    device=device,
    epochs=epochs,
    # overfit_batch=True,
    scheduler=scheduler_cosine,
    save_dir="checkpoints/deeplab_adamW_cosine_3epochs_lr1e-4_BCElog",  # use a new directory for every experiment
    load_path=None,  # set to a checkpoint, e.g. "checkpoints/baseline/last.pth", to resume training
)

# Evaluate the best model on the validation set
results = evaluate(trained_model, val_loader, device, verbose=True)
# %% U-Net
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")  # Apple-silicon Mac
else:
    device = torch.device("cpu")
print("using device:", device)

# unet
epochs = 20

model_unet = get_unet_model(in_channels=1)
loss_fn = DiceCELoss(sigmoid=True)
optimizer = torch.optim.AdamW(model_unet.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler_cosine=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)

trained_model, history = train(
    model=model_unet,
    train_loader=train_loader, 
    val_loader=val_loader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    device=device,
    epochs=epochs,
    scheduler=scheduler_cosine,
    save_dir="checkpoints/unet_adamW_cosine_20epochs_batch16_augment",  # use a new directory for every experiment
    load_path=None,  # set to a checkpoint, e.g. "checkpoints/baseline/last.pth", to resume training
)

# Evaluate the best model on the validation set
results = evaluate(trained_model, val_loader, device, verbose=True)

# %% VISUALIZATION
from modules.attention_maps import GradCAM, apply_cam

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def visualize_attention(model, target_layer, data_loader, device, sample_idx=0):
    model.to(device).eval()

    # take a single image with mask from test_loader
    images, masks = next(iter(data_loader))
    single_img = images[sample_idx:sample_idx+1].to(device)
    single_mask = masks[sample_idx:sample_idx+1]

    # generate grad-cam heatmap 
    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate_cam(single_img, target_class=0)

    # binary predicted mask computation
    with torch.no_grad():
        outputs = model(single_img)

        if isinstance(outputs,dict):
            outputs=outputs["out"]

        pred_mask = (torch.sigmoid(outputs) > 0.5).float()

    # plot original | ground truth | prediciton | attention map and remove hooks
    apply_cam(single_img, single_mask, cam, class_idx=0, prediction=pred_mask)
    gradcam.remove_hooks()

# For U-Net
model_unet = get_unet_model(in_channels=1, out_channels=1)
load_unet = torch.load(
    "C:/Users/Admin/Documents/GitHub/cm2003_miniproject/checkpoints/unet_adamW_cosine_20epochs_batch16_augment",
    map_location=device,
    weights_only=True
)

model_unet.load_state_dict(load_unet["model"])
print("U-Net Attention Map:")
visualize_attention(model_unet, target_layer=model_unet.model[-1], 
                    data_loader=test_loader, device=device, sample_idx=0)

# For DeepLabV3
model_deeplab = get_deeplabv3_model(in_channels=1, out_channels=1, pretrained=False)
load_deeplab = torch.load(
    "C:/Users/Admin/Documents/GitHub/cm2003_miniproject/checkpoints/deeplab_adamW_cosine_20epochs_lr1e-4_BCElog",
    map_location=device,
    weights_only=True
)

model_deeplab.load_state_dict(load_deeplab["model"])
print("DeepLabV3 Attention Map:")
visualize_attention(model_deeplab, target_layer=model_deeplab.backbone.layer4[-1], 
                    data_loader=test_loader, device=device, sample_idx=0)
