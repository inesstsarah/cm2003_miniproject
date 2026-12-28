# Python code for evaluation 
# Python code to assess accuracy of the segmentation 
import scipy
from skimage.metrics import jaccard_score, hausdorff_distance
import torch
from collections import defaultdict


def dice_coefficient(gt_img, res_img):
    '''Function to calculate Dice coefficient of a segmentation result and 
    a ground truth segmentation. Measurement is done in voxels, not mm. 
    Inputs
        gt_img [2D image array]: ground segmentation truth image 
        res_img [2D image array]: segmentation result image
    Results
        dice_coeff [float]: calculated dice coefficient of the two images'''
    jaccard = jaccard_score(gt_img.flatten(), res_img.flatten())
    dice_coeff = 2*jaccard / (1 + jaccard)
    return dice_coeff 

def hausdorff_dist(gt_img, res_img):
    '''Function to calcualte Hausdorff distance between 2 segmentation results.
    Measurement is done in voxels, not mm. 
    Inputs
        gt_img [2D image array]: ground segmentation truth image 
        res_img [2D image array]: segmentation result image
    Results
        haus_dist: calculated dice coefficient of the two images'''
    haus_dist = hausdorff_distance(gt_img.astype(bool), res_img.astype(bool))
    return haus_dist

def intersection_over_union(gt_img, res_img):
    '''Function to calculate intersection over union between 2 segmentation results
    Inputs
            gt_img [2D image array]: ground segmentation truth image 
            res_img [2D image array]: segmentation result image
        Results
            dice_coeff [float]: calculated dice coefficient of the two images'''
    iou = jaccard_score(gt_img.flatten(), res_img.flatten())
        
    return iou 

def evaluate(model, data_loader, device, threshold=0.5, verbose=True):
    """
    Evaluate a binary segmentation model with the Dice score per 2D image.

    Args:
        model (nn.Module): Model that outputs one logit per pixel, shape (B, 1, H, W).
        data_loader (DataLoader): Loader whose batches contain "image", "label" and "volume".
        device (torch.device): Device to run the model on.
        threshold (float): Probability threshold for a pixel to count as tumour.
        verbose (bool): Print the result.

    Returns:
        dict with "dice" (mean over volumes) and "dice_per_volume" (list).
    """
    model.eval()
    model.to(device)
    counts = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))  # TP, FP, FN per img

    with torch.no_grad():
        for batch in data_loader:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            preds = torch.sigmoid(model(inputs)) > threshold
            labels = labels > 0.5
            tp = (preds & labels).flatten(1).sum(1)
            fp = (preds & ~labels).flatten(1).sum(1)
            fn = (~preds & labels).flatten(1).sum(1)

            #dice_per_img += torch.stack()
            
            for v, t, p, n in zip(batch["image"].tolist(), tp.cpu(), fp.cpu(), fn.cpu()): # Change from volume to image
                counts[v] += torch.stack([t, p, n]).double()

    dice_per_img = []
    for tp, fp, fn in counts.values():
        if tp + fp + fn > 0:  # volumes without tumour and without predicted tumour are skipped
            dice_per_img.append((2 * tp / (2 * tp + fp + fn)).item())
    dice = sum(dice_per_img) / len(dice_per_img) if dice_per_img else float("nan")
    if verbose:
        print(f"Mean Dice per volume: {dice:.4f} ({len(dice_per_img)} volumes)")
    return {"dice": dice, "dice_per_volume": dice_per_img}    


    
