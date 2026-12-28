# Python code for evaluation 
# Python code to assess accuracy of the segmentation 
import scipy
from skimage.metrics import hausdorff_distance
from sklearn.metrics import jaccard_score 
import torch
from collections import defaultdict
import numpy as np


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
    # counts = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))  # TP, FP, FN per img

    dice_list, iou_list,hd_list=[],[],[]

    with torch.no_grad():
        for inputs,labels in data_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)

            if isinstance(outputs,dict):
                outputs=outputs["out"]

            preds = (torch.sigmoid(outputs) > threshold).cpu().numpy()
            gts = (labels > 0.5).cpu().numpy()

            for pred,gt in zip(preds,gts):
                gt_2d,pred_2d = gt[0],pred[0]    

                dice_list.append(dice_coefficient(gt_2d,pred_2d))
                iou_list.append(intersection_over_union(gt_2d,pred_2d))
                if pred_2d.any() and gt_2d.any(): #to prevent from inf if predistion is empty
                    hd_list.append(hausdorff_dist(gt_2d,pred_2d))


    summary = {
        "dice": float(np.mean(dice_list)),
        "iou": float(np.mean(iou_list)),
        "hausdorff": float(np.mean(hd_list)) if hd_list else float("nan"),
    }

    if verbose:
        print(f"Dice: {summary['dice']: .4f} | IoU: {summary['iou']: .4f} | Hausdorff: {summary['hausdorff']:.2f}px")

    return summary


    
