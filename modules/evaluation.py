# Python code for evaluation 
# Python code to assess accuracy of the segmentation 
import scipy
from skimage.metrics import jaccard_score, hausdorff_distance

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

def evaluate():
    


    
