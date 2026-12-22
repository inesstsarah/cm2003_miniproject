# Python file to prepare data for training (split into batches, etc)
import os
import pandas as pd
from sklearn.model_selection import train_test_split

def split_data(df_xlsx, target_column="Pathological Result", test_size=0.15, val_size=0.15, random_state=42, save_dir=None):

    # load the excel dataset spreadsheet (combine data within one fold)
    train_fold = pd.read_excel(df_xlsx, sheet_name="fold1_train")
    test_fold= pd.read_excel(df_xlsx, sheet_name="fold1_test")
    df = pd.concat([train_fold, test_fold], ignore_index=True)

    # split the dataset into training, validation, and test sets (stratified based on target column = 'benign' default)
    train_df,temp_df = train_test_split(df, test_size=test_size + val_size, random_state=random_state, stratify=df[target_column])
    val_df, test_df = train_test_split(temp_df, test_size=test_size/(test_size + val_size), random_state=random_state, stratify=temp_df[target_column])

    # reset the raw indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # save the split datasets to excel files (if save_dir is given)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        train_df.to_excel(f"{save_dir}/train.xlsx",index=False)
        val_df.to_excel(f"{save_dir}/val.xlsx",index=False)
        test_df.to_excel(f"{save_dir}/test.xlsx",index=False)

    train_percent = len(train_df)/len(df)*100
    val_percent = len(val_df)/len(df)*100
    test_percent = len(test_df)/len(df)*100

    print(f"Data split into train ({len(train_df)} samples -> {train_percent:.2f}%), validation ({len(val_df)} samples -> {val_percent:.2f}%) and test ({len(test_df)} samples -> {test_percent:.2f}%)")

    return train_df, val_df, test_df