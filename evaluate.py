from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import roc_curve
from numpy import argmax
import torch
from sklearn import metrics
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import auc
from sklearn.metrics import average_precision_score, precision_recall_curve
"""
# پیش‌بینی نهایی
with torch.no_grad():
    z_combined = model(drug_features, hypergraphs)
    probs = model.predict_link(z_combined, test_pairs).cpu().numpy()
    labels = test_labels.cpu().numpy()
    
    auc = roc_auc_score(labels, probs)
    ap = average_precision_score(labels, probs)
    print(f"AUC: {auc:.4f}, AP: {ap:.4f}")
"""
def score(y,z):# false positive rate
    FPR = []
    # true positive rate
    TPR = []
    # Iterate thresholds from 0.0 to 1.0
    thresholds = np.arange(0.0, 1.001, 0.01)
    # array([0. , 0.2, 0.4, 0.6, 0.8, 1. ])
    # get number of positive and negative examples in the dataset
    P = sum(y)
    N = len(y) - P
    # iterate through all thresholds and determine fraction of true positives
    # and false positives found at this threshold
    for thresh in thresholds:
        FP=0
        TP=0
        #thresh = round(thresh,2) #Limiting floats to two decimal points, or threshold 0.6 will be 0.6000000000000001 which gives FP=0
        for i in range(len(z)):
            if (z[i] >= thresh):
                if y[i] == 1:
                    TP = TP + 1
                if y[i] == 0:
                    FP = FP + 1
        FPR.append(FP/N)
        TPR.append(TP/P)

    return FPR,TPR
from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np

def find_best_f1_threshold(y_true, y_pred_proba):
    """
    نسخه امن با بررسی‌های بیشتر
    """
    best_threshold = 0.5
    best_f1 = 0
    best_precision = 0
    best_recall = 0
    
    thresholds = np.arange(0.01, 1.0, 0.01)  # گام‌های کوچک‌تر
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # بررسی اینکه آیا نمونه مثبت پیش‌بینی شده است
        if np.sum(y_pred) == 0:
            continue  # از این threshold صرف نظر کن
        
        # بررسی اینکه آیا نمونه منفی پیش‌بینی شده است
        if np.sum(y_pred) == len(y_pred):
            continue  # همه نمونه‌ها مثبت پیش‌بینی شده‌اند
        
        # محاسبه معیارها
        f1 = f1_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_precision = precision
            best_recall = recall
    
    # اگر هیچ threshold مناسبی پیدا نشد
    if best_f1 == 0:
        print("⚠️  No suitable threshold found. Using default threshold 0.5")
        y_pred_default = (y_pred_proba >= 0.5).astype(int)
        best_f1 = f1_score(y_true, y_pred_default, zero_division=0)
        best_precision = precision_score(y_true, y_pred_default, zero_division=0)
        best_recall = recall_score(y_true, y_pred_default, zero_division=0)
    
    return  best_threshold, best_f1, best_precision, best_recall


def find_f1_threshold(y_true, y_pred_proba,best_thre_val):
    
    
    
    y_pred = (y_pred_proba >= best_thre_val).astype(int)
        
    
        
    # محاسبه معیارها
    f1 = f1_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    
    
    return   f1, precision, recall
   
def acc_test(Z_real,Y_test,best_thre_val):

    Z_real=Z_real.detach().numpy()
    Y_test=Y_test.detach().numpy()
    auc_ok = roc_auc_score(Y_test,Z_real)
    aupr_ok = average_precision_score(Y_test, Z_real)
    F1, precision, recall =find_f1_threshold(Y_test,Z_real,best_thre_val)
    
    
    print ("AUPR = ", aupr_ok , "auc = " , auc_ok)
    return auc_ok,aupr_ok, precision, recall, F1
  
def acc(Z_real,Y_test):

    Z_real=Z_real.detach().numpy()
    Y_test=Y_test.detach().numpy()
    auc_ok = roc_auc_score(Y_test,Z_real)
    aupr_ok = average_precision_score(Y_test, Z_real)
    best_threshold, F1, precision, recall =find_best_f1_threshold(Y_test,Z_real)
    """
    pre, re, th = precision_recall_curve(Y_test, Z_real)
    auc_precision_recall_f = metrics.auc(re, pre)

    # calculate roc curves
    fpr, tpr, thresholds = roc_curve(Y_test, Z_real)
    # get the best threshold
    J = tpr - fpr
    ix = argmax(J)
    best_thresh = thresholds[ix]
    print('Best Threshold=%f' % (best_thresh))
    
    Z_test=Z_real
    


    TP = 0
    TN = 0
    FN = 0
    FP = 0

    
    for i in range(len(Z_test)):

        if Z_real[i]>=0.3:# best_thresh :
          Z_test[i]=1
        else :
          Z_test[i]=0
        
        
        
        if (Y_test[i] == 1) and (Z_test[i] == 1):
            TP += 1
        if (Y_test[i] == 1) and (Z_test[i] == 0):
            FN += 1
        if (Y_test[i] == 0) and (Z_test[i] == 1):
            FP += 1
        if (Y_test[i] == 0) and (Z_test[i] == 0):
            TN += 1

    if (TP + TN + FP + FN )==0 :
      acc = 0 
    else :
      acc = (TP + TN)/(TP + TN + FP + FN)
    if (TP+FP)==0 : 
      precision= 0 
    else :
      precision = TP / (TP + FP)
    if (TP+FN)==0:
      recall=0
    else :
      recall = TP / (TP + FN)
    if (2*TP + FP + FN )==0 :
      F1=0
    else :
      F1 = 2*TP /(2*TP + FP + FN )


    pre, re, th = precision_recall_curve(Y_test, Z_test)
    
    # Use AUC function to calculate the area under the curve of precision recall curve
    auc_precision_recall = metrics.auc(re, pre)
    print('test_AUPR binary : ', auc_precision_recall)
    
    print('test_AUPR fuzzy : ', auc_precision_recall_f)
  
    FPR, TPR = score(Y_test,Z_real)
    auc = metrics.auc(FPR,TPR)
    auc2 = roc_auc_score(Y_test,Z_test)


    print ('test AUC fuzzy: ',auc)
    print ('test AUC2 bin : ',auc2)
    print ( " F1, precision , recall   :::::", F1, precision, recall)
    """
    
    print ("AUPR = ", aupr_ok , "auc = " , auc_ok)
    return auc_ok,aupr_ok, precision, recall, F1, best_threshold