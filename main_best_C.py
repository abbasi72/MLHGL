import pickle
import pandas as pd 
import torch
import build_hypergraphs
import HyperGCL_DrugDisease_best
import Drug_Feature_Dataset
import autoencoder
import HyGAN
#import PUlearning
import torch.nn.functional as F
import numpy as np
import evaluate
from numpy import random
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

from torch.utils.data import DataLoader, TensorDataset
import torch
# پارامترها
drug_feat_dim = 768  # بعد ویژگی‌های داروها
dis_feat_dim = 200
hidden_dim = 128
lr = 0.001
epochs = 200
num_drugs = 269
num_dis = 598
batch_size = 512
# Dataset سفارشی

# لایه پیش‌بینی نهایی (اضافه کنید به مدل)
class PredictionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, drug_vec, disease_vec):
        combined = torch.cat([drug_vec, disease_vec], dim=1)
        return self.fc(combined)
      

################################################################################################################
# داده‌های ورودی (مثال)

df = pd.read_csv("data_C/drug_dis" , header=None, encoding='utf-8-sig')#drug_dis
feature_dr_dis = df.to_numpy()
drug_disease_mat = feature_dr_dis  # ماتریس تعامل
####################################
with open('drug_C_gemma_reduced.pickle', 'rb') as handle:
    drug_features_gamma = pickle.load(handle)  # ویژگی‌های داروها
with open('dis_C_gemma_reduced.pickle', 'rb') as handle:
    disease_features_gamma = pickle.load(handle)  # ویژگی های بیماریها
"""    
with open('drug_C_gemma_alldata.pickle', 'rb') as handle:
    drug_features_gamma = pickle.load(handle)  # ویژگی‌های داروها
with open('dis_C_gemma_alldata.pickle', 'rb') as handle:
    disease_features_gamma = pickle.load(handle)  # ویژگی های بیماریها  
"""      
"""
drug_features_gamma = np.array(drug_features_gamma)
disease_features_gamma = np.array(disease_features_gamma)
drug_features_gamma = np.squeeze(drug_features_gamma, axis=1)
disease_features_gamma = np.squeeze(disease_features_gamma, axis=1)
"""
drug_features = torch.tensor(drug_features_gamma, dtype=torch.float32)
dis_features = torch.tensor(disease_features_gamma, dtype=torch.float32)

#################################################################################################################
# 2. آموزش Autoencoder برای داروها
"""print("Training Autoencoder for drug features...")
ae_trainer_drug = autoencoder.AutoencoderTrainer(input_dim=2048, latent_dim=256, use_vae=True)

# تقسیم داده به train/val
if isinstance(drug_features_gamma, list):
    drug_features_np = np.array(drug_features_gamma, dtype=np.float32)
elif torch.is_tensor(drug_features_gamma):
    drug_features_np = drug_features_gamma.numpy()
else:
    drug_features_np = drug_features_gamma
train_idx = int(0.8 * len(drug_features_np))
train_data_drug = drug_features_np[:train_idx]
val_data_drug = drug_features_np[train_idx:]

# آموزش
ae_trainer_drug.train(train_data_drug, val_data_drug, epochs=100, batch_size=32)

# استخراج ویژگی‌های کاهش‌یافته
drug_features_reduced = ae_trainer_drug.extract_features(drug_features_np)
print(f"Drug features reduced from {drug_features_np.shape} to {drug_features_reduced.shape}")
######################################################
# 3. آموزش Autoencoder برای بیماری‌ها (یا استفاده از همان مدل)
print("Training Autoencoder for disease features...")
ae_trainer_disease = autoencoder.AutoencoderTrainer(input_dim=2048, latent_dim=128, use_vae=True)

if isinstance(disease_features_gamma, list):
    disease_features_np = np.array(disease_features_gamma, dtype=np.float32)
elif torch.is_tensor(disease_features_gamma):
    disease_features_np = disease_features_gamma.numpy()
else:
    disease_features_np = disease_features_gamma
train_idx = int(0.8 * len(disease_features_np))
train_data_disease = disease_features_np[:train_idx]
val_data_disease = disease_features_np[train_idx:]



ae_trainer_disease.train(train_data_disease, val_data_disease, epochs=100, batch_size=32)
disease_features_reduced = ae_trainer_disease.extract_features(disease_features_np)
print(f"Disease features reduced from {disease_features_np.shape} to {disease_features_reduced.shape}")

# 4. تبدیل به tensor برای مدل HyGAN
drug_features = torch.tensor(drug_features_reduced, dtype=torch.float32)
dis_features = torch.tensor(disease_features_reduced, dtype=torch.float32)

with open('drug_C_gemma_reduced.pickle', 'wb') as file:
    pickle.dump(drug_features, file) 
with open('dis_C_gemma_reduced.pickle', 'wb') as file:
    pickle.dump(dis_features, file)
print ("kkkkkkkkkkkkkkkkkkkkkkkkk")
"""
#drug_features = drug_features_gamma
#dis_features = disease_features_gamma
"""
pca = PCA(n_components=256)
drug_features= pca.fit_transform(drug_features)
pca = PCA(n_components=256)
dis_features = pca.fit_transform(dis_features)
"""
####################################################################################################################
# ساخت هایپرگراف‌ها
hypergraphs = build_hypergraphs.build_hypergraphs_drug(drug_disease_mat)
###################################################################################################################

drug_feat_dim = len(drug_features[0])
dis_feat_dim = len(dis_features[0])
# مدل و بهینه‌ساز
model = HyperGCL_DrugDisease_best.HyperGCL_DrugDisease(drug_feat_dim, hidden_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

######################################################################################################################
# آموزش
n_splits =1
random_state=42
np.random.seed(random_state)

# لیست‌ها برای ذخیره نتایج هر فولد
fold_aucs = []
fold_auprs = []
fold_precisions = []
fold_recalls = []
fold_f1_scores = []
fold_treshold=[]
for fold in range(n_splits):
    
    print(f"\n=================== Fold {fold + 1} ========================")
    
    df_n = pd.read_csv(f"folds_data_C_manual/fold_{fold+1}/train_set/train_neg.csv")#output/folds/fold_{fold+1}/train_negatives_unlabeled.csv")# , header=None)
    neg_pairs_tr = np.zeros((len(df_n["drug_idx"].to_numpy()), 2), dtype=float)
    df_p = pd.read_csv(f"folds_data_C_manual/fold_{fold+1}/train_set/train_pos.csv")# , header=None)
    pos_pairs_tr = np.zeros((len(df_p["drug_idx"].to_numpy()), 2), dtype=float)

    # پر کردن آرایه‌ها
    pos_pairs_tr[:, 0] = df_p["drug_idx"].to_numpy()
    pos_pairs_tr[:, 1] = df_p["disease_idx"].to_numpy()

    neg_pairs_tr[:, 0] = df_n["drug_idx"].to_numpy()
    neg_pairs_tr[:, 1] = df_n["disease_idx"].to_numpy()

    ##########################################################################
    df_n = pd.read_csv(f"folds_data_C_manual/fold_{fold+1}/val_set/val_neg.csv")# , header=None)
    neg_pairs_val = np.zeros((len(df_n["drug_idx"].to_numpy()), 2), dtype=float)
    df_p = pd.read_csv(f"folds_data_C_manual/fold_{fold+1}/val_set/val_pos.csv")# , header=None)
    pos_pairs_val = np.zeros((len(df_p["drug_idx"].to_numpy()), 2), dtype=float)

    # پر کردن آرایه‌ها
    pos_pairs_val[:, 0] = df_p["drug_idx"].to_numpy()
    pos_pairs_val[:, 1] = df_p["disease_idx"].to_numpy()

    neg_pairs_val[:, 0] = df_n["drug_idx"].to_numpy()
    neg_pairs_val[:, 1] = df_n["disease_idx"].to_numpy()
    ##########################################################################  
    df_n = pd.read_csv("folds_data_C_manual/test_set/test_neg.csv", header=None)
    neg_pairs_test = np.zeros((len(df_n[0].to_numpy()), 2), dtype=float)
    df_p = pd.read_csv("folds_data_C_manual/test_set/test_pos.csv" , header=None)
    pos_pairs_test = np.zeros((len(df_p[0].to_numpy()), 2), dtype=float)

    # مقداردهی مستقیم
    neg_pairs_test = np.zeros((len(df_n), 2), dtype=float)
    pos_pairs_test = np.zeros((len(df_p), 2), dtype=float)

    # دسترسی با شماره ستون (0 و 1)
    pos_pairs_test[:, 0] = df_p[0].to_numpy()  # ستون اول
    pos_pairs_test[:, 1] = df_p[1].to_numpy()  # ستون دوم

    neg_pairs_test[:, 0] = df_n[0].to_numpy()
    neg_pairs_test[:, 1] = df_n[1].to_numpy()
    
    
    ##########################################################################
    print (f" pos pairs and neg pairs : {len(pos_pairs_tr)},{len(neg_pairs_tr)},{len(pos_pairs_val)}, {len(neg_pairs_val)},{len(pos_pairs_test)}, {len(neg_pairs_test)}")
    
    ####
    for epoch in range(epochs):
    
            optimizer.zero_grad()
            
            # تولید امبدینگ‌ها
            z_drug , z_dis = model(drug_features, hypergraphs)
           
            # نمونه گیری از جفتهای مثبت و منفی 
            pos_pairs = pos_pairs_tr # جفت‌های مثبت (دارو-بیماری موجود)
            neg_pairs = neg_pairs_tr # جفت‌های منفی (دارو-بیماری ناموجود)
            print (z_dis)
            # پیش‌بینی
            pos_probs = model.predict_link(z_drug, z_dis, pos_pairs)
            neg_probs = model.predict_link(z_drug, z_dis, neg_pairs)
            
            
            # تابع زیان
            
            loss_model =  F.binary_cross_entropy(
                torch.cat([pos_probs, neg_probs]),
                torch.cat([torch.ones_like(pos_probs), torch.zeros_like(neg_probs)])
            )
            

            loss_model.backward()
            optimizer.step()
            
            print(f"Epoch {epoch} finished, Average Loss: {loss_model:.4f}")
    # validate result 
    # پیش‌بینی
    pos_probs = model.predict_link(z_drug, z_dis, pos_pairs_val)#ar_one[index_test_pos,:])#index_test_pos)#
    neg_probs = model.predict_link(z_drug, z_dis, neg_pairs_val)#ar_zero[index_test_neg,:])#index_test_neg)#
    
    auc, aupr, precision, recall, F1, th = evaluate.acc(torch.cat([pos_probs, neg_probs]),
            torch.cat([torch.ones_like(pos_probs), torch.zeros_like(neg_probs)]))    
    # ذخیره نتایج
    fold_aucs.append(auc)
    fold_auprs.append(aupr)
    fold_precisions.append(precision)
    fold_recalls.append(recall)
    fold_f1_scores.append(F1)
    fold_treshold.append(th)
    print ( " Fold ",fold, " :   *auc : ", np.mean(fold_aucs)," *aupr : ", np.mean(fold_auprs),
        " *precision : ",np.mean(fold_precisions)," *recall : ",np.mean(fold_recalls)," *F1_score : ",np.mean(fold_f1_scores))
   
# پیش‌بینی

print ("*******************final_test ******************")
pos_probs = model.predict_link(z_drug, z_dis, pos_pairs_test)#ar_one[index_test_pos,:])#index_test_pos)#
neg_probs = model.predict_link(z_drug, z_dis, neg_pairs_test)#ar_zero[index_test_neg,:])#index_test_neg)#
"""
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
y_true = torch.cat([torch.ones_like(pos_probs), torch.zeros_like(neg_probs)])
y_true = y_true.detach().cpu().numpy()
probs_mlhgl = torch.cat([pos_probs, neg_probs])
probs_mlhgl = probs_mlhgl.detach().cpu().numpy()
# منحنی ROC
# ===============================
plt.figure(figsize=(6,5))
fpr, tpr, _ = roc_curve(y_true, probs_mlhgl)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, lw=2, label=f'MLHGL (AUC = {roc_auc:.3f})')
plt.plot([0,1], [0,1], 'k--', lw=1, label='Random (AUC=0.5)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve of MLHGL on CTD Test Set')
plt.legend(loc='lower right')
plt.grid(linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('roc_mlhgl.pdf')
plt.show()

# ===============================
# منحنی Precision-Recall
# ===============================
plt.figure(figsize=(6,5))
precision, recall, _ = precision_recall_curve(y_true, probs_mlhgl)
ap = average_precision_score(y_true, probs_mlhgl)
plt.plot(recall, precision, lw=2, label=f'MLHGL (AP = {ap:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve of MLHGL on CTD Test Set')
plt.legend(loc='lower left')
plt.grid(linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('pr_mlhgl.pdf')
plt.show()
"""

auc, aupr, precision, recall, F1 = evaluate.acc_test(torch.cat([pos_probs, neg_probs]),
        torch.cat([torch.ones_like(pos_probs), torch.zeros_like(neg_probs)]),np.mean(fold_treshold))
print (f"auc ={auc}, aupr = {aupr}, F1 = {F1}, precision = {precision}, recall = {recall}")

##################################################################################
disease_idx = 16
num_drugs = z_drug.shape[0]

# ساخت آرایه از همه جفت‌ها
pairs_array = np.array([[i, disease_idx] for i in range(num_drugs)], dtype=np.int64)

# پیش‌بینی احتمالات
all_probs = model.predict_link(z_drug, z_dis, pairs_array)

# تبدیل به آرایه numpy یک‌بعدی
if torch.is_tensor(all_probs):
    all_probs = all_probs.detach().cpu().numpy().flatten()
else:
    all_probs = np.asarray(all_probs).flatten()

# یافتن ۲۰ داروی برتر
top_20_indices = np.argsort(all_probs)[-30:][::-1]
top_20_probs = all_probs[top_20_indices]

print(f"Top 20 drugs for disease {disease_idx}:")
for idx, prob in zip(top_20_indices, top_20_probs):
    print(f"  Drug {idx}: probability = {prob:.4f}")
