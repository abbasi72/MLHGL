import torch
import numpy as np
from torch_geometric.data import Data, HeteroData
from sklearn.neighbors import NearestNeighbors

def build_hypergraphs_drug(drug_disease_mat):#, drug_side_effect_mat, drug_target_mat):
    """
    ساخت هایپرگراف‌های چندمُدی از ماتریس‌های ورودی.
    
    Args:
        drug_disease_mat: ماتریس تعامل دارو-بیماری (شکل: num_drugs × num_diseases).
        drug_side_effect_mat: ماتریس دارو-اثر جانبی (شکل: num_drugs × num_side_effects).
        drug_target_mat: ماتریس دارو-پروتئین (شکل: num_drugs × num_targets).
    
    Returns:
        hyperedge_indices: لیست هایپریج‌ها برای هر نمای هایپرگراف.
    """
    num_drugs = drug_disease_mat.shape[0]
    
    # هایپرگراف دارو-بیماری (هر بیماری یک هایپریج)
    disease_hyperedges = []
    for disease_idx in range(drug_disease_mat.shape[1]):
        drugs = np.where(drug_disease_mat[:, disease_idx] == 1)[0]
        if len(drugs) > 0:
            disease_hyperedges.append(drugs)
     
    #disease_hyperedges = [[i] for i in range(drug_disease_mat.shape[0])]
    
    """
    # هایپرگراف دارو-اثر جانبی (هر اثر جانبی یک هایپریج)
    side_effect_hyperedges = []
    for se_idx in range(drug_side_effect_mat.shape[1]):
        drugs = np.where(drug_side_effect_mat[:, se_idx] == 1)[0]
        if len(drugs) > 0:
            side_effect_hyperedges.append(drugs)
    
    # هایپرگراف دارو-پروتئین (هر پروتئین یک هایپریج)
    target_hyperedges = []
    for target_idx in range(drug_target_mat.shape[1]):
        drugs = np.where(drug_target_mat[:, target_idx] == 1)[0]
        if len(drugs) > 0:
            target_hyperedges.append(drugs)
    """
    return {
        'disease': disease_hyperedges#,
        #'side_effect': side_effect_hyperedges,
        #'target': target_hyperedges
    }
def build_hypergraphs_dis(drug_disease_mat):
    """
    ساخت هایپرگراف‌های چندمُدی از ماتریس‌های ورودی.
    
    Args:
        drug_disease_mat: ماتریس تعامل دارو-بیماری (شکل: num_drugs × num_diseases).

    
    Returns:
        hyperedge_indices: لیست هایپریج‌ها برای هر نمای هایپرگراف.
    """
    num_dis = drug_disease_mat.shape[0]
    
    # هایپرگراف دارو-بیماری (هر دارو یک هایپریج)
    disease_hyperedges = []
    for disease_idx in range(drug_disease_mat.shape[1]):
        drugs = np.where(drug_disease_mat[:, disease_idx] == 1)[0]
        if len(drugs) > 0:
            disease_hyperedges.append(drugs)
 
    return {
        'drug': disease_hyperedges,

    }