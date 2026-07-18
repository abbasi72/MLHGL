from torch_geometric.nn import GCNConv
import torch.nn.functional as F
import torch.nn as nn
import torch
from HyGAN import HyGAN



class HyperGCL_DrugDisease(nn.Module):
    def __init__(self, drug_feat_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # انکودرهای ویژه‌نمای برای هر هایپرگراف
        self.disease_encoder = HyGAN(drug_feat_dim, hidden_dim)
        self.side_effect_encoder = HyGAN(drug_feat_dim, hidden_dim)
        self.target_encoder = HyGAN(drug_feat_dim, hidden_dim)
        
        # لایه‌های پیش‌بینی پیوند
        self.link_predictor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, drug_features, hypergraphs):
        # محاسبه امبدینگ‌های هر نمای هایپرگراف
        z_drug , z_disease = self.disease_encoder(drug_features, hypergraphs['disease'])
        
        return z_drug , z_disease
    
    def predict_link(self, z_drug, z_disease, pairs):
        # پیش‌بینی پیوند برای جفت دارو-بیماری
        z_src = z_drug[pairs[:, 0]]
        z_dst = z_disease[pairs[:, 1]]
        return self.link_predictor(torch.cat([z_src, z_dst], dim=-1))



