import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
import pickle
from sklearn.decomposition import PCA
class HyGAN(nn.Module):
    """
    مدل HyGAN برای هایپرگراف واقعی با توجه ساختاریافته
    از توجه سراسری (all-to-all) جلوگیری می‌کند و فقط به هایپریال‌های مرتبط توجه می‌کند
    """
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Feature transformation layers
        self.W_node = nn.Linear(in_dim, hidden_dim)
        self.W_hyperedge = nn.Linear(in_dim, hidden_dim)
        
        # Attention layers
        self.attention_node = nn.Linear(hidden_dim, hidden_dim)
        self.attention_hyperedge = nn.Linear(hidden_dim, hidden_dim)
        
        # Output layer and normalization
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # برای جلوگیری از NaN در softmax
        self.softmax_eps = 1e-10
        self.mask_value = -1e9  # به جای -inf
        
    def safe_softmax(self, x, dim=-1):
        """Softmax با حفاظت در برابر NaN/Inf"""
        # 1. محدود کردن مقادیر خیلی بزرگ/کوچک
        x = torch.clamp(x, -50, 50)
        
        # 2. محاسبه softmax پایدار
        x_max = torch.max(x, dim=dim, keepdim=True)[0]
        exp_x = torch.exp(x - x_max)
        
        # 3. جلوگیری از تقسیم بر صفر
        sum_exp = torch.sum(exp_x, dim=dim, keepdim=True) + self.softmax_eps
        
        # 4. محاسبه نهایی
        softmax_val = exp_x / sum_exp
        
        # 5. جایگزینی مقادیر NaN/Inf
        softmax_val = torch.nan_to_num(softmax_val, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 6. اطمینان از نرمال‌سازی
        softmax_val = softmax_val / (torch.sum(softmax_val, dim=dim, keepdim=True) + self.softmax_eps)
        
        return softmax_val
    
    def create_structural_masks(self, hyperedge_index, num_nodes, num_hyperedges):
        """
        ساخت ماسک‌های توجه بر اساس ساختار هایپرگراف
        """
        # 1. ماسک Node-to-Hyperedge: [num_nodes, num_hyperedges]
        mask_n2h = torch.full((num_nodes, num_hyperedges), self.mask_value)
        
        # پر کردن ماسک بر اساس هایپرگراف واقعی
        for i, nodes_in_hyperedge in enumerate(hyperedge_index):
            if not torch.is_tensor(nodes_in_hyperedge):
                nodes_in_hyperedge = torch.tensor(nodes_in_hyperedge, dtype=torch.long)
            
            # فقط نودهای عضو این هایپریج می‌توانند به آن توجه کنند
            valid_indices = nodes_in_hyperedge[nodes_in_hyperedge < num_nodes]
            if len(valid_indices) > 0:
                mask_n2h[valid_indices, i] = 0
        
        # 2. ماسک Hyperedge-to-Node: [num_hyperedges, num_nodes] (ترانهاده)
        mask_h2n = mask_n2h.T.clone()
        
        # 3. جایگزینی NaN/Inf
        mask_n2h = torch.nan_to_num(mask_n2h, nan=0.0, posinf=0.0, neginf=0.0)
        mask_h2n = torch.nan_to_num(mask_h2n, nan=0.0, posinf=0.0, neginf=0.0)
        
        return mask_n2h, mask_h2n
    
    def compute_hyperedge_embeddings(self, h_nodes, hyperedge_index):
        """
        محاسبه embeddings اولیه هایپریال‌ها (میانگین نودهای عضو)
        """
        all_node_indices = []
        all_hyperedge_indices = []
        num_hyperedges = len(hyperedge_index)
        
        for i, nodes_in_hyperedge in enumerate(hyperedge_index):
            if not torch.is_tensor(nodes_in_hyperedge):
                nodes_in_hyperedge = torch.tensor(nodes_in_hyperedge, dtype=torch.long)
            
            # اطمینان از اندیس‌های معتبر
            valid_nodes = nodes_in_hyperedge[nodes_in_hyperedge < h_nodes.shape[0]]
            all_node_indices.extend(valid_nodes.tolist())
            all_hyperedge_indices.extend([i] * len(valid_nodes))
        
        # اگر هیچ ارتباطی وجود نداشت
        if len(all_node_indices) == 0:
            # بازگشت میانگین کلی نودها
            mean_embedding = h_nodes.mean(dim=0, keepdim=True)
            return mean_embedding.repeat(num_hyperedges, 1)
        
        # تبدیل به تانسور
        all_node_indices = torch.tensor(all_node_indices, dtype=torch.long)
        all_hyperedge_indices = torch.tensor(all_hyperedge_indices, dtype=torch.long)
        
        # محاسبه میانگین با scatter_mean
        h_hyperedges = scatter_mean(
            h_nodes[all_node_indices],
            all_hyperedge_indices,
            dim=0,
            dim_size=num_hyperedges
        )
        
        # جایگزینی NaN/Inf
        #h_hyperedges = torch.nan_to_num(h_hyperedges, nan=0.0, posinf=0.0, neginf=0.0)
        
        return h_hyperedges
    
    def forward(self, x, hyperedge_index):
        """
        x: snode features (shape: num_nodes × in_dim)
        hyperedge_index: لیست هایپریج‌ها (هر هایپریج لیستی از اندیس نودهای عضو)
        """
        # ========== 1. آماده‌سازی ورودی‌ها ==========
        if not torch.is_tensor(x):
            x = torch.tensor(x, dtype=torch.float32)
        
        # پاکسازی ورودی
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        #x = torch.clamp(x, -10, 10)
        
        num_nodes = x.shape[0]
        num_hyperedges = len(hyperedge_index)
        
        # ========== 2. تبدیل ویژگی‌های نودها ==========
        h_nodes = F.gelu(self.W_node(x))
        #h_nodes = torch.nan_to_num(h_nodes, nan=0.0, posinf=0.0, neginf=0.0)
        #h_nodes = torch.clamp(h_nodes, -10, 10)
        
        # ========== 3. محاسبه embeddings هایپریال‌ها ==========
        h_hyperedges = self.compute_hyperedge_embeddings(h_nodes, hyperedge_index)
        """
        with open('dis_gemma_reduced.pickle', 'rb') as handle:
            dis_features = pickle.load(handle)  # ویژگی های بیماریها
        #pca = PCA(n_components=128)
        #dis_features= pca.fit_transform(dis_features)
        h_hyperedges = dis_features#torch.tensor(dis_features,dtype =torch.float)
        #print ("type ....::::",type(h_hyperedges), h_hyperedges.shape)
        #h_hyperedges =  torch.tensor(dis_features, dtype=torch.long)
        """
        # ========== 4. ساخت ماسک‌های توجه ساختاری ==========
        mask_n2h, mask_h2n = self.create_structural_masks(hyperedge_index, num_nodes, num_hyperedges)
        
        # ========== 5. توجه نود به هایپریال (با ساختار) ==========
        query_nodes = self.attention_node(h_nodes)
        key_hyperedges = self.attention_hyperedge(h_hyperedges)
        
        # محاسبه امتیازات توجه
        attention_scores = torch.matmul(query_nodes, key_hyperedges.T) / torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float32))
        
        # اضافه کردن ماسک ساختاری (فقط هایپریال‌های مرتبط)
        attention_scores = attention_scores + mask_n2h
        
        # محدود کردن مقادیر برای جلوگیری از NaN
        attention_scores = torch.clamp(attention_scores, -50, 50)
        attention_scores = torch.nan_to_num(attention_scores, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Softmax با حفاظت
        attention_weights = self.safe_softmax(attention_scores, dim=-1)
        
        # به‌روزرسانی embeddings هایپریال‌ها
        h_hyperedges_updated = torch.matmul(attention_weights.T, h_nodes)
        
        # پاکسازی
        #h_hyperedges_updated = torch.nan_to_num(h_hyperedges_updated, nan=0.0, posinf=0.0, neginf=0.0)
        #h_hyperedges_updated = torch.clamp(h_hyperedges_updated, -10, 10)
        
        # ========== 6. توجه هایپریال به نود (با ساختار) ==========
        query_hyperedges = self.attention_hyperedge(h_hyperedges_updated)
        key_nodes = self.attention_node(h_nodes)
        
        # محاسبه امتیازات توجه
        attention_scores = torch.matmul(query_hyperedges, key_nodes.T) / torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float32))
        
        # اضافه کردن ماسک ساختاری (فقط نودهای مرتبط)
        attention_scores = attention_scores + mask_h2n
        
        # محدود کردن مقادیر
        attention_scores = torch.clamp(attention_scores, -50, 50)
        attention_scores = torch.nan_to_num(attention_scores, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Softmax با حفاظت
        attention_weights = self.safe_softmax(attention_scores, dim=-1)
        
        # به‌روزرسانی embeddings نودها
        h_nodes_updated = torch.matmul(attention_weights.T, h_hyperedges_updated)
        
        # پاکسازی
        #h_nodes_updated = torch.nan_to_num(h_nodes_updated, nan=0.0, posinf=0.0, neginf=0.0)
        #h_nodes_updated = torch.clamp(h_nodes_updated, -10, 10)
        
        # ========== 7. اتصال باقیمانده و نرمال‌سازی ==========
        # محدود کردن قبل از جمع
        #h_nodes = torch.clamp(h_nodes, -10, 10)
        
        # جمع باقیمانده
        h_nodes_combined = h_nodes + h_nodes_updated
        
        # پاکسازی
        h_nodes_combined = torch.nan_to_num(h_nodes_combined, nan=0.0, posinf=0.0, neginf=0.0)
        
        # نرمال‌سازی لایه
        h_nodes_combined = self.layer_norm(h_nodes_combined)
        
        # لایه خروجی
        h_nodes_final = F.gelu(self.output_layer(h_nodes_combined))
        
        # پاکسازی نهایی
        h_nodes_final = torch.nan_to_num(h_nodes_final, nan=0.0, posinf=0.0, neginf=0.0)
        h_nodes_final = torch.clamp(h_nodes_final, -10, 10)
        
        return h_nodes_final, h_hyperedges_updated
        # ========== ۱. آماده‌سازی ==========
        """x = torch.nan_to_num(x, nan=0.0)
        num_nodes = x.shape[0]
        
        # ========== ۲. تبدیل ویژگی نودها ==========
        h_nodes = F.gelu(self.W_node(x))
        
        # ========== ۳. محاسبه embedding هایپرادج (میانگین ساده) ==========
        # از تابع compute_hyperedge_embeddings خود شما استفاده می‌کنیم
        h_hyperedges = self.compute_hyperedge_embeddings(h_nodes, hyperedge_index)
        
        # ========== ۴. بدون توجه! مستقیماً خروجی بگیرید ==========
        # خروجی نهایی: همان h_nodes و h_hyperedges (به‌روزرسانی نشده)
        # در صورت تمایل می‌توانید یک residual یا layer norm هم اضافه کنید، اما برای ablation صرفاً همین کافی است.
        return h_nodes, h_hyperedges"""
    
    
    
    