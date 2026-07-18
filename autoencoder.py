import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DrugFeatureAutoencoder(nn.Module):
    """
    Autoencoder برای کاهش ابعاد ویژگی‌های دارو/بیماری از 2560 به 256
    """
    def __init__(self, input_dim=2560, latent_dim=256):
        super().__init__()
        
        # Encoder: 2560 → 1024 → 512 → 256
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.Tanh()  # برای محدود کردن خروجی بین -1 و 1
        )
        
        # Decoder: 256 → 512 → 1024 → 2560
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(1024, input_dim),
            # می‌توانی Sigmoid بزنی اگر داده‌ها normalized باشند
            # nn.Sigmoid()
        )
        
        # برای نگهداری mean و std برای normalization
        self.register_buffer('data_mean', torch.zeros(input_dim))
        self.register_buffer('data_std', torch.ones(input_dim))
        
    def normalize(self, x):
        """Normalize داده‌ها با mean و std ذخیره شده"""
        return (x - self.data_mean) / (self.data_std + 1e-8)
    
    def denormalize(self, x_norm):
        """Denormalize داده‌ها"""
        return x_norm * self.data_std + self.data_mean
    
    def compute_statistics(self, data):
        """محاسبه mean و std از داده‌ها"""
        if isinstance(data, np.ndarray):
            data = torch.tensor(data, dtype=torch.float32)
        
        self.data_mean = data.mean(dim=0)
        self.data_std = data.std(dim=0) + 1e-8  # جلوگیری از تقسیم بر صفر
    
    def forward(self, x, return_latent=False):
        """
        x: input features [batch_size, 2560]
        return_latent: اگر True باشد، latent و reconstructed را برمی‌گرداند
        """
        # Normalize کردن
        x_norm = self.normalize(x)
        
        # Encoding
        latent = self.encoder(x_norm)
        
        # Decoding
        reconstructed_norm = self.decoder(latent)
        
        # Denormalize کردن
        reconstructed = self.denormalize(reconstructed_norm)
        
        if return_latent:
            return latent, reconstructed
        else:
            return reconstructed
    
    def encode(self, x):
        """فقط encoding (برای استخراج بردارهای کاهش‌یافته)"""
        x_norm = self.normalize(x)
        return self.encoder(x_norm)
    
    def decode(self, latent):
        """فقط decoding (برای بازسازی)"""
        reconstructed_norm = self.decoder(latent)
        return self.denormalize(reconstructed_norm)


# ========== Autoencoder با معماری پیچیده‌تر ==========

class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder (VAE) برای کاهش ابعاد
    بهتر از Autoencoder معمولی است چون latent space مرتب‌تری می‌سازد
    """
    def __init__(self, input_dim=2560, latent_dim=256):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Latent space parameters
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(1024, input_dim),
        )
        
    def reparameterize(self, mu, logvar):
        """Reparameterization trick برای VAE"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, return_latent=False):
        # Encoding
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        # Sampling از latent space
        z = self.reparameterize(mu, logvar)
        
        # Decoding
        reconstructed = self.decoder(z)
        
        if return_latent:
            return z, reconstructed, mu, logvar
        else:
            return reconstructed
    
    def encode(self, x):
        """فقط encoding (میانگین latent)"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        return mu  # استفاده از میانگین به جای نمونه‌گیری تصادفی
    
    def loss_function(self, recon_x, x, mu, logvar, beta=1.0):
        """Loss function برای VAE"""
        # Reconstruction loss
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        return recon_loss + beta * kl_loss


# ========== کلاس آموزش Autoencoder ==========

class AutoencoderTrainer:
    """کلاس برای آموزش Autoencoder"""
    
    def __init__(self, input_dim=2560, latent_dim=256, use_vae=False):
        self.use_vae = use_vae
        
        if use_vae:
            self.model = VariationalAutoencoder(input_dim, latent_dim)
        else:
            self.model = DrugFeatureAutoencoder(input_dim, latent_dim)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=10, factor=0.5
        )
        
    def train(self, train_data, val_data=None, epochs=100, batch_size=64):
        """
        آموزش Autoencoder - نسخه اصلاح شده
        """
        # 1. تبدیل همه چیز به تانسور
        def to_tensor(data):
            if data is None:
                return None
            if isinstance(data, list):
                data = np.array(data)
            if isinstance(data, np.ndarray):
                data = torch.tensor(data, dtype=torch.float32)
            return data
        
        train_data = to_tensor(train_data)
        val_data = to_tensor(val_data)
        
        # 2. اطمینان از shape درست
        if train_data.dim() == 1:
            train_data = train_data.unsqueeze(0)  # [2560] → [1, 2560]
        
        # 3. محاسبه statistics
        if not self.use_vae:
            self.model.compute_statistics(train_data)
        
        # 4. ایجاد DataLoader
        train_dataset = torch.utils.data.TensorDataset(train_data)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=min(batch_size, len(train_data)), 
            shuffle=True
        )
        
        if val_data is not None:
            if val_data.dim() == 1:
                val_data = val_data.unsqueeze(0)
            
            val_dataset = torch.utils.data.TensorDataset(val_data)
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=min(batch_size, len(val_data)), 
                shuffle=False
            )
        
        # 5. آموزش
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # آموزش
            self.model.train()
            epoch_train_loss = 0
            
            for batch in train_loader:
                x = batch[0]
                self.optimizer.zero_grad()
                
                if self.use_vae:
                    z, recon_x, mu, logvar = self.model(x, return_latent=True)
                    loss = self.model.loss_function(recon_x, x, mu, logvar, beta=0.1)
                else:
                    recon_x = self.model(x)
                    loss = F.mse_loss(recon_x, x)
                
                loss.backward()
                self.optimizer.step()
                epoch_train_loss += loss.item()
            
            avg_train_loss = epoch_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Validation
            if val_data is not None:
                self.model.eval()
                epoch_val_loss = 0
                
                with torch.no_grad():
                    for batch in val_loader:
                        x = batch[0]
                        
                        if self.use_vae:
                            z, recon_x, mu, logvar = self.model(x, return_latent=True)
                            loss = self.model.loss_function(recon_x, x, mu, logvar, beta=0.1)
                        else:
                            recon_x = self.model(x)
                            loss = F.mse_loss(recon_x, x)
                        
                        epoch_val_loss += loss.item()
                
                avg_val_loss = epoch_val_loss / len(val_loader)
                val_losses.append(avg_val_loss)
                
                self.scheduler.step(avg_val_loss)
                
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:3d} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
            else:
                if epoch % 10 == 0:
                    print(f"Epoch {epoch:3d} | Train Loss: {avg_train_loss:.6f}")
        
        return train_losses, val_losses if val_data is not None else train_losses

    def extract_features(self, data):
        """استخراج بردارهای کاهش‌یافته از داده‌ها"""
        # ========== اصلاح این بخش ==========
        if isinstance(data, list):
            data = np.array(data)  # لیست → numpy array
        
        if isinstance(data, np.ndarray):
            data = torch.tensor(data, dtype=torch.float32)
        # ====================================
        
        # اطمینان از shape درست
        if data.dim() == 1:
            data = data.unsqueeze(0)  # [2560] → [1, 2560]
        
        self.model.eval()
        with torch.no_grad():
            latent_features = self.model.encode(data)
        
        # اگر ورودی numpy بود، خروجی هم numpy برگردان
        if isinstance(data, np.ndarray):
            return latent_features.numpy()
        else:
            return latent_features
    
    def save_model(self, path):
        """ذخیره مدل"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'use_vae': self.use_vae
        }, path)
    
    def load_model(self, path):
        """بارگذاری مدل"""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])