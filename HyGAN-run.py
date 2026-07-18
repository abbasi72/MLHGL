# پارامترها
in_dim = 200  # بعد ویژگی‌های ورودی (مثلاً ویژگی‌های داروها)
hidden_dim = 128

# ساخت مدل HyGAN
hygan = HyGAN(in_dim, hidden_dim)

# داده‌های نمونه
num_nodes = 100
x = torch.randn(num_nodes, in_dim)  # ویژگی‌های گره‌ها
hyperedge_index = torch.tensor([
    [0, 0, 1, 1, 2, 2],  # اندیس هایپریج‌ها
    [0, 1, 1, 2, 2, 3]   # اندیس گره‌های عضو هایپریج
])

# اجرای مدل
node_embeddings = hygan(x, hyperedge_index)
print("امبدینگ نهایی گره‌ها:", node_embeddings.shape)  # شکل: (num_nodes, hidden_dim)