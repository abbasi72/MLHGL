#مرحله ۲: بارگذاری مدل و توکنایزر
import torch
from transformers import AutoTokenizer, AutoModel, pipeline, AutoModelForCausalLM
import numpy as np
import pandas as pd
import pickle

import joblib
 
#num_drugs = 269
#num_dis = 598
# کد سریع و ساده
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
#مرحله ۳: تابع استخراج ویژگی
def extract_features_with_gemma(text, model, tokenizer, layer_index=-2):
    """
    نسخه اصلی با خطایابی - خطاها را پنهان نمی‌کند
    """
    # چک اولیه
    if not isinstance(text, str):
        raise TypeError(f"ورودی باید string باشد، نه {type(text)}")
    
    text = text.strip()
    if len(text) == 0:
        raise ValueError("متن ورودی خالی است")
    
    # پردازش
    prompt = f"Medical description of: {text}"
    print ("input text : ", text)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256,  # بازگشت به مقدار منطقی
        padding=True,
        return_attention_mask=True
    )
    #print ("input tokenizer dimension model : ",len(inputs),len(inputs[0]))#inputs.shape)
    print ("input Gemma model  ( tokenizer ) : ", inputs)
    device = model.device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        #print ("initial output vector dimensional  : ",outputs.shape)
        print ("initial output vector  : ",outputs , len(outputs))
        # چک hidden states
        if outputs.hidden_states is None:
            raise RuntimeError("مدل hidden_states برنمی‌گرداند")
        
        hidden_states = outputs.hidden_states[layer_index]
        
        # Pooling با چک
        attention_mask = inputs['attention_mask'].unsqueeze(-1).float()
        
        # اگر مشکلی هست، همینجا مشخص می‌شود
        masked_states = hidden_states * attention_mask
        sum_states = masked_states.sum(dim=1)
        sum_mask = attention_mask.sum(dim=1)
        
        # گزارش اگر مشکلی باشد
        if torch.any(sum_mask == 0):
            bad_indices = torch.where(sum_mask == 0)[0]
            print(f"⚠️  هشدار: sum_mask=0 برای indices: {bad_indices.tolist()}")
            print(f"   attention_mask: {attention_mask[bad_indices].sum(dim=1)}")
        
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        pooled = sum_states / sum_mask
        
        # چک مقادیر نامعتبر
        if torch.isnan(pooled).any():
            nan_mask = torch.isnan(pooled)
            nan_count = nan_mask.sum().item()
            print(f"🔍 دیباگ NaN:")
            print(f"  hidden_states range: [{hidden_states.min():.3f}, {hidden_states.max():.3f}]")
            print(f"  sum_states range: [{sum_states.min():.3f}, {sum_states.max():.3f}]")
            print(f"  sum_mask range: [{sum_mask.min():.3f}, {sum_mask.max():.3f}]")
            raise RuntimeError(f"{nan_count} مقدار NaN ایجاد شد")
        
        # نرمال‌سازی
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
    
    result = pooled.cpu().numpy().squeeze()
    
    # چک نهایی
    if result.ndim == 0:
        raise RuntimeError(f"خروجی اسکالر شد: {result}")
    
    if np.isnan(result).any():
        raise RuntimeError(f"NaN در خروجی نهایی")
    
    print ("final output vector dimensional : ", result.shape)
    print ("final output vector  :: ", result)
    return result

#def extract_features_with_gemma(texts, model, tokenizer, layer_index=-2, pooling="mean"):
    """
    استخراج ویژگی از متون با استفاده از Gemma
    
    پارامترها:
    texts: لیستی از متون
    model: مدل Gemma
    tokenizer: توکنایزر Gemma
    layer_index: index لایه برای استخراج ویژگی (پیش‌فرض: لایه ماقبل آخر)
    pooling: روش pooling ('mean', 'max', 'cls')
    
    بازگشت:
    numpy array از ویژگی‌ها
    """
    """
    # توکنایز کردن متون
    inputs = tokenizer(
        texts, 
        return_tensors="pt", 
        padding=True, 
        truncation=True, 
        max_length=512,
        return_attention_mask=True
    )
    
    # انتقال به دستگاه مناسب
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # استخراج ویژگی‌ها بدون محاسبه گرادیان
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        
        # گرفتن hidden states از لایه مورد نظر
        hidden_states = outputs.hidden_states[layer_index]
        
        # اعمال pooling برای تبدیل به بردار ثابت
        if pooling == "mean":
            # میانگین با در نظر گرفتن attention mask
            attention_mask = inputs['attention_mask'].unsqueeze(-1)
            hidden_states = hidden_states * attention_mask
            pooled_output = hidden_states.sum(dim=1) / attention_mask.sum(dim=1)
        elif pooling == "max":
            # ماکسیمم
            pooled_output = hidden_states.max(dim=1)[0]
        elif pooling == "cls":
            # توکن [CLS] - اگر مدل داشته باشد
            pooled_output = hidden_states[:, 0, :]
        else:
            raise ValueError("pooling method باید 'mean', 'max', یا 'cls' باشد")
    
    return pooled_output.cpu().numpy()
"""

# مسیر پوشه محلی که مدل را دانلود کردید
local_model_path = "C:/abbasi/HyGCL/gemma_2b"  # مسیر کامل رو بده

# بارگذاری توکنایزر با اشاره مستقیم به spiece.model
tokenizer = AutoTokenizer.from_pretrained(
    local_model_path,
    use_fast=False 
)
print ("kk")
#from transformers import BitsAndBytesConfig
import torch
"""
quantization_config1 = BitsAndBytesConfig(
    load_in_4bit=True,  # یا load_in_8bit=True
    bnb_4bit_compute_dtype=torch.float16
)"""
# بارگذاری مدل
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    
    #quantization_config=quantization_config1,
    dtype=torch.float32,
    device_map="auto" if torch.cuda.is_available() else None
)
model = model.to(torch.float32)
print (model)
"""
with open('data/feature_drug_distil.pickle', 'rb') as handle:
    drug_features = pickle.load(handle)  # ویژگی‌های داروها
with open('data/feature_dis_distil.pickle', 'rb') as handle:
    dis_features = pickle.load(handle)  # ویژگی های بیماریها
print ("cc")"""

# اگر توکنایزر پد ندارد، آن را تنظیم کنید
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

"""
try:
    df_dr = pd.read_csv("data_C/DrugsName", encoding='utf-8-sig')
except:
    try:
        df_dr = pd.read_csv("data_C/DrugsName", encoding='windows-1256')
    except:
        df_dr = pd.read_csv("data_C/DrugsName", encoding='utf-8', errors='ignore')
"""      
df_dr = pd.read_csv("data_C/DrugsName", header=None, encoding='utf-8-sig')
drug_names = df_dr[0]#["name"]
num_drugs = len(drug_names)
df_dis = pd.read_csv("data_C/DiseasesName", header=None, encoding='utf-8-sig') 
dis_names = df_dis[0]#["name"]
num_dis = len(dis_names)
drug_features=[]
dis_features=[]
print ("rrrrrrrrrrrrrrrrr", type(drug_names),type(dis_names)) 

for i in range(num_drugs):
  drug_features.append(extract_features_with_gemma(
            text=drug_names[i],#+"|"+str(df_dr["drug_id"][i])+"|"+str(df_dr["drugbank_id"][i])+"|"+str(df_dr["alias"][i]),
            model=model,
            tokenizer=tokenizer,
            layer_index=-2
        ))
#print("dd")
#+"|"+df_dis["disease_id"][j]+"|"+df_dis["alias"][j],
for j in range(num_dis):
  dis_features.append(extract_features_with_gemma(
            text=dis_names[j],
            model=model,
            tokenizer=tokenizer,
            layer_index=-2
        ))
#print ("dddddddddd",drug_features, dis_features)
#joblib.dump(drug_features, 'drug_features_gemma.pkl')
#joblib.dump(dis_features, 'dis_features_gemma.pkl') 
with open('drug_C_gemma_alldata.pickle', 'wb') as file:
    pickle.dump(drug_features, file) 
with open('dis_C_gemma_alldata.pickle', 'wb') as file:
    pickle.dump(dis_features, file) 
    
print ("finish")