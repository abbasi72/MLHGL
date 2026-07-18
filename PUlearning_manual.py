import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from pulearn import ElkanotoPuClassifier
from sklearn.ensemble import RandomForestClassifier
import pickle
import os
from pulearn import WeightedElkanotoPuClassifier
class PurePULearning:
    def __init__(self, drug_features, disease_features, test_size=0.1, random_state=42):
        self.drug_features = drug_features
        self.disease_features = disease_features
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.svm_model = None
        np.random.seed(random_state)
        
        # بررسی ابعاد
        self._validate_dimensions()
    
    def _validate_dimensions(self):
        """بررسی تطابق ابعاد ویژگی‌ها"""
        print("🔍1 بررسی ابعاد ویژگی‌ها...")
        print(f" 2 drug_features dimention: {self.drug_features.shape}")
        print(f" 3 disease_features dimention: {self.disease_features.shape}")
        
        if self.drug_features.shape[1] != self.disease_features.shape[1]:
            print("⚠️ 4 error هشدار: ابعاد ویژگی‌ها تطابق ندارند!")
            print(" 5 error  - در حال تطبیق ابعاد...")
            
            # تطبیق ابعاد با گرفتن حداقل بعد
            min_dim = min(self.drug_features.shape[1], self.disease_features.shape[1])
            self.drug_features = self.drug_features[:, :min_dim]
            self.disease_features = self.disease_features[:, :min_dim]
            
            print(f" 6  - ابعاد جدید drug_features: {self.drug_features.shape}")
            print(f" 7  - ابعاد جدید disease_features: {self.disease_features.shape}")
    
    def calculate_distance_matrix(self):
        """محاسبه فاصله اقلیدسی بین تمام داروها و بیماری‌ها"""
        print("📐8 calculate euclidean_distances between all of drugs and diseases..")
        
        # بررسی نهایی ابعاد
        if self.drug_features.shape[1] != self.disease_features.shape[1]:
            raise ValueError(f"9 errorابعاد هنوز تطابق ندارند: drug_features={self.drug_features.shape[1]}, disease_features={self.disease_features.shape[1]}")
        
        drug_scaled = self.scaler.fit_transform(self.drug_features)
        disease_scaled = self.scaler.fit_transform(self.disease_features)
        
        
        self.distance_matrix = euclidean_distances(drug_scaled, disease_scaled)
        print(f"  12 - distance_matrix dimention: {self.distance_matrix.shape}")
        
        return self.distance_matrix
    
    def select_definite_samples(self, interaction_matrix):
        """
        انتخاب نمونه‌های قطعی:
        - Positiveهای قطعی: تمام ۱های اصلی
        - Negativeهای قطعی: به تعداد positiveها، دورترین فاصله‌ها
        """
        print("🎯13 select definite dataی...")
        
        # 1. Positiveهای قطعی (تمام ۱های اصلی)
        positive_indices = np.where(interaction_matrix == 1)
        definite_positive_pairs = list(zip(positive_indices[0], positive_indices[1]))
        n_positive = len(definite_positive_pairs)
        
        print(f" 14  - definite Positive :  {n_positive}")
        
        if n_positive == 0:
            raise ValueError("❌15 error هیچ positive واقعی در داده‌ها وجود ندارد!")
        
        # 2. Negativeهای قطعی (دورترین فاصله‌ها به تعداد positiveها)
        zero_indices = np.where(interaction_matrix == 0)
        zero_pairs = list(zip(zero_indices[0], zero_indices[1]))
        
        print(f" 16  - all zero pairs : {len(zero_pairs)}")
        
        if len(zero_pairs) > 0:
            # محاسبه فاصله برای تمام صفرها
            zero_distances = [self.distance_matrix[i, j] for i, j in zero_pairs]
            
            # انتخاب n_positive تا از دورترین‌ها
            sorted_indices = np.argsort(-np.array(zero_distances))  # نزولی
            definite_negative_pairs = [zero_pairs[i] for i in sorted_indices[:n_positive]]
        else:
            definite_negative_pairs = []
        
        print(f" 17  - definite Negative selected: {len(definite_negative_pairs)}")
        
        # 3. داده‌های باقیمانده (برای پیش‌بینی)
        definite_set = set(definite_positive_pairs + definite_negative_pairs)
        remaining_pairs = [pair for pair in zero_pairs if pair not in definite_negative_pairs]
        
        print(f" 18  - remaining data :  {len(remaining_pairs)}")
        
        return {
            'definite_positive': definite_positive_pairs,
            'definite_negative': definite_negative_pairs,
            'remaining': remaining_pairs,
            'all_pairs': definite_positive_pairs + definite_negative_pairs + remaining_pairs
        }
    
    def split_test_data(self, definite_samples):
        """
        جداکردن داده‌های تست از نمونه‌های قطعی
        """
        
        # جداکردن تست از positiveهای قطعی
        n_test_positive = max(1, int(self.test_size * len(definite_samples['definite_positive'])))
        ###
        #n_test=n_test_positive
        #n_test_positive =2*n_test_positive
        test_positive_indices = np.random.choice(
            len(definite_samples['definite_positive']), n_test_positive, replace=False
        )#به اندازه كل تست و وليديشن جدا مي كند از داده قطعي
        test_positive_pairs = [definite_samples['definite_positive'][i] for i in test_positive_indices]

        train_positive_pairs = [p for i, p in enumerate(definite_samples['definite_positive']) 
                              if i not in test_positive_indices]
        
        # جداکردن تست از negativeهای قطعی (به تعداد مساوی)
        n_test_negative = n_test_positive #int( np.round(n_test_positive/3))
        #n_test=int(np.round(n_test/3))
        if n_test_negative > len(definite_samples['definite_negative']):
            n_test_negative = len(definite_samples['definite_negative'])
            print(f"⚠️20  errorتنظیم تعداد negativeهای تست به: {n_test_negative}")
            
        test_negative_indices = np.random.choice(
            len(definite_samples['definite_negative']), n_test_negative, replace=False
        )
        test_negative_pairs = [definite_samples['definite_negative'][i] for i in test_negative_indices]
        train_negative_pairs = [p for i, p in enumerate(definite_samples['definite_negative']) 
                              if i not in test_negative_indices]
        
        print(f" 21  - Positive test length : {len(test_positive_pairs)}")
        print(f" 22  - Negative test  length : {len(test_negative_pairs)}")
        print(f" 23  - Positive difinate train length : {len(train_positive_pairs)}")
        print(f" 24  - Negative difinate train length : {len(train_negative_pairs)}")
        
        test_data = {
            'positive_pairs': test_positive_pairs,
            #'positive_pairs_val':val_positive_pairs,
            'negative_pairs': test_negative_pairs,
            #'negative_pairs_val':val_negative_pairs,
            'all_pairs': test_positive_pairs + test_negative_pairs ,
            'labels': [1] * ( len(test_positive_pairs) ) + [0] * ( len(test_negative_pairs) )
        }
        os.makedirs('folds_data_manual/test_set', exist_ok=True)
        pd.DataFrame(test_positive_pairs).to_csv(f'folds_data_manual/test_set/test_pos.csv', index=False)
        pd.DataFrame(test_negative_pairs).to_csv(f'folds_data_manual/test_set/test_neg.csv', index=False)
        train_data = {
            'positive_pairs': train_positive_pairs,
            'negative_pairs': train_negative_pairs,
            'remaining_pairs': definite_samples['remaining']  # داده‌های باقیمانده برای پیش‌بینی
        }
        
        return train_data, test_data
    
    def create_feature_vector(self, drug_idx, disease_idx):
        """ایجاد بردار ویژگی برای یک جفت دارو-بیماری"""
        return np.concatenate([
            [self.distance_matrix[drug_idx, disease_idx]],
            self.drug_features[drug_idx],
            self.disease_features[disease_idx]
        ])
    
    def train_pu_and_predict_remaining(self, train_data):
        """
        آموزش SVM روی داده‌های قطعی آموزشی و پیش‌بینی داده‌های باقیمانده
        """
        print("\n🤖25 آموزش SVM و پیش‌بینی داده‌های باقیمانده...")
        
        # آماده‌سازی داده‌های آموزشی قطعی
        X_train = []
        y_train = []
        
        # positiveهای آموزشی قطعی
        for i, j in train_data['positive_pairs']:
            X_train.append(self.create_feature_vector(i, j))
            y_train.append(1)
        
        # negativeهای آموزشی قطعی
        for i, j in train_data['negative_pairs']:
            X_train.append(self.create_feature_vector(i, j))
            y_train.append(0)
        
        if len(X_train) == 0:
            raise ValueError("❌error  هیچ داده آموزشی برای SVM وجود ندارد!")
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        print(f" 26  - definite train data : {X_train.shape[0]}")
        print(f"   -  definite train Positive : {len(train_data['positive_pairs'])}")
        print(f"   - definite train Negative : {len(train_data['negative_pairs'])}")
        
        
        # 2. آموزش مدل PU
        print("\n stage 2 : train model PU with ElkanotoPuClassifier...")
        #svc = SVC(C=10, kernel='rbf', gamma=0.4, probability=True, random_state=42)
        base_estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            max_depth=10,
            class_weight='balanced')
        pu_model = SVC(C=10, kernel='rbf', gamma=0.4, probability=True, random_state=self.random_state)#ElkanotoPuClassifier(estimator=base_estimator, hold_out_ratio=0.2, random_state=42)
        """from sklearn.svm import SVC
        from pulearn import BaggingPuClassifier  # تغییر در کلاس

        svc = SVC(C=10, kernel='rbf', gamma=0.4, probability=True, random_state=self.random_state)
        pu_model = BaggingPuClassifier(
            estimator=svc,
            n_estimators=15,               # تعداد مدل‌های SVM که در گروه آموزش می‌بینند
            random_state=self.random_state
        )"""
        #base_rf = RandomForestClassifier(n_estimators=100, random_state=42)
        #   'labeled' تعداد داده‌های مثبت شماست
        #pu_model = WeightedElkanotoPuClassifier(estimator=base_rf, labeled=len(train_data['positive_pairs']), unlabeled=len(train_data['negative_pairs']), hold_out_ratio=0.2)
        """ RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            max_depth=10,
            class_weight='balanced')"""
        pu_model.fit(X_train, y_train)
        
        ########################################
        # بعد از آموزش pu_model روی train_data
        proba_test = pu_model.predict_proba(X_train)[:, 1]
        best_th=0
        best_acc=0
        # آستانه‌های مختلف را امتحان کنید
        for thresh in [0.5, 0.7, 0.8, 0.9, 0.95]:
            pred_test = (proba_test >= thresh).astype(int)
            acc = accuracy_score(y_train, pred_test)
            if acc> best_acc : 
                best_th = thresh 
                best_acc  = acc 
            print(f"Threshold {thresh}: accuracy={acc}")
        # بهترین آستانه را انتخاب کنید
        ##########################################
        # 3. پیش‌بینی برای همه نمونه‌ها
        print("\n predict for  drug-disease pairs..")
        predicted_proba = pu_model.predict_proba(X_train)[:, 1]
        # پیش‌بینی داده‌های باقیمانده
        if len(train_data['remaining_pairs']) > 0:
            X_remaining = []
            for i, j in train_data['remaining_pairs']:
                X_remaining.append(self.create_feature_vector(i, j))
            X_remaining = np.array(X_remaining)
            
            #remaining_predictions = pu_model.predict(X_remaining)
            remaining_probabilities = pu_model.predict_proba(X_remaining)[:, 1]
            remaining_predictions = (remaining_probabilities >= best_th).astype(int)
            
            print(f" 27  - remaining data predicted ه: {len(remaining_predictions)}")
            print(f"    -predict positive: {np.sum(remaining_predictions == 1)}")
            print(f"   - predict negative: {np.sum(remaining_predictions == 0)}")
        else:
            remaining_predictions = np.array([])
            remaining_probabilities = np.array([])
            X_remaining = np.array([])
        
        return {
            'remaining_predictions': remaining_predictions,
            'remaining_probabilities': remaining_probabilities,
            'X_train': X_train,
            'y_train': y_train,
            'X_remaining': X_remaining
        }
    
    def create_final_complete_dataset(self, interaction_matrix, train_data, test_data, predictions):
        """
        ایجاد مجموعه داده کامل نهایی فقط با ۰ و ۱
        """
        print("\n📊28 ایجاد مجموعه داده کامل نهایی...")
        
        n_drugs, n_diseases = interaction_matrix.shape
        
        # ایجاد ماتریس خالی
        final_matrix = np.zeros((n_drugs, n_diseases), dtype=int)
        
        # 1. ثبت positiveهای قطعی آموزشی
        for i, j in train_data['positive_pairs']:
            final_matrix[i, j] = 1
        
        # 2. ثبت negativeهای قطعی آموزشی
        for i, j in train_data['negative_pairs']:
            final_matrix[i, j] = 0
        
        # 3. ثبت داده‌های باقیمانده پیش‌بینی شده
        for idx, (i, j) in enumerate(train_data['remaining_pairs']):
            final_matrix[i, j] = predictions['remaining_predictions'][idx]
        
        # 4. ثبت داده‌های تست (همان قطعی‌ها)
        for i, j in test_data['positive_pairs']:
            final_matrix[i, j] = 1
        for i, j in test_data['negative_pairs']:
            final_matrix[i, j] = 0
        """
        for i, j in test_data['positive_pairs_val']:
            final_matrix[i, j] = 1
        for i, j in test_data['negative_pairs_val']:
            final_matrix[i, j] = 0
        """
        # تأیید که همه سلول‌ها پر شده‌اند
        total_cells = n_drugs * n_diseases
        filled_cells = len(train_data['positive_pairs']) + len(train_data['negative_pairs']) + \
                      len(train_data['remaining_pairs']) + len(test_data['positive_pairs']) + \
                      len(test_data['negative_pairs'])
        
        print(f"   -  sure of correct final matrix: {total_cells == filled_cells}")
        
        # آمار نهایی
        n_final_positive = np.sum(final_matrix == 1)
        n_final_negative = np.sum(final_matrix == 0)
        
        print(f"📈30 آمار نهایی:")
        print(f"   - number of final Positive pairs : {n_final_positive}")
        print(f"   - number of final Negative pairs : {n_final_negative}")
        print(f"   - positive percent%: {n_final_positive/total_cells*100:.2f}%")
        
        return final_matrix
    
    def organize_final_output(self, final_matrix, train_data, test_data, predictions):
        """
        سازماندهی خروجی نهایی شامل جفت‌های تست و آموزشی
        """
        print("\n📁31 سازماندهی خروجی نهایی...")
        
        # جفت‌های تست
        test_pairs_output = {
            'positive': test_data['positive_pairs'],
            'negative': test_data['negative_pairs'],
            #'positive_val':test_data['positive_pairs_val'],
            #'negative_val':test_data['negative_pairs_val'],
            'all': test_data['all_pairs'],
            'labels': test_data['labels']
        }
        #####################
        print (" ")
        for i in range (len(train_data['remaining_pairs'])):
            if predictions['remaining_predictions'][i]==1:
                train_data['positive_pairs'].append(train_data['remaining_pairs'][i])
            else :
                if  predictions['remaining_predictions'][i]==0 : 
                    train_data['negative_pairs'].append(train_data['remaining_pairs'][i])
        #######################
        # جفت‌های آموزشی
        train_pairs_output = {
            'positive': train_data['positive_pairs'],
            'negative': train_data['negative_pairs'],
            #'remaining': train_data['remaining_pairs'],
            #'remaining_predictions': predictions['remaining_predictions'],
            'all': train_data['positive_pairs'] + train_data['negative_pairs'], 
            'labels' : [1]*(len(train_data['positive_pairs'])) + [0]*(len(train_data['negative_pairs']))
        }
        
        final_output = {
            'final_matrix': final_matrix,
            'test_pairs': test_pairs_output,
            'train_pairs': train_pairs_output,
            #'test_accuracy': test_accuracy,
            #'svm_model': self.svm_model,
            #'distance_matrix': self.distance_matrix,
           
        }
        
        return final_output
    
    def run_pure_pu_pipeline(self, interaction_matrix):
        """
        اجرای کامل پایتلاین PU Learning
        """
        print("🚀 33شروع پایتلاین start Pure PU Learning...")
        
        # 1. محاسبه ماتریس فاصله
        self.calculate_distance_matrix()
        
        # 2. انتخاب نمونه‌های قطعی
        definite_samples = self.select_definite_samples(interaction_matrix)
        
        # 3. جداکردن داده‌های تست
        train_data, test_data = self.split_test_data(definite_samples)
        
        # 4. آموزش SVM و پیش‌بینی داده‌های باقیمانده
        predictions = self.train_pu_and_predict_remaining(train_data)
        
        # 5. ایجاد مجموعه داده کامل نهایی
        final_matrix = self.create_final_complete_dataset(
            interaction_matrix, train_data, test_data, predictions
        )
        
        # 6. سازماندهی خروجی نهایی
        final_output = self.organize_final_output(
            final_matrix, train_data, test_data, predictions
        )
        
        print("\n✅ 34پایتلاین Pure PU Learning کامل شد!")
        return final_output

def save_pure_pu_results(final_results, base_filename='pure_pu_results'):
    """ذخیره نتایج Pure PU Learning"""
    import pickle
    import os
    
    # ایجاد پوشه برای نتایج
    os.makedirs('results', exist_ok=True)
    base_path = f'results/{base_filename}'
    
    # ذخیره همه نتایج
    with open(f'{base_path}.pkl', 'wb') as f:
        pickle.dump(final_results, f)
    
    # ذخیره ماتریس نهایی
    final_matrix_df = pd.DataFrame(final_results['final_matrix'])
    final_matrix_df.to_csv(f'{base_path}_matrix.csv', index=False)
    
    # ========== ذخیره جفت‌های تست ==========
    test_data = []
    
    # positive‌های تست
    for pair in final_results['test_pairs']['positive']:
        test_data.append({
            'drug_idx': pair[0],
            'disease_idx': pair[1],
            'label': 1,
            'type': 'test_positive'
        })
    
    # negative‌های تست
    for pair in final_results['test_pairs']['negative']:
        test_data.append({
            'drug_idx': pair[0],
            'disease_idx': pair[1],
            'label': 0,
            'type': 'test_negative'
        })
    
    test_df = pd.DataFrame(test_data)
    test_df.to_csv(f'{base_path}_test_pairs.csv', index=False)
    
    # ========== ذخیره جفت‌های آموزشی ==========
    train_data = []
    
    # positive‌های آموزشی
    for pair in final_results['train_pairs']['positive']:
        train_data.append({
            'drug_idx': pair[0],
            'disease_idx': pair[1],
            'label': 1,
            'type': 'train_positive'
        })
    
    # negative‌های آموزشی
    for pair in final_results['train_pairs']['negative']:
        train_data.append({
            'drug_idx': pair[0],
            'disease_idx': pair[1],
            'label': 0,
            'type': 'train_negative'
        })
    
    train_df = pd.DataFrame(train_data)
    train_df.to_csv(f'{base_path}_train_pairs.csv', index=False)
    
    # ========== آمار ==========
    print(f"\n💾 نتایج Pure PU Learning ذخیره شدند در پوشه 'results':")
    print(f"   - {base_path}.pkl (همه داده‌ها)")
    print(f"   - {base_path}_matrix.csv (ماتریس نهایی)")
    print(f"   - {base_path}_test_pairs.csv (جفت‌های تست)")
    print(f"   - {base_path}_train_pairs.csv (جفت‌های آموزشی)")
    
    print(f"\n📊 آمار:")
    print(f"   - تست: {len(test_data)} نمونه")
    print(f"     * مثبت: {sum(1 for d in test_data if d['label']==1)}")
    print(f"     * منفی: {sum(1 for d in test_data if d['label']==0)}")
    print(f"   - آموزش: {len(train_data)} نمونه")
    print(f"     * مثبت: {sum(1 for d in train_data if d['label']==1)}")
    print(f"     * منفی: {sum(1 for d in train_data if d['label']==0)}")
    
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def create_folds_balance_only_validation(final_results, n_folds=10, 
                                         val_ratio=1.0, random_state=42):
    """
    فقط Validation متوازن میشه، Train با نسبت طبیعی
    """
    
    # ===== ساخت دیتافریم از train_pairs =====
    train_pairs_list = []
    
    # positive‌های آموزشی
    for pair in final_results['train_pairs']['positive']:
        train_pairs_list.append({
            'drug_idx': pair[0],
            'disease_idx': pair[1],
            'label': 1
        })
    
    # negative‌های آموزشی
    for pair in final_results['train_pairs']['negative']:
        train_pairs_list.append({
            'drug_idx': pair[0],
            'disease_idx': pair[1],
            'label': 0
        })
    
    # تبدیل به دیتافریم
    train_val_data = pd.DataFrame(train_pairs_list)
    
    print(f"\n📊 داده‌های آموزشی برای فولدینگ:")
    print(f"   - تعداد کل: {len(train_val_data)}")
    print(f"   - مثبت: {sum(train_val_data['label'] == 1)}")
    print(f"   - منفی: {sum(train_val_data['label'] == 0)}")
    print(f"   - نسبت منفی به مثبت: {sum(train_val_data['label'] == 0)/sum(train_val_data['label'] == 1):.2f}")
    
    # اگر داده کافی نباشد
    if len(train_val_data) < n_folds:
        print(f"⚠️ هشدار: تعداد نمونه‌ها ({len(train_val_data)}) کمتر از تعداد فولدها ({n_folds}) است")
        n_folds = max(2, len(train_val_data) // 10)
        print(f"   - تنظیم تعداد فولدها به {n_folds}")
    
    # StratifiedKFold برای حفظ نسبت در فولدها
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    X = train_val_data[['drug_idx', 'disease_idx']].values
    y = train_val_data['label'].values
    
    folds = []
    
    print(f"\n📁 ایجاد {n_folds} فولد:")
    print("-" * 70)
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        # داده‌های اولیه
        train_data_raw = train_val_data.iloc[train_idx].copy()
        val_data_raw = train_val_data.iloc[val_idx].copy()
        
        # ===== بالانس کردن Validation =====
        val_positive = val_data_raw[val_data_raw['label'] == 1]
        val_negative = val_data_raw[val_data_raw['label'] == 0]
        
        n_val_positive = len(val_positive)
        n_val_negative_needed = int(n_val_positive * val_ratio)
        
        if len(val_negative) >= n_val_negative_needed:
            val_negative_sampled = val_negative.sample(n=n_val_negative_needed, 
                                                       random_state=random_state)
        else:
            val_negative_sampled = val_negative
            print(f"   ⚠️ فولد {fold_idx}: فقط {len(val_negative)} منفی برای validation موجود است")
        
        # ساخت validation متوازن
        val_data = pd.concat([val_positive, val_negative_sampled], ignore_index=True)
        
        # ===== Train با همان نسبت طبیعی =====
        train_data = train_data_raw  # بدون تغییر
        
        train_positive = train_data[train_data['label'] == 1]
        train_negative = train_data[train_data['label'] == 0]
        
        # ایجاد پوشه برای ذخیره فایل‌ها
        fold_name = f"fold_{fold_idx}"
        os.makedirs(f'folds_data_manual/{fold_name}/train_set', exist_ok=True)
        os.makedirs(f'folds_data_manual/{fold_name}/val_set', exist_ok=True)
        
        # ذخیره فایل‌ها
        train_positive.to_csv(f'folds_data_manual/{fold_name}/train_set/train_pos.csv', index=False)
        train_negative.to_csv(f'folds_data_manual/{fold_name}/train_set/train_neg.csv', index=False)
        val_positive.to_csv(f'folds_data_manual/{fold_name}/val_set/val_pos.csv', index=False)
        val_negative_sampled.to_csv(f'folds_data_manual/{fold_name}/val_set/val_neg.csv', index=False)
        
        # آمار فولد
        train_pos_count = len(train_positive)
        train_neg_count = len(train_negative)
        val_pos_count = len(val_positive)
        val_neg_count = len(val_negative_sampled)
        
        fold = {
            'fold': fold_idx,
            'train': train_data,
            'validation': val_data,
            'train_stats': {
                'size': len(train_data),
                'positive': train_pos_count,
                'negative': train_neg_count,
                'ratio': train_neg_count/train_pos_count if train_pos_count > 0 else 0
            },
            'val_stats': {
                'size': len(val_data),
                'positive': val_pos_count,
                'negative': val_neg_count,
                'ratio': val_neg_count/val_pos_count if val_pos_count > 0 else 0,
                'target_ratio': val_ratio
            }
        }
        folds.append(fold)
        
        print(f"فولد {fold_idx}:")
        print(f"  Train: {len(train_data)} نمونه (مثبت={train_pos_count}, "
              f"منفی={train_neg_count}, نسبت={train_neg_count/train_pos_count:.2f})")
        print(f"  Val:   {len(val_data)} نمونه (مثبت={val_pos_count}, "
              f"منفی={val_neg_count}, نسبت={val_neg_count/val_pos_count:.2f})")
    
    return folds


print("🏥 اجرای Pure PU Learning...")

with open('drug_gemma_reduced.pickle', 'rb') as handle:
        drug_features = pickle.load(handle)  
with open('dis_gemma_reduced.pickle', 'rb') as handle:
        disease_features= pickle.load(handle) 
from sklearn.decomposition import PCA
"""
pca = PCA(n_components=256)
drug_features= pca.fit_transform(drug_features)
pca = PCA(n_components=256)
dis_features = pca.fit_transform(disease_features)
"""
df = pd.read_csv("data/drug_dis.csv" , header=None)#, sep=None, engine='python')#, encoding='utf-8-sig')#drug_dis
feature_dr_dis = df.to_numpy()

interaction_matrix = feature_dr_dis  # ماتریس تعامل


drug_features = np.array(drug_features)
disease_features = np.array(disease_features)
"""drug_features = np.squeeze(drug_features, axis=1)
disease_features = np.squeeze(disease_features, axis=1)"""
print (drug_features.shape ,"yyyyyyyyyyyyyyyyyyyyyyyyyyyyyy")
# ایجاد مدل
pu_model = PurePULearning(
        drug_features, 
        disease_features, 
        test_size=0.1,
        random_state=42
)
print ("before run the pu model ....")
# اجرای پایتلاین
final_results = pu_model.run_pure_pu_pipeline(interaction_matrix)
    
print("\n🎉 اجرا با موفقیت کامل شد!")

# ذخیره نتایج
save_pure_pu_results(final_results)
folds= create_folds_balance_only_validation(final_results,
        n_folds=10,  # برای مثال ۵ فولد
        val_ratio=1.0  # نسبت منفی به مثبت در validation = 2
    )