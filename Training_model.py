import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt

print("=== MEMULAI TRAINING MODEL XGBOOST & NLP ===")


df = pd.read_csv('dataset_gabungan.csv')
print(f"Berhasil meload {len(df)} data dari dataset.")

df = df.dropna(subset=['teks', 'label'])
X = df['teks']
y = df['label']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Data Latih: {len(X_train)} dokumen | Data Uji: {len(X_test)} dokumen")

print("\nSedang melakukan ekstraksi TF-IDF...")
vectorizer = TfidfVectorizer(max_features=1000, stop_words=None)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("\nMembuat Grafik 1: Pengujian Max Depth...")
depths = [1, 3, 5, 7, 9]
depth_train_scores = []
depth_test_scores = []

for d in depths:
    model_depth = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.01,
        max_depth=d,
        random_state=42
    )
    model_depth.fit(X_train_tfidf, y_train, eval_set=[(X_test_tfidf, y_test)], verbose=False)

    y_pred_train = model_depth.predict(X_train_tfidf)
    y_pred_test = model_depth.predict(X_test_tfidf)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    train_f1 = f1_score(y_train, y_pred_train, average='weighted')
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')

    depth_train_scores.append(train_acc)
    depth_test_scores.append(test_acc)
    print(f"  max_depth={d} -> Train Acc: {train_acc*100:.2f}%, Test Acc: {test_acc*100:.2f}%, Train F1: {train_f1:.4f}, Test F1: {test_f1:.4f}")

plt.figure(figsize=(8, 6))
plt.plot(depths, depth_train_scores, 'o-', label='Train Accuracy', color='blue')
plt.plot(depths, depth_test_scores, 's-', label='Test Accuracy', color='red')
plt.title('Pengujian Max Depth pada XGBoost')
plt.xlabel('max_depth')
plt.ylabel('Accuracy')
plt.xticks(depths)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


print("\nMembuat Grafik 2: Pengujian Learning Rate...")
learning_rates = [0.001, 0.01, 0.1, 0.2]
lr_train_scores = []
lr_test_scores = []

for lr in learning_rates:
    model_lr = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=lr,
        max_depth=3,
        random_state=42
    )
    model_lr.fit(X_train_tfidf, y_train, eval_set=[(X_test_tfidf, y_test)], verbose=False)

    y_pred_train = model_lr.predict(X_train_tfidf)
    y_pred_test = model_lr.predict(X_test_tfidf)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    train_f1 = f1_score(y_train, y_pred_train, average='weighted')
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')

    lr_train_scores.append(train_acc)
    lr_test_scores.append(test_acc)
    print(f"  learning_rate={lr} -> Train Acc: {train_acc*100:.2f}%, Test Acc: {test_acc*100:.2f}%, Train F1: {train_f1:.4f}, Test F1: {test_f1:.4f}")

plt.figure(figsize=(8, 6))
plt.plot([str(lr) for lr in learning_rates], lr_train_scores, 'o-', label='Train Accuracy', color='blue')
plt.plot([str(lr) for lr in learning_rates], lr_test_scores, 's-', label='Test Accuracy', color='red')
plt.title('Pengujian Learning Rate pada XGBoost')
plt.xlabel('learning_rate')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.show()


print("\nMembuat Grafik 3: Pengujian n_estimators...")
n_estimators_list = [50, 150, 200, 250, 300, 350]
test_scores = []
train_scores = []

for n_est in n_estimators_list:
    model_nest = xgb.XGBClassifier(
        n_estimators=n_est,
        learning_rate=0.01,
        max_depth=3,
        random_state=42
    )
    model_nest.fit(X_train_tfidf, y_train, eval_set=[(X_test_tfidf, y_test)], verbose=False)

    y_pred_train = model_nest.predict(X_train_tfidf)
    y_pred_test = model_nest.predict(X_test_tfidf)

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    train_f1 = f1_score(y_train, y_pred_train, average='weighted')
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')

    train_scores.append(train_acc)
    test_scores.append(test_acc)
    print(f"  n_estimators={n_est} -> Train Acc: {train_acc*100:.2f}%, Test Acc: {test_acc*100:.2f}%, Train F1: {train_f1:.4f}, Test F1: {test_f1:.4f}")

plt.figure(figsize=(8, 6))
plt.plot(n_estimators_list, train_scores, 'o-', label='Train Accuracy', color='blue')
plt.plot(n_estimators_list, test_scores, 's-', label='Test Accuracy', color='red')
plt.title('Pengujian n_estimators pada XGBoost')
plt.xlabel('n_estimators')
plt.ylabel('Accuracy')
plt.xticks(n_estimators_list)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


print("\nSedang melatih Final Model XGBoost...")
final_model = xgb.XGBClassifier(
    n_estimators=350,
    learning_rate=0.01,
    max_depth=3,
    random_state=42
)

eval_set = [(X_train_tfidf, y_train), (X_test_tfidf, y_test)]
final_model.fit(
    X_train_tfidf, y_train,
    eval_set=eval_set,
    verbose=False
)

print("\nMembuat Grafik 4: Learning Curve (Train vs Test)...")
results = final_model.evals_result()
metric = list(results['validation_0'].keys())[0]

train_metric = results['validation_0'][metric]
test_metric = results['validation_1'][metric]

plt.figure(figsize=(8, 6))
plt.plot(train_metric, label='train')
plt.plot(test_metric, label='test')
plt.legend()
plt.title('XGBoost Learning Curve')
plt.ylabel('Log Loss')
plt.xlabel('n_estimators / Iterations')
plt.tight_layout()
plt.show()

print("\nMengevaluasi model...")
y_pred = final_model.predict(X_test_tfidf)

akurasi = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Model: {akurasi * 100:.2f}%")

print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# === CONFUSION MATRIX ===
print("\n=== CONFUSION MATRIX ===")
cm = confusion_matrix(y_test, y_pred)
label_names = encoder.classes_

# Tampilkan confusion matrix dalam bentuk teks
print("\nConfusion Matrix (numerik):")
print(pd.DataFrame(cm, index=label_names, columns=label_names))

# Visualisasi Confusion Matrix sebagai heatmap
fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
disp.plot(cmap='Blues', ax=ax, values_format='d')
ax.set_title('Confusion Matrix - Hasil Pengujian Model XGBoost')
ax.set_xlabel('Prediksi')
ax.set_ylabel('Aktual')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

y_train_pred = final_model.predict(X_train_tfidf)
train_akurasi = accuracy_score(y_train, y_train_pred)
selisih_overfitting = (train_akurasi - akurasi) * 100

print("-" * 50)
print(f"Akurasi Data Latih (Train Accuracy) : {train_akurasi * 100:.2f}%")
print(f"Akurasi Data Uji  (Test Accuracy)  : {akurasi * 100:.2f}%")
print(f"Selisih Performa (Indikasi Overfit): {selisih_overfitting:.2f}%")

if selisih_overfitting <= 5.0:
    print("Status: Aman / Model Stabil (Tidak Overfitting)")
else:
    print("Status: Terindikasi Overfitting (Selisih > 5%)")

print("=" * 50)
print("TRAINING SELESAI!")
print("=" * 50)