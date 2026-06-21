import scipy.io
import numpy as np
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load Data
raw_data_path = r'e:\(故障诊断)VMD-CNN-LSTM在滚动轴承故障诊断\01_Data\data_total_1797.mat'
mat = scipy.io.loadmat(raw_data_path)
raw_signal = mat['data']  # 1200 x 2048

# 2. Extract Features
features = []
for i in range(raw_signal.shape[0]):
    xdata = raw_signal[i, :]
    junzhi = np.mean(xdata)
    fangcha = np.mean((xdata - junzhi)**2)
    p = np.max(xdata) - np.min(xdata)
    k = scipy.stats.kurtosis(xdata, fisher=False) if hasattr(scipy.stats, 'kurtosis') else np.mean((xdata - junzhi)**4) / fangcha**2
    r = np.sqrt(np.mean(xdata**2))
    c = p / r
    v = p / np.mean(np.abs(xdata))
    s = r / np.mean(np.abs(xdata))
    ma = p / (np.mean(np.sqrt(np.abs(xdata))))**2
    features.append([junzhi, fangcha, p, k, r, c, v, s, ma])

features = np.array(features)

# 3. Split Data
num_classes = 10
samples_per_class = 120
n_train = int(samples_per_class * 0.75)
n_test = samples_per_class - n_train

X_train = []
Y_train = []
X_test = []
Y_test = []

for c in range(num_classes):
    start = c * samples_per_class
    end = (c + 1) * samples_per_class
    class_feats = features[start:end, :]
    
    X_train.append(class_feats[:n_train, :])
    X_test.append(class_feats[n_train:, :])
    
    Y_train.extend([c+1] * n_train)
    Y_test.extend([c+1] * n_test)

X_train = np.vstack(X_train)
X_test = np.vstack(X_test)
Y_train = np.array(Y_train)
Y_test = np.array(Y_test)

# Normalize
scaler = MinMaxScaler(feature_range=(-1, 1))
X_train_n = scaler.fit_transform(X_train)
X_test_n = scaler.transform(X_test)

# 4. Train BP (MLP)
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
mlp.fit(X_train_n, Y_train)
bp_pred = mlp.predict(X_test_n)

# 5. Train SVM
svm = SVC(kernel='rbf', random_state=42)
svm.fit(X_train_n, Y_train)
svm_pred = svm.predict(X_test_n)

# 6. Evaluate
def evaluate(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
    print(f"{name} -> Acc: {acc:.2f}%, Prec: {prec:.2f}%, Rec: {rec:.2f}%, F1: {f1:.2f}%")

evaluate(Y_test, bp_pred, "BP")
evaluate(Y_test, svm_pred, "SVM")

