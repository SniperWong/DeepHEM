import data_helper as DH
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.spatial.distance import cdist
from scipy import stats
from sklearn.preprocessing import StandardScaler
from datetime import datetime

mice_seq, mice_label, human_seq = DH.read_mirna_sequences(
    'source_data.xlsx', 'source_label.xlsx', 'target_data.xlsx')

mmu_f = pd.read_excel('mmu_feature.xlsx').iloc[:, 1:].values
hsa_f = pd.read_excel('hsa_feature.xlsx').iloc[:, 1:].values
mmu_pca = pd.read_excel('mmu_feature_pca.xlsx').values
hsa_pca = pd.read_excel('hsa_feature_pca.xlsx').values

from sklearn.feature_extraction.text import CountVectorizer
def kmer(seqs, k=3):
    vec = CountVectorizer(analyzer='char', ngram_range=(k, k))
    mat = vec.fit_transform(seqs).toarray().astype(float)
    return mat / mat.sum(axis=1, keepdims=True)

X_src = np.hstack([kmer(mice_seq),  mmu_f,  mmu_pca])
X_tar = np.hstack([kmer(human_seq), hsa_f,  hsa_pca])
y_src = np.array(mice_label)

class TCA:
    def __init__(self, dim=50, gamma=0.5, lamb=1.0):
        self.dim, self.gamma, self.lamb = dim, gamma, lamb

    def _kernel(self, X, Z=None):
        if Z is None: Z = X
        K = np.exp(-self.gamma * cdist(X, Z, 'sqeuclidean'))
        return K

    def fit_transform(self, Xs, Xt):
        X = np.vstack([Xs, Xt])
        n, m = Xs.shape[0], Xt.shape[0]
        L = np.block([[np.ones((n, n))/n, -np.ones((n, m))/n],
                      [-np.ones((m, n))/n,  np.ones((m, m))/m]])
        K = self._kernel(X)
        H = np.eye(n+m) - np.ones((n+m, n+m))/(n+m)
        M = K @ H @ L @ H @ K + self.lamb * np.eye(n+m)
        eig_vals, eig_vecs = np.linalg.eigh(M)
        W = eig_vecs[:, :self.dim]
        Xs_new = K[:n] @ W
        Xt_new = K[n:] @ W
        return Xs_new, Xt_new

tca = TCA(dim=64, gamma=0.1, lamb=1)
Xs_tca, Xt_tca = tca.fit_transform(X_src, X_tar)

class Classifier(nn.Module):
    def __init__(self, input_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.net(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH = 64
EPOCHS = 100

scaler = StandardScaler()
Xs_tca = scaler.fit_transform(Xs_tca)
Xt_tca = scaler.transform(Xt_tca)

src_tensor = TensorDataset(torch.tensor(Xs_tca, dtype=torch.float32),
                           torch.tensor(y_src, dtype=torch.long))
loader = DataLoader(src_tensor, batch_size=BATCH, shuffle=True, drop_last=True)

model = Classifier().to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)
ce = nn.CrossEntropyLoss()

model.train()
for epoch in range(EPOCHS):
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = ce(model(xb), yb)
        loss.backward()
        opt.step()
    if (epoch+1) % 20 == 0:
        print(f'Epoch {epoch+1:03d}  loss={loss.item():.4f}')

model.eval()
with torch.no_grad():
    proba = torch.softmax(model(torch.tensor(Xt_tca, dtype=torch.float32).to(device)), dim=1)[:, 1]
    proba = proba.cpu().numpy()

df_pred = pd.DataFrame(proba, columns=['pred'])
df_pred.to_excel('all_human_miRNA_predictions_TCA_FC.xlsx', index=False)

y_true_dsw = np.loadtxt('hsa_dsw_score_1913.txt')
dsw_name = np.loadtxt('dsw_name_1913.txt', dtype=str)
y_true_con = np.loadtxt('hsa_conserv_score_1913.txt')
con_name = np.loadtxt('conservation_name_1913.txt', dtype=str)
pred_name = np.loadtxt('pred_name_1913.txt', dtype=str)

def corr(y_true, names):
    y_pred = [proba[list(pred_name).index(n)] for n in names]
    return (stats.pearsonr(y_true, y_pred),
            stats.spearmanr(y_true, y_pred),
            stats.kendalltau(y_true, y_pred))

print('DSW corr: ', corr(y_true_dsw, dsw_name))
print('Cons corr:', corr(y_true_con, con_name))
print('Finished at', datetime.now())