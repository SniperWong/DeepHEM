import torch
import torch.nn as nn
import math
CUDA = True if torch.cuda.is_available() else False
import torch.nn.functional as F
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# Transformer-based feature extractor for global miRNA sequence features
class TransformerFeatureExtractor(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers):
        super(TransformerFeatureExtractor, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
       # self.fc = nn.Linear(d_model, num_classes)

    def forward(self, src):
        src = src.float()
        src = self.embedding(src)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = output.mean(dim=1)  # Global average pooling
      #  output = self.fc(output)
        return output

class AttentionFusion(nn.Module):
    def __init__(self, feature_dim, hidden_dim):
        super(AttentionFusion, self).__init__()

        self.query = nn.Linear(feature_dim, hidden_dim)
        self.key = nn.Linear(feature_dim, hidden_dim)
        self.value = nn.Linear(feature_dim, hidden_dim)


        self.output_projection = nn.Linear(hidden_dim, feature_dim)

    def forward(self, global_feat, extra_feat, mti_feat):

        q_global = self.query(global_feat)  # Shape: (batch_size, hidden_dim)
        k_global = self.key(global_feat)  # Shape: (batch_size, hidden_dim)
        v_global = self.value(global_feat)  # Shape: (batch_size, hidden_dim)

        q_local = self.query(mti_feat)
        k_local = self.key(mti_feat)
        v_local = self.value(mti_feat)

        q_extra = self.query(extra_feat)
        k_extra = self.key(extra_feat)
        v_extra = self.value(extra_feat)
        Q = torch.stack([q_global, q_extra, q_local], dim=1)  # Shape: (batch_size, 3, hidden_dim)
        K = torch.stack([k_global, k_extra, k_local], dim=1)  # Shape: (batch_size, 3, hidden_dim)
        V = torch.stack([v_global, v_extra, v_local], dim=1)  # Shape: (batch_size, 3, hidden_dim)

        attn_weights = torch.softmax(torch.bmm(Q, K.transpose(1, 2)) / (128 ** 0.5), dim=-1)

        attended_values = torch.bmm(attn_weights, V)

        fused_features = self.output_projection(attended_values.sum(dim=1))
        return fused_features

# Classifier for final prediction
class MiRNAClassifier(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(384, 256)

    def forward(self, seq_input, extra_feat, mti, target_batch_size):
        if target_batch_size==1:
            extra_feat = extra_feat.unsqueeze(0)
            mti = mti.unsqueeze(0)
        # Extract features
        global_feat = self.global_extractor(seq_input)  # Shape: (batch_size, global_dim)
        extra_feat = F.relu(self.fc1(extra_feat.float()))  # Shape: (batch_size, 18)
        mti_feat = F.relu(self.MLP1(mti.float()))

        fused_features = torch.cat((global_feat, extra_feat, mti_feat), dim=1)
        # Attention-based fusion
        #fused_features = self.attention_fusion(global_feat, extra_feat, mti_feat)
      # fused_features = self.MLP2(fused_features)

        return fused_features #, output_value (sample * 256)

# Classifier for final prediction
class MiRNAClassifier_MTI18(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier_MTI18, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(256, 384)

    def forward(self, extra_feat, mti, target_batch_size):
        if target_batch_size==1:
            extra_feat = extra_feat.unsqueeze(0)
            mti = mti.unsqueeze(0)
        # Extract features
       # global_feat = self.global_extractor(seq_input)  # Shape: (batch_size, global_dim)
        extra_feat = F.relu(self.fc1(extra_feat.float()))  # Shape: (batch_size, 18)
        mti_feat = F.relu(self.MLP1(mti.float()))
        fused_features = torch.cat((extra_feat, mti_feat), dim=1)
        # Attention-based fusion
        #fused_features = self.attention_fusion(global_feat, extra_feat, mti_feat)
        fused_features = self.MLP2(fused_features)
        return fused_features #, output_value (sample * 256)

# Classifier for final prediction
class MiRNAClassifier_onlyMTI(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier_onlyMTI, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(128, 384)

    def forward(self, mti, target_batch_size):
        if target_batch_size==1:
           # extra_feat = extra_feat.unsqueeze(0)
            mti = mti.unsqueeze(0)
        # Extract features
      #  global_feat = self.global_extractor(seq_input)  # Shape: (batch_size, global_dim)
      #  extra_feat = F.relu(self.fc1(extra_feat.float()))  # Shape: (batch_size, 18)
        mti_feat = F.relu(self.MLP1(mti.float()))
        fused_features = self.MLP2(mti_feat)
       # fused_features = torch.cat((global_feat, extra_feat, mti_feat), dim=1)
        # Attention-based fusion
        #fused_features = self.attention_fusion(global_feat, extra_feat, mti_feat)
      # fused_features = self.MLP2(fused_features)

        return fused_features #, output_value (sample * 256)

# Classifier for final prediction
class MiRNAClassifier_onlyseq(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier_onlyseq, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(128, 384)

    def forward(self, seq_input, target_batch_size):

        global_feat = self.global_extractor(seq_input)  # Shape: (batch_size, global_dim)
  
        fused_features = self.MLP2(global_feat)

        return fused_features #, output_value (sample * 256)

# Classifier for final prediction
class MiRNAClassifier_only18(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier_only18, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(128, 384)

    def forward(self, extra_feat, target_batch_size):
        if target_batch_size==1:
            extra_feat = extra_feat.unsqueeze(0)
        extra_feat = F.relu(self.fc1(extra_feat.float()))  # Shape: (batch_size, 18)
        fused_features = self.MLP2(extra_feat)
        return fused_features #, output_value (sample * 256)

# Classifier for final prediction
class MiRNAClassifier_seqMTI(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier_seqMTI, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(256, 384)

    def forward(self, seq_input, mti, target_batch_size):
        if target_batch_size==1:

            mti = mti.unsqueeze(0)
        # Extract features
        global_feat = self.global_extractor(seq_input)  # Shape: (batch_size, global_dim)

        mti_feat = F.relu(self.MLP1(mti.float()))

        fused_features = torch.cat((global_feat, mti_feat), dim=1)
        fused_features = self.MLP2(fused_features)
        # Attention-based fusion
        #fused_features = self.attention_fusion(global_feat, extra_feat, mti_feat)
      # fused_features = self.MLP2(fused_features)

        return fused_features #, output_value (sample * 256)


# Classifier for final prediction
class MiRNAClassifier_seq18(nn.Module):
    def __init__(self, global_dim, extra_dim, num_classes):
        super(MiRNAClassifier_seq18, self).__init__()
        self.global_extractor = TransformerFeatureExtractor(input_dim=64, d_model=global_dim, nhead=8, num_layers=4)
       # self.local_extractor = CNNFeatureExtractor()
        self.fc1 = nn.Linear(18, extra_dim)  # Linear layer for the 18 additional features

        # Attention-based fusion
        self.attention_fusion = AttentionFusion(feature_dim=128, hidden_dim=128)

        # Classifier
        self.MLP1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.MLP2 = nn.Linear(256, 384)

    def forward(self, seq_input, extra_feat, target_batch_size):
        if target_batch_size==1:
            extra_feat = extra_feat.unsqueeze(0)
        # Extract features
        global_feat = self.global_extractor(seq_input)  # Shape: (batch_size, global_dim)
        extra_feat = F.relu(self.fc1(extra_feat.float()))  # Shape: (batch_size, 18)

        fused_features = torch.cat((global_feat, extra_feat), dim=1)
        # Attention-based fusion
        #fused_features = self.attention_fusion(global_feat, extra_feat, mti_feat)
        fused_features = self.MLP2(fused_features)

        return fused_features #, output_value (sample * 256)





def rbf_kernel(X, Y, sigma):

    XX = torch.matmul(X, X.t())  # [n, n]
    YY = torch.matmul(Y, Y.t())  # [m, m]
    XY = torch.matmul(X, Y.t())  # [n, m]

    X_norm = torch.diag(XX).unsqueeze(1)  # [n, 1]
    Y_norm = torch.diag(YY).unsqueeze(0)  # [1, m]

    K_XY = torch.exp(- (X_norm + Y_norm - 2 * XY) / (2 * sigma ** 2))
    return K_XY

class MK_MMDLoss(torch.nn.Module):
    def __init__(self, kernels=[1, 2, 4]):    # [1, 5, 10]   [1, 2, 5, 10, 20, 50] [1, 2, 4]  [1, 2, 5, 8, 10]
        super(MK_MMDLoss, self).__init__()
        self.kernels = kernels

    def forward(self, X, Y):

        mmd_loss = 0.0
        for sigma in self.kernels:
    
            K_XX = rbf_kernel(X, X, sigma)
            K_YY = rbf_kernel(Y, Y, sigma)
            K_XY = rbf_kernel(X, Y, sigma)

            loss = torch.mean(K_XX) + torch.mean(K_YY) - 2 * torch.mean(K_XY)
            mmd_loss += loss

        return mmd_loss

def CORAL(source, target):
    d = source.data.shape[1]
    # source covariance
    xm = torch.mean(source, 0, keepdim=True) - source
    xc = xm.t() @ xm
    # target covariance
    xmt = torch.mean(target, 0, keepdim=True) - target
    xct = xmt.t() @ xmt
    # frobenius norm between source and target
    loss = torch.mean(torch.mul((xc - xct), (xc - xct)))
    loss = loss/(4*d*d)
    return loss

# PositionalEncoding----zl version
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500): # max_len=5000   500
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:x.size(0), :].detach()
        return self.dropout(x)

class classifier_S(nn.Module):
    def __init__(self, input_dim):
        super(classifier_S, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)

        self.dropout = nn.Dropout(p=0.5)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim):
        super(DomainDiscriminator, self).__init__()
        self.grl = GradientReversalLayer(lambda_=1)
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

        self.dropout = nn.Dropout(p=0.5)
    def forward(self, x):
        x = self.grl(x)
        x1 = F.relu(self.fc1(x))
        x1 = self.dropout(x1)
        x2 = F.relu(self.fc2(x1))
        x2 = self.dropout(x2)
        x3 = torch.sigmoid(self.fc3(x2))
        return x3

class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_): # lambda_: float = 1.0
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return x.view_as(x)

    def backward(self, grad_output):
        return -self.lambda_ * grad_output

def compute_adversarial_loss(domain_discriminator, features_source, features_target, device):

    features_source = features_source.to(device)
    features_target = features_target.to(device)

    domain_pred_source = domain_discriminator(features_source)
    domain_pred_target = domain_discriminator(features_target)

    labels_source = torch.zeros(features_source.size(0), 1).to(device)
    labels_target = torch.ones(features_target.size(0), 1).to(device)

    loss_source = F.binary_cross_entropy(domain_pred_source, labels_source)
    loss_target = F.binary_cross_entropy(domain_pred_target, labels_target)

    l_adv = loss_source + loss_target
    return l_adv

