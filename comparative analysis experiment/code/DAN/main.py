import data_helper as DH
import models
import time
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional
import pandas as pd
from numpy import *
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
from datetime import datetime
from scipy import stats
import models
from models import *
from torch.utils.data import DataLoader
import torch.nn.functional as F
import os
import itertools

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CUDA = True if torch.cuda.is_available() else False
# read data
mouse_data_path = 'source_data.xlsx'
mouse_label_file_path = 'source_label.xlsx'
human_data_path = 'target_data.xlsx'

# 18 manually features
hsa_feature = "hsa_feature.xlsx"
hsa_feature = pd.read_excel(hsa_feature)
hsa_feature = hsa_feature.iloc[:, 1:].values.tolist()

mmu_feature = "mmu_feature.xlsx"
mmu_feature = pd.read_excel(mmu_feature)
mmu_feature = mmu_feature.iloc[:, 1:].values.tolist()


# pca_MTI_feature
mmu_feature_pca = "mmu_feature_pca.xlsx"
mmu_feature_pca = pd.read_excel(mmu_feature_pca)
mmu_feature_pca = mmu_feature_pca.iloc[:, :].values.tolist()

hsa_feature_pca = "hsa_feature_pca.xlsx"
hsa_feature_pca = pd.read_excel(hsa_feature_pca)
hsa_feature_pca = hsa_feature_pca.iloc[:, :].values.tolist()


# read miRNA seq of mice and human
mice_seq, mice_label, human_seq = DH.read_mirna_sequences(mouse_data_path, mouse_label_file_path, human_data_path)

def extract_kmer_matrix(sequences, k):
    """Extract k-mer frequency vectors for multiple sequences."""
    # Use CountVectorizer to extract k-mers for all sequences
    vectorizer = CountVectorizer(analyzer='char', ngram_range=(k, k))
    kmer_matrix = vectorizer.fit_transform(sequences)

    # Get the k-mer feature names
    kmer_features = vectorizer.get_feature_names_out()
    # Convert k-mer matrix to dense array (optional)
    kmer_matrix_dense  = kmer_matrix.toarray()
  #  kmer_matrix = torch.tensor(kmer_matrix, dtype=torch.float32)
    kmer_frequency_matrix = kmer_matrix_dense / np.sum(kmer_matrix_dense, axis=1, keepdims=True)

    # Handle cases where the sum is zero (to avoid division by zero)
    kmer_frequency_matrix[np.isnan(kmer_frequency_matrix)] = 0  # Replace NaNs with 0

    return kmer_frequency_matrix, kmer_features

kmer_mice_seq, kmer_features_mice_seq = extract_kmer_matrix(mice_seq, k=3) # 182*64
kmer_human_seq, kmer_features_human_seq = extract_kmer_matrix(human_seq, k=3) # 1913*64

# parameter setting
miceseq_maxlen, humanseq_maxlen = 200, 200
max_sequence_length = max(len(sequence) for sequence in human_seq)

# construct model
EPOCHS, BATCH_SIZE_source, BATCH_SIZE_target = 100, 64, 64  # 182, 182   128, 128 # 18, 190 # 16, 64    26,273--7 times 45,478--4 times

input_dim = 384

# only trans + 18 feat
source_data = kmer_mice_seq
source_labels = mice_label
target_data = kmer_human_seq

source_dataset = DH.SourceDataset(source_data, source_labels, mmu_feature, mmu_feature_pca)
target_dataset = DH.TargetDataset(target_data, hsa_feature, hsa_feature_pca)

# training
source_data_loader = DataLoader(source_dataset, batch_size=BATCH_SIZE_source, shuffle=True, num_workers=0,
                                drop_last=True, collate_fn=lambda x: x)
target_data_loader = DataLoader(target_dataset, batch_size=BATCH_SIZE_target, shuffle=True, num_workers=0,
                                drop_last=True, collate_fn=lambda x: x)

#coral_loss = models.CORAL()
mmd_loss = models.MK_MMDLoss()
mi_loss_fn = models.MutualInformationMaximizationLoss(threshold=0.1)

weights = [1]#[0.01, 0.1, 1, 10] #[0.001, 0.01, 0.1, 1, 10]
weight_combinations = list(itertools.product(weights, repeat=4)) 
results = []
for weight_combination in weight_combinations:
    l_mmd_weight, l_class_weight, l_adv_weight, l_mi_weight = weight_combination
    print(f"：l_mmd_weight={l_mmd_weight}, l_class_weight={l_class_weight}, l_adv_weight={l_adv_weight}, l_mi_weight={l_mi_weight}")

    weight_str = "_".join(map(str, weight_combination))
    modelFX_fromTrain = f'mmdcl_modelFX_weights_{weight_str}.pth'
    modelCL_fromTrain = f'mmdcl_modelCL_weights_{weight_str}.pth'

    # Define model
    model_FX = models.MiRNAClassifier(global_dim=128, extra_dim=128, num_classes=2).to(device)
    model_CL = models.classifier_S(input_dim).to(device)
    model_DD = models.DomainDiscriminator(input_dim).to(device)

    optimizer_FX = optim.Adam(model_FX.parameters(), lr=0.0001)
    optimizer_CL = optim.Adam(model_CL.parameters(), lr=0.001) # 0.001
    optimizer_DD = optim.Adam(model_DD.parameters(), lr=0.001) # 0.001

    model_FX.train()
    model_CL.train()
    model_DD.train()

    min_train_loss = 10000  # save best model in train
    start = time.time()

    for epoch in range(0, EPOCHS):
        result = []
        _lambda = 1
        source, target = list(enumerate(source_data_loader)), list(enumerate(target_data_loader))
        train_steps = np.minimum(len(source), len(target))

        for batch_idx in range(train_steps):
            source_list = source[batch_idx][1]
            source_data = [d['data'] for d in source_list]
            source_label = [d['label'] for d in source_list]
            source_feature = [d['feature'] for d in source_list]
            source_mti = [d['MTI'] for d in source_list]

            target_list = target[batch_idx][1]
            target_data = [d['data'] for d in target_list]
            target_feature = [d['feature'] for d in target_list]
            target_mti = [d['MTI'] for d in target_list]

            source_data = [torch.from_numpy(arr).float() for arr in source_data]
            source_data = torch.stack(source_data)
            source_label = torch.tensor(source_label).detach()
            source_feature = torch.tensor(source_feature)
            source_mti = torch.tensor(source_mti)

            target_data = [torch.from_numpy(arr).float() for arr in target_data]
            target_data = torch.stack(target_data)
            target_feature = torch.tensor(target_feature)
            target_mti = torch.tensor(target_mti)

            if CUDA:
               source_data = source_data.cuda()
               source_label = source_label.cuda()
               source_feature = source_feature.cuda()
               source_mti = source_mti.cuda()

               target_data = target_data.cuda()
               target_feature = target_feature.cuda()
               target_mti = target_mti.cuda()

            optimizer_FX.zero_grad()
            optimizer_CL.zero_grad()
            optimizer_DD.zero_grad()

            combined_src = model_FX(source_data, source_feature, source_mti, target_batch_size=None)
            combined_tar = model_FX(target_data, target_feature, target_mti, target_batch_size=BATCH_SIZE_target)
            out1_domain1, out1_domain2, out1 = model_CL(combined_src)
            out1 = out1.to(device)
            out1_domain1 = out1_domain1.to(device)
            out1_domain2 = out1_domain2.to(device)

            out2_domain1, out2_domain2, out2 = model_CL(combined_tar)
            out2 = out2.to(device)
            out2_domain1 = out2_domain1.to(device)
            out2_domain2 = out2_domain2.to(device)

            source_label = source_label.to(device)

            combined_src = combined_src.to(device)
            combined_tar = combined_tar.to(device)

            l_mmd = mmd_loss(combined_src, combined_tar)

            l_mmd1 = mmd_loss(out1, out2)
            l_mmd2 = mmd_loss(out1_domain1, out2_domain1)
            l_mmd3 = mmd_loss(out1_domain2, out2_domain2)

           # l_mmd = models.CORAL(combined_src, combined_tar)

            l_class = torch.nn.functional.cross_entropy(out1, source_label)
            l_adv = models.compute_adversarial_loss(model_DD, combined_src, combined_tar, device)
            l_mi = mi_loss_fn(out2)

            sum_loss = l_mmd1 + l_mmd2 + l_mmd3 + l_class_weight * l_class #+ l_adv_weight * l_adv #+ l_mi_weight * l_mi

            sum_loss.backward()

            optimizer_FX.step()
            optimizer_CL.step()
            optimizer_DD.step()

            result.append({
                'epoch': epoch,
                'step': batch_idx + 1,
                'total_steps': train_steps,
                'lambda': _lambda,
                'l_mi': l_mi.item(),
                'l_mmd': l_mmd.item(),
                'l_class': l_class.item(),
                'l_adv': l_adv.item(),
                'total_loss': sum_loss.item()
            })
            train_epoch_loss = sum_loss
            if train_epoch_loss < min_train_loss:
                min_train_loss = train_epoch_loss
                torch.save(model_FX.state_dict(), modelFX_fromTrain)
                torch.save(model_CL.state_dict(), modelCL_fromTrain)

                print('Best FX model in train from', '%04d' % (epoch + 1), 'Epoch', 'at', format(modelFX_fromTrain))
                print('Best CL model in train from', '%04d' % (epoch + 1), 'Epoch', 'at', format(modelCL_fromTrain))

            print('Train Epoch: {:2d} [{:2d}/{:2d}]\t'
                  'Lambda: {:.4f}, l_mi: {:.6f},MMD: {:.6f}, Class: {:.6f}, ADV: {:.6f}, Total_Loss: {:.6f}'.format(
                epoch,
                batch_idx + 1,
                train_steps,
                _lambda,
                l_mi.item(),
                l_mmd.item(),
                l_class.item(),
                l_adv.item(),
                sum_loss.item()
            ))
        print('###EPOCH {}: l_mi: {:.6f}, MMD: {:.6f},Class: {:.6f}, ADV: {:.6f}, Total_Loss: {:.6f}'.format(
            epoch + 1,
            sum(row['l_mi'] / row['total_steps'] for row in result),
            sum(row['l_mmd'] / row['total_steps'] for row in result),
            sum(row['l_class'] / row['total_steps'] for row in result),
            sum(row['l_adv'] / row['total_steps'] for row in result),
            sum(row['total_loss'] / row['total_steps'] for row in result),
        ))
        print('Time taken for 1 epoch is {:.4f} minutes'.format((time.time() - start) / 60))
        print('\n')


    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:32'

    # target dataloader--one epoch(one data input)
    target_data_test_loader = DataLoader(target_dataset, batch_size=1, shuffle=False, num_workers=0)

   # path_modelFX = 'modelFX_fromTrain111222.pth'
    #path_modelCL = 'modelCL_fromTrain111222.pth'
    path_modelFX = modelFX_fromTrain
    path_modelCL = modelCL_fromTrain



    input_dim = 384
    model_FX = models.MiRNAClassifier(global_dim=128, extra_dim=128, num_classes=2).to(device)
    model_FX.load_state_dict(torch.load(path_modelFX))
    print(f" {path_modelFX} ")
    model_CL = models.classifier_S(input_dim).to(device)
    model_CL.load_state_dict(torch.load(path_modelCL))
    print(f" {path_modelCL} ")

    model_FX.eval()
    model_CL.eval()

    target_data_num = list(enumerate(target_data_test_loader))
    predict_steps = len(target_data_num)
    all_predictions = []

    with torch.no_grad():
        for batch_idx in range(predict_steps): # predict_steps
            tar_list = target_data_num[batch_idx][1]
            Sample_tar_list = tar_list['data']
            Sample_tar = torch.tensor(Sample_tar_list)
            Sample_tar = Sample_tar.clone().detach()

            target_feature_list = tar_list['feature']
            target_feature = torch.tensor(target_feature_list)
            target_feature = target_feature.clone().detach()

            target_pca_list = tar_list['MTI']
            target_feature_pca = torch.tensor(target_pca_list)
            target_feature_pca = target_feature_pca.clone().detach()
            if CUDA:
                Sample_tar = Sample_tar.cuda()
                target_feature = target_feature.cuda()
                target_feature_pca = target_feature_pca.cuda()

            Rep_target = model_FX(Sample_tar, target_feature, target_feature_pca, target_batch_size=1)
            if CUDA:
                Rep_target = Rep_target.cuda()
            prediction_domain1, prediction_domain2, prediction = model_CL(Rep_target)
            predictions = F.softmax(prediction, dim=1)
            predictions = predictions[:, 1]
            predictions = predictions.cpu().numpy()
            all_predictions.append(predictions)

    excel_filename = f'mmdcl_all_human_miRNA_predictions_{weight_str}.xlsx'  
    df = pd.DataFrame(all_predictions)
    df.to_excel(excel_filename, index=False)

    start = datetime.now()
    pre_list_path = excel_filename

    pre_list = pd.read_excel(pre_list_path)
    pre_score = pre_list.iloc[:, 0].tolist()
    # data loading
    hsa_label_dsw_score = np.loadtxt('hsa_dsw_score_1913.txt', dtype=float)
    dsw_name = np.loadtxt('dsw_name_1913.txt', dtype=str)  # 1913
    hsa_label_conserv_score = np.loadtxt('hsa_conserv_score_1913.txt', dtype='float32')
    conservation_name = np.loadtxt('conservation_name_1913.txt', dtype=str)

    pred_name = np.loadtxt('pred_name_1913.txt', dtype=str)  # 1913

    y_true_dsw = list(hsa_label_dsw_score)
    y_true_conserv = list(hsa_label_conserv_score)

    y_pred_all = pre_score
    ###### DSW correlation analysis
    y_pred_dsw = []
    for a in range(len(dsw_name)):
        if str(dsw_name[a]) in list(pred_name):
            bb = list(pred_name).index(dsw_name[a])
            aa = y_pred_all[bb]
            y_pred_dsw.append(aa)
    print('DSW correlation analysis')

    # performance evaluation
    print('Pearson', stats.pearsonr(y_true_dsw, y_pred_dsw))
    print('', stats.spearmanr(y_true_dsw, y_pred_dsw, axis=None))
    print('', stats.kendalltau(y_true_dsw, y_pred_dsw))
    print('-------------------------------------')

    ###### Conservation score correlation analysis
    y_pred_conserv = []
    for a in range(len(conservation_name)):
        if str(conservation_name[a]) in list(pred_name):
            bb = list(pred_name).index(conservation_name[a])
            aa = y_pred_all[bb]
            y_pred_conserv.append(aa)
    print('Conservation score correlation analysis')

    # performance evaluation
    print('Pearson', stats.pearsonr(y_true_conserv, y_pred_conserv))
    print('', stats.spearmanr(y_true_conserv, y_pred_conserv, axis=None))
    print('', stats.kendalltau(y_true_conserv, y_pred_conserv))
    print('-------------------------------------')


    # DSW
    pearson_corr, pearson_p = stats.pearsonr(y_true_dsw, y_pred_dsw)
    spearman_corr, spearman_p = stats.spearmanr(y_true_dsw, y_pred_dsw, axis=None)
    kendall_corr, kendall_p = stats.kendalltau(y_true_dsw, y_pred_dsw)
    DSW = 'DSW correlation analysis'
    results.append({
        'DSW': DSW,
        'weights': weight_combination,
        'pearson': pearson_corr,
        'spearman': spearman_corr,
        'kendall': kendall_corr,
        'pearson_p': pearson_p,
        'spearman_p': spearman_p,
        'kendall_p': kendall_p
    })

    # conservation
    pearson_corr_con, pearson_con_p = stats.pearsonr(y_true_conserv, y_pred_conserv)
    spearman_corr_con, spearman_con_p = stats.spearmanr(y_true_conserv, y_pred_conserv, axis=None)
    kendall_corr_con, kendall_con_p = stats.kendalltau(y_true_conserv, y_pred_conserv)
    Conser = 'Conser correlation analysis'
    results.append({
        'Conservation': Conser,
        'weights': weight_combination,
        'pearson': pearson_corr_con,
        'spearman': spearman_corr_con,
        'kendall': kendall_corr_con,
        'pearson_p': pearson_con_p,
        'spearman_p': spearman_con_p,
        'kendall_p': kendall_con_p
    })

    excel_filename_grid = f'mmdcl_grid_search_results_{weight_str}.xlsx' 
    df = pd.DataFrame(results)
    df.to_excel(excel_filename_grid, index=False)

    end = datetime.now()
    print((end - start))


