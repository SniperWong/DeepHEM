import numpy as np
from torch.utils import data
import pandas as pd
from torch.utils.data import Dataset
import torch
PremiRSeq_vocab = {"A": 1, "U": 2, "G": 3, "C": 4}


# read miRNA sequence (mice_seq, mice_label, human_seq)
def read_mirna_sequences(mouse_file, mouse_label, human_file):
    # read mice miRNA table
    mouse_df = pd.read_excel(mouse_file)
    # read mice miRNA label table
    mouse_label_df = pd.read_excel(mouse_label) 
    # read human miRNA table
    human_df = pd.read_excel(human_file)
    # extract miRNA sequence
    mouse_sequences = mouse_df.iloc[:, 1].tolist()
    mouse_label = mouse_label_df.iloc[:, 0].tolist()
    human_sequences = human_df.iloc[:, 1].tolist()
    return mouse_sequences, mouse_label, human_sequences

# transfer token -> number
def Label_seq(source_seqs, target_seqs, sourceSeq_maxlen, targetSeq_maxlen):
    label_sourceSeqs, label_targetSeqs = [], []
    sourceSeq_truncated, targetSeq_truncated = sourceSeq_maxlen, targetSeq_maxlen
    # SOURCE ENCODING
    for i in range(len(source_seqs)):
        label_sourceSeqs.append([])
        if len(source_seqs[i]) <= sourceSeq_truncated:
            for j in range(sourceSeq_truncated):
                if j < len(source_seqs[i]):
                    label_source = PremiRSeq_vocab[source_seqs[i][j].split()[0]]
                else:
                    label_source = 0
                label_sourceSeqs[i].append(label_source)
        else:
            for j in range(len(source_seqs[i])):
                label_source = PremiRSeq_vocab[source_seqs[i][j].split()[0]]
                label_sourceSeqs[i].append(label_source)
            
    # TARGET ENCODING             
    for i in range(len(target_seqs)):
        label_targetSeqs.append([])
        if len(target_seqs[i]) <= targetSeq_truncated:
            for j in range(targetSeq_truncated):
                if j < len(target_seqs[i]):
                    label_traget = PremiRSeq_vocab[target_seqs[i][j].split()[0]]
                else:
                    label_traget = 0
                label_targetSeqs[i].append(label_traget)
        else:
            for j in range(len(target_seqs[i])):
                label_traget = PremiRSeq_vocab[target_seqs[i][j].split()[0]]
                label_targetSeqs[i].append(label_traget)

    return label_sourceSeqs, label_targetSeqs

#
def shuttle(source, label, target):
    source = np.array(source, dtype = object)
    label = np.array(label, dtype = object)
    target = np.array(target, dtype = object)
    index1 = [i for i in range(len(source))]
    np.random.shuffle(index1)
    index2 = [i for i in range(len(target))]
    np.random.shuffle(index2)
    
    shttle_source = source[index1]
    shttle_label = label[index1]
    shttle_target = target[index2]

    return shttle_source, shttle_label, shttle_target

class DatasetIterater(data.Dataset):
    def __init__(self, texta, textb, label):
        self.texta = texta
        self.textb = textb
        self.label = label

    def __getitem__(self, item):
        return self.texta[item], self.textb[item], self.label[item]

    def __len__(self):
        return len(self.texta)

class SourceDataset(Dataset):
    def __init__(self, source_data, source_labels, feature_vectors, mmu_feature_pca):
        self.data = source_data
        self.labels = source_labels
        self.features = feature_vectors
        self.mti_src = mmu_feature_pca

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'label': self.labels[index], 'feature': self.features[index], 'MTI': self.mti_src[index]}
        return sample

class TargetDataset(Dataset):
    def __init__(self, target_data, feature_vectors_tar, hsa_feature_pca):
        self.data = target_data
        self.features = feature_vectors_tar
        self.mti_tar = hsa_feature_pca

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'feature': self.features[index], 'MTI': self.mti_tar[index]}
        return sample


class SourceDataset_MTI18(Dataset):
    def __init__(self, source_labels, feature_vectors, mmu_feature_pca):

        self.labels = source_labels
        self.features = feature_vectors
        self.mti_src = mmu_feature_pca

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = {'label': self.labels[index], 'feature': self.features[index], 'MTI': self.mti_src[index]}
        return sample

class TargetDataset_MTI18(Dataset):
    def __init__(self, feature_vectors_tar, hsa_feature_pca):

        self.features = feature_vectors_tar
        self.mti_tar = hsa_feature_pca

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        sample = {'feature': self.features[index], 'MTI': self.mti_tar[index]}
        return sample

class SourceDataset_onlyMTI(Dataset):
    def __init__(self, source_labels, mmu_feature_pca):

        self.labels = source_labels
        self.mti_src = mmu_feature_pca

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = {'label': self.labels[index], 'MTI': self.mti_src[index]}
        return sample

class TargetDataset_onlyMTI(Dataset):
    def __init__(self, hsa_feature_pca):


        self.mti_tar = hsa_feature_pca

    def __len__(self):
        return len(self.mti_tar)

    def __getitem__(self, index):
        sample = {'MTI': self.mti_tar[index]}
        return sample

class SourceDataset_onlyseq(Dataset):
    def __init__(self, source_data, source_labels):
        self.data = source_data
        self.labels = source_labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'label': self.labels[index]}
        return sample

class TargetDataset_onlyseq(Dataset):
    def __init__(self, target_data):
        self.data = target_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index]}
        return sample

class SourceDataset_only18(Dataset):
    def __init__(self, source_labels, feature_vectors):

        self.labels = source_labels
        self.features = feature_vectors


    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = {'label': self.labels[index], 'feature': self.features[index]}
        return sample

class TargetDataset_only18(Dataset):
    def __init__(self, feature_vectors_tar):

        self.features = feature_vectors_tar

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        sample = {'feature': self.features[index]}
        return sample

class SourceDataset_seqMTI(Dataset):
    def __init__(self, source_data, source_labels, mmu_feature_pca):
        self.data = source_data
        self.labels = source_labels
        self.mti_src = mmu_feature_pca

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'label': self.labels[index], 'MTI': self.mti_src[index]}
        return sample

class TargetDataset_seqMTI(Dataset):
    def __init__(self, target_data, hsa_feature_pca):
        self.data = target_data
        self.mti_tar = hsa_feature_pca

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'MTI': self.mti_tar[index]}
        return sample



class SourceDataset_seq18(Dataset):
    def __init__(self, source_data, source_labels, feature_vectors):
        self.data = source_data
        self.labels = source_labels
        self.features = feature_vectors

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'label': self.labels[index], 'feature': self.features[index]}
        return sample

class TargetDataset_seq18(Dataset):
    def __init__(self, target_data, feature_vectors_tar):
        self.data = target_data
        self.features = feature_vectors_tar

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {'data': self.data[index], 'feature': self.features[index]}
        return sample


