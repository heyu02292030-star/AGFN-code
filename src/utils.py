import torch
import numpy as np
from torch.utils.data import Dataset

def weight_initialization(snp_data, gwas_value, lit_value):
    # check
    assert snp_data.shape[1] == len(gwas_value) == len(lit_value)
    lit_pvalue = torch.as_tensor(-np.log10(lit_value)).reshape(-1, 1)
    gwas_pvalue = torch.as_tensor(-np.log10(gwas_value)).reshape(-1, 1)
    ones_value = torch.ones(snp_data.shape).unsqueeze(2)
    snp_train_ad = (snp_data - 1).unsqueeze(2)
    snp_train_do = abs(abs(snp_train_ad)-1)
    snp_data = torch.cat([snp_train_ad, snp_train_do, ones_value], dim=2)
    domi_value = torch.ones([snp_data.shape[1], 1])
    weight_init = torch.cat([gwas_pvalue, domi_value, lit_pvalue], dim=1)
    snp_data = snp_data * weight_init
    return snp_data

class MilletDataset(Dataset):
    def __init__(self, snp, gwas, lit, phen):
        super().__init__()
        self.snp = snp
        self.phen = phen
        self.knowledged_snp = weight_initialization(snp, gwas, lit)
        self.data = {}
        self.data['snp'] = self.snp
        self.data['phen'] = self.phen
        self.data['knowledged_snp'] = self.knowledged_snp
    
    def __len__(self):
        return self.snp.shape[0]

    def __getitem__(self, index):
        items = {}
        for key, value in self.data.items():
            items.update({
                key: value[index]
            })
        return items
    
def extend_dicts(dict1, dict2):
    if len(dict1) == 0:
        for key, value in dict2.items():
            dict1[key] = value.data.cpu().numpy()
        return dict1
    
    assert set(dict1.keys()) == set(dict2.keys())
    for key, value in dict2.items():
        dict1[key] = np.concatenate([dict1[key], value.data.cpu().numpy()])
    return dict1
import numpy as np
from sklearn.decomposition import PCA


def process_pedigree(pedigree_data):

    n = pedigree_data.shape[0]

    A_matrix = np.eye(n)

    inbreeding_coeff = np.zeros(n)

    def find_index(id_value):

        for i in range(n):
            if pedigree_data[i, 0] == id_value:
                return i
        return None


    for i in range(n):
        sire_id = pedigree_data[i, 1]
        dam_id = pedigree_data[i, 2]

        if sire_id != 0:
            sire_index = find_index(sire_id)
            if sire_index is not None:
                for j in range(n):
                    A_matrix[i, j] += 0.5 * A_matrix[sire_index, j]
                    A_matrix[j, i] = A_matrix[i, j]

        if dam_id != 0:
            dam_index = find_index(dam_id)
            if dam_index is not None:
                for j in range(n):
                    A_matrix[i, j] += 0.5 * A_matrix[dam_index, j]
                    A_matrix[j, i] = A_matrix[i, j]

        if sire_id != 0 and dam_id != 0:
            sire_index = find_index(sire_id)
            dam_index = find_index(dam_id)
            if sire_index is not None and dam_index is not None:
                inbreeding_coeff[i] = 0.5 * A_matrix[sire_index, dam_index]


    pca = PCA(n_components=10)
    pca_vectors = pca.fit_transform(A_matrix)

    return A_matrix, inbreeding_coeff, pca_vectors