import os
import sys
sys.path.append('./pyComBat-master')  # 添加 sd 文件夹到 Python 路径
import numpy as np
import pandas as pd
import torch
import torch.optim.lr_scheduler as lr_scheduler
#from torch_geometric.data import Data
import scipy.sparse as sp
import random
#import scanpy as sc
from operator import itemgetter
#import pkg_resources
from combat.pycombat import pycombat
#from pycombat import pycombat


# Z-score 
from sklearn.preprocessing import StandardScaler
# Min-Max 
from sklearn.preprocessing import MinMaxScaler
# Robust 
from sklearn.preprocessing import RobustScaler
# Quantile Transformation（
from sklearn.preprocessing import QuantileTransformer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import normalize
import statsmodels.api as sm
import re

def quantile_normalize(df):
    rank_mean = df.stack().groupby(df.rank(method='first').stack().astype(int)).mean()
    return df.rank(method='min').stack().astype(int).map(rank_mean).unstack()


def take():
    feature_file = pd.read_csv('./modified_file_nano.csv')
    col_file = pd.read_csv('./cols_nano_final.csv')
    feature_fill = feature_file.fillna(0.)
    features = feature_fill.groupby('Leading razor protein').sum()



    filtered_features = features

    filtered_features = np.log(filtered_features + 1)
    filtered_features = filtered_features.iloc[:,1:]


 
    scalerN2 = StandardScaler(feature_range=(-1, 1))
    filtered_features = pd.DataFrame(scalerN2.fit_transform(filtered_features),columns=filtered_features.columns, index=filtered_features.index)


   
    filtered_features=colandRow(filtered_features,False,col_file)




    # 按照TMT去批次
    filtered_features=combat(False, filtered_features)

   
  

    data_quantile_norm = quantile_normalize(filtered_features)
    filtered_features = data_quantile_norm
    #
    #
    # scaler = RobustScaler()
    # data_robust = pd.DataFrame(scaler.fit_transform(filtered_features), columns=filtered_features.columns)
    # filtered_features=data_robust

    # filtered_features = np.log(filtered_features + 1)
    # filtered_features2 = np.log(filtered_features2 + 1)


    filtered_features.to_csv('features_nano.csv', index=False)  # index=True 表示保留行索引


    features = filtered_features

    #print(features2.columns)

    features = np.array(features.values)

    np.save('nano.npy', features.T)


    print('ok')
    return  0



 
def combat(isN2, normalized_features):
    batch_info_list = []

    for i in range(1, 13):
        if isN2:
            batch_info_list.extend([i] * (9))  # N2
        else:
            batch_info_list.extend([i] * (6))  # nano

    batch_info = pd.Series(batch_info_list, index=normalized_features.columns)

    aa = pd.Series(batch_info)
    data_combat = pycombat(normalized_features , aa)

    # normalized_features = data_combat[data_combat.columns]
    normalized_features = data_combat
    # normalized_features = normalized_features[features.columns]
    return normalized_features
def combat2(isN2, normalized_features):
    batch_info_list = []

    for i in range(1, 13):
        if isN2:
            batch_info_list.extend([i] * (9))  # N2
        else:
            batch_info_list.extend([i] * (6))  # nano

    batch_info = pd.Series(batch_info_list, index=normalized_features.columns)
    normalized_features.isna().sum().sum()  # 看有多少个 NaN

    aa = pd.Series(batch_info)

    data_combat = pycombat(normalized_features , aa)

    # normalized_features = data_combat[data_combat.columns]
    normalized_features = data_combat
    # normalized_features = normalized_features[features.columns]
    return normalized_features


def normalize_matrix(matrix):
    # Step 1: 行标准化（蛋白质标准化）
    row_medians = np.nanmedian(matrix, axis=1).reshape(-1, 1)

    matrix = matrix - row_medians

    #
    # Step 2: 列标准化（单细胞标准化）
    # column_medians = np.nanmedian(matrix, axis=0)
    # matrix = matrix - column_medians

    # matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    return matrix


def normalize_matrix2(matrix):
    # Step 1: 行标准化（MAD 标准化）
    row_medians = np.nanmedian(matrix, axis=1).reshape(-1, 1)
    row_mad = np.nanmedian(np.abs(matrix - row_medians), axis=1).reshape(-1, 1)
    matrix = (matrix - row_medians) / row_mad

    # Step 2: 列标准化（MAD 标准化）
    column_medians = np.nanmedian(matrix, axis=0)
    column_mad = np.nanmedian(np.abs(matrix - column_medians), axis=0)
    matrix = (matrix - column_medians) / column_mad

    return matrix


# 行列标准化
def colandRow(features, isN2, col_file):
    # region 行列标准化
    col_names = col_file.iloc[:, 0]
    # categoriesStr = col_file.iloc[:, 1]  # 第二列作为类别名
    if isN2:
        categories = ['B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']  # N2
    else:
        categories = ['1_A', '1_B', '1_C', '2_A', '2_B', '2_C', '3_A', '3_B', '3_C', '4_A', '4_B', '4_C']  # nano

    # 创建一个字典，用于存放不同类别的子矩阵
    category_matrices = {}

    # 根据类别名对矩阵进行分割
    for category in categories:
        # 获取属于该类别的列名
        # cols_in_category = col_names[categories == category].values #第一版本，按照细胞来标准化
        cols_in_category = col_names[col_names.str.contains(category)].values  # 第二版本，按照 TMT set 来标准化


        if not isN2:

            cols_in_category = [col.replace("('", "").replace("',)", "")for col in cols_in_category]

        # 根据列名提取对应的子矩阵
        #print(features.columns)
        category_matrices[category] = features[cols_in_category]

    normalized_matrices = {}
    for category, matrix in category_matrices.items():
        normalized_matrices[category] = normalize_matrix(matrix.values)

    for category in normalized_matrices:
        normalized_matrices[category] = pd.DataFrame(normalized_matrices[category],
                                                     columns=category_matrices[category].columns)
    normalized_features = pd.concat(normalized_matrices.values(), axis=1)
    return normalized_features
    # endregion


def graph_generation(features, threshold, feature_preprocess):
    # take cell*protein matrix as input
    # output cell*cell graph
    features = features.astype(float)
    features_pd = pd.DataFrame(features.T)
    adj = features_pd.corr()
    adj_matrix = np.where(adj > threshold, 1, 0)

    if feature_preprocess:
        features = sp.coo_matrix(features)
        features, _ = preprocess_features(features)

    adj_matrix_sp = sp.coo_matrix(adj_matrix)
    edge_index = torch.tensor(np.vstack((adj_matrix_sp.row, adj_matrix_sp.col)), dtype=torch.long)
    features = torch.tensor(features, dtype=torch.float32)

    data = Data(x=features, edge_index=edge_index)
    return data


def preprocess_graph(adj):
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return adj_normalized, sparse_to_tuple(adj_normalized)




if __name__ == "__main__":
    take()


def sparse_to_tuple(sparse_mx):
    if not sp.isspmatrix_coo(sparse_mx):
        sparse_mx = sparse_mx.tocoo()
    coords = np.vstack((sparse_mx.row, sparse_mx.col)).transpose()
    values = sparse_mx.data
    shape = sparse_mx.shape
    return coords, values, shape


def load_cell_type_labels():
    # print('ok')
    # cell_type_file = pd.read_csv('./data/cols_nano2.csv')
    cell_type_file = pd.read_csv('./data/cols_N22.csv')

    labels = list(cell_type_file.iloc[0, 1:].values)
    return labels


def regres():
    # region 回归去批次，
    batch = [0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0,
             0,
             2, 2, 1, 1, 0, 2,
             2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2,
             1,
             1, 0, 0, 2]
    batch2 = [0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2,
              1,
              0, 2, 1, 0, 2, 1,
              0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1,
              0,
              2, 1, 0, 2, 1, 0,
              2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0,
              2, 1]

    filtered_features = remove_batch_effects(filtered_features, batch)
    filtered_features2 = remove_batch_effects(filtered_features2, batch2)
    # endregion


# load overlap protein data from two datasets
def integrate_sc_proteomic_features(dataset1, dataset2):
    # load individual scp data
    adata1 = sc.read_h5ad('./integration_dataset/{}.h5ad'.format(dataset1))
    adata2 = sc.read_h5ad('./integration_dataset/{}.h5ad'.format(dataset2))
    adata2.var_names = [name.split('|')[-1] for name in adata2.var_names]

    protein_data1, protein_data2 = adata1.X, adata2.X
    # df_protein_data1 = pd.DataFrame(protein_data1)
    # df_protein_data2 = pd.DataFrame(protein_data2)
    # df_protein_data1.to_csv('对比三nano.csv', index=False)
    # df_protein_data2.to_csv('对比三N2.csv', index=False)
    # print(adata2.var_names)
    # print(adata1.var_names)
    #
    # # print(protein_data1)
    #
    # a=1/0
    protein_data1 = np.nan_to_num(protein_data1)
    protein_data2 = np.nan_to_num(protein_data2)
    cell_num1, cell_num2 = protein_data1.shape[0], protein_data2.shape[0]
    proteins1, proteins2 = list(adata1.var_names), list(adata2.var_names)

    # define batch label and cell type labels for both two datasets
    batch_label = np.concatenate((np.zeros(cell_num1), np.ones(cell_num2))).astype(int)
    cell_type1, cell_type2 = list(adata1.obs['cell_type']), list(adata2.obs['cell_type'])
    cell_type_with_dataname = cell_type1 + cell_type2

    cell_type1 = [i.split('(')[0] for i in cell_type1]
    cell_type2 = [i.split('(')[0] for i in cell_type2]
    overlap_cell_type = list(set(cell_type1) & set(cell_type2))
    print('overlap celltype:', overlap_cell_type)

    cell_type_all = cell_type1 + cell_type2
    cell_type_dic = dict(zip(set(cell_type_all), range(len(set(cell_type_all)))))
    # print(cell_type1)
    # print(cell_type2)
    #
    # a=1/0
    cell_type_label = np.array(itemgetter(*list(cell_type_all))(cell_type_dic))
    overlap_cell_type_label = [cell_type_dic[i] for i in overlap_cell_type]

    # search overlap protein from both two datasets
    proteins1_pd, proteins2_pd = pd.DataFrame(proteins1, columns=['protein_name']), pd.DataFrame(proteins2, columns=[
        'protein_name'])

    overlap_protein = pd.merge(proteins1_pd, proteins2_pd, on=['protein_name'])

    overlap_protein = list(overlap_protein['protein_name'])
    print('overlap protein nums:', len(overlap_protein))

    # construct overlap protein features
    features_concat = np.zeros((cell_num1 + cell_num2, len(overlap_protein)))
    for i, protein in enumerate(overlap_protein):
        index1 = proteins1.index(protein)
        protein_data1_slice = protein_data1[:, index1]
        index2 = proteins2.index(protein)
        protein_data2_slice = protein_data2[:, index2]
        protein_data_slice_concat = np.concatenate([protein_data1_slice, protein_data2_slice])
        features_concat[:, i] = protein_data_slice_concat

    # combined = list(zip(batch_label, cell_type_with_dataname, cell_type_label, overlap_cell_type_label, features_concat))
    # random.shuffle(combined)
    # shuffled_list1, shuffled_list2, shuffled_list3, shuffled_list4, shuffled_list5 = zip(*combined)
    # batch_label_df1 = pd.DataFrame(shuffled_list1)
    # cell_type_with_dataname_df2 = pd.DataFrame(shuffled_list2)
    # cell_type_label_df3 = pd.DataFrame(shuffled_list3)
    # overlap_cell_type_label_df4 = pd.DataFrame(shuffled_list4)
    # features_concat_df5 = pd.DataFrame(shuffled_list5)
    # print(batch_label_df1)

    return batch_label, cell_type_with_dataname, cell_type_label, overlap_cell_type_label, features_concat
    # return batch_label_df1,cell_type_with_dataname_df2,cell_type_label_df3,overlap_cell_type_label_df4, features_concat_df5


def setup_seed(seed):
    # --- Fix random seed ---#
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense(), sparse_to_tuple(features)


def normalize_to_range(data, new_min=-4, new_max=3):
    min_val = data.min()
    max_val = data.max()
    normalized_data = new_min + (data - min_val) * (new_max - new_min) / (max_val - min_val)
    return normalized_data


def remove_batch_effects(expression_data, batch_info):
    """
    去除批次效应的函数

    参数：
    expression_data (ndarray或DataFrame): 蛋白质表达矩阵，行代表蛋白质，列代表细胞
    batch_info (array): 批次信息数组，长度应与细胞数相同

    返回：
    adjusted_data (DataFrame): 去除批次效应后的蛋白质表达矩阵
    """
    adjusted_data = expression_data.copy()

    for protein in range(expression_data.shape[0]):
        # 准备自变量和因变量
        X = sm.add_constant(batch_info)  # 添加常数项

        y = expression_data.iloc[protein, :]  # 当前蛋白质的表达值

        # 拟合模型
        model = sm.OLS(y, X).fit()
        residuals = model.resid  # 获取残差

        # 将调整后的蛋白质表达值存入新 DataFrame

        adjusted_data.loc[protein, :] = residuals

        # adjusted_data.loc[protein] = residuals

    return adjusted_data


def method():
    # combat:按照细胞去批次（单个实验操作）
    flag2 = False
    if flag2:
        # region combat:按照细胞去批次

        batch_info_list = [0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0,
                           0,
                           2, 2, 1, 1, 0, 2,
                           2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2,
                           1,
                           1, 0, 0, 2]  # 72
        batch_info_list2 = [0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2,
                            1, 0, 2, 1, 0, 2, 1, 0, 2, 1,
                            0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2,
                            1, 0, 2, 1, 0, 2, 1, 0,
                            2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1,
                            0, 2, 1]

        batch_info = pd.Series(batch_info_list, index=filtered_features.columns)
        filtered_features = pycombat(filtered_features, pd.Series(batch_info))

        batch_info = pd.Series(batch_info_list2, index=filtered_features2.columns)
        filtered_features2 = pycombat(filtered_features2, pd.Series(batch_info))

        # print(filtered_features2.columns)
        # endregion
