import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import numpy as np
import warnings
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import scanpy as sc
from scipy import stats


#data = pd.read_csv('Afeatures_house.csv' )
coldata = pd.read_csv('./data/final/cols_house_final.csv')
data2 = pd.read_csv('/house.csv')
coldata.columns = ['column_name', 'cell_type']


data3 = pd.read_csv('/pro_ft.csv')
data3_proteins = set(data3['Leading razor protein'])
str = data2['Leading razor protein'].apply(lambda x: 1 if x in data3_proteins else 0)
str_0_index = str[str == 0].index


# asd = pd.read_csv('./asdasfgaewfasdf.csv')
# log2_threshold = np.log2(1.5)
#
# # 筛选 New_Protein 为 0 且 P-value < 0.05 的数据
# filtered_data = asd[(asd['New_Protein'] == 0) & (asd['pvalue'] < 0.05)]
#
# # 筛选 log2FoldChange 大于 log2(1.5) 的为显著上调 (up)
# upregulated_data = filtered_data[filtered_data['log2FoldChange'] > log2_threshold]
#
# # 筛选 log2FoldChange 小于 -log2(1.5) 的为显著下调 (down)
# downregulated_data = filtered_data[filtered_data['log2FoldChange'] < -log2_threshold]
#
# # 保存 upregulated 和 downregulated 数据到 CSV 文件
# upregulated_data.to_csv('upregulated_proteins.csv', index=False)
# downregulated_data.to_csv('downregulated_proteins.csv', index=False)






#region volcano_plot

matrices = {}

for cell_type in coldata['cell_type'].unique():

    column_names = coldata[coldata['cell_type'] == cell_type]['column_name'].tolist()

    valid_columns = list(set(column_names).intersection(data2.columns))

    if valid_columns:
        matrix = data2[valid_columns]
        matrices[cell_type] = matrix

matrix1 = matrices['GC1(In-house)'] 
matrix2 = matrices['GC2(In-house)']  



mean_group1 = matrix1.mean(axis=1)
mean_group2 = matrix2.mean(axis=1)

#  log2FoldChange
log2FoldChange = np.log2(mean_group1 / mean_group2)

pvalues = []


for i in range(matrix1.shape[0]):
    _, pvalue = stats.ttest_ind(matrix1.iloc[i, :], matrix2.iloc[i, :], equal_var=False)
    pvalues.append(pvalue)

pvalues = np.array(pvalues)
results = pd.DataFrame({

    'Gene': matrix1.index,
    'log2FoldChange': log2FoldChange,
    'pvalue': pvalues,
    'New Protein':str
})
data2['log2FoldChange']=log2FoldChange
data2['pvalue']=pvalues
data2['New_Protein']=str

log2_threshold = np.log2(1.5)
results['significant'] = 'no'
#results['significant'] = np.where(results['pvalue'] < 0.05, 'yes', 'no')
results.loc[(results['log2FoldChange'] > log2_threshold) & (results['pvalue'] < 0.05), 'significant'] = 'up'

# 下调基因：log2FoldChange < -log2(1.5) 且 p-value < 0.05
results.loc[(results['log2FoldChange'] < -log2_threshold) & (results['pvalue'] < 0.05), 'significant'] = 'down'
results.loc[(results['New Protein'] ==0 ), 'significant'] = 'New Protein'

results['-log10(pvalue)'] = -np.log10(results['pvalue'])


def plot_volcano(data, cell_type):
    plt.figure(figsize=(10, 6))

    sns.scatterplot(data=data, x='log2FoldChange', y='-log10(pvalue)', hue='significant',
                    palette={'up': 'red', 'down': 'blue', 'no': 'gray','New Protein':'green'}, alpha=0.7)
                    #palette=colors, alpha=0.7)

    #  阈值线
    plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', label='P-value = 0.05')

    plt.axvline(x=log2_threshold, color='grey', linestyle='--', label='log2(1.5) threshold')
    plt.axvline(x=-log2_threshold, color='grey', linestyle='--')

    plt.title( 'Volcano Plot ')
    plt.xlabel('Log2 Fold Change')
    plt.ylabel('-Log10 P-Value')
    plt.legend(title='Expression Change')
    plt.grid()

    plt.savefig('volcano_plot.png', dpi=300)
    plt.close()
plot_volcano(results, 'cell_type_comparison')



data2.to_csv('protein.csv', index=False)
#endregion
print("ok")













 #test method
def integration_visualization(embedding):
    # adata = sc.read_h5ad('./data_integration/integration_dataset/N2.h5ad')
    # cell_types = adata.obs['cell_type']  # 替换为你实际的细胞类型列名
    #embedding = adata.X

    warnings.filterwarnings("ignore")
    # print(cell_type_with_dataname)
    print('embedding')
    # print(embedding.shape)
    cell_type_with_dataname44  = ['C10(nano)', 'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)',
                                'C10(nano)', 'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)',
                                'C10(nano)', 'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)',
                                'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)',
                                'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)',
                                'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)',
                                'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)',
                                'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)',
                                'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)',
                                'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)', 'RAW(nano)',
                                'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)', 'RAW(nano)',
                                'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)', 'RAW(nano)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
                                'RAW(N2)',
                                'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
                                'C10(N2)', 'RAW(N2)', 'SVEC(N2)']
    cell_type_with_dataname8  = ['C10(nano)', 'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)',
                                'C10(nano)', 'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)',
                                'C10(nano)', 'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)',
                                'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)',
                                'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)',
                                'C10(nano)', 'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)',
                                'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)',
                                'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)',
                                'RAW(nano)', 'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)',
                                'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)', 'RAW(nano)',
                                'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)', 'RAW(nano)',
                                'RAW(nano)', 'SVEC(nano)', 'SVEC(nano)', 'C10(nano)', 'C10(nano)', 'RAW(nano)',
                                ]
    cell_type_with_datanameddd = [
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)',
        'RAW(N2)',
        'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)', 'C10(N2)', 'RAW(N2)', 'SVEC(N2)',
        'C10(N2)', 'RAW(N2)', 'SVEC(N2)']
    cell_type_with_dataname  =['GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)', 'GC1(inhouse)', 'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)',
 'GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)',
 'GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)', 'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)' ,'GC1(inhouse)',
 'GC1(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)',
 'GC2(inhouse)' ,'GC2(inhouse)' ,'GC2(inhouse)', 'GC2(inhouse)']

    #cell_type_with_dataname = cell_types
    color_dic = {'GC1(inhouse)': 'cyan',   # Example color for GC1
                 'GC2(inhouse)': 'orangered',  # Example color for GC2
                 'C10(nano)': 'violet',
                 'RAW(nano)': 'dodgerblue',
                 'SVEC(nano)': 'coral',
                 'C10(N2)': 'darkviolet',
                 'RAW(N2)': 'cyan',
                 'SVEC(N2)': 'orangered',
                 'Hela(SCoPE2_Leduc)': plt.cm.Set3(0),
                 'U-937(SCoPE2_Leduc)': plt.cm.tab20(4),
                 'U-937(plexDIA)': plt.cm.tab20(5),
                 'Melanoma(plexDIA)': plt.cm.tab20(10),
                 'HPAFII(plexDIA)': plt.cm.tab20b(14),
                 'BxPC3(pSCoPE_Huffman)': plt.cm.Set3(2),
                 'HPAFII(pSCoPE_Huffman)': plt.cm.tab20b(15),
                 'CFPACI(pSCoPE_Huffman)': plt.cm.tab20c(12),
                 'U-937(pSCoPE_Leduc)': plt.cm.Set3(6),
                 'Melanoma(pSCoPE_Leduc)': plt.cm.tab20(11)
                 }
    marker_dic = {
                  'GC1': 'o',  # Example marker for GC1
                  'GC2': 'D',  # Example marker for GC2
                  'C10': 'o',
                  'RAW': '^',
                  'SVEC': 'h',
                  'Hela': "s",
                  'U-937': "p",
                  'Melanoma': "D",
                  'HPAFII': "*",
                  'CFPACI': "P",
                  'BxPC3': "H"
                  }
    embedding = dimension_reduce(embedding)


    cell_type_with_dataname = np.array(cell_type_with_dataname)
    #print(cell_type_with_dataname)

    for cell_type in list(set(cell_type_with_dataname)):

        plt.scatter(
            embedding[cell_type_with_dataname == cell_type, 0],
            embedding[cell_type_with_dataname == cell_type, 1],
            label=cell_type,
            s=10,
            color=color_dic[cell_type],
            marker=marker_dic[cell_type.split('(')[0]]
        )
    plt.legend()
    plt.xlabel('tsne 1')
    plt.ylabel('tsne 2')
    plt.xticks([])
    plt.yticks([])
    plt.show()
    plt.savefig('AAAAAA.png')
def dimension_reduce(embedding):
        # print(embedding.shape)
        # embedding = embedding.fillna(0)
        # print(embedding.shape)

        X_trans_PCA = PCA(n_components=10, random_state=0).fit_transform(embedding)
        X_trans = TSNE(n_components=2, random_state=0).fit_transform(X_trans_PCA)
        return X_trans

flag=False
if flag:
    print(data)
    data=data[(data.abs().sum(axis=1)> 1.5)]
    data = data.reset_index(drop=True)
    print(data)
    # region 热图
    coldata.columns = ['Unnamed', 'celltype']
    grouped_coldata = coldata.groupby('celltype')
    new_matrices = {}

    for celltype, group in grouped_coldata:

        # 获取当前组中所有列名（'Unnamed'列）
        col_names = group['Unnamed'].tolist()

        # 在 data 中提取这些列名对应的列
        subset_data = data[col_names]

        # 将该 celltype 对应的矩阵存入字典
        # subset_data = np.abs(subset_data)

        new_matrices[celltype] = subset_data

    # 为每个 celltype 的矩阵绘制热图
    for celltype, matrix in new_matrices.items():

        plt.figure(figsize=(10, 8))  # 设置图形大小
        ax=sns.heatmap(matrix, cmap="seismic", cbar=True, center=0)
        plt.title(f'Heatmap for {celltype}')  # 设置标题
        plt.xlabel('Cells')  # 横坐标为细胞
        plt.ylabel('Proteins')  # 纵坐标为蛋白质
        plt.xticks(rotation=90)  # 旋转横坐标标签

        # 随机选择三个横坐标标签的索引
        random_indices = np.random.choice( np.arange(2, 40), size=3, replace=False)

        # 获取当前横坐标的刻度位置
        xtick_positions = ax.get_xticks()
        # 在选定的索引处画出垂直虚线
        for idx in random_indices:
            plt.axvline(x=xtick_positions[idx] , color='black', linestyle='--', linewidth=1)  # 加 0.5 使线在单元格中心

        plt.tight_layout()  # 调整图像布局以防止标签重叠
        plt.show()  # 显示图像
        plt.savefig(f'{celltype}_heatmap.png')

    print('ok')
    # endregion


#数据分布图tesn
#integration_visualization(data.T)


flag =False
if flag:
    # region 画折现图


    # 2. 获取前六列数据
    data_subset = data#.iloc[:, :6]

    scaler = MinMaxScaler(feature_range=(-1, 1))
    data_normalized = pd.DataFrame(scaler.fit_transform(data_subset), columns=data_subset.columns).abs()
    # data_normalized=data_subset[["('Set31',)_Reporter intensity corrected 1", "('Set34',)_Reporter intensity corrected 11", "('Set42',)_Reporter intensity corrected 13",
    #                              "('Set35',)_Reporter intensity corrected 12",
    #                              "('Set36',)_Reporter intensity corrected 13"]]

    data_normalized=data_normalized[["('1_B',)_Reporter intensity corrected 4",
                                 "('1_C',)_Reporter intensity corrected 4",
                                 "('3_B',)_Reporter intensity corrected 2",

                                 ]]


    # data_normalized=data_normalized[(data_normalized.abs().sum(axis=1)> 0.01)]
    # data_normalized = data_normalized.reset_index(drop=True)

    #print(data_normalized)

    # 3. 绘制每一列的图
    plt.figure(figsize=(15, 10))  # 调整画布大小



    for i in range(3):
        plt.subplot(3, 1, i + 1)  # 创建 3 行 2 列的子图，每次绘制一个图
        plt.plot(data_normalized.index, data_normalized.iloc[:, i], label=f'Column {i + 1}')
        plt.xlabel('Proteins')  # 横坐标：蛋白质
        plt.ylabel('Intensity')  # 纵坐标：数值强度
        # plt.title(f'Column {i + 1}')
        #plt.title(data_normalized.columns[i])  # 使用列名作为标题
        plt.title(f'SVEC(nano):  {data_normalized.columns[i]}')  # 在列名前加上 "SEQ"

        plt.grid(True)

    # 4. 显示图像
    plt.tight_layout()  # 调整子图间的间距
    plt.show()
    plt.savefig('b.png', format='png')  # 保存为 PNG 格式
    # endregion
    print('ok')

def drawH5ad():
    adata = sc.read_h5ad('./data_integration/integration_dataset/nanoPOTS.h5ad')
    cell_types = adata.obs['cell_type'].unique()  # 替换为你实际的细胞类型列名
    for cell_type in cell_types:
        # 获取该细胞类型的数据
        subset = adata[adata.obs['cell_type'] == cell_type]  # 替换为实际的列名
        data_matrix = subset.X  # 提取表达矩阵

        # 将稀疏矩阵转换为DataFrame（如果需要）
        if isinstance(data_matrix, np.ndarray):
            data_df = pd.DataFrame(data_matrix, index=subset.obs.index, columns=subset.var.index)
        else:
            data_df = pd.DataFrame(data_matrix.todense(), index=subset.obs.index, columns=subset.var.index)

        # 绘制热图
        plt.figure(figsize=(12, 10))
        sns.heatmap(data_df.T, cmap="seismic", cbar=True, center=0)  # 蓝到红的颜色映射
        plt.title(f'Heatmap for {cell_type}')
        plt.xlabel('Cells')
        plt.ylabel('Proteins')
        plt.xticks(rotation=90)  # 细胞标签旋转以便显示
        plt.yticks(rotation=0)  # 蛋白质标签水平显示
        plt.tight_layout()  # 自动调整布局
        plt.savefig(f'{cell_type}_heatmap666.png')

    print(adata.X)
    print(adata.obs)
    a = 1 / 0


flag =False
if flag:
    coldata.columns = ['Unnamed', 'celltype']
    grouped_coldata = coldata.groupby('celltype')
    new_matrices = {}

    # 提取每个 celltype 对应的数据列
    for celltype, group in grouped_coldata:
        # 获取当前组中所有列名（'Unnamed'列）
        col_names = group['Unnamed'].tolist()

        # 在 data 中提取这些列名对应的列
        subset_data = data[col_names]

        # 将该 celltype 对应的矩阵存入字典
        new_matrices[celltype] = subset_data

    # 为每个 celltype 绘制折线图
    for celltype, matrix in new_matrices.items():
        plt.figure(figsize=(10, 8))  # 设置图形大小

        # 绘制每一列的折线
        for column in matrix.columns:
            plt.plot(matrix.index, matrix[column], label=column)  # 绘制每个蛋白质的折线

        plt.title(f'Line Plot for {celltype}')  # 设置标题
        plt.xlabel('Proteins')  # 横坐标为蛋白质
        plt.ylabel('Intensity')  # 纵坐标为丰度值
        plt.legend(loc='upper right')  # 显示图例
        plt.xticks(rotation=90)  # 旋转横坐标标签
        plt.tight_layout()  # 调整图像布局以防止标签重叠
        plt.show()  # 显示图像
        plt.savefig(f'{celltype}_line_plot.png')  # 保存图像

    print('ok')

