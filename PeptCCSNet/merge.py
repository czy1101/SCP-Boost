import pandas as pd
import random

# 读取两个Excel表格
# df1 = pd.read_csv('../data_csv/evidence_aligned_4.csv')
# df2 = pd.read_csv('../data_csv/evidence_aligned_PT_5.csv')
df1 = pd.read_csv('./output2/evidence_aligned_4.csv')
df2 = pd.read_csv('./output2/evidence_aligned_PT_5.csv')
# 添加pro列
df1['PT'] = 'FALSE'
df2['PT'] = 'TRUE'

# 合并两个数据框
combined_df = pd.concat([df1, df2], ignore_index=True)

# 按照Modified sequence列排序
sorted_df = combined_df.sort_values(by='Modified sequence')

final_df = sorted_df.reset_index()[['Modified sequence', 'Charge', 'Mass', 'Intensity', 'Retention time', 'CCS', 'PT']]

# 重置索引，可以加上reset_index()
final_df.reset_index(drop=True, inplace=True)

# 在第一列第二行插入0开始的索引
final_df.insert(0, '', range(len(final_df)))

# 保存到新的Excel文件
final_df.to_csv('../data_csv/combined.csv', index=False)
print('merge OK！')