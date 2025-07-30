 # -*- coding: utf-8 -*-
import os
import pandas as pd
import math
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
import argparse
from sklearn.model_selection import StratifiedKFold

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--categorise_cnv', type=int, default=1)
    parser.add_argument('--include_rnaseq', type=int, default=1)
    parser.add_argument('--exclude_genomics', type=int, default=0)
    parser.add_argument('--dataroot', type=str, default='data')
    parser.add_argument('--roi_dir', type=str, default='selected_3')
    opt = parser.parse_known_args()[0]
    return opt

opt = parse_args()
"""

##################### Load data #####################
print("Loading data...")
### CNV data
sample_id_df_cnv = pd.read_csv('data/cnv_data/gdc_sample_sheet.2024-04-12.tsv', sep='\t')
# lambda function to extract the case id from the file name
sample_id_df_cnv['Subject ID']=sample_id_df_cnv['Case ID'].apply(lambda x: x.split(',')[0])
# dictionary with a key of fild id and value of file name
dir_file_dict = dict(zip(sample_id_df_cnv['File ID'], sample_id_df_cnv['File Name']))

### Mutation status data
sample_id_df_mut = pd.read_csv('data/mut_data/gdc_sample_sheet.2024-05-03.tsv', sep='\t')
# exclude rows if Sample Type inclues metastatic
sample_id_df_mut = sample_id_df_mut[~sample_id_df_mut['Sample Type'].str.contains("Metastatic")]
# lambda function to extract the case id from the file name
sample_id_df_mut['Subject ID']=sample_id_df_mut['Case ID'].apply(lambda x: x.split(',')[0])
sample_id_df_mut['File Name'] = sample_id_df_mut['File Name'].apply(lambda x: x[:-3])
# dictionary with a key of fild id and value of file name
dir_file_dict_mut = dict(zip(sample_id_df_mut['File ID'], sample_id_df_mut['File Name']))

### RNA-seq data
sample_id_df_rnaseq = pd.read_csv('data/rnaseq_data/gdc_sample_sheet.2024-04-29.tsv', sep='\t')
sample_id_df_rnaseq = sample_id_df_rnaseq[sample_id_df_rnaseq['Sample Type']=="Primary Tumor"]
# dictionary with a key of fild id and value of file name
dir_file_dict_rnaseq = dict(zip(sample_id_df_rnaseq['File ID'], sample_id_df_rnaseq['File Name']))
#####################################################

################### Preprocessing ###################
print("Preprocessing data...")
print("CNV data...")
# ### CNV data
# # subject ids in cnv data
# case_cnv = list(sample_id_df_cnv['Subject ID'])
# # subject ids in rnaseq data
# case_rnaseq = list(sample_id_df_rnaseq['Case ID'])
# # subject ids in mutation status data
# case_mut = list(sample_id_df_mut['Subject ID'])

# if opt.include_rnaseq:
#     # common subject ids between three data
#     common_id = list(set(case_cnv) & set(case_rnaseq) & set(case_mut))
# else:
#     # without rnaseq
#     common_id = list(set(case_cnv) & set(case_mut))

# # update sample_id_df_cnv and sample_id_df_rnaseq with common subject ids
# sample_id_df_cnv = sample_id_df_cnv[sample_id_df_cnv['Subject ID'].isin(common_id)]

# if opt.include_rnaseq:
#     sample_id_df_rnaseq = sample_id_df_rnaseq[sample_id_df_rnaseq['Case ID'].isin(common_id)]

# sample_id_df_mut = sample_id_df_mut[sample_id_df_mut['Subject ID'].isin(common_id)]


# iterating through each file in the directory
for i, directory in enumerate(list(sample_id_df_cnv['File ID'])):
    
    # open the tsv file within the directory
    file_path = os.path.join('data/cnv_data', directory, dir_file_dict[directory])

    # find the subject id based on the file id
    subject = sample_id_df_cnv[sample_id_df_cnv['File ID'] == directory]['Subject ID'].values[0]

    # cnv information in the dataframe
    temp_df = pd.read_csv(file_path, sep='\t')

    if i == 0:
        # initialise the empty dataframe with gene name as index and subject id as columns
        cnv_df = pd.DataFrame()
        gene_to_chr_df = temp_df[['gene_name', 'chromosome']]
        
    # add the column values copy number based on each gene and subject id
    temp_df = temp_df[['gene_name', 'copy_number']]
    cnv_df[subject] = temp_df['copy_number']

cnv_df['gene_name'] = temp_df['gene_name']
cnv_df.set_index('gene_name', inplace=True)

# remove na entries and transpose into the dataframe (columns: gene name, rows: participants)
cnv_df = cnv_df.dropna()
cnv_df = cnv_df.T

# save the dataframe to csv file
# cnv_df.to_csv('data/final_data/cnv_data_{}.csv'.format(opt.categorise_cnv))

if opt.categorise_cnv:
    cnv_df_cat=cnv_df.applymap(lambda x: -2 if x == 0 else x)
    cnv_df_cat=cnv_df_cat.applymap(lambda x: -1 if x == 1 else x)
    cnv_df_cat=cnv_df_cat.applymap(lambda x: 0 if x == 2 else x)
    cnv_df_cat=cnv_df_cat.applymap(lambda x: 1 if x >= 3 and x <= 9 else x)
    cnv_df_cat=cnv_df_cat.applymap(lambda x: 2 if x >= 10 else x)


print("Mutation status data...")
### Mutation status data
total_gene = []
subjects = list(sample_id_df_mut['Subject ID'])
# first for loop to define the gene list
for i, directory in enumerate(list(sample_id_df_mut['File ID'])):

    # open the tsv file within the directory
    file_path = os.path.join('data/mut_data', directory, dir_file_dict_mut[directory])

    # # find the subject id based on the file id
    subject = sample_id_df_mut[sample_id_df_mut['File ID'] == directory]['Subject ID'].values[0]

    temp_df = pd.read_csv(file_path, sep='\t', skiprows=7)

    temp_df = temp_df[temp_df['Hugo_Symbol'].isin(['TP53', 'FAT1', 'CDKN2A', 'PIK3CA', 'LRP1B', 'NOTCH1'])]
    mut_gene_list = ['TP53', 'FAT1', 'CDKN2A', 'PIK3CA', 'LRP1B', 'NOTCH1']

    if i == 0:
        mut_status_df = pd.DataFrame(columns = mut_gene_list, index = subjects)

    # check if all the genes in the gene list are in the columns
    # if not, add the gene to the columns
    for gene in mut_gene_list:     
        if gene in list(temp_df['Hugo_Symbol']):
            mut_status_df.loc[subject, gene] = "MUT"
    
mut_status_df = mut_status_df.fillna("WT")
mut_status_df = mut_status_df.applymap(lambda x: 1 if x == "MUT" else 0)
mut_status_df.to_csv("data/final_data/mut_data.csv")


### Optional: RNA-seq data
print("RNA-seq data...")
# normalisation = ["unstranded", "fpkm_uq_unstranded"]
normalisation = "tpm_unstranded"

# iterating through each file in the directory
for i, directory in enumerate(list(sample_id_df_rnaseq['File ID'])):

    # open the tsv file within the directory
    file_path = os.path.join('data/rnaseq_data', directory, dir_file_dict_rnaseq[directory])

    # # find the subject id based on the file id
    subject = sample_id_df_rnaseq[sample_id_df_rnaseq['File ID'] == directory]['Case ID'].values[0]

    # cnv information in the dataframe
    temp_df = pd.read_csv(file_path, sep='\t', skiprows=1)
    temp_df = temp_df.iloc[4:, :]

    # temp_df = temp_df[temp_df['gene_type'] == 'protein_coding']
    # do I need to filter only protein_coding genes?

    if i == 0:
        # initialise the empty dataframe with gene name as index and subject id as columns
        rnaseq_df = pd.DataFrame()
        
    # add the column values copy number based on each gene and subject id
    temp_df = temp_df[['gene_name', normalisation]]

    rnaseq_df[subject] = temp_df[normalisation]

rnaseq_df['gene_name'] = temp_df['gene_name']
rnaseq_df.set_index('gene_name', inplace=True)

# remove na entries and transpose into the dataframe (columns: gene name, rows: participants)
rnaseq_df = rnaseq_df.dropna()
rnaseq_df = rnaseq_df.T

# save the dataframe to csv file
# rnaseq_df.to_csv('rnaseq_data_{}.csv'.format(normalisation))

print("CNV", cnv_df.shape)
if opt.include_rnaseq:
    print("RNA-seq", rnaseq_df.shape)
print("MUT", mut_status_df.shape)

# save dataframes to csv files
if opt.categorise_cnv:
    cnv_df_cat.to_csv('data/final_data/cnv_data_{}.csv'.format(opt.categorise_cnv))
else:
    cnv_df.to_csv('data/final_data/cnv_data_{}.csv'.format(opt.categorise_cnv))
if opt.include_rnaseq:
    rnaseq_df.to_csv('data/final_data/rnaseq_data.csv')

"""


###### Filter common id ######


img_fnames = os.listdir(os.path.join(opt.dataroot, opt.roi_dir))
img_pat_list = set([img_fname[:12] for img_fname in img_fnames])
 
cnv_df = pd.read_csv('data/final_data/cnv_data_{}.csv'.format(opt.categorise_cnv), index_col=0)
mut_status_df = pd.read_csv('data/final_data/mut_data.csv', index_col=0)
rnaseq_df = pd.read_csv('data/final_data/rnaseq_data.csv', index_col=0)

cnv_df_cat = cnv_df if opt.categorise_cnv else None
    
common_id = list(set(cnv_df.index) & set(rnaseq_df.index) & set(mut_status_df.index) & set(img_pat_list))
cnv_df = cnv_df.loc[common_id]
cnv_df_cat = cnv_df_cat.loc[common_id] if opt.categorise_cnv else None
mut_status_df = mut_status_df.loc[common_id]
rnaseq_df = rnaseq_df.loc[common_id]
# later imaging data should be filtered with common id ja

print("Number of common subjects: ", len(common_id))



################# Feature Selection #################
print("Feature selection...")
### CNV data
# normalisation
scaler = MinMaxScaler(feature_range=(0, 1))

if not opt.exclude_genomics==1:
    if opt.categorise_cnv:
        cnv_df_normalised = pd.DataFrame(scaler.fit_transform(cnv_df_cat), columns=cnv_df_cat.columns, index=cnv_df_cat.index)
        # for each gene, count the occurrence of -2 an +2
        cnv_frequency_df = pd.DataFrame()
        cnv_frequency_df['Deep deletion'] = cnv_df_cat.apply(lambda x: x.tolist().count(-2))
        cnv_frequency_df['Shallow deletion'] = cnv_df_cat.apply(lambda x: x.tolist().count(-1))
        cnv_frequency_df['Diploid'] = cnv_df_cat.apply(lambda x: x.tolist().count(0))
        cnv_frequency_df['Gain'] = cnv_df_cat.apply(lambda x: x.tolist().count(1))
        cnv_frequency_df['Amplification'] = cnv_df_cat.apply(lambda x: x.tolist().count(2))

        cnv_frequency_df = cnv_frequency_df / cnv_df_cat.shape[0]
        print(cnv_df_cat.head(5))
    else:
        cnv_df_normalised = pd.DataFrame(scaler.fit_transform(cnv_df), columns=cnv_df.columns, index=cnv_df.index)
        cnv_frequency_df = pd.DataFrame()
        cnv_frequency_df['Deep deletion'] = cnv_df.apply(lambda x: x.tolist().count(0))
        cnv_frequency_df['Shallow deletion'] = cnv_df.apply(lambda x:x.tolist().count(1))
        cnv_frequency_df['Diploid'] = cnv_df.apply(lambda x: x.tolist().count(2))
        cnv_frequency_df['Gain'] = cnv_df.apply(lambda x: sum(1 for i in x.tolist() if i > 2 and i <= 9))
        cnv_frequency_df['Amplification'] = cnv_df.apply(lambda x: sum(1 for i in x.tolist() if i >= 10))
        cnv_frequency_df = cnv_frequency_df / cnv_df.shape[0]

    # pick the gene where deep deletion or amplification is higher than the cut off threshold
    threshold = 0.03
    cnv_frequency_selected_df = cnv_frequency_df[(cnv_frequency_df['Deep deletion'] > threshold) | (cnv_frequency_df['Amplification'] > threshold)]
    cnv_final_df = cnv_frequency_selected_df
    print("Number of genes selected: ", cnv_final_df.shape[0])


    threshold = [ x/200 for x in range(0, 11)]
    num_genes = []
    for i, thres in enumerate(threshold):
        cnv_frequency_selected_df = cnv_frequency_df[(cnv_frequency_df['Deep deletion'] > thres) | (cnv_frequency_df['Amplification'] > thres)]
        cnv_final2_df = cnv_frequency_selected_df
        print(f"Threshold: {threshold[i]}, Number of genes: {cnv_final2_df.shape[0]}")


    selected_genes = cnv_final_df.index
    # print(selected_genes)
    intersect = set(selected_genes).intersection(cnv_final_df.index)
    # print(cnv_df_normalised.head(5))
    cnv_df = cnv_df_normalised[selected_genes]
    cnv_df.columns = [col + "_cnv" for col in cnv_df.columns]



### RNA-seq data
if opt.include_rnaseq or opt.exclude_genomics==1:
    # normalisation
    scaler = MinMaxScaler()
    rnaseq_df_tpm_normalised = pd.DataFrame(scaler.fit_transform(rnaseq_df), columns=rnaseq_df.columns, index=rnaseq_df.index)

    # feature selection with different threshold values
    selector = VarianceThreshold(0.03)
    selector.fit(rnaseq_df_tpm_normalised)
    rnaseq_selected_df = rnaseq_df_tpm_normalised.loc[:, selector.get_support()]
    rnaseq_selected_df.columns = [col + "_rnaseq" for col in rnaseq_selected_df.columns]
    print("Number of genes selected: ", rnaseq_selected_df.shape[1])

if opt.exclude_genomics!=1:
    ### Mutation status data
    mut_status_df.columns = [col + "_mut" for col in mut_status_df.columns]



if opt.exclude_genomics!=1:
    if opt.include_rnaseq:
        merged_df = pd.concat([cnv_df, rnaseq_selected_df, mut_status_df], axis=1)
    else:
        merged_df = pd.concat([cnv_df, mut_status_df], axis=1)

else:
    merged_df = rnaseq_selected_df

# read csv file with pandas
hpv_df = pd.read_excel('hpvexp.xlsx', sheet_name="Table S1M")
hnsc_df = hpv_df.loc[hpv_df['Site'] == 'HNSC']
hpv_positive = list(hnsc_df.loc[hnsc_df['HPV_status']=="positive"]['Patient Barcodes'])
merged_df['hpv_label'] = merged_df.index.isin(hpv_positive).astype(int)


# hpv_df = pd.read_csv('hnscHpvExp.csv')
# # hnsc_df = hpv_df.loc[hpv_df['Site'] == 'HNSC']
# # hpv_positive = list(hnsc_df.loc[hnsc_df['HPV_status']=="positive"]['Patient Barcodes'])
# merged_df['hpv_label'] = merged_df.index.isin(hpv_df['TCGA']).astype(int)

print(merged_df['hpv_label'].value_counts())

with open('hpv.txt', 'w') as f:
    for id, label in  zip(list(merged_df.index), list(merged_df['hpv_label'])):
        f.write(f"{id, label}\n")

print(merged_df.shape)
if opt.exclude_genomics:
    merged_df.to_csv('data/genomics_data/genomics_data_{}.csv'.format(opt.exclude_genomics))
else:
    merged_df.to_csv('data/genomics_data/genomics_data_{}_{}.csv'.format(opt.categorise_cnv, opt.include_rnaseq))



# set the first column as the index
# merged_df.set_index(merged_df.columns[0], inplace=True)
print('Number of samples', merged_df.shape)


def generate_kfold_splits(df, k=5, random_state=42):
    skf = StratifiedKFold(n_splits=k, random_state=random_state, shuffle=True)

    kfold_df = pd.DataFrame(index=df.index, columns=[str(i + 1) for i in range(k)])

    for fold, (train_index, test_index) in enumerate(skf.split(df.index, df['hpv_label'])):
        train = [df.index[i] for i in train_index]
        test = [df.index[i] for i in test_index]

        kfold_df.loc[train, str(fold + 1)] = 'Train'   
        kfold_df.loc[test, str(fold + 1)] = 'Test'  

# kfold_df.to_csv('kfold_split_info.csv')

    return kfold_df 


kfold_df = generate_kfold_splits(merged_df)


if opt.exclude_genomics:
    kfold_df.to_csv('data/folds/split_df_{}.csv'.format(opt.exclude_genomics))
else:
    kfold_df.to_csv('data/folds/split_df_{}_{}.csv'.format(opt.categorise_cnv, opt.include_rnaseq))
#####################################################
