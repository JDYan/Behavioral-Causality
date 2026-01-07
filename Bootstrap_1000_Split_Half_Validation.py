from scipy.io import loadmat
import scipy.io as scio
import numpy as np
from scipy.stats import zscore
from sklearn.linear_model import LinearRegression

# import setting
bootstrap_num = 1000
list_path = '.../Second_Project_Result/Split_Half_Validation/bootstrap_list.mat'
list_data = loadmat(list_path)
list_data = list_data['bootstrap_list']
list_data = np.array(list_data)
# import data
y_path = '.../Second_Project_Result/Split_Half_Validation/Beh12_MH8/output_Delta_C.mat'
y_data = loadmat(y_path)
y_data = y_data['output_Delta_C']
y_data_all = np.array(y_data)
X_path = '.../Second_Project_Result/Split_Half_Validation/Beh12_MH8/input_Delta_C_pca.mat'
X_data = loadmat(X_path)
X_data = X_data['input_Delta_C_pca']
X_data_all = np.array(X_data)

for v_num in range(100):
    # obtain two list_data
    b_indices = np.random.permutation(list_data.shape[0])
    # Split the indices into two halves
    indices_1 = b_indices[:664]
    indices_2 = b_indices[664:]
    # Use the indices to split the data into two 664 * 1000 matrices
    list_data1 = list_data[indices_1, :]
    list_data2 = list_data[indices_2, :]

    # bootstrap 1
    All_para = []
    for i in range(bootstrap_num):
        first_index = list_data1[:, i]
        X_data = X_data_all[first_index, :]
        indices = np.random.choice(range(len(X_data)), size=len(X_data), replace=True)
        X_data = X_data[indices, :]
        y_bootstrap = y_data_all[first_index, :]
        y_bootstrap = y_bootstrap[indices, :]
        y_data = y_bootstrap
        X_data = zscore(X_data, axis=0)
        y_data = zscore(y_data, axis=0)
        # start
        model = LinearRegression()
        model.fit(X_data, y_data)
        # parameter
        coefficients = model.coef_
        All_para.append(coefficients)
    # save
    All_para = np.array(All_para)
    save_path = '.../Second_Project_Result/Split_Half_Validation/Beh12_MH8/All_para_%s_1.mat' % (v_num+1)
    scio.savemat(save_path, {'All_para': All_para})

    # bootstrap 2
    All_para = []
    for i in range(bootstrap_num):
        first_index = list_data2[:, i]
        X_data = X_data_all[first_index, :]
        indices = np.random.choice(range(len(X_data)), size=len(X_data), replace=True)
        X_data = X_data[indices, :]
        y_bootstrap = y_data_all[first_index, :]
        y_bootstrap = y_bootstrap[indices, :]
        y_data = y_bootstrap
        X_data = zscore(X_data, axis=0)
        y_data = zscore(y_data, axis=0)
        # start
        model = LinearRegression()
        model.fit(X_data, y_data)
        # parameter
        coefficients = model.coef_
        All_para.append(coefficients)
    # save
    All_para = np.array(All_para)
    save_path = '.../Second_Project_Result/Split_Half_Validation/Beh12_MH8/All_para_%s_2.mat' % (v_num+1)
    scio.savemat(save_path, {'All_para': All_para})
