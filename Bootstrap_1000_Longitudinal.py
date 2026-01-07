from scipy.io import loadmat
import scipy.io as scio
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Delta C
# import setting
bootstrap_num = 1000
list_path = r'...\Second_Project_Result_fix_241126\Longitude\New_training_data_241126\bootstrap_list.mat'
list_data = loadmat(list_path)
list_data = list_data['bootstrap_list']
list_data = np.array(list_data)
# import data
y_path = r'...\Second_Project_Result_fix_241126\Longitude\New_training_data_241126\Beh15_MH9\output_Delta_C.mat'
y_data = loadmat(y_path)
y_data = y_data['output_Delta_C']
y_data_all = np.array(y_data)
X_path = r'...\Second_Project_Result_fix_241126\Longitude\New_training_data_241126\Beh15_MH9\input_Delta_C_pca.mat'
X_data = loadmat(X_path)
X_data = X_data['input_Delta_C_pca']
X_data_all = np.array(X_data)
All_para = []
All_r2 = []
All_b = []
# bootstrap
for i in range(bootstrap_num):
    first_index = list_data[:, i]
    X_data = X_data_all[first_index, :]
    indices = np.random.choice(range(len(X_data)), size=len(X_data), replace=True)
    X_data = X_data[indices, :]
    y_bootstrap = y_data_all[first_index, :]
    y_bootstrap = y_bootstrap[indices, :]
    y_data = y_bootstrap
    # start
    model = LinearRegression()
    model.fit(X_data, y_data)
    # parameter
    coefficients = model.coef_
    All_para.append(coefficients)
    intercept = model.intercept_
    All_b.append(intercept)
    # r2
    y_pred = model.predict(X_data)
    r2 = r2_score(y_data, y_pred)
    All_r2.append(r2)
# save
All_para = np.array(All_para)
save_path = r'...\Second_Project_Result_fix_241126\Longitude\New_training_data_241126\Beh15_MH9\All_para.mat'
scio.savemat(save_path, {'All_para': All_para})
All_b = np.array(All_b)
save_path = r'...\Second_Project_Result_fix_241126\Longitude\New_training_data_241126\Beh15_MH9\All_b.mat'
scio.savemat(save_path, {'All_b': All_b})
All_r2 = np.array(All_r2)
save_path = r'...\Second_Project_Result_fix_241126\Longitude\New_training_data_241126\Beh15_MH9\All_r2.mat'
scio.savemat(save_path, {'All_r2': All_r2})
