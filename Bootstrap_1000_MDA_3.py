from scipy.io import loadmat
import scipy.io as scio
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import time

# import setting
feature_num = 1224
bootstrap_num = 1000
list_path = '.../Second_Project_Result/Second_step/Experiment_base_35/XM_to_Y/bootstrap_list.mat'
list_data = loadmat(list_path)
list_data = list_data['bootstrap_list']
list_data = np.array(list_data)
# import cognition
y_path = '.../Second_Project_Result/Second_step/Experiment_base_35/XM_to_Y/output_Y.mat'
y_data = loadmat(y_path)
y_data = y_data['output_Y']
y_data_all = np.array(y_data)

start_time = time.time()
X_path = '.../Second_Project_Result/Second_step/Experiment_base_35/XM_to_Y/input_XM.mat'
X_data = loadmat(X_path)
X_data = X_data['input_XM']
X_data_all = np.array(X_data)
for cog_id in range(6):
    X_data_input = X_data_all[:, np.concatenate([np.arange(0, feature_num), [feature_num + cog_id]])]
    for beh_ind in range(11):
        All_para = []
        All_r2 = []
        # bootstrap
        for i in range(bootstrap_num):
            first_index = list_data[:, i]
            X_data = X_data_input[first_index, :]
            indices = np.random.choice(range(len(X_data)), size=len(X_data), replace=True)
            X_data = X_data[indices, :]
            y_bootstrap = y_data_all[first_index, :]
            y_bootstrap = y_bootstrap[indices, :]
            y_data = y_bootstrap[:, beh_ind]
            # start
            model = LinearRegression()
            model.fit(X_data, y_data)
            # parameter
            coefficients = model.coef_
            All_para.append(coefficients)
            # r2
            y_pred = model.predict(X_data)
            r2 = r2_score(y_data, y_pred)
            All_r2.append(r2)
        # save
        All_para = np.array(All_para)
        save_path = '.../Second_Project_Result/Second_step/Experiment_base_35/XM_to_Y/Results/Behavior%s/All_para_%s.mat' % ((cog_id+1), (beh_ind+1))
        scio.savemat(save_path, {'All_para': All_para})
        All_r2 = np.array(All_r2)
        save_path = '.../Second_Project_Result/Second_step/Experiment_base_35/XM_to_Y/Results/Behavior%s/All_r2_%s.mat' % ((cog_id+1), (beh_ind+1))
        scio.savemat(save_path, {'All_r2': All_r2})
end_time = time.time()
elapsed_time = end_time - start_time
print(elapsed_time)

