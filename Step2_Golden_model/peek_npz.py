import numpy as np

with np.load('/home/tirtaajin/TA_FPGA/Step2_Golden_model/int8_export/int8_params.npz') as data:
    print({k: data[k].shape for k in data.files})
