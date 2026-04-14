from ALG.Optimizer_tilde import *
from ALG.Models import *
from ALG.Utils import *
from ALG.dataclass import *
torch.manual_seed(123)
torch.set_default_dtype(torch.float64)

# try:
#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     torch.cuda.get_device_name(0)
# except AssertionError:
device = 'cpu'

# Load the data
# gisette: https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/gisette_scale.bz2
# sido0: https://www.causality.inf.ethz.ch/data/sido0_matlab.zip, please use the *_train.mat
# a9a: https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a, please save it as txt
# FMINST,MNIST,CIFAR10 will be downloaded by itself.
data_name = 'gisette' # gisette, sido0, a9a, MNIST, F-MNIST, CIFAR10,
train_set = loaddata(data_name,device)
#data normalization
if data_name == 'gisette':
    train_set.data = (train_set.data - torch.min(train_set.data,dim=1,keepdim=True)[0])/(torch.max(train_set.data,dim=1,keepdim=True)[0] - torch.min(train_set.data,dim=1,keepdim=True)[0])
elif data_name == 'sido0':
    train_set.data = (train_set.data - torch.min(train_set.data,dim=1,keepdim=True)[0])/(torch.max(train_set.data,dim=1,keepdim=True)[0] - torch.min(train_set.data,dim=1,keepdim=True)[0])
    #train_set.data = train_set.data/torch.norm(train_set.data)
    
print(f'data:{data_name},number_of_data:{train_set.data.shape[0]},dim_features:{train_set.data.shape[1]}')

# set the model
# Q: anydata works since it wont use it
# DRO: for gisette, sido0,a9a or any binary classification task.
# FairCNN: for FMINST,MNIST,CIFAR10 or any image m-classification task. 
b = 10
for stdx,stdy in[(1,1)]:
    for kappa,mu_y in [(5,1),(10,1),(50,1)]:
        model_type = 'Q'  # Q: projection_y=False,DRO,FairCNN: projection_y=True
        sim_time = 10
        max_iter = 40000
        freq = 5000  # print result by freq
        my_optimizer = ALG(train_set=train_set, data_name=data_name, mu_y=mu_y, kappa=kappa,
                           sim_time=sim_time, max_iter=max_iter,
                           freq=freq, is_show_result=True, is_save_data=True,
                           projection_y=False, projection_x=False,
                           # Q: projection_y=False; DRO,FairCNN: projection_y=True
                           maxsolver_step=1 / 10 / mu_y, maxsolver_tol=1e-4, maxsolver_b=40000,
                           # this is the setting for find y*(x)
                           b=b, isSameInitial=True,
                           inject_noise_x=stdx,inject_noise_y=stdy,
                           device=device, model_type=model_type)
        print(f'L_true:{my_optimizer.start_model.L}, mu:{mu_y}, kappa: {kappa}')
        gamma1 = 0.8
        result = my_optimizer.line_search(N=5,T=3,gamma=gamma1)
        result = my_optimizer.line_search(N=2,T=3,gamma=gamma1)
        result = my_optimizer.line_search(N=1,T=3,gamma=gamma1)