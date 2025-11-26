import numpy as np
import matplotlib.pyplot as plt

data_x=np.array([235,216,148,35,85,204,49,25,173,191,134,99,117,112,162,272,159,159,59,198])
print(data_x)
data_y=np.array([591,539,413,310,308,519,325,332,498,498,392,334,385,386,425,659,400,427,319,522])
print(data_y)
#定义预测函数
def f(x,theta):
    return np.dot(x,theta)
def standardize(x):
    return (x-np.mean(x))/np.std(x)
#X转矩阵
def to_matrix(x):
    return np.vstack([np.ones(x.shape[0]),x,x**2]).T
#目标函数
def E(x,y,theta):
    return 0.5*np.sum((f(x,theta)-data_y)**2)
#回归函数
def regression(x,y,theta):
    #inti
    count=0
    diff=1
    new_x=to_matrix(standardize(x))
    error=E(new_x,y,theta)
    ETA=1e-3
    while diff>1e-2:
        theta=theta-ETA*np.dot(f(new_x,theta)-y,new_x)
        #计算新的error
        new_error=E(new_x,y,theta)
        diff=error-new_error
        error=new_error
        count +=1
        print('第{}次，theta={},差值={:.4f}'.format(count,theta,diff))
    return theta
if __name__=='__main__':
    theta=np.random.rand(3)
    x=to_matrix(standardize(data_x))
    new_theta=regression(data_x,data_y,theta)
    x=standardize(data_x)

    #可视化
    plt.scatter(data_x,data_y,c='cyan')
    xx=np.arange(0,3,0.1)
    plt.plot(xx,f(to_matrix(xx),new_theta),c='red')
    plt.show()