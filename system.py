import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve

def Symmetric_solve(a,b):
    c, lower = cho_factor(a)
    result = cho_solve((c, lower), b)
    return result


def Symmetric_inv(a):
    c, lower = cho_factor(a)
    result = cho_solve((c, lower), np.eye(a.shape[0]))
    return (result+result.T)/2

# State Space System
class system:
    def __init__(self,**arg):
        # parameters
        self.A = arg['A']
        self.B = arg['B']
        self.C = arg['C']
        self.D = arg['D']
        self.Q = arg['Q']
        self.R = arg['R']
        self.P0 = arg['P0']
        self.mu0 = arg['mu0']
        self.m_x = self.A.shape[0]
        self.m_u = self.B.shape[1]
        self.m_y = self.C.shape[0]
        self.v_gen = stats.multivariate_normal(np.zeros([self.m_x]),self.Q , allow_singular = True)
        self.e_gen = stats.multivariate_normal(np.zeros([self.m_y]),self.R , allow_singular = True)
        self.init = stats.multivariate_normal(self.mu0[:,0],self.P0 , allow_singular = True)
        self.x = np.c_[self.init.rvs()]
    def generate(self,u):
        num = u.shape[1]
        x = np.zeros([ self.m_x,num ])
        y = np.zeros([ self.m_y,num ])
        for t in range(num):
            x[: , t:t+1] = self.x
            y[: , t:t+1] = self.C @ self.x + self.D @ u[:,t:t+1] + np.c_[self.e_gen.rvs()]
            self.x = self.A @ self.x + self.B @ u[:,t:t+1] + np.c_[self.v_gen.rvs()]
        return {'u':u,'y':y}, x
    def reset(self):
        self.x = np.c_[self.init.rvs()]


        


#-------------------Filer---------------------------#
#----Kalman Filter
def KF(data = None,system = None):
    u = data['u']
    y = data['y']
    num = u.shape[1]

    A = system.A
    B = system.B
    C = system.C
    D = system.D
    Q = system.Q
    R = system.R

    x_hat = np.zeros([system.m_x,num])
    x_pri = system.mu0
    Sigma_pri = system.P0
    I = np.eye(system.m_x)
    for i in range(num):
        K = Symmetric_solve( C @ Sigma_pri @ C.T + R , C @ Sigma_pri ).T
        L = ( I - K @ C )
        Sigma_pos = L @ Sigma_pri @ L.T + K @ R @ K.T
        
        x_pos = x_pri + K @ ( y[:,i:i+1] - C@x_pri - D@u[:,i:i+1] )
        x_pri = A@x_pos + B @ u[:,i:i+1]
        Sigma_pri = A @ Sigma_pos @ A.T + Q
        x_hat[:,i:i+1] = x_pos
    return x_hat



# RTS-Smoother
def RTS(data = None, system = None):
    u = data['u']
    y = data['y']
    num = u.shape[1]
    A = system.A
    B = system.B
    C = system.C
    D = system.D
    Q = system.Q
    R = system.R
    x_pri = np.zeros([system.m_x,num+1])*np.nan
    x_pri[:,0:1] = system.mu0
    Sigma_pri = np.zeros([system.m_x,system.m_x,num+1])*np.nan #Sigma_pri[:,:,t] : Sigma_{t|t-1}
    Sigma_pri[:,:,0] = system.P0 
    I = np.eye(system.m_x)
    x_pos = np.zeros([system.m_x,num])*np.nan
    Sigma_pos = np.zeros([system.m_x,system.m_x,num])*np.nan
    for i in range(num):
        K = Symmetric_solve( C @ Sigma_pri[:,:,i] @ C.T + R , C @ Sigma_pri[:,:,i] ).T
        Sigma_pos[:,:,i] = ( I - K @ C ) @ Sigma_pri[:,:,i]
        x_pos[:,i:i+1] = x_pri[:,i:i+1] + K @ ( y[:,i:i+1] - C@x_pri[:,i:i+1] - D@u[:,i:i+1] )
        x_pri[:,i+1:i+2] = A @ x_pos[:,i:i+1] + B @ u[:,i:i+1]
        Sigma_pri[:,:,i+1] = A @ Sigma_pos[:,:,i] @ A.T + Q
    x_hat = np.zeros([system.m_x,num])*np.nan
    x_hat[:,num-1:num] = x_pos[:,num-1:num]
    for i in range(1,num):
        j = num - i
        H =Symmetric_solve(Sigma_pri[:,:,j], A @ Sigma_pos[:,:,j-1]).T
        x_hat[:,j-1:j] = x_pos[:,j-1:j] + H @ (x_hat[:,j:j+1]-x_pri[:,j:j+1])
    return x_hat









    

def RTS_EM(data=None, x_dim=None, terms=1000):
    batch = len(data)
    sum_num = 0
    for i in range(batch):
        sum_num += data[i]['u'].shape[1]
    y_dim = data[0]['y'].shape[0]
    u_dim = data[0]['u'].shape[0]
    I = np.eye(x_dim)
    # [A B]: x_dim, x_dim+u_dim
    num_row = x_dim
    num_col = x_dim + u_dim
    Q = np.c_[stats.invwishart.rvs(df=num_row + 2, scale=0.01 * np.eye(num_row))]
    AB = stats.matrix_normal.rvs(mean=np.zeros([num_row, num_col]), rowcov=Q, colcov=np.eye(num_col))
    A = AB[:, 0:x_dim]
    B = AB[:, x_dim::]
    # [C D]: y_dim, x_dim+u_dim
    num_row = y_dim
    num_col = x_dim + u_dim
    R = np.c_[stats.invwishart.rvs(df=num_row + 2, scale=0.01 * np.eye(num_row))]
    CD = stats.matrix_normal.rvs(mean=np.zeros([num_row, num_col]), rowcov=R, colcov=np.eye(num_col))
    C = CD[:, 0:x_dim]
    D = CD[:, x_dim::]
    # mu0: x_dim, 1
    P0 = np.c_[stats.invwishart.rvs(df=x_dim + 2, scale=0.01 * np.eye(x_dim))]
    mu0 = stats.matrix_normal.rvs(mean=np.zeros([x_dim, 1]), rowcov=P0, colcov=np.eye(1))
    for term in range(terms):
        print(term)
        # E step
        M = np.zeros([x_dim + u_dim, x_dim + u_dim])
        N = np.zeros([x_dim, x_dim + u_dim])
        L = np.zeros([x_dim + u_dim, x_dim + u_dim])
        O = np.zeros([x_dim, x_dim])
        S = np.zeros([y_dim, x_dim + u_dim])
        F = np.zeros([y_dim, y_dim])
        Y = np.zeros([x_dim, x_dim])
        Z = np.zeros([x_dim, 1])
        for k in range(batch):
            y = data[k]['y']
            u = data[k]['u']
            num = u.shape[1]
            x_pri = np.zeros([x_dim, num + 1]) * np.nan
            x_pri[:, 0:1] = mu0
            Sigma_pri = np.zeros([x_dim, x_dim, num + 1]) * np.nan
            Sigma_pri[:, :, 0] = P0
            x_pos = np.zeros([x_dim, num]) * np.nan
            Sigma_pos = np.zeros([x_dim, x_dim, num]) * np.nan
            Sigma_pos_n = np.zeros([x_dim, x_dim, num]) * np.nan
            H = np.zeros([x_dim, x_dim, num]) * np.nan
            for i in range(num):
                K = Symmetric_solve(C @ Sigma_pri[:, :, i] @ C.T + R, C @ Sigma_pri[:, :, i]).T
                MM = ( I - K @ C )
                Sigma_pos[:, :, i] = MM @ Sigma_pri[:, :, i] @ MM.T + K @ R @ K.T
                x_pos[:, i:i + 1] = x_pri[:, i:i + 1] + K @ (y[:, i:i + 1] - C @ x_pri[:, i:i + 1] - D @ u[:, i:i + 1])
                x_pri[:, i + 1:i + 2] = A @ x_pos[:, i:i + 1] + B @ u[:, i:i + 1]
                Sigma_pri[:, :, i + 1] = A @ Sigma_pos[:, :, i] @ A.T + Q
            x_hat = np.zeros([x_dim, num]) * np.nan
            x_hat[:, num - 1:num] = x_pos[:, num - 1:num]
            Sigma_pos_n[:, :, num - 1] = Sigma_pos[:, :, num - 1]
            H[:, :, num - 1] = Symmetric_solve(Sigma_pri[:, :, num], A @ Sigma_pos[:, :, num - 1]).T
            for i in range(1, num):
                j = num - i
                H[:, :, j - 1] = Symmetric_solve(Sigma_pri[:, :, j], A @ Sigma_pos[:, :, j - 1]).T
                x_hat[:, j - 1:j] = x_pos[:, j - 1:j] + H[:, :, j - 1] @ (x_hat[:, j:j + 1] - x_pri[:, j:j + 1])
                Sigma_pos_n[:, :, j - 1] = Sigma_pos[:, :, j - 1] + H[:, :, j - 1] @ (
                            Sigma_pos_n[:, :, j] - Sigma_pri[:, :, j]) @ H[:, :, j - 1].T
            M[0:x_dim, 0:x_dim] += np.sum(Sigma_pos_n[:,:,0:-1],2) + x_hat[:, 0:-1] @ x_hat[:, 0:-1].T#np.sum(x_hat[:,np.newaxis, 0:-1] * x_hat[np.newaxis, :, 0:-1],2)
            M[0:x_dim, x_dim::] += x_hat[:,0:-1] @ u[:,0:-1].T#np.sum(x_hat[:, np.newaxis,0:-1] * u[np.newaxis,:,0:-1],2)
            M[x_dim::, x_dim::] += u[:, 0:-1] @ u[:, 0:-1].T
            N[:, 0:x_dim] += np.einsum('ijk,ljk->il', Sigma_pos_n[:,:,1::], H[:,:,0:-1]) + x_hat[:, 1::]@x_hat[:, 0:-1].T  
            N[:, x_dim::] += x_hat[:, 1::] @ u[:, 0:-1].T
            O += np.sum(Sigma_pos_n[:, :, 1::], 2) + x_hat[:, 1::] @ x_hat[:, 1::].T
            L[0:x_dim, 0:x_dim] += np.sum(Sigma_pos_n, 2) + x_hat @ x_hat.T
            L[0:x_dim, x_dim::] += x_hat @ u.T
            L[x_dim::, x_dim::] += u @ u.T
            S += np.c_[y @ x_hat.T, y @ u.T]
            F += y @ y.T
            Y += Sigma_pos_n[:,:,0] + x_hat[:,0:1] @ x_hat[:,0:1].T
            Z += x_hat[:,0:1]
        M[x_dim::, 0:x_dim] = M[0:x_dim, x_dim::].T
        L[x_dim::, 0:x_dim] = L[0:x_dim, x_dim::].T
        # M step
        mu0 = Z/batch
        P0 = Y/batch - mu0 @ mu0.T
        AB = Symmetric_solve(M, N.T).T
        A = AB[:, 0:x_dim]
        B = AB[:, x_dim::]
        Q = (O - AB @ N.T) / (sum_num - batch)  #
        CD = Symmetric_solve(L, S.T).T
        C = CD[:, 0:x_dim]
        D = CD[:, x_dim::]
        R = (F - CD @ S.T) / sum_num  #
        
        Q = (Q+Q.T)/2
        R = (R+R.T)/2
        P0 = (P0+P0.T)/2
    return {"Q": Q, "R": R, "A": A, "B": B, "C": C, "D": D, "mu0": mu0, "P0": P0}





if __name__ == "__main__":
    from scipy.stats import norm
    A = np.array([[0, 0, 0], [0, 0, 1], [0.1277, -0.9048, -1.7915]]).T
    B = np.array([[0.1277, -0.9048, -1.7916],[0.0, -1.0, -0.1]]).T
    C = np.array([[0.0,0.0], [0.0,0.1], [1.0,0.0]]).T
    D = np.eye(2)
    Q = np.eye(3) * 0.01
    R = np.eye(2) * 0.01
    P0 = np.eye(3) * 1e8
    mu0 = np.zeros([3, 1])

    P = P0

    n0 = 50
    parameter = {
    "Q": Q,
    "R": R,
    "A": A,
    "B": B,
    "C": C, # 
    "D": D,
    "mu0": mu0,
    "P0": P0,
        }
    model = system(**parameter)

    # data for system identification
    data_train = []
    for i in range(5):
        u = norm.rvs(size=[2, n0])
        data_train += [ model.generate(u)[0] ]
        model.reset()

    # system identification
    parameter_estimation = RTS_EM(data = data_train , x_dim = 3)
    model_est = system( **parameter_estimation )

    # testing
    u = norm.rvs(size=[2, 200])
    data_test,_ = model.generate(u)

    x_predict = KF(data = {"u":data_test["u"][:,0:100],"y":data_test["y"][:,0:100]},system = model_est)
    model_est.x = x_predict[:,-1::]
    data_est,_ = model_est.generate(data_test["u"][:,99::])

    from matplotlib import pyplot as plt
    
    plt.plot(data_test["y"][0,99::])
    plt.plot(data_est["y"][0,:])
    plt.show()

    plt.plot(data_test["y"][1,99::])
    plt.plot(data_est["y"][1,:])
    plt.show()

    
    

    


        

        

    
        

