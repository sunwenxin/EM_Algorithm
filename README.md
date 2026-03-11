[TOC]

## 状态空间方程的似然函数

已知状态空间方程如下：
$$
\begin{aligned}
&x_{t+1}=Ax_t+Bu_t+v_t,\\
&y_t = Cx_t+Du_t+e_t,\\
&\text{Cov}\left(v_t\right)=Q,~~\text{Cov}\left(e_t\right)=R,~~x_0\sim\mathcal N\left(\mu_0,P_0\right).
\end{aligned}
$$
其中，$\theta\triangleq\left\{A,B,C,D,P_0,Q,R,\mu_0\right\}$是系统参数，$v_t$和$e_t$都是白噪声，且$v_t$、$e_t$、$x_0$三者相互独立。本文采用迭代方式估计系统参数，并用$\theta^i$表示系统参数的一个估计结果，上标$i$表示迭代次数。此外，将概率测度$p\left(\cdot|\cdot,\theta\right)$简写为$p\left(\cdot|\cdot\right)$或$p\left(\cdot\right)$。由于只有$y_{0:n}$和$u_{0:n}$是可获得的，因此似然函数如下
$$
p\left(y_{0:n}|u_{0:n}\right)=\int p\left(y_{0:n},x_{0:n}|u_{0:n}\right)\text{d}x_{0:n}.
$$
本文中简写为：
$$
\label{eq:likeli-hood}
p\left(y_{0:n}\right)=\int p\left(y_{0:n},x_{0:n}\right)\text{d}x_{0:n}.
$$
极大似然估计无法保证参数无偏，但能够使模型与实际系统有相似的输入输出表现，
$$
p(y_{0:n}|u_{0:n},\theta)\approx p(y_{0:n}|u_{0:n},\theta^i).
$$
详细说明见（目前还没写，日后会给出）。需要说明，状态空间模型本身就是有多种表达方式（比如某个能控的系统就能转换成能控标准型），因此在状态空间方程表示中最优估计并不一定是无偏估计。似然函数$\eqref{eq:likeli-hood}$难以直接求得，但我们能进一步研究$p\left(y_{0:n},x_{0:n}\right)$的特性。根据链式法则可以得到，
$$
\begin{aligned}
p\left(y_{0:n},x_{0:n}\right)&=p\left(y_{0:n}|x_{0:n}\right)p\left(x_{0:n}\right)\\&=p\left(x_{0}\right)\prod_{t=0}^n p\left(y_{t}|x_{t}\right)\prod_{t=0}^{n-1}p\left(x_{t+1}|x_{t}\right).
\end{aligned}
$$
已知高斯分布的对数似然函数的形式如下：
$$
\ln \mathcal N\left(z;\mu_{\boldsymbol z},C_{z}\right)=-\frac{1}{2}\ln\det\left(C_{z}\right)-\frac{1}{2}\left\|z-\mu_{z}\right\|^2_{C^{-1}_\boldsymbol z}-\frac{m_z}{2}\ln\left(2\pi\right)
$$
由此可以得到：
$$
\begin{aligned}\ln p\left(y_{0:n},x_{0:n}\right)&=\ln p\left(x_{0}\right)+\sum_{t=0}^{n}\ln p\left(y_{t}|x_{t}\right)+\sum_{t=0}^{n-1}\ln p\left(x_{t+1}|x_{t}\right)\\&=-\frac{1}{2}\mathcal A-\frac{1}{2}\sum_{t=0}^{n} \mathcal B_t-\frac{1}{2}\sum_{t=0}^{n-1} \mathcal C_t+\Delta,
\end{aligned}
$$
其中，$\mathcal A$ 、$\mathcal B_t$、$\mathcal C_t$和$\Delta$的定义如下：
$$
\label{eq:ABC_def}
\begin{array}{ll}
\mathcal A\triangleq \ln\det\left(P_0\right)+\left\| x_0-\mu_0\right\|^2_{P^{-1}_0}&\text{仅与$P_0$和$\mu_0$相关},\\
\mathcal B_t\triangleq \ln\det\left(R\right)+\left\| y_t-Cx_t-Du_t\right\|^2_{R^{-1}}&\text{仅与$C$、$D$和$R$相关},\\
\mathcal C_t\triangleq \ln\det\left(Q\right)+\left\| x_{t+1}-Ax_t-Bu_t\right\|^2_{Q^{-1}}&\text{仅与$A$、$B$和$Q$相关},\\
\Delta\triangleq-\frac{(n+1)(m_x+m_y)}{2}\ln(2\pi)&\text{常数项}. 
\end{array}
$$

## 状态空间方程的证据下界（Evidence Lower Bound, ELBO）

通常，我们基于极大化似然方法优化系统参数$\theta$。然而，直接极大化$\eqref{eq:likeli-hood}$是很困难的。Expectation-Maximization算法（EM算法）通过反复最小化ELBO实现参数的最优化。本章节重点讨论ELBO的推导和特性。对于任意概率测度函数$q\left(x_{0:n}\right)$，
$$
\label{eq:ELBO_deduction}
\begin{aligned}
\ln p\left(y_{0:n}\right)&=\ln p\left(y_{0:n},x_{0:n}\right)-\ln p\left(x_{0:n}|y_{0:n}\right)\\&=\ln \frac{p\left(y_{0:n},x_{0:n}\right)}{q\left(x_{0:n}\right)}-\ln \frac{p\left(x_{0:n}|y_{0:n}\right)}{q\left(x_{0:n}\right)}\\&=\underbrace{\int q\left(x_{0:n}\right)\ln \frac{p\left(y_{0:n},x_{0:n}\right)}{q\left(x_{0:n}\right)}\text{d}x_{0:n}}_{\text{Evidence Lower Bound (ELBO)}}+\underbrace{\int q\left(x_{0:n}\right)\ln \frac{q\left(x_{0:n}\right)}{p\left(x_{0:n}|y_{0:n}\right)}\text{d}x_{0:n}}_{\text{定义为}\mathbb{KL}(q\|p)},
\end{aligned}
$$
其中，$q$通常被称为提议分布（Proposal distribution）。EM算法中将$q(x_{0:n})$定义为$p(x_{0:n}|y_{0:n},\theta^i)$，这里暂且认为$q$是任意概率测度函数。上式可总结为
$$
\label{eq:ELBO_ded2}
\ln p\left(y_{0:n}\right)=\underbrace{\overbrace{\int q\left(x_{0:n}\right)\ln p\left(y_{0:n},x_{0:n}\right)\text{d}x_{0:n}}^{\text{定义为$\mathcal L_q(\theta)$}}+\mathbb H\left(q\right)}_{\text{Evidence Lower Bound (ELBO), 记作为}\mathcal E_q\left(\theta\right)}+\underbrace{\mathbb{KL}\left(q\|p\right)}_{\geq 0}.
$$

其中$\mathbb H(q)$表示在概率测度$q$下$x_{0:n}$的熵值；$\mathbb {KL}$表示KL散度。显然，
$$
\mathcal E_q\left(\theta\right)\leq p(y_{0:n}|\theta),
$$
因此该项被命名为证据下界，当且仅当$q(x_{0:n})=p(x_{0:n}|y_{0:n})$时$\mathcal E_q(\theta)=\ln p(y_{0:n}|\theta)$。

## 基于EM算法的参数辨识（单批次情形）

首先随机初始化一组参数$\theta^0$。使用高斯分布初始化$A$、$B$、$C$、$D$、$\mu_0$；采用 inverse Wishart分布初始化$P_0$、$Q$、$R$ （这样能确保这些矩阵正定对称）。随后，轮流执行E步和M步如下：

- Expectation步 （E步）：基于给定的参数$\theta^i$，定义提议分布$q^i$如下，
  $$
  q^i(x_{0:n})\triangleq p(x_{0:n}|y_{0:n},\theta^i),
  $$
  推导函数$\mathcal L_{q^i}(\theta)$如下（详细形式将在后文中给出）

$$
\label{eq:L_def}
\begin{aligned}
\mathcal L_{q^i}(\theta)&=\int q^i\left(x_{0:n}\right)\ln p\left(y_{0:n},x_{0:n}|\theta\right)\text{d}x_{0:n}\\&=-\frac{1}{2}\mathbb E_{q^i}\left(\mathcal A\right)-\frac{1}{2}\sum_{t=0}^{n} \mathbb E_{q^i}\left(\mathcal B_t\right)-\frac{1}{2}\sum_{t=0}^{n-1} \mathbb E_{q^i}\left(\mathcal C_t\right)+\Delta.
\end{aligned}
$$

- Maximization 步（M步）：通过极大化函数$\mathcal L_{q^i}(\theta)$，求解$\theta^{i+1}$, (在给定提议分布$q^i$时，极大化$\mathcal L_{q^i}(\theta)$等价于极大化$\mathcal E_{q^i}(\theta)$)

$$
\theta^{i+1}\leftarrow\arg\max_{\theta}\mathcal L_{q^i}(\theta).
$$

其中，$\mathbb E_{q^i}$表示随机变量（与$x_{0:n}$相关的变量）在概率测度$q^i$下的期望，定义如下
$$
\mathbb E_{q^i}(f(x_{0:n}))=\int q^i(x_{0:n})f(x_{0:n})\text{d}x_{0:n}.
$$
同理，定义$\mathbb D_{q^i}$和$\text{Cov}_{q^i}$如下：
$$
\begin{aligned}
&\mathbb D_{q^i}\left(f\right)=\mathbb E_{q^i}\left\{[f-\mathbb E_{q^i}\left(f\right)][f-\mathbb E_{q^i}\left(f\right)]^\top\right\},\\
&\text{Cov}_{q^i}\left(f,g\right)=\mathbb E_{q^i}\left\{[f-\mathbb E_{q^i}\left(f\right)][g-\mathbb E_{q^i}\left(g\right)]^\top\right\}, 
\end{aligned}
$$
其中$f$和$g$都表示某一于$x_{0:n}$相关的随机变量（例如：$f=x_t$），都是纵向量。在介绍具体步骤之前，首先探讨EM算法的有效性。

**结论1：**EM算法的每一步迭代都能提高对数似然函数，
$$
\label{eq:un}
\ln p(y_{0:n}|\theta^{i+1})\geq \ln p(y_{0:n}|\theta^{i}).
$$
当且仅当$\theta^{i+1}=\theta^i$时（也就是收敛时），$\eqref{eq:un}$才取等。

**证明：**同理于$\eqref{eq:ELBO_ded2}$, 
$$
\ln p(y_{0:n}|\theta^{i+1})=\underbrace{\int q^i\left(x_{0:n}\right)\ln p\left(y_{0:n},x_{0:n}|\theta^{i+1}\right)\text{d}x_{0:n}}_{\mathcal L_{q^i}\left(\theta^{i+1}\right)}+\mathbb H\left(q^i\right)+\underbrace{\int q^i\left(x_{0:n}\right)\ln \frac{q^i\left(x_{0:n}\right)}{p\left(x_{0:n}|y_{0:n},\theta^{i+1}\right)}\text{d}x_{0:n}}_{\geq 0}.
$$
由于$q^i(x_{0:n})=p(x_{0:n}|y_{0:n},\theta^i)$, 
$$
\ln p(y_{0:n}|\theta^{i})=\underbrace{\int q^i\left(x_{0:n}\right)\ln p\left(y_{0:n},x_{0:n}|\theta^{i}\right)\text{d}x_{0:n}}_{\mathcal L_{q^i}\left(\theta^{i}\right)}+\mathbb H\left(q^i\right)+\underbrace{\int q^i\left(x_{0:n}\right)\ln \frac{q^i\left(x_{0:n}\right)}{p\left(x_{0:n}|y_{0:n},\theta^{i}\right)}\text{d}x_{0:n}}_{= 0}.
$$
由于$\mathcal L_{q^i}\left(\theta^{i+1}\right)\geq \mathcal L_{q^i}\left(\theta^{i}\right)$，因此$\ln p(y_{0:n}|\theta^{i+1})\geq \ln p(y_{0:n}|\theta^{i})$（只有当$\theta^{i+1}=\theta^i$时才能取等，此时算法收敛）。说明EM算法的每一次迭代都能提高参数的对数似然值。

**结论2：**假定参数$\theta^i$是极大似然估计
$$
\theta^i=\arg\max_{\theta} p(y_{0:n}),
$$
那么$\theta^{i+1}=\theta^i$。（证明略）

### E步详解

根据$\eqref{eq:L_def}$可知，推导$\mathcal L_{q^i}(\theta)$等价于推导出$\mathbb E_{q^i}\left(\mathcal A\right)$、$\mathbb E_{q^i}\left(\mathcal B_t\right)$和$\mathbb E_{q^i}\left(\mathcal C_t\right)$。为了简化符号，定义

$$
\label{eq:hat_def}
\hat x_{t|n}\triangleq \mathbb E_{q^i}\left(x_t\right),~~\Sigma_{t|n}\triangleq \mathbb D_{q^i}\left(x_t\right),~~\Sigma_{t+1,t|n}\triangleq\text{Cov}_{q^i}\left(x_{t+1},x_{t}\right).
$$
于是，根据$\mathcal A$ 、$\mathcal B_t$、$\mathcal C_t$的定义$\eqref{eq:ABC_def}$可知
$$
\begin{aligned}
&\mathbb E_{q^i}\left(\mathcal A\right)=\ln\det\left(P_0\right)+\left \|\hat x_{0|n}-\mu_0 \right\|_{P_0^{-1}}^2+\text{Tr}[P_0^{-1}\Sigma_{0|n}],\\
&\mathbb E_{q^i}\left(\mathcal B_t\right)=\ln\det\left(R\right)+\left \|\begin{bmatrix}C&D\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix}-y_t\right\|_{R^{-1}}^2+\text{Tr}[R^{-1}C\Sigma_{t|n} C^\top],\\
&\mathbb E_{q^i}\left(\mathcal C_t\right)=\ln\det\left(Q\right)+\left\| \hat x_{t+1|n}-\begin{bmatrix}A&B\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix} \right\|^2_{Q^{-1}}+\text{Tr}\left[Q^{-1}\begin{bmatrix}-I\\A^\top\end{bmatrix}^\top\begin{bmatrix}\Sigma_{t+1|n}&\Sigma_{t+1,t|n}\\\Sigma_{t+1,t|n}^\top&\Sigma_{t|n}\end{bmatrix}\begin{bmatrix}-I\\A^\top\end{bmatrix}\right]. 
\end{aligned}
$$

**注：**式$\eqref{eq:hat_def}$中的三项是依据$\theta^i$获得的，它们已不再随$\theta$的变化而变化。

定义$\theta^i=\left\{A^i,B^i,C^i,D^i,P^i,Q^i,R^i,\mu_0^i\right\}$，式$\eqref{eq:hat_def}$中的三项需采用RTS平滑算法求解。本文仅给出算法的执行步骤（分为初始化步、前向滤波步和后向平滑步），原理介绍忽略。

**初始化步：**令$\hat x_{0|-1}=\mu_0^i$，$\Sigma_{0|-1}=P_0^i$，执行
$$
\label{eq:init_step}
\begin{aligned}
&K_0 = \Sigma_{0|-1}C^{i\top}\left(C^i\Sigma_{0|-1}C^{i\top} +R^i\right)^{-1},\\&\hat x_{0|0}=\hat x_{0|-1}+K_0\left(y_0- C^i\hat x_{0|-1}-D^iu_0\right),\\
&\Sigma_{0|0}=\left(I-K_0C^i\right)\Sigma_{0|-1};
\end{aligned}
$$
**前向滤波步：**令$t=1,2,\cdots,n$，执行


$$
\label{eq:filter_step_}
\begin{aligned}
&\Sigma_{t|t-1}=A^i\Sigma_{t-1|t-1}A^{i\top}+ Q^i,\\
&K_t = \Sigma_{t|t-1}C^{i\top}\left(C^i\Sigma_{t|t-1}C^{i\top} +R^i\right)^{-1},\\
&\hat x_{t|t-1}=A^i\hat x_{t-1|t-1}+B^iu_{t-1},\\
&\hat x_{t|t}=\hat x_{t|t-1}+K_t\left(y_t- C^i\hat x_{t|t-1}-D^iu_t\right),\\
&\Sigma_{t|t}=\left(I-K_tC^i\right)\Sigma_{t|t-1};
\end{aligned}
$$
**后向平滑步：**令$t=n-1,n-2,\cdots,0$，执行
$$
\begin{aligned}
&H_t = \Sigma_{t|t} A^{i\top}\Sigma_{t+1|t}^{-1},\\
&\hat x_{t|n}=\hat x_{t|t}+H_t\left(\hat{x}_{t+1|n}-\hat{x}_{t+1|t}\right),\\
&\Sigma_{t|n}=\Sigma_{t|t}+H_t\left(\Sigma_{t+1|n}-\Sigma_{t+1|t}\right)H_t^\top,\\
&\Sigma_{t+1,t|n}=\Sigma_{t+1|n} H_{t}^\top.
\end{aligned}
$$
**注：**为了提高稳定性，$\eqref{eq:init_step}$和$\eqref{eq:filter_step_}$中$\Sigma_{t|t}$的计算最好改用下式 （我们的实践也表明，下式能够提高算法的数值稳定性）
$$
\Sigma_{t|t}=\left(I-K_tC^i\right)\Sigma_{t|t-1}\left(I-K_tC^i\right)^\top+K_tR^iK_t^\top.
$$

### M步详解

计算$\mathbb E_{q^i}\left(\mathcal A\right)$、$\mathbb E_{q^i}\left(\mathcal B_t\right)$和$\mathbb E_{q^i}\left(\mathcal C_t\right)$的参数梯度如下
$$
\label{eq:grad1}
\begin{aligned}
&\frac{\partial \mathbb E_{q^i}\left(\mathcal A\right)}{\partial \mu_0}=2P_0^{-1}\left(\hat x_{0|n}-\mu_0 \right),\\
&\frac{\partial \mathbb E_{q^i}\left(\mathcal A\right)}{\partial P_0}=P_0^{-1}-P_0^{-1}\left[\left(\hat x_{0|n}-\mu_0 \right)\left(\hat x_{0|n}-\mu_0 \right)^\top+\Sigma_{0|n}\right] P_0^{-1},\\
&\frac{\partial \mathbb E_{q^i}\left(\mathcal B_t\right)}{\partial \begin{bmatrix}C&D\end{bmatrix}}=2R^{-1}\left\{\left(\begin{bmatrix}C&D\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix}-y_t \right)\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix}^\top+\begin{bmatrix}C\Sigma_{t|n}&0\end{bmatrix}\right\},
\\&\frac{\partial \mathbb E_{q^i}\left(\mathcal B_t\right)}{\partial R}=R^{-1}-R^{-1}\left[\left(y_{t}-\begin{bmatrix}C&D\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix} \right)\left(y_{t}-\begin{bmatrix}C&D\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix} \right)^\top+C\Sigma_{t|n}C^\top\right] R^{-1},\\
&\frac{\partial \mathbb E_{q^i}\left(\mathcal C_t\right)}{\partial \begin{bmatrix}A&B\end{bmatrix}}=2Q^{-1}\left\{\left(\begin{bmatrix}A&B\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix} -\hat x_{t+1|n} \right)\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix}^\top+\begin{bmatrix}A\Sigma_{t|n}-\Sigma_{t+1,t|n}&0\end{bmatrix}\right\},\\
&\frac{\partial \mathbb E_{q^i}\left(\mathcal C_t\right)}{\partial Q}=Q^{-1}-Q^{-1}\left[\begin{aligned}&\left(\begin{bmatrix}A&B\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix} -\hat x_{t+1|n} \right)\left(\begin{bmatrix}A&B\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\\u_t\end{bmatrix} -\hat x_{t+1|n}\right)^\top\\&+\begin{bmatrix}-I\\A^\top\end{bmatrix}^\top\begin{bmatrix}\Sigma_{t+1|n}&\Sigma_{t+1,t|n}\\\Sigma_{t+1,t|n}^\top&\Sigma_{t|n}\end{bmatrix}\begin{bmatrix}-I\\A^\top\end{bmatrix}\end{aligned}\right] Q^{-1}. 
\end{aligned}
$$
若对$\eqref{eq:grad1}$进行展开，也可得到
$$
\label{eq:grad2}
\begin{aligned}
&\begin{aligned}\frac{\partial \mathbb E_{q^i}\left(\mathcal B_t\right)}{\partial \begin{bmatrix}C&D\end{bmatrix}}=2R^{-1}\left(\begin{bmatrix}C&D\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\hat x_{t|n}^\top+\Sigma_{t|n}&\hat x_{t|n}u_t^\top\\u_t\hat x_{t|n}^\top&u_tu_t^\top\end{bmatrix}-\begin{bmatrix}y_t \hat x_{t|n}^\top&y_tu_t^\top\end{bmatrix}\right)
\end{aligned},
\\&\frac{\partial \mathbb E_{q^i}\left(\mathcal B_t\right)}{\partial R}=R^{-1}-R^{-1}\left\{y_ty_t^\top-\begin{bmatrix}C^\top\\D^\top\end{bmatrix}^\top\begin{bmatrix}\hat x_{t|n}y_t^\top\\u_ty_t^\top\end{bmatrix} -\begin{bmatrix}\hat x_{t|n}y_t^\top\\u_ty_t^\top\end{bmatrix}^\top\begin{bmatrix}C^\top\\D^\top\end{bmatrix}+\begin{bmatrix}C^\top\\D^\top\end{bmatrix}^\top\begin{bmatrix}\hat x_{t|n}\hat x_{t|n}^\top+\Sigma_{t|n}&\hat x_{t|n}u_t^\top\\u_t\hat x_{t|n}^\top&u_tu_t^\top\end{bmatrix}\begin{bmatrix}C^\top\\D^\top\end{bmatrix}\right\} R^{-1},\\
&\begin{aligned}\frac{\partial \mathbb E_{q^i}\left(\mathcal C_t\right)}{\partial \begin{bmatrix}A&B\end{bmatrix}}=2Q^{-1}\left(\begin{bmatrix}A&B\end{bmatrix}\begin{bmatrix}\hat x_{t|n}\hat x_{t|n}^\top+\Sigma_{t|n}&\hat x_{t|n}u_t^\top\\u_t\hat x_{t|n}^\top&u_tu_t^\top\end{bmatrix}-\begin{bmatrix}\hat x_{t+1|n} \hat x_{t|n}^\top+\Sigma_{t+1,t|n}&\hat x_{t+1|n}u_t^\top\end{bmatrix}\right)
\end{aligned},\\
&\frac{\partial \mathbb E_{q^i}\left(\mathcal C_t\right)}{\partial Q}=Q^{-1}-Q^{-1}\left\{\begin{aligned}&\hat x_{t+1|n}\hat x_{t+1|n}^\top+\Sigma_{t+1|n}-\begin{bmatrix}A^\top\\B^\top\end{bmatrix}^\top\begin{bmatrix}\hat x_{t|n}\hat x_{t+1|n}^\top+\Sigma_{t+1,t|n}^\top\\u_t\hat x_{t+1|n}^\top\end{bmatrix}\\&-
\begin{bmatrix}\hat x_{t|n}\hat x_{t+1|n}^\top+\Sigma_{t+1,t|n}^\top\\u_t\hat x_{t+1|n}^\top\end{bmatrix}^\top\begin{bmatrix}A^\top\\B^\top\end{bmatrix}+\begin{bmatrix}A^\top\\B^\top\end{bmatrix}^\top\begin{bmatrix}\hat x_t\hat x_t^\top+\Sigma_{t|n}&\hat x_{t|n}u_t^\top\\u_t\hat x_{t|n}^\top&u_tu_t^\top\end{bmatrix}\begin{bmatrix}A^\top\\B^\top\end{bmatrix}\end{aligned}\right\} Q^{-1}. 
\end{aligned}
$$

随后，定义
$$
\begin{array}{ll}
M\triangleq\sum_{t=0}^{n-1}\begin{bmatrix}\hat{x}_{t|n}\hat{x}_{t|n}^\top+\Sigma_{t|n}&\hat{x}_{t|n}u_{t}^\top\\u_{t}\hat{x}_{t|n}^\top&u_{t}u_{t}^\top\end{bmatrix},&N\triangleq\sum_{t=0}^{n-1}\begin{bmatrix}\Sigma_{t+1,t|n}+\hat x_{t+1|n}\hat x_{t|n}^\top&\hat x_{t+1|n}u_{t}^\top\end{bmatrix},\\
O=\sum_{t=0}^{n-1}\hat{x}_{t+1|n}\hat{x}_{t+1|n}^\top+\Sigma_{t+1|n},
&L\triangleq\sum_{t=0}^n\begin{bmatrix}\hat{x}_{t|n}\hat{x}_{t|n}^\top+\Sigma_{t|n}&\hat{x}_{t|n}u_t^\top\\u_t\hat{x}_{t|n}^\top&u_tu_t^\top\end{bmatrix},\\
S\triangleq\sum_{t=0}^n\begin{bmatrix}y_t\hat{x}_{t|n}^\top&y_tu_t^\top\end{bmatrix},&F\triangleq\sum_{t=0}^ny_ty_{t}^\top.
\end{array}
$$

于是：
$$
\begin{aligned}
&\frac{\partial \mathcal L_{q^i}(\theta)}{\partial \mu_0}=2P_0^{-1}\left(\hat x_{0|n}-\mu_0 \right),\\
&\frac{\partial \mathcal L_{q^i}(\theta)}{\partial P_0}=P_0^{-1}-P_0^{-1}\left[\left(\hat x_{0|n}-\mu_0 \right)\left(\hat x_{0|n}-\mu_0 \right)^\top+\Sigma_{0|n}\right] P_0^{-1},\\
&\frac{\partial \mathcal L_{q^i}(\theta)}{\partial \begin{bmatrix}C&D\end{bmatrix}}=2R^{-1}\left(\begin{bmatrix}C&D\end{bmatrix}L-S\right),
\\
&\begin{aligned}\frac{\partial \mathcal L_{q^i}(\theta)}{\partial R}&=(n+1)R^{-1}-R^{-1}\left\{F-\begin{bmatrix}C^\top\\D^\top\end{bmatrix}^\top S^\top -S\begin{bmatrix}C^\top\\D^\top\end{bmatrix}+\begin{bmatrix}C^\top\\D^\top\end{bmatrix}^\top L\begin{bmatrix}C^\top\\D^\top\end{bmatrix}\right\} R^{-1}\\&=(n+1)R^{-1}-R^{-1}\left\{F-\begin{bmatrix}C&D\end{bmatrix} S^\top +\left(\begin{bmatrix}C&D\end{bmatrix}L-S\right)\begin{bmatrix}C^\top\\D^\top\end{bmatrix}\right\} R^{-1},\end{aligned}\\
&\frac{\partial \mathcal L_{q^i}(\theta)}{\partial \begin{bmatrix}A&B\end{bmatrix}}=2Q^{-1}\left(\begin{bmatrix}A&B\end{bmatrix}M-N\right),
\\
&\begin{aligned}\frac{\partial \mathcal L_{q^i}(\theta)}{\partial Q}&=nQ^{-1}-Q^{-1}\left\{O-\begin{bmatrix}A^\top\\B^\top\end{bmatrix}^\top N^\top-
N\begin{bmatrix}A^\top\\B^\top\end{bmatrix}+\begin{bmatrix}A^\top\\B^\top\end{bmatrix}^\top M\begin{bmatrix}A^\top\\B^\top\end{bmatrix}\right\} Q^{-1}\\&=nQ^{-1}-Q^{-1}\left\{O-\begin{bmatrix}A&B\end{bmatrix} N^\top+\left(\begin{bmatrix}A&B\end{bmatrix}M-
N\right)\begin{bmatrix}A^\top\\B^\top\end{bmatrix}\right\} Q^{-1}.\end{aligned}
\end{aligned}
$$

令$\theta^{i+1}=\left\{A^{i+1},B^{i+1},C^{i+1},D^{i+1},P^{i+1},Q^{i+1},R^{i+1},\mu_0^{i+1}\right\}$如下
$$
\begin{array}{ll}
\mu_0^{i+1}= \hat{x}_{0|n},&P_0^{i+1}= \Sigma_{0|n},\\
\begin{bmatrix}C^{i+1}&D^{i+1}\end{bmatrix}= SL^{-1},&R^{i+1}= \left(F-\begin{bmatrix}C^{i+1}&D^{i+1}\end{bmatrix}S^\top\right)/(n+1),\\
\begin{bmatrix}A^{i+1}&B^{i+1}\end{bmatrix}= NM^{-1},&Q^{i+1}= \left(O-\begin{bmatrix}A^{i+1}&B^{i+1}\end{bmatrix}N^\top\right)/n,
\end{array}
$$
则可以得到
$$
\left.\frac{\partial \mathcal L_{q^i}(\theta)}{\partial \theta}\middle|_{\theta=\theta^{i+1}}\right.=0. 
$$
这表明$\theta^{i+1}$是函数$\mathcal L_{q^i}(\theta)$的一个极值点。进一步，容易证明$\theta^{i+1}$还是函数$\mathcal L_{q^i}(\theta)$的最大值点，证明省略
