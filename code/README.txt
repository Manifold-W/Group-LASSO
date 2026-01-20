#库依赖
cvxpy==1.7.5
gurobipy==13.0.0
matplotlib==3.10.7
Mosek==11.0.30
numpy==2.3.5

评测脚本为Test_group_lasso，此外在每个函数文件内可以单独评测此函数.
关于优化器的超参数:
1.传入优化器的字典opt包含的键值对：
-- max_iter_out: 连续化策略外层最大迭代步数
-- mu_0: 正则化系数初始取值
-- beta: 正则化系数指数衰减速率
-- verbose: 是否打印参数到控制台&是否记录迭代过程中的x.对于速度评测，应设为False;对于收敛性评测，应设为True.
-- tol: 外层容忍度，判断收敛的阈值

-- alpha_0: 内层迭代的初始步长
-- step_type: 步长策略，"fixed", "diminishing" or "bb"
-- max_step: BB步长调度的最大步长
-- min_step: BB步长调度的最小步长
-- max_iter_in: 连续化策略内层最大迭代步数
-- tol_in: 内层收敛检查的容忍度
-- mu_target: 真实mu值
-- method: 所使用的优化器

-- sigma_mu: 连续化策略中GD_primal的光滑化参数与罚因子之比
-- linesearch: 是否使用线搜索, True or False 
-- Back_M: Gippo准则记忆长度. BB步长通常搭配非单调线搜索.
-- ls_sigma: 下降充分性常数
-- ls_decay: 回溯衰减率

-- rho: ALM的固定罚因子
-- tol_primal: 原问题残差收敛阈值(用于ADMM)
-- tol_dual: 对偶问题残差收敛阈值(用于ADMM用到)

-- mu_factor: 原始对偶残差相对偏差最大容忍度(用于ADMM)
-- tau_in: 罚因子增大速率(用于ADMM)
-- tau_out: 罚因子减小速率(用于ADMM)
-- check_period: ADMM每个多少代检查一次罚因子

-- L_const:固定罚因子预计算的Cholesky分解

2.内层优化输出info字典记录的信息：
-- iter: 内层迭代次数
-- inner_fvals: 内层记录的函数值


3.优化器返回的字典out包含的键值对：
-- fval: 优化函数值
-- mu_hist: 正则化系数列表
-- iters_inner: 总计迭代次数
-- fvals: 函数值列表
-- fval: 最终函数值

-- dual_fvals:  对偶问题函数值
-- prim_res: 原始残差