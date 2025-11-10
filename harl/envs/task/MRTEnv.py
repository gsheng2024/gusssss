# from harl.envs.task import task_env
import random
from gym.spaces import Discrete
import numpy as np

from .task_env import TaskEnv
class HeteroMRTEnv:
    def __init__(self, env_config):
        # 初始化HeteroMRTA的原始环境
        self.original_env = TaskEnv(env_config)
        # 定义智能体ID（如机器人编号）
        self.agents = [i for i in range(self.original_env.agents_num)]
        self.n_agents=self.original_env.agents_num

        self.observation_space = []
        self.share_observation_space = []
        for i in range(self.n_agents):
            self.observation_space.append([self.n_agents*11+self.original_env.tasks_num*15+15])
            self.share_observation_space.append([self.n_agents*11+self.original_env.tasks_num*15+15])#存的是形状

        self.action_space = [
            Discrete(self.original_env.tasks_num+1)  # 不同机器人动作空间可能不同（如可选任务范围）
            for i in range(self.n_agents)
        ]
        self.episode_limit=300
        # self.share_observation_space=np.zeros((1, self.original_env.get_state_dim()), dtype=np.float32)

    def reset(self):
        # 重置环境，返回初始观测（字典形式，key为智能体ID）
        obs,state,avail_action=self.original_env.init_state()
        return obs,obs,avail_action#观测是全局的智能体和任务信息

    def step(self, actions):#actions格式是什么样的
        # 接收动作字典（key为智能体ID），执行一步环境
        perf_metrics={}
        #note 决策步数需要修改
        if self.original_env.finished and self.original_env.current_time < 200 :#note cut掉最大步数，酌情加回去
            done=False
        else:
            done=True
        release_agents, current_time = self.original_env.next_decision()#note  当前需要执行动作的智能体
        self.original_env.current_time = current_time  # note 环境时间的更新
        random.shuffle(release_agents[0])  # note  打乱列表元素的顺序

        decision_step=0#note  智能体决策次数
        while release_agents[0] or release_agents[1]:
            agent_id = release_agents[0].pop(0) if release_agents[0] else release_agents[1].pop(0)
            agent = self.original_env.agent_dic[agent_id]  # note 存储所有智能体的详细信息
            r, doable, f_t = self.original_env.agent_step(agent_id, actions[agent_id].item(), decision_step)  # note 交互1 任务执行情况；
            # agent['current_action_index'] = current_action_index  # note 追踪动作时序
        obs,state,avail_action=self.original_env.look()
        self.original_env.finished = self.original_env.check_finished()
        decision_step += 1
        if done:
            terminal_reward, finished_tasks = self.original_env.get_episode_reward(200)  # note 获取奖励和完成的任务
            perf_metrics['success_rate'] = [np.sum(finished_tasks) / len(finished_tasks)]
            perf_metrics['makespan'] = [self.original_env.current_time]
            perf_metrics['time_cost'] = [np.nanmean(self.original_env.get_matrix(self.original_env.task_dic, 'time_start'))]
            perf_metrics['waiting_time'] = [np.mean(self.original_env.get_matrix(self.original_env.agent_dic, 'sum_waiting_time'))]
            perf_metrics['travel_dist'] = [np.sum(self.original_env.get_matrix(self.original_env.agent_dic, 'travel_dist'))]
            perf_metrics['efficiency'] = [self.original_env.get_efficiency()]
        else:
            terminal_reward=0
        reward=self.repeat(terminal_reward)
        reward = np.array(reward).reshape(-1, 1)
        return obs,obs,reward,[done]*self.n_agents,[perf_metrics]*self.n_agents,avail_action
    #note 返回值应该是局部观测；全局状态；奖励；终止信号；辅助信息；可行动作

    # 辅助函数：定义异构的观测/动作空间
    def _get_obs_space(self, agent_id):
        return self.original_env.obs_num(agent_id)#观测信息的长度

    def _get_action_space(self, agent_id):
        return self.original_env.get_action_space(agent_id)

    def repeat(self, a):
        return [a for _ in range(self.original_env.agents_num)]

    def seed(self, seed=None):
        self.original_env.reset(seed=seed)

    def close(self):
        pass