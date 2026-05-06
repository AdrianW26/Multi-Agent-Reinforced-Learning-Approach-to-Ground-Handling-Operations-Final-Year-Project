import tensordict
import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal
from torch.optim import Adam
from Network import FeedForwardNN
import numpy as np
import csv
import os
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.envs.utils import step_mdp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
from Main import Environment


class PPO:
    def __init__(self, env):
        self.env = env
        #define observation dimension
        self.obs_dim = env.observation_spec['agents', 'observation'].shape[-1]
        #define action dimension
        self.act_dim = env.action_spec['agents', 'action'].shape[-1]
        #define number of agents
        self.number_agents = env._env.scenario.number_agents
        #define shared actor network
        self.actor = FeedForwardNN(self.obs_dim + self.number_agents, self.act_dim)
        #define centralised critic network
        self.critic = nn.Sequential(
            nn.Linear(self.obs_dim * self.number_agents, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        #initialise hyperparameters
        self._init_hyperparameters()
        #define time in minutes for each step
        self.time_per_step = 60.0 / self.max_time_per_ep
        #diagonal covariance matrix for action distribution
        self.cov_var = torch.full(size=(self.act_dim,), fill_value=0.1)
        self.cov_matrix = torch.diag(self.cov_var)
        #define adam optimiser for actor
        self.actor_optimiser = Adam(self.actor.parameters(), lr=self.actor_lr)
        #define adam optimiser for critic
        self.critic_optimiser = Adam(self.critic.parameters(), lr=self.critic_lr)

        plt.ion()
        self.fig, self.axes = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('Training Progress')
        self.plot_iter = []
        self.plot_rewards = []
        self.plot_actor_losses = []
        self.plot_critic_losses = []
        self.plot_tasks = []
        self.plot_timesteps = []

    def _init_hyperparameters(self):
        #define total steps per iteration
        self.total_time_per_iter = 8000
        #define max steps per episode
        self.max_time_per_ep = 2000
        #define gamma
        self.gamma = 0.97
        #define number of updates per iteration
        self.n_updates_per_iter = 4
        #clipping value
        self.clip = 0.2
        #actor learning rate
        self.actor_lr = 0.0001
        #critic learning rate
        self.critic_lr = 0.001
        #lambda
        self.lam = 0.95
        #minibatch size
        self.number_minibatch = 2
        #entropy
        self.entropy_coef = 0.05
        #target kl
        self.target_kl = 0.02
        #max_grad_norm
        self.max_grad_norm = 0.5


    def learn(self, total_time):
        #define path for results to be stored and write row names
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'cargo_unload', 'cargo_load', 'fuel1', 'catering',
                'cleaning', 'water',
                'total_time', 'tasks_completed'])
        timestep = 0
        iteration = 0
        #while timestep is less than total time for training
        while timestep < total_time:
            #call rollout function and collect experience
            iter_obs, iter_acts, iter_log_probs, iter_rewards, iter_values, iter_dones, iter_turnaround_step, iter_completions = self.rollout()
            #increment timestep by number of steps collected
            timestep += len(iter_values)
            #increment iteration by 1
            iteration += 1
            #compute advantage from genralised advantage estimation
            advantage = self.calculate_gae(iter_rewards, iter_values, iter_dones)
            #flatten to 1d tensor
            advantage = advantage.flatten()
            #normalise advantage
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-10)
            #clamp between -5.0 and 5.0, prevent unstable updates
            advantage = advantage.clamp(-5.0, 5.0)
            #stack observations for each agent
            all_obs = torch.stack([torch.stack(iter_obs[i]) for i in range(self.number_agents)], dim=1)
            #stack action space for each agent
            all_acts = torch.stack([torch.stack(iter_acts[i]) for i in range(self.number_agents)], dim=1)
            #stack action log probabilities for each agent
            all_log_prob = torch.stack([torch.stack(iter_log_probs[i]) for i in range(self.number_agents)], dim=1)
            #stack values and squeeze to remove dimension
            value = torch.stack(iter_values).squeeze()
            #compute rewards to go for critic estimation, detach to remove gradients
            rewards_to_go = (advantage + value.detach())
            #get total timesteps collected
            T = all_obs.shape[0]
            #create indices for shuffling
            inds = np.arange(T)
            #compute minibatches from total steps and number of minibatches
            minibatch_size = max(T // self.number_minibatch, 1)
            #initialise actor loss
            actor_loss = torch.tensor(0.0)
            actor_loss_list = []
            critic_loss_list = []
            #for number of updates per iteration
            for _ in range(self.n_updates_per_iter):
                #shuffle indices
                np.random.shuffle(inds)
                #iterate through minibatch
                for start in range(0, T, minibatch_size):
                    #get shuffled indices
                    index = inds[start:start + minibatch_size]
                    #slice observation, actions, log probability, advantage and rewards to go for minibatch
                    mini_obs = all_obs[index]
                    mini_acts = all_acts[index]
                    mini_log_probs = all_log_prob[index]
                    mini_advantage = advantage[index]
                    mini_rewards_to_go = rewards_to_go[index]
                    #create encoding for agent and expand to minibatch size
                    agent = torch.eye(self.number_agents).unsqueeze(0).expand(len(index), -1, -1)
                    #concatenate mini observation with agent encoding
                    obs_with_id = torch.cat([mini_obs, agent], dim=-1)
                    #get action distribution means
                    mean = self.actor(obs_with_id)
                    #get multivariate distribution from mean and covariance matrix
                    dist = MultivariateNormal(mean, self.cov_matrix)
                    #compute log probability of minibatch actions in new policy
                    new_log_prob = dist.log_prob(mini_acts)
                    #compute entropy distribution
                    entropy = dist.entropy().mean()
                    #compute probability ratio between new and old
                    ratio = (new_log_prob - mini_log_probs).exp()
                    #expand minibatch advantage to match probabilty ratio shape
                    advantage_exp = mini_advantage.unsqueeze(-1).expand_as(ratio)
                    #unclipped loss
                    loss1 = ratio * advantage_exp
                    #clipped loss between 1-epsilon and 1+epsilon
                    loss2 = ratio.clamp(1 - self.clip, 1 + self.clip) * advantage_exp
                    #actor loss takes negative minimum of losses, minus entropy
                    actor_loss = (-torch.min(loss1, loss2)).mean() - self.entropy_coef * entropy
                    #zero gradients from previous update
                    self.actor_optimiser.zero_grad()
                    #compute gradients backwards
                    actor_loss.backward()
                    #clip gradient to prevent large changes
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    #update shared actor networks
                    self.actor_optimiser.step()
                    #flatten observation to one vector
                    global_obs = mini_obs.flatten(start_dim=1)
                    #compute new value estimate from critic
                    v = self.critic(global_obs).squeeze()
                    #get old value estimate and detach from gradient
                    mini_old_values = value[index].detach()
                    #add old value with clamped new value difference between -epsilon and +epsilon
                    value_clipped = mini_old_values + (v - mini_old_values).clamp(-self.clip, self.clip)
                    #maximum of clipped and unclipped squared errors against rewards
                    critic_loss = torch.max(
                        (v - mini_rewards_to_go).pow(2),
                        (value_clipped - mini_rewards_to_go).pow(2)).mean()
                    #zero gradients from previous update
                    self.critic_optimiser.zero_grad()
                    #compute gradients backwards
                    critic_loss.backward()
                    #clip gradients to prevent large updates
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    #update centralised critic
                    self.critic_optimiser.step()
                    #record losses
                    actor_loss_list.append(actor_loss.detach().item())
                    critic_loss_list.append(critic_loss.detach().item())
                #compute kl divergence between old and new policy
                avg_kl = sum(
                    ((new_log_prob - mini_log_probs).exp() - 1 - (new_log_prob - mini_log_probs)).mean().item()
                    for _ in [None])
                #stop if divergence exceeds target to preventlarge update
                if avg_kl > self.target_kl: break
            #collect all rewards
            all_rewards = [
                iter_rewards[i][t].item()
                for i in range(self.number_agents)
                for t in range(len(iter_rewards[i]))
            ]
            #compute average rewards, actor loss, critic loss and turnaround
            avg_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
            avg_actor_loss = sum(actor_loss_list) / len(actor_loss_list)
            avg_critic_loss = sum(critic_loss_list) / len(critic_loss_list)
            avg_turnaround = ((sum(iter_turnaround_step) / len(iter_turnaround_step)) * self.time_per_step) if iter_turnaround_step else None
            tasks_done = sum(
                1 for i in range(self.number_agents)
                for r in iter_rewards[i]
                if r.item() >= 10.0
            )
            print(
                f'Iter {iteration} | '
                f'Timesteps {timestep}/{total_time} | '
                f'Avg reward: {avg_reward} | '
                f'Actor loss: {avg_actor_loss} | '
                f'Critic loss: {avg_critic_loss} | '
                f'Tasks completed: {tasks_done} | '
                f'Full completions: {iter_completions} | '
                f'Average turnaround: {f"{avg_turnaround: .2f}" if avg_turnaround else "N/A"} mins | '
                f'LR: {self.actor_optimiser.param_groups[0]["lr"]}'
            )
            self.update_plot(iteration, timestep, avg_reward, avg_actor_loss, avg_critic_loss, tasks_done)
        plt.ioff()
        plt.show()

    def calculate_gae(self, iter_rewards, iter_values, iter_dones):
        #get number of steps collected
        number_steps = len(iter_values)
        ##stack values and squeeze to remove dimension
        values = torch.stack(iter_values).squeeze()
        #average rewards across agents at each timestep for cooperative reward
        avg_reward = torch.stack([
            sum(iter_rewards[i][t] for i in range(self.number_agents)) / self.number_agents
            for t in range(number_steps)])
        #standardise rewards for stability
        avg_reward = (avg_reward - avg_reward.mean()) / (avg_reward.std() + 1e-8)
        #convert done flags
        dones = torch.tensor(iter_dones, dtype=torch.float32)
        #initialise advantage list and last advantage for recursive
        advantages = []
        last_advantage = 0.0
        #for each timestep in reverse
        for t in reversed(range(number_steps)):
            #compute temporal difference
            if t + 1 < number_steps:
                td = avg_reward[t].item() + self.gamma * values[t + 1].item() * (1 - dones[t]) - values[t].item()
            else:
                #final step with no next step
                td = avg_reward[t].item() - values[t].item()
            #compute advantage recursively and insert at front of order
            last_advantage = td + self.gamma * self.lam * (1 - dones[t].item()) * last_advantage
            advantages.insert(0, last_advantage)
        return torch.tensor(advantages, dtype=torch.float32)

    def rollout(self):
        #initialise observations, actions, log probabilities, rewards for each agent
        iter_obs = {i: [] for i in range(self.number_agents)}
        iter_acts = {i: [] for i in range(self.number_agents)}
        iter_log_probs = {i: [] for i in range(self.number_agents)}
        iter_rewards = {i: [] for i in range(self.number_agents)}
        #initialise values, dones, turnaround steps and completion lists
        iter_values = []
        iter_dones = []
        iter_turnaround_steps = []
        iter_completions = 0
        t = 0
        tensordict = self.env.reset()
        scenario   = self.env.scenario
        #while timestep is less than step per iteration
        while t < self.total_time_per_iter:
            tensordict = self.env.reset()
            done = False
            #for step in max time per episodes
            for ep in range(self.max_time_per_ep):
                #increment timestep
                t += 1
                #get observation tensor
                obs = tensordict['agents']['observation']
                #squeeze to get shape of number of agents and observation dimensions
                obs_squeeze = obs.squeeze(0)
                #flatten observation to one vector
                global_obs = obs_squeeze.flatten()
                #get value estimate from centralised critic, detach to prevent gradients
                value = self.critic(global_obs).detach().squeeze()
                #sample actions and log probabilities from actor for each agent
                action, log_prob = self.get_action(obs_squeeze)
                #clamp sample action between range of -1.0 and 1.0, 1e-6 for tanh boundary
                action_clamp = torch.clamp(action, -1.0 + 1e-6, 1.0 - 1e-6)
                #expand action to match environment shape
                action_expand = action_clamp.unsqueeze(0).expand(obs.shape[0], -1, -1)
                #set actions in tensordict
                tensordict.set(('agents', 'action'), action_expand)
                #move environment forward
                tensordict = self.env.step(tensordict)
                #get rewards for environment
                rewards = tensordict['next', 'agents', 'reward'][0]
                #get done signal for environment
                done = tensordict['next', 'done'][0].squeeze()
                #store observations, actions, log probabilities and rewards for each agent
                for i in range(self.number_agents):
                    iter_obs[i].append(obs_squeeze[i])
                    iter_acts[i].append(action[i])
                    iter_log_probs[i].append(log_prob[i])
                    iter_rewards[i].append(rewards[i].squeeze())
                #store value estimates and done flags
                iter_values.append(value)
                iter_dones.append(done.float())
                #advance tensordict to next state
                tensordict = step_mdp(tensordict)
                #end episode early if done flag
                if done:
                    break
            #get episode step count
            step = self.env.scenario.episode_steps[0].item()
            #get task completion time
            times = self.env.scenario.time_info[0].tolist()
            task_done_count = self.env.scenario.task_done[0].sum().item()
            #write to csv
            csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.csv')
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([f'{task * self.time_per_step}' for task in times] + [f'{step * self.time_per_step}'] + [f'{int(task_done_count)}'])
            #check if all tasks are completed
            finished = self.env.scenario.task_done[0].all()
            #record step count and completion counter if finished
            if finished:
                step = self.env.scenario.episode_steps[0].item()
                iter_turnaround_steps.append(step)
                iter_completions += 1
            tensordict = self.env.reset()
        return iter_obs, iter_acts, iter_log_probs, iter_rewards, iter_values, iter_dones, iter_turnaround_steps, iter_completions

    def get_action(self, obs):
        #create encoding for agents
        agent = torch.eye(self.number_agents)
        #concatenate observation with agent encoding
        obs = torch.cat([obs, agent], dim=-1)
        #get mean action distribution mean
        mean = self.actor(obs)
        #get multivariate distribution from mean and covariance matrix
        dist = MultivariateNormal(mean, self.cov_matrix)
        #sample action from distribution
        action = dist.sample()
        #compute log probabilities for sample action
        log_prob = dist.log_prob(action)
        #use tanh to squeeze between -1 and 1
        action_squeeze = torch.tanh(action)
        log_prob = log_prob - torch.log(1- action_squeeze.pow(2) + 1e-6).sum(dim=-1)
        return action_squeeze.detach(), log_prob.detach()

    def baseline(self, number_eps=100):
        turnaround_times = []
        completion_rate = []
        task_per_episode = []
        for ep in range(number_eps):
            tensordict = self.env.reset()
            for step in range(self.max_time_per_ep):
                random_actions = torch.rand(1, self.number_agents, self.act_dim) * 2 - 1
                tensordict.set(('agents', 'action'), random_actions)
                tensordict = self.env.step(tensordict)
                done = tensordict['next', 'done'].squeeze()
                all_task_done = self.env.scenario.task_done[0].all()
                tensordict = step_mdp(tensordict)
                if done or all_task_done:
                    turnaround_times.append(step)
                    break
            tasks = self.env.scenario.task_done[0].sum().item()
            task_per_episode.append(tasks)
            completion_rate.append(tasks / len(self.env.scenario.tasks))
        avg_turnaround_step = (sum(turnaround_times) / len(turnaround_times)) if turnaround_times else None
        avg_turnaround_mins = (avg_turnaround_step * self.time_per_step) if avg_turnaround_step else None
        avg_completion = (sum(completion_rate) / len(completion_rate)) if completion_rate else None
        avg_task_completed = (sum(task_per_episode) / len(task_per_episode)) if task_per_episode else None
        evaluation = {
            'avg_turnaround_steps': avg_turnaround_step,
            'avg_turnaround_mins': avg_turnaround_mins,
            'avg_completion_rate': avg_completion * 100 if avg_completion else 0,
            'avg_tasks_completed': avg_task_completed,
            'full_completions': len(turnaround_times),
            'full_completion_rate': len(turnaround_times) / number_eps * 100
        }
        return evaluation

    #plot graph for average rewards, actor loss, critic loss and task done
    def update_plot(self, iter, timestep, average_reward, actor, critic, task_done):
        self.plot_iter.append(iter)
        self.plot_timesteps.append(timestep)
        self.plot_rewards.append(average_reward)
        self.plot_actor_losses.append(actor)
        self.plot_critic_losses.append(critic)
        self.plot_tasks.append(task_done)
        for ax in self.axes.flat:
            ax.cla()

        # Top left — average reward
        self.axes[0, 0].plot(self.plot_iter, self.plot_rewards, color='blue')
        self.axes[0, 0].set_title('Average Reward')
        self.axes[0, 0].set_xlabel('Iteration')
        self.axes[0, 0].set_ylabel('Reward')

        # Top right — actor loss
        self.axes[0, 1].plot(self.plot_iter, self.plot_actor_losses, color='red')
        self.axes[0, 1].set_title('Average Actor Loss')
        self.axes[0, 1].set_xlabel('Iteration')
        self.axes[0, 1].set_ylabel('Actor Loss')

        # Bottom left — tasks completed
        self.axes[1, 0].plot(self.plot_iter, self.plot_tasks, color='green')
        self.axes[1, 0].set_title('Tasks Completed per Iteration')
        self.axes[1, 0].set_xlabel('Iteration')
        self.axes[1, 0].set_ylabel('Tasks')

        # Bottom right — tasks completed
        self.axes[1, 1].plot(self.plot_iter, self.plot_critic_losses, color='orange')
        self.axes[1, 1].set_title('Average Critic Loss')
        self.axes[1, 1].set_xlabel('Iteration')
        self.axes[1, 1].set_ylabel('Critic Loss')

        plt.tight_layout()
        plt.pause(0.01)

env = VmasEnv(scenario=Environment(), num_envs=1, continuous_actions=True, max_steps=2000, device='cpu', n_agents=5)
ppo = PPO(env)
ppo.learn(total_time=1_000_000)
try:
    baseline_result = ppo.baseline(number_eps=100)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Evaluate failed: {e}")
print("Evaluation Results")
print(f"{'Number of total completions:'}{baseline_result['full_completions']}")
print(f"{'Full completion rate:'}{baseline_result['full_completion_rate']:.2f}%")
print(f"{'Average number of tasks completed:'}{baseline_result['avg_tasks_completed']:.2f}")
print(f"{'Average completion rate:'}{baseline_result['avg_completion_rate']:.2f}")
if baseline_result['avg_turnaround_mins']:
    print(f"Average turnaround time:       {baseline_result['avg_turnaround_mins']:.1f} minutes")