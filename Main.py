import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Categorical
from typing import List, Optional
import numpy as np
import csv
import os

from vmas import make_env
from vmas.simulator.core import Agent, World, Landmark, Sphere, Box
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils, AGENT_OBS_TYPE, AGENT_REWARD_TYPE, AGENT_INFO_TYPE

from torchrl.envs.libs.vmas import VmasEnv
from torchrl.collectors import SyncDataCollector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal
from tensordict.nn import TensorDictModule, TensorDictSequential

# 0:baggage 1:fuel 2:catering 3:cleaning 4:water
vehicle_type_list = [0, 1, 2, 3, 4]
vehicle_type_dict = {
    0: {'name': 'baggage', 'width': 0.08, 'length': 0.04, 'color': Color.PURPLE},
    1: {'name': 'fuel', 'width': 0.06, 'length': 0.04, 'color': Color.GRAY},
    2: {'name': 'catering', 'width': 0.08, 'length': 0.04, 'color': Color.GREEN},
    3: {'name': 'cleaning', 'width': 0.04, 'length': 0.04, 'color': Color.YELLOW},
    4: {'name': 'water', 'width': 0.08, 'length': 0.04, 'color': Color.BLUE},
}
number_vehicle_types = len(vehicle_type_list)

# 0:cargo_unload 1:cargo_load 2:fuel 3:catering 4:cleaning 5:water
task_type_list = [0, 1, 2, 3, 4, 5]
task_type_dict = {
    0: {'name': 'cargo_unload', 'amount': 3, 'vehicle_type': 0, 'color': Color.LIGHT_GREEN},
    1: {'name': 'cargo_load', 'amount': 3, 'vehicle_type': 0, 'color': Color.LIGHT_GREEN},
    2: {'name': 'fuel', 'amount': 3, 'vehicle_type': 1, 'color': Color.LIGHT_GREEN},
    3: {'name': 'catering', 'amount': 3, 'vehicle_type': 2, 'color': Color.LIGHT_GREEN},
    4: {'name': 'cleaning', 'amount': 3, 'vehicle_type': 3, 'color': Color.LIGHT_GREEN},
    5: {'name': 'water', 'amount': 3, 'vehicle_type': 4, 'color': Color.LIGHT_GREEN},
}
number_task_types = len(task_type_list)

#define aircraft landmark dimensions
aircraft_color = Color.BLACK
aircraft_dimensions = [
    ('fuselage', 0.76, 0.08, aircraft_color),
    ('wing1', 0.14, 0.02, aircraft_color),('wing12', 0.14, 0.02, aircraft_color),
    ('wing2', 0.12, 0.04, aircraft_color),('wing22', 0.12, 0.04, aircraft_color),
    ('wing3', 0.1, 0.04, aircraft_color),('wing32', 0.1, 0.04, aircraft_color),
    ('wing4', 0.08, 0.02, aircraft_color),('wing42', 0.08, 0.02, aircraft_color),
    ('wing5', 0.1, 0.02, aircraft_color),('wing52', 0.1, 0.02, aircraft_color),
    ('wing6', 0.08, 0.04, aircraft_color),('wing62', 0.08, 0.04, aircraft_color),
    ('wing7', 0.06, 0.04, aircraft_color),('wing72', 0.06, 0.04, aircraft_color),
    ('wing8', 0.04, 0.02, aircraft_color),('wing82', 0.04, 0.02, aircraft_color),
    ('rear1', 0.1, 0.02, aircraft_color),('rear12', 0.1, 0.02, aircraft_color),
    ('rear2', 0.08, 0.02, aircraft_color),('rear22', 0.08, 0.02, aircraft_color),
    ('rear3', 0.06, 0.02, aircraft_color),('rear32', 0.06, 0.02, aircraft_color),
    ('rear4', 0.04, 0.02, aircraft_color),('rear42', 0.04, 0.02, aircraft_color),
]

#rewards
r_task_progress = 5.0
r_task_finished = 10.0
r_episode_complete = 20.0
r_enter_vehicle = 0.5
r_timestep = -0.005
r_collision = -0.5
r_unsafe = -0.05
r_progress = 1.0 #per distance to target

class Environment(BaseScenario):

    def make_world(self, batch_dim: int, device: torch.device, **kwargs) -> World:
        #define number of agents
        self.number_agents = kwargs.get('number_agents', 5)
        #define agent radius
        self.agent_radius = 0.01
        #define episode bonus flag to award once
        self.episode_complete_bonus = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        #define episode steps as 0
        self.episode_steps = torch.zeros(batch_dim, device=device)

        world = World(
            batch_dim = batch_dim,
            device = device,
            dt = 0.1,
            substeps = 10,
            drag = 0.25,
            dim_c = 0,
            #environment dimensions ranges from -1 to 1
            x_semidim = 1.0,
            y_semidim = 1.0
        )

        #define safe zones
        self.safe_zone = []
        #define spawn location area for agents
        spawn = Landmark(
            name = 'spawn',
            collide = False,
            shape = Box(width=0.1, length=0.16),
            color = Color.PURPLE
        )
        #append to safe zone list and add to world
        world.add_landmark(spawn); self.safe_zone.append(spawn)
        #define safe parking area for vehicles to spawn
        safe_park = Landmark(
            name = 'safe_park1',
            collide = False,
            shape = Box(width=0.24, length=0.55),
            color = Color.ORANGE
        )
        #append to safe zone list and add to world
        world.add_landmark(safe_park); self.safe_zone.append(safe_park)
        #define second safe parking area
        safe_park = Landmark(
            name = 'safe_park2',
            collide = False,
            shape = Box(width=0.60, length=0.40),
            color = Color.ORANGE
        )
        #append to safe zone list and add to world
        world.add_landmark(safe_park); self.safe_zone.append(safe_park)

        #define unsafe zones
        self.unsafe_zone = []
        unsafe = Landmark(
            name = 'no_parking',
            collide = False,
            shape = Box(width=0.16, length=0.24),
            color = Color.RED
        )
        world.add_landmark(unsafe); self.unsafe_zone.append(unsafe)
        #define unsafe zone
        unsafe = Landmark(
            name = 'unsafe_zone',
            collide = False,
            shape = Box(width=0.1, length=2.0),
            color = Color.RED
        )
        #append to unsafe list and add to world
        world.add_landmark(unsafe); self.unsafe_zone.append(unsafe)
        #define second unsafe zone
        unsafe = Landmark(
            name = 'unsafe_zone',
            collide = False,
            shape = Box(width=0.1, length=2.0),
            color = Color.RED
        )
        #append to unsafe list and add to world
        world.add_landmark(unsafe); self.unsafe_zone.append(unsafe)

        #define aircraft and airbridge
        self.aircraft = []
        for name, width, length, color in aircraft_dimensions:
            a = Landmark(
                name = name,
                collide = True if 'fuselage' in name.lower() else False,
                movable = False,
                shape = Box(length=length, width=width),
                color = color
            )
            #append to list and add to world
            world.add_landmark(a); self.aircraft.append(a)

        self.airbridge = []
        #define immovable airbridge
        a = Landmark(
            name = 'airbridge1',
            collide = True,
            shape = Box(width=0.32, length=0.04),
            color = Color.PINK
        )
        #append to list and add to world
        world.add_landmark(a); self.airbridge.append(a)
        #define airbridge agents can walk under
        a = Landmark(
            name = 'airbridge2',
            collide = False,
            shape = Box(width=0.04, length=0.2),
            color = Color.PINK
        )
        #append to list and add to world
        world.add_landmark(a); self.airbridge.append(a)

        #define agents and add to world
        for i in range(self.number_agents):
            agent = Agent(
                name = f'agent_{i}',
                collide = True,
                mass = 1.0,
                shape = Sphere(radius=self.agent_radius),
                max_speed = 0.03,
                color = Color.PURPLE,
                u_range = 1.0,
                collision_filter = lambda e: not isinstance(e, Agent)
            )
            world.add_agent(agent)

        #define vehicle landmark and add to world
        self.vehicles = []
        for i in range(number_vehicle_types):
            v_type = vehicle_type_list[i]
            v_detail = vehicle_type_dict[v_type]
            v = Landmark(
                name = f'{v_detail["name"]}_{i}',
                collide = False,
                shape = Box(length=v_detail['length'], width=v_detail['width']),
                color = v_detail['color']
            )
            world.add_landmark(v); self.vehicles.append(v)

        #define tasks and add to world
        self.tasks = []
        for i in range(number_task_types):
            t_type = task_type_list[i]
            t_detail = task_type_dict[t_type]
            t = Landmark(
                name = f'task_{t_detail["name"]}',
                collide = False,
                shape = Sphere(radius=0.02),
                color = Color.LIGHT_GREEN,
            )
            world.add_landmark(t); self.tasks.append(t)

       #define tracking
       #for each agent, fill with -1 initially for no vehicle occupied
        self.agent_vehicle = torch.full((batch_dim, self.number_agents), -1, dtype=torch.long, device=device)
        #for each vehicle, fill with vehicle type
        self.vehicle_types = torch.tensor(vehicle_type_list, dtype=torch.long, device=device).unsqueeze(0).expand(batch_dim, -1)
        #for each task, fill with False initially
        self.task_done = torch.zeros(batch_dim, number_task_types, dtype=torch.bool, device=device)
        #for each task, fill with vehicle type required
        self.task_type = torch.tensor([task_type_dict[i]['vehicle_type'] for i in task_type_list], dtype=torch.long, device=device).unsqueeze(0).expand(batch_dim, -1)
        #for each task, fill with required amount
        self.task_amounts = torch.tensor([task_type_dict[i]['amount'] for i in task_type_list], dtype=torch.long, device=device).unsqueeze(0).expand(batch_dim, -1).clone()
        #for each agent, fill with 0 initially
        self.previous_distance_to_target = torch.zeros(batch_dim, self.number_agents, dtype=torch.float32, device=device)
        return world

    def reset_world_at(self, env_index: Optional[int] = None):
        #define agent positions inside spawn area and set agent positions
        agent_position = torch.tensor([
            [-0.16, 0.88], [-0.14, 0.88], [-0.12, 0.88],
            [-0.16, 0.78], [-0.14, 0.78], [-0.12, 0.78]
        ], dtype=torch.float32, device=self.world.device)
        for i, agent in enumerate(self.world.agents):
            agent.set_pos(
                agent_position[i], batch_index=env_index)
            agent.set_vel(
                torch.zeros(2, device=self.world.device), batch_index=env_index)

        #define vehicle positions and set vehicle positions
        vehicle_positions = torch.tensor([
            [0.45, 0.20], [-0.65, -0.4], [0.7, -0.40],
            [0.55, 0.65], [-0.8, -0.40]
        ], dtype=torch.float32, device=self.world.device)
        for i, vehicle in enumerate(self.vehicles):
            vehicle.set_pos(
                vehicle_positions[i], batch_index=env_index)

        #define task positions and set task positions
        task_positions = torch.tensor([
            [0.04, 0.28], [0.04, 0.28], [-0.12, 0.52], [0.04, 0.70],
            [-0.04, 0.32], [-0.04, 0.45]
        ], dtype=torch.float32, device=self.world.device)
        for i, task in enumerate(self.tasks):
            task.set_pos(
                task_positions[i], batch_index=env_index)

        #define aircraft origin for all components
        aircraft_origin = torch.tensor([0.0, 0.4], dtype=torch.float32, device=self.world.device)
        #define aircraft component positions
        aircraft_offsets = torch.tensor([
            [0, 0],
            [0.05, 0.1], [-0.05, 0.1],
            [0.08, 0.09], [-0.08, 0.09],
            [0.12, 0.08], [-0.12, 0.08],
            [0.15, 0.07], [-0.15, 0.07],
            [0.17, 0.06], [-0.17, 0.06],
            [0.20, 0.05], [-0.20, 0.05],
            [0.24, 0.04], [-0.24, 0.04],
            [0.27, 0.03], [-0.27, 0.03],
            [0.05, -0.27], [-0.05, -0.27],
            [0.07, -0.28], [-0.07, -0.28],
            [0.09, -0.29], [-0.09, -0.29],
            [0.11, -0.3], [-0.11, -0.3]
        ], dtype=torch.float32, device=self.world.device)
        #aircraft positions computed from origin and component positions
        aircraft_positions = aircraft_origin + aircraft_offsets
        #set aircraft positions
        for i, aircraft in enumerate(self.aircraft):
            aircraft.set_pos(
                aircraft_positions[i], batch_index=env_index)

        #define airbridge positions and set airbridge positions
        airbridge_positions = torch.tensor([
            [-0.26, 0.84], [-0.14, 0.7]
        ], dtype=torch.float32, device=self.world.device)
        for i, airbridge in enumerate(self.airbridge):
            airbridge.set_pos(
                airbridge_positions[i], batch_index=env_index)

        #define safe zone positions and set safe zone positions
        safe_zone_positions = torch.tensor([
            [-0.14, 0.8], [0.5, 0.7], [0.575, 0.28]
        ], dtype=torch.float32, device=self.world.device)
        for i, safe in enumerate(self.safe_zone):
            safe.set_pos(
                safe_zone_positions[i], batch_index=env_index)

        #define unsafe zone positions and set unsafe zone positions
        unsafe_zone_positions = torch.tensor([
            [-0.15, 0.67], [0, 0.95], [0, -0.5]
        ], dtype=torch.float32, device=self.world.device)
        for i, unsafe in enumerate(self.unsafe_zone):
            unsafe.set_pos(
                unsafe_zone_positions[i], batch_index=env_index)

        #full reset of all environments
        if env_index is None:
            #all agents exit vehicles
            self.agent_vehicle.fill_(-1)
            #all tasks are reset and not done
            self.task_done.fill_(False)
            #all task amounts are reset
            self.task_amounts = torch.tensor([task_type_dict[i]['amount'] for i in task_type_list], dtype=torch.long, device=self.world.device).unsqueeze(0).expand(self.world.batch_dim, -1).clone()
            #episode bonus flag is false
            self.episode_complete_bonus.fill_(False)
            #all episode steps are set to 0
            self.episode_steps.fill_(0)
            #remove all task completed times
            self.time_info = torch.zeros(self.world.batch_dim, len(self.tasks), device=self.world.device)

        else:
            #all agents in env_index environment exit vehicles
            self.agent_vehicle[env_index].fill_(-1)
            #all tasks in env_index environment are reset and not done
            self.task_done[env_index].fill_(False)
            #all tasks in env_index environment amounts are reset
            self.task_amounts[env_index] = torch.tensor([task_type_dict[i]['amount'] for i in task_type_list], dtype=torch.long, device=self.world.device)
            #episode bonus flag in env_index environment is false
            self.episode_complete_bonus[env_index] = False
            #all episode steps in env_index environment are set to 0
            self.episode_steps[env_index] = 0
            #remove all task completed times in env_index environment
            self.time_info[env_index] = 0

    def observation(self, agent: Agent) -> Tensor:
        #get agent index in the world
        index = self._agent_index(agent)
        #get the dimension size
        batch_dim = self.world.batch_dim
        #get current agent position
        own_position = agent.state.pos
        #get current agent velocity
        own_velocity = agent.state.vel
        #get agent vehicle index if occupied, -1 if not
        own_vehicle = self.agent_vehicle[:, index]
        #get vehicle type if occupied, -1 if not
        held_type = torch.where(
            own_vehicle >= 0,
            self.vehicle_types.gather(1, own_vehicle.clamp(min=0).unsqueeze(-1)).squeeze(-1),
            torch.full((batch_dim,), -1, device=self.world.device))
        #get vehicle one-hot encoding
        held_one_hot = self._type_onehot(held_type)

        #define vehicle observation list
        vehicle_obs = []
        #for each vehicle, get relative position, vehicle one-hot encoding from type and if its occupied, then add to list
        for i, vehicle in enumerate(self.vehicles):
            relative_position = vehicle.state.pos - own_position
            vehicle_type = self.vehicle_types[:, i]
            vehicle_onehot = self._type_onehot(vehicle_type)
            occupied = (self.agent_vehicle == i).any(dim=1).float().unsqueeze(-1)
            vehicle_obs.append(torch.cat([relative_position, vehicle_onehot, occupied], dim=-1))
        vehicle_obs = torch.cat(vehicle_obs, dim=-1)

        #define task observation list
        task_obs = []
        #for each task, get relative position, task one-hot encoding from type and if its completed, then add to list
        for i, task in enumerate(self.tasks):
            relative_position = task.state.pos - own_position
            task_type = self.task_type[:, i]
            task_onehot = self._type_onehot(task_type)
            done = self.task_done[:, i].float().unsqueeze(-1)
            task_obs.append(torch.cat([relative_position, task_onehot, done], dim=-1))
        task_obs = torch.cat(task_obs, dim=-1)

        #define other agent observation list
        other_obs = []
        #for each agent, get relative position, vehicle one-hot encoding from type, then add to list
        for i, other in enumerate(self.world.agents):
            if i == index: continue
            relative_position = other.state.pos - own_position
            vehicle = self.agent_vehicle[:, i]
            vehicle_type = torch.where(
                vehicle >= 0, self.vehicle_types.gather(1, vehicle.clamp(min=0).unsqueeze(-1)).squeeze(-1),
                torch.full((batch_dim,), -1, device=self.world.device))
            vehicle_onehot = self._type_onehot(vehicle_type)
            other_obs.append(torch.cat([relative_position, vehicle_onehot], dim=-1))
        other_obs = torch.cat(other_obs, dim=-1)

        #concatenate observation and return
        return torch.cat([own_position, own_velocity, own_vehicle.unsqueeze(-1),
                          held_one_hot, vehicle_obs, task_obs, other_obs], dim=-1)

    def reward(self, agent: Agent) -> Tensor:
        #get agent index
        index = self._agent_index(agent)
        if index == 0:
            #increase episode step once per step
            self.episode_steps += 1
            #for each vehicle
            for vehicle_id, vehicle in enumerate(self.vehicles):
                #for each agent
                for agent_idx, a in enumerate(self.world.agents):
                    #check if agent vehicle matches vehicle
                    occupied = self.agent_vehicle[:, agent_idx] == vehicle_id
                    #if occupied, update vehicle position to agent position
                    if occupied.any():
                        vehicle.state.pos[occupied] = a.state.pos[occupied]
        batch_dim = self.world.batch_dim
        #set rewards to 0
        reward = torch.zeros(batch_dim, device=self.world.device)

        #give timestep reward
        reward += r_timestep
        #compute distance to current target
        current_distance_to_target = self._distance_to_target(index)
        #compute and award reward based on previous and current distance difference
        reward += r_progress * (self.previous_distance_to_target[:, index] - current_distance_to_target)
        #change current distance to previous distance for next step
        self.previous_distance_to_target[:, index] = current_distance_to_target
        #add aircraft and airbridge landmarks into obstacles
        obstacles = self.aircraft + self.airbridge
        #for each landmark in obstacles, if collisions are enabled
        for o in obstacles:
            if not o.collide: continue
            #compute distance from agent
            distance = torch.norm(agent.state.pos - o.state.pos, dim=-1)
            #collision occurs if within 0.08
            collision = distance < 0.08
            #give collision reward if true
            reward[collision] += r_collision
        #for each unsafe zone, if not no_parking
        for unsafe in self.unsafe_zone:
            if 'no_parking' in unsafe.name: continue
            #compute distance from agent
            distance = torch.norm(agent.state.pos - unsafe.state.pos, dim=-1)
            #calculate half length and width as center point halves these.
            length = unsafe.shape.length / 2
            width = unsafe.shape.width / 2
            #compute position
            position = agent.state.pos - unsafe.state.pos
            #if agent is within half length and width, give unsafe reward
            in_unsafe_x = position[:, 0].abs() < length
            in_unsafe_y = position[:, 1].abs() < width
            in_area = in_unsafe_x & in_unsafe_y
            reward[in_area] += r_unsafe
        #get current agent position
        position = agent.state.pos
        #compute distance from boundary
        boundary_dist = torch.minimum(
            torch.minimum(position[:, 0] + 1.0, 1.0 - position[:, 0]),
            torch.minimum(position[:, 1] + 1.0, 1.0 - position[:, 1]))
        #if within 0.05, give collision reward
        near_wall = boundary_dist < 0.05
        reward[near_wall] += r_collision
        #get current vehicle index, -1 if no vehicle
        current_vehicle = self.agent_vehicle[:, index]
        no_vehicle = current_vehicle < 0
        #for each vehicle
        for i, vehicle in enumerate(self.vehicles):
            #compute distance to vehicle
            distance_to_vehicle = torch.norm(agent.state.pos - vehicle.state.pos, dim=-1)
            #if within 0.2
            close = distance_to_vehicle < 0.2
            #if not occupied
            unoccupied = ~(self.agent_vehicle == i).any(dim=-1)
            #if agent not in vehicle and within 0.02 and unoccupied
            board = no_vehicle & close & unoccupied
            #board vehicle
            if board.any():
                #set agent occupied in vehicle
                self.agent_vehicle[board, index] = i
                #get vehicle type boarded
                vehicle_type = self.vehicle_types[board, i]
                #get task type for vehicle boarded
                task_type = self.task_type[board]
                #check if task is done
                tasks_done = self.task_done[board]
                #check if task matches and is not complete
                type_match = vehicle_type.unsqueeze(-1) == task_type
                finished = (type_match & ~tasks_done).any(dim=-1)
                #give reward for entering vehicle that has incomplete task
                reward[board] += torch.where(finished,
                                             torch.tensor(r_enter_vehicle, device=self.world.device),
                                             torch.tensor(0.0, device=self.world.device))
        #get current vehicle index, -1 if none
        current_vehicle_now = self.agent_vehicle[:, index]
        in_vehicle = current_vehicle_now >= 0
        #for each task
        for i, task in enumerate(self.tasks):
            #check if task is not done
            task_not_done = ~self.task_done[:, i]
            #if task is baggage_load, baggage_unload must be complete first
            if i == 1:
                previous_task_done = self.task_done[:, 0]
                task_not_done = task_not_done & previous_task_done
            #get distance to task
            distance_to_task = torch.norm(agent.state.pos - task.state.pos, dim=-1)
            #close if within 0.2
            close = distance_to_task < 0.2
            held_clamp = current_vehicle_now.clamp(min=0)
            #get type of vehicle held
            held_type_now = self.vehicle_types[torch.arange(batch_dim), held_clamp]
            #get task type
            task_type_now = self.task_type[:, i]
            #check if vehicle and task match
            type_match = held_type_now == task_type_now
            #complete task if in vehicle, in range, not complete and type matches
            complete = in_vehicle & close & task_not_done & type_match
            #if complete
            if complete.any():
                #reduce amount by 1
                self.task_amounts[complete, i] -= 1
                #give task progress reward
                reward[complete] += r_task_progress
                #check if task has finished
                finished = self.task_amounts[complete, i] == 0
                #task is done if finished
                self.task_done[complete, i] = finished
                #give task finished reward if task has finished
                reward[complete] += torch.where(finished,
                    torch.tensor(r_task_finished, device=self.world.device),
                    torch.tensor(0.0, device=self.world.device))
                #get batch indices of environments that completed task
                complete_index = complete.nonzero(as_tuple=True)[0]
                #convert finished flags to batch indices
                finished = complete_index[finished]
                #record episode step into time_info for completed environments
                if finished.numel() > 0:
                    self.time_info[finished, i] = self.episode_steps[finished].float()
        #check if all tasks have finished
        all_task_done = self.task_done.all(dim=-1)
        #episode is completed if all tasks are done and episode bonus has not been awarded
        episode_completed = all_task_done & ~self.episode_complete_bonus
        #give episode complete reward to agent
        reward[episode_completed] += r_episode_complete
        #change episode bonus flag to true
        self.episode_complete_bonus[episode_completed] = True
        return reward

    def info(self, agent: Agent) -> dict:
        index = self._agent_index(agent)
        return {
            'task_done': self.task_done.float().sum(dim=-1),
            'in_vehicle': (self.agent_vehicle[:, index] >= 0).float(),
            'distance_to_target': self._distance_to_target(index),
            'episode_step': self.episode_steps,
            'task_completed': self.task_done.sum(dim=-1).float(),
        }

    #shows interface of environment
    def extra_render(self, env_index: int = 0):
        from vmas.simulator import rendering
        geoms = []
        for i, agent in enumerate(self.world.agents):
            vehicle_index = self.agent_vehicle[env_index, i].item()
            if vehicle_index >= 0:
                vehicle_type = self.vehicle_types[env_index, vehicle_index].item()
                for j, task in enumerate(self.tasks):
                    if self.task_type[env_index, j].item() == vehicle_type and not self.task_done[env_index, j].item():
                        line = rendering.Line(
                            agent.state.pos[env_index],
                            self.tasks[vehicle_index].state.pos[env_index]
                        )
                        line.set_color(0.2, 0.8, 0.2)
                        geoms.append(line)
                        break
        return geoms

    #returns agent index from world
    def _agent_index(self, agent: Agent) -> int:
        return self.world.agents.index(agent)

    #returns one-hot encoding
    def _type_onehot(self, type_ids: Tensor) -> Tensor:
        #get batchsize
        batch_dim = type_ids.shape[0]
        #create tensor of zeros, shape of batch size and vehicle types
        oh = torch.zeros(batch_dim, number_vehicle_types, device=type_ids.device)
        #true for valid vehicle, -1 for no vehicle
        valid = type_ids >= 0
        #fill in only for valid vehicles, other is 0
        oh[valid] = torch.nn.functional.one_hot(type_ids[valid].long(), num_classes=number_vehicle_types).float()
        return oh

    def _distance_to_target(self, agent_index: int) -> Tensor:
        #get batch size
        batch_dim = self.world.batch_dim
        #get agent object
        agent = self.world.agents[agent_index]
        #get vehicle index occupied by agent
        current_vehicle = self.agent_vehicle[:, agent_index]
        #fill each batch size with 999
        distance = torch.full((batch_dim,), 999.0, device=self.world.device)
        #check if in vehicle or not in vehicle
        no_vehicle = current_vehicle < 0
        in_vehicle = ~no_vehicle
        #if not in vehicle
        if no_vehicle.any():
            #compute distance to each vehicle
            distance_to_vehicle = torch.stack([
                torch.norm(agent.state.pos - vehicle.state.pos, dim=-1) for vehicle in self.vehicles
            ], dim=-1)
            #get closest vehicle to agent
            min_v_distance = distance_to_vehicle.min(dim=-1).values
            #put closest distance for vehicle into distance for agent
            distance[no_vehicle] = min_v_distance[no_vehicle]
        #if agent in vehicle
        if in_vehicle.any():
            held_vehicle = current_vehicle.clamp(min=0)
            #get vehicle type of held vehicle
            held_type = self.vehicle_types[torch.arange(batch_dim), held_vehicle]
            #for each task
            for i, task in enumerate(self.tasks):
                #get vehicle type for task
                task_type = self.task_type[:, i]
                #if vehicle type and task type are the same
                type_match = held_type == task_type
                #if task is not finished
                not_finished = ~self.task_done[:, i]
                #closest task if in vehicle, task matches and not finished
                closest_task = in_vehicle & type_match & not_finished
                #if true, get closest task
                if closest_task.any():
                    d = torch.norm(agent.state.pos - task.state.pos, dim=-1)
                    distance[closest_task] = torch.minimum(distance[closest_task], d[closest_task])
        return distance



if __name__ == "__main__":
    env = VmasEnv(scenario=Environment(), num_envs= 1, continuous_actions=True, max_steps=1000, device="cpu", render_mode="human", n_agents=5, n_obstacles=4)
    tensordict = env.reset()
    while True:
        tensordict = env.rand_step(tensordict)
        env.render()
        if tensordict.get('done').any():
            tensordict = env.reset()
