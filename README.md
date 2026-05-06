# Multi-Agent Reinforcement Learning Approach to Ground Handling Operations

## Description
A MAPPO implementation using VMAS to simulate airport ground handling 
turnaround operations. 5 agents operate ground handling vehicles to 
complete 6 tasks on an Airbus A320 apron.

## Requirements
- Python
- torch
- vmas
- torchrl
- tensordict
- matplotlib
- numpy

## Installation
```
pip install torch vmas torchrl tensordict matplotlib numpy
```

## File Structure
- `results_for_figure_22` - Displays episode results for figure 22 in the report
- `Main.py` — VMAS custom environment scenario
- `ppo.py` — MAPPO training script  
- `Network.py` — FeedForwardNN actor network
- `graph1.png`, `graph2.png`, `graph3.png`, `graph4.png` - Graph screenshots in order of appearance in report

## How to Run
- `python ppo.py` - To run main training loop
- `python Main.py` - To run a visualisation of environment


## Output
- Training progress printed each iteration showing reward, losses, 
  tasks completed and turnaround times
- Live training plots displayed during training
- Episode results saved to results.csv