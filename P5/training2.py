import numpy as np
import gymnasium as gym
import pygame
# Write just ONE line of code below this comment to import DQN from stable baseline
from stable_baselines3 import DQN

def visualize_model_performance(model):
    env = gym.make('MountainCar-v0', render_mode='human')
    
    x, _ = env.reset()
    total_reward = 0
    terminated, truncated = False, False
    while not(terminated) and not(truncated):
        action, _ = model.predict(x)
        x, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
    
    print('Total reward = {}'.format(total_reward))
    env.close()
    # pygame.display.quit() # Use this line when the display screen is not going away
        


class Custom_Wrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)


    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        
        # Extract position and velocity from observation
        position = observation[0]  
        velocity = observation[1]  
        
        if position > -0.5:  # Closer to goal
            position_reward = position + 0.5  # Will be 0 to 1.0
        else:
            position_reward = 0  # No reward for far positions
        
        #Component 2- Speed reward (using absolute value as suggested)
        speed_reward = abs(velocity)
        
        #Component 3- Time penalty
        time_penalty = -1  # Same as original penalty
        
        # Weighted combination 
        modified_reward = (
            10.0 * position_reward +   # Strong weight on position
            5.0 * speed_reward +       # Moderate weight on speed
            0.2 * time_penalty         # Small weight on penalty
        )        
        # large bonus reward if goal is reached
        if terminated and position >= 0.5:
            modified_reward += 100.0  

        # these are debugging statements, ignore
        # if hasattr(self, 'step_count'):
        #     self.step_count += 1
        # else:
        #     self.step_count = 1
            
        # if self.step_count % 50 == 0:  # Print every 50 steps
        #     print(f"Step {self.step_count}: pos={position:.3f}, vel={velocity:.3f}, reward={modified_reward:.3f}")
        
        return observation, modified_reward, terminated, truncated, info

# Initiate the mountain car environment.
env = gym.make('MountainCar-v0')

# Write just one line of code below this comment to create a modified environment using Custom_Wrapper class.
wrapped_env = Custom_Wrapper(env)

# Write just TWO lines of code below this comment to train a DQN model for mountain car.
model = DQN("MlpPolicy", wrapped_env, learning_rate=0.0004, buffer_size=100000, learning_starts=1000, batch_size=128, tau=1.0, train_freq=4, gradient_steps=1, target_update_interval=1000, exploration_fraction=0.3, exploration_initial_eps=1.0, exploration_final_eps=0.01, policy_kwargs=dict(net_arch=[64, 64]), verbose=1)
model.learn(total_timesteps=200000, log_interval=100)

# Close the mountain car environment.
wrapped_env.close()

# Write just ONE line of code below to save the DQN model that you have trained.
# YOU HAVE TO SUBMIT THIS MODEL. THE NAME OF THE MODEL MUST BE MODEL2.
# THE MODEL THAT YOU SUBMIT MUST NOT EXCEED 1 MB. ELSE ZERO FOR SECTION 4.
model.save("MODEL2")

# Write just ONE line of code below this comment to call visualize_model_performance in order to test the performance of the trained model
visualize_model_performance(model)
