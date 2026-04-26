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


# Initiate the mountain car environment.
env = gym.make('MountainCar-v0')

# Write just TWO lines of code below this comment to train a DQN model for mountain car.
model = DQN("MlpPolicy", env, learning_rate=0.001, buffer_size=50000, learning_starts=100, batch_size=32, tau=1.0, gamma=0.99, train_freq=4, target_update_interval=500, exploration_fraction=0.1, exploration_initial_eps=1.0, exploration_final_eps=0.05, verbose=1)
model.learn(total_timesteps=50000, log_interval=4)

# Close the mountain car environment.
env.close()

# Write just ONE line of code below to save the DQN model that you have trained. YOU DON'T HAVE TO SUBMIT THIS MODEL.
model.save("MODEL1")

# Write just ONE line of code below this comment to call visualize_model_performance in order to test the performance of the trained model
visualize_model_performance(model)
