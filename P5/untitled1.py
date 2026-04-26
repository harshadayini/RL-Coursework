import numpy as np
import gymnasium as gym
import pygame
from RobotNavigation import RobotNavigationEnv
from stable_baselines3.common.callbacks import BaseCallback
# Imported the libraries which I think are useful. You can import the rest.
from stable_baselines3 import PPO, SAC, TD3, A2C, DQN
import os


class LoggingAndSavingCallback(BaseCallback):
    def __init__(self, test_period, test_count, verbose=0):
        super().__init__(verbose)
        # test_period is the number of time steps (env.step()) after which we
        # want to test the model. You also have to save the latest model every
        # test_period.
        
        # test_count is the number of episodes for which we want to test the model.
        
        self.test_period = test_period
        self.test_count = test_count
        
        # You can declare other variables here that are required to do the
        # tasks mentioned in _on_step() function.
        self.episode_rewards = []
        self.current_episode_reward = 0
        self.training_log = []
        self.testing_log = []
        self.best_avg_reward = -np.inf
        

    def _on_step(self) -> bool:
        
        # This function should do the following:
        #  1. Calculate the sum of reward of every episode and save it in a
        #     .npy file named training_log.npy during training. This MUST be
        #     done in the end of every episode. To do this, you can access the
        #     reward of the current time step using self.locals['rewards'][0]
        #     and you can check if the current episode is terminated/truncated
        #     using self.locals['dones'][0].
        #
        #  2. Every self.test_period time steps:
        #      2.a. Save the latest model as LATEST_MODEL. You can access the
        #           latest model using self.model. 
        #
        #      2.b. Test the latest model by calculating the average sum reward
        #           of the latest model over self.test_count episodes. After
        #           calculating average sum of reward, append this latest test
        #           result to a .npy file named testing_log.npy. Also, if the
        #           average sum of reward is highest till now, save the latest
        #           model as BEST_MODEL.
        #
        #           VERY IMPORTANT: While testing, you need to initiate a LOCAL
        #           robot navigation environment here. You MUST NOT use the
        #           environment that you initiated for training for testing
        #           purposes.
        
        # Part 1: Track episode rewards
        self.current_episode_reward += self.locals['rewards'][0]
        
        if self.locals['dones'][0]:
            # Episode ended, save the reward
            self.training_log.append(self.current_episode_reward)
            np.save('training_log.npy', np.array(self.training_log))
            self.current_episode_reward = 0
        
        # Part 2: Test and save every test_period steps
        if self.num_timesteps > 0 and self.num_timesteps % self.test_period == 0:
            # 2.a. Save latest model
            self.model.save("LATEST_MODEL")
            
            # 2.b. Test the model
            test_env = RobotNavigationEnv()
            test_rewards = []
            
            for _ in range(self.test_count):
                obs, _ = test_env.reset()
                done = False
                episode_reward = 0
                
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = test_env.step(action)
                    episode_reward += reward
                    done = terminated or truncated
                
                test_rewards.append(episode_reward)
            
            test_env.close()
            
            # Calculate average reward
            avg_reward = np.mean(test_rewards)
            self.testing_log.append(avg_reward)
            np.save('testing_log.npy', np.array(self.testing_log))
            
            # Save best model if this is the best so far
            if avg_reward > self.best_avg_reward:
                self.best_avg_reward = avg_reward
                self.model.save("BEST_MODEL")
            
        return True # This MUST return True unless you want the training to stop.


# Initiate the robot navigation environment.
env = RobotNavigationEnv()


# Initiate an instance of the LoggingAndSavingCallback. Desription of test_period
# and test_count are there in _init__ function of LoggingAndSavingCallback.
test_period = 20000   # Default value. You can change it.
test_count = 10       # Default value. You can change it.
callback = LoggingAndSavingCallback(test_period, test_count)


# The code that you use to train the RL agent for the robot navigation environment
# goes below this line. The total number of lines is unlikely to be more than 10.
model = PPO("MlpPolicy", env, learning_rate=0.0003, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, verbose=1)
model.learn(total_timesteps=500000, callback=callback)


# Close the robot navigation environment.
env.close()


# Write just ONE line of code below to save the model that you have trained.
# YOU HAVE TO SUBMIT THIS MODEL. THE NAME OF THE MODEL MUST BE MODEL3.
model.save("MODEL3")