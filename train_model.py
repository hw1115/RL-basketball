import gymnasium as gym
from stable_baselines3 import PPO
import os

# Import the custom environment class from the local file
# The environment must be registered with Gymnasium for the spec to be set correctly.
from environment import BasketballEnv

# --- Script Configuration ---
MODEL_PATH = "final_model.zip"
NUM_EPISODES = 10

# --- Register the custom environment ---
# This ensures gym.make() can find and properly set up the environment.
try:
    gym.register(
        id='BasketballEnv-v0',
        entry_point='environment:BasketballEnv',
    )
except gym.error.UnregisteredEnv:
    # This means the environment is already registered, so we can ignore the error
    pass

# --- Main Evaluation Script ---
def main():
    # Check if the model file exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        return

    # Create the environment using gym.make().
    # This is the recommended way to instantiate a registered environment
    # and ensures the `spec` attribute is correctly populated.
    try:
        env = gym.make("BasketballEnv-v0", render_mode="human")
    except Exception as e:
        print(f"Error: Could not create the environment.")
        print(f"Details: {e}")
        return

    print("--- Loading and Evaluating PPO Agent ---")
    print(f"Loaded environment: {env.spec.id}")

    # Load the pre-trained PPO model
    try:
        model = PPO.load(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error: Could not load the model from '{MODEL_PATH}'.")
        print(f"Details: {e}")
        env.close()
        return

    # Run the agent for the specified number of episodes
    for episode in range(1, NUM_EPISODES + 1):
        obs, info = env.reset()
        done = False
        total_reward = 0
        
        # Loop until the episode is terminated or truncated
        while not done:
            # Predict the action using the loaded model
            action, _states = model.predict(obs, deterministic=True)

            # Take a step in the environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Sum up the rewards
            total_reward += reward

            # Render the environment to display the game window
            env.render()
            
            # Check if the episode is done
            done = terminated or truncated

        # Print the total reward for the episode
        print(f"Episode {episode}/{NUM_EPISODES} finished with total reward: {total_reward:.2f}")

    # Close the environment after the evaluation loop is complete
    env.close()
    print("Evaluation complete. Environment closed.")

if __name__ == "__main__":
    main()
