import os
import glob
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

# Import the custom environment from the local file
# The user's uploaded file is named environment.py and contains BasketballEnv
from environment import BasketballEnv as GameEnv

# --- Configuration ---
# Directories for saving logs and models
LOG_DIR = "tensorboard_logs/"
CHECKPOINT_DIR = "checkpoints/"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Training parameters
TOTAL_TIMESTEPS = 1_500_00
CHECKPOINT_FREQ = 30_000 # Save a checkpoint every 10,000 steps
FINAL_MODEL_PATH = "final_model.zip"


def find_latest_checkpoint(checkpoint_dir):
    """
    Finds the path to the latest checkpoint in a directory.

    Args:
        checkpoint_dir (str): The directory where checkpoints are saved.

    Returns:
        str or None: The path to the latest checkpoint file, or None if no checkpoints are found.
    """
    # Use glob to find all checkpoint files, which are saved as .zip
    list_of_files = glob.glob(os.path.join(checkpoint_dir, "*.zip"))
    if not list_of_files:
        return None

    # The checkpoints are named like 'rl_model_10000_steps.zip'.
    # We can sort them numerically by extracting the step count.
    def get_step_from_filename(filename):
        # Extracts the step number from the filename, e.g., 'rl_model_10000_steps.zip' -> 10000
        basename = os.path.basename(filename)
        try:
            # Split by '_' and take the second to last element
            return int(basename.split('_')[-2])
        except (ValueError, IndexError):
            # Return -1 for any files that don't match the pattern
            return -1

    latest_checkpoint = max(list_of_files, key=get_step_from_filename)
    # Check if the found file is a valid checkpoint file
    if get_step_from_filename(latest_checkpoint) == -1:
        return None

    return latest_checkpoint

def main():
    """
    Main function to set up and run the training process.
    """
    print("Initializing environment...")
    # Using make_vec_env is a good practice for SB3, even for a single environment
    env = make_vec_env(GameEnv, n_envs=1)

    # 1. Configure Checkpoint Callback
    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=CHECKPOINT_DIR,
        name_prefix="rl_model"
    )

    # 2. Check for the latest checkpoint to resume training
    latest_checkpoint = find_latest_checkpoint(CHECKPOINT_DIR)
    reset_timesteps = True
    
    if latest_checkpoint:
        print(f"Resuming training from checkpoint: {latest_checkpoint}")
        # Load the model from the checkpoint
        model = PPO.load(latest_checkpoint, env=env, tensorboard_log=LOG_DIR)
        # Set reset_num_timesteps to False to continue the timestep count
        reset_timesteps = False
    else:
        print("Starting a new training session.")
        # If no checkpoint is found, create a new PPO model
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=LOG_DIR,
            learning_rate=0.0003,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
        )

    # 3. Train the agent
    print(f"Training for {TOTAL_TIMESTEPS} timesteps...")
    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
            reset_num_timesteps=reset_timesteps
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        # 4. Save the final model
        print(f"Saving final model to {FINAL_MODEL_PATH}")
        model.save(FINAL_MODEL_PATH)
        env.close()
        print("Training complete.")

if __name__ == '__main__':
    main()
