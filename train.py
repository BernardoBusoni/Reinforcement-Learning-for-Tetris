import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import random
import torch
import torch.optim as optim
import numpy as np


from src.environment import TetrisEnv
from src.model import DQN
from src.memory import ReplayBuffer
from src.agent import select_action, compute_dqn_loss, update_target_network_hard, get_epsilon
from src.rewards import get_shaped_reward
from src.utils import set_seed, get_device, save_checkpoint_video

# --- CONFIGURAZIONE PERCORSI ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "training_checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# --- IPERPARAMETRI ---
TOTAL_EPISODES = 10_000
WARMUP_STEPS = 5_000
REPLAY_CAPACITY = 20_000
BATCH_SIZE = 256
TRAIN_FREQ = 200
TARGET_UPDATE_FREQ = 3_000
MAX_GRAD_NORM = 1.0
GAMMA = 0.99
LEARNING_RATE = 0.00025
EPS_START = 1.0
EPS_END = 0.001
EPS_DECAY_EPISODES = 600 #int(0.2 * TOTAL_EPISODES)

# --- REWARD WEIGHTS ---
REWARD_WEIGHTS = {
    "lines": [0.0, 0.1, 0.4, 0.9, 1.6],
    "holes": 0.02,
    "height": 0.001,
    "bumpiness": 0.001,
    "death": 1.0
}

# Configurazione Log
PRINT_EVERY = 100  # Ogni quanti episodi stampare a video
SAVE_EVERY = 500  # Ogni quanti episodi salvare checkpoint e video

def train():
    # 1. Setup Iniziale
    set_seed(42)
    device = get_device()
    print(f"Avvio Training su device: {device}")
    

    # 2. Inizializzazione Ambiente e Reti
    env = TetrisEnv(seed=42)
    
    policy_net = DQN().to(device)
    target_net = DQN().to(device)
    update_target_network_hard(policy_net, target_net)
    
    optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    buffer = ReplayBuffer(capacity=REPLAY_CAPACITY)

    # 3. Variabili di monitoraggio
    env_step = 0
    start_time = time.time()
    
    # Liste per logging
    recent_rewards = []
    recent_losses = []
    
    # Variabili temporanee per l'episodio
    completed_lines = 0

    # --- FASE 1: WARMUP ---
    print(f"Inizio Warmup ({WARMUP_STEPS} steps)...")
    env.reset()
    
    while len(buffer) < WARMUP_STEPS:
        current_piece = env.get_piece_by_id(env.get_current_piece_id())
        placements = env.get_valid_placements(env.board, current_piece)
        
        if not placements:
            env.reset()
            continue

        action = random.choice(placements)
        p_id = env.get_current_piece_id()
        old_b = env.board.copy()

        # Simuliamo la board dopo il piazzamento
        cand_state = env.simulate_board_after_placement(old_b, action["piece"], (action["y"], action["x"]))

        _, _, done, info = env.execute_placement(action["rot"], action["x"])
        l_cl = info.get('lines', 0)
        reward = get_shaped_reward(old_b, env.board, l_cl, done, REWARD_WEIGHTS)

        # Salviamo cand_state come stato corrente
        buffer.push(cand_state, action["action_id"], reward, env.board.copy(), done, p_id, env.get_current_piece_id())
        
        if done: env.reset()

    print("Warmup Completato. Inizio Allenamento...")

    # --- FASE 2: TRAINING LOOP ---
    episode = 0
    env.reset()
    episode_reward = 0.0

    while episode < TOTAL_EPISODES:
        epsilon = get_epsilon(episode, EPS_START, EPS_END, EPS_DECAY_EPISODES)

        # Partite "pazze"
        if epsilon == EPS_END and (episode - 10) % 100 < 5:
            epsilon = 0.50

        current_piece = env.get_piece_by_id(env.get_current_piece_id())
        placements = env.get_valid_placements(env.board, current_piece)

        if not placements:
            # Caso Morte (nessuno spazio per spawnare o muovere)
            done = True
            shaped_reward = -REWARD_WEIGHTS["death"]
            
            # Salvataggio morte
            buffer.push(env.board, 0, shaped_reward, env.board, True, env.get_current_piece_id(), 0)
        
        else:
            # Selezione azione
            action = select_action(env, policy_net, placements, epsilon, device)
            
            p_id = env.get_current_piece_id()
            old_b = env.board.copy()

            cand_state = env.simulate_board_after_placement(old_b, action["piece"], (action["y"], action["x"]))

            _, _, done, info = env.execute_placement(action["rot"], action["x"])

            l_cl = info.get('lines', 0)
            completed_lines += l_cl
            shaped_reward = get_shaped_reward(old_b, env.board, l_cl, done, REWARD_WEIGHTS)

            buffer.push(cand_state, action["action_id"], shaped_reward, env.board.copy(), done, p_id, env.get_current_piece_id())

        episode_reward += shaped_reward
        env_step += 1

        # Aggiornamento policy network
        if env_step % TRAIN_FREQ == 0 and len(buffer) >= BATCH_SIZE:
            s_t, a_t, r_t, n_s_np, d_t, n_p_np = buffer.sample(BATCH_SIZE, device)

            loss = compute_dqn_loss(policy_net, target_net, s_t, r_t, n_s_np, n_p_np, d_t, GAMMA, device, env)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            
            recent_losses.append(loss.item())

        # Aggiornamento target network
        if env_step % TARGET_UPDATE_FREQ == 0:
            update_target_network_hard(policy_net, target_net)

        # Fine episodio
        if done:
            episode += 1
            recent_rewards.append(episode_reward)

            # Logging periodico
            if episode % PRINT_EVERY == 0:
                speed = env_step / max(1e-9, time.time() - start_time)
                avg_rew = np.mean(recent_rewards[-PRINT_EVERY:]) if recent_rewards else 0
                avg_loss = np.mean(recent_losses[-PRINT_EVERY:]) if recent_losses else 0
                avg_lines = completed_lines / PRINT_EVERY
                
                print(f"Ep: {episode} | Rew: {avg_rew:.2f} | Avg_Lines: {avg_lines:.4f} | Loss: {avg_loss:.4f} | Eps: {epsilon:.3f} | {speed:.1f} st/s")
                
                # Reset contatori parziali
                completed_lines = 0

            # Salvataggio Checkpoint e Video
            if episode % SAVE_EVERY == 0:
                # 1. Salva Modello
                torch.save(policy_net.state_dict(), os.path.join(CHECKPOINT_DIR, f"model_ep_{episode}.pth"))
                
                # 2. Salva Video
                try:
                    video_path = os.path.join(CHECKPOINT_DIR, f"video_ep_{episode}.mp4")
                    save_checkpoint_video(env, policy_net, device, video_path)
                except Exception as e:
                    print(f"Salvataggio video fallito: {e}")

            env.reset()
            episode_reward = 0.0

    # Salvataggio Finale
    print("Training Completato.")
    torch.save(policy_net.state_dict(), os.path.join(CHECKPOINT_DIR, "dqn_tetris_final.pth"))

if __name__ == "__main__":
    train()