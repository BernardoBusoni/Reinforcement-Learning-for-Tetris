import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import random
import copy
import itertools
import numpy as np
import torch
import torch.optim as optim

from src.environment import TetrisEnv
from src.model import DQN
from src.memory import ReplayBuffer
from src.agent import select_action, compute_dqn_loss, update_target_network_hard, get_epsilon
from src.rewards import get_shaped_reward
from src.utils import set_seed, get_device, plot_final_comparison

# --- CONFIGURAZIONE PERCORSI ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "validation_checkpoints")
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- IPERPARAMETRI ---
TOTAL_EPISODES = 2_000
WARMUP_STEPS = 5_000
REPLAY_CAPACITY = 20_000
BATCH_SIZE = 256
TRAIN_FREQ = 200
TARGET_UPDATE_FREQ = 1_500
GAMMA = 0.99
LEARNING_RATE = 0.00025
MAX_GRAD_NORM = 1.0

# --- PARAMETRI EPSILON ---
EPS_START = 1.0
EPS_END = 0.001
EPS_DECAY_EPISODES = 600 #int(0.2 * TOTAL_EPISODES)

# --- GRIGLIA DI VALIDAZIONE REWARD ---
SHAPE_LINE_REWARD_TABLE = [0.0, 0.1, 0.4, 0.9, 1.6]
HOLES_LIST = [0.01, 0.02]
HEIGHT_LIST = [0.0005, 0.001]
BUMP_LIST = [0.002, 0.0002]

def run_validation():
    # 1. Setup Iniziale
    set_seed(42)
    device = get_device()
    print(f"Avvio Validation su device: {device}")
    print(f"Salvataggio grafici in: {RESULTS_DIR}\n")

    # Generazione combinazioni
    combinazioni = list(itertools.product(HOLES_LIST, HEIGHT_LIST, BUMP_LIST))
    all_results = {}

    for i, (w_h, w_ht, w_b) in enumerate(combinazioni):
        test_label = f"H:{w_h}_Ht:{w_ht}_B:{w_b}"
        
        # Configurazione rewards
        current_weights = {
            "lines": SHAPE_LINE_REWARD_TABLE,
            "holes": w_h,
            "height": w_ht,
            "bumpiness": w_b,
            "death": 1.0
        }

        print(f"\n--- TEST {i+1}/{len(combinazioni)}: {test_label} ---")

        # Inizializzazione per ogni test (Reset completo modello e ambiente)
        env = TetrisEnv(seed=42)
        policy_net = DQN().to(device)
        target_net = copy.deepcopy(policy_net).to(device)
        
        optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
        buffer = ReplayBuffer(REPLAY_CAPACITY)

        # --- 1. WARMUP ---
        # Riempimento buffer con mosse casuali
        env.reset()
        print(f"  Inizio Warmup ({WARMUP_STEPS} steps)...")
        
        while len(buffer) < WARMUP_STEPS:
            current_piece = env.get_piece_by_id(env.get_current_piece_id())
            placements = env.get_valid_placements(env.board, current_piece)
            
            if not placements:
                env.reset()
                continue
            
            action = random.choice(placements)
            p_id = env.get_current_piece_id()
            old_b = env.board.copy()

            cand_state = env.simulate_board_after_placement(old_b, action["piece"], (action["y"], action["x"]))

            _, _, done, info = env.execute_placement(action["rot"], action["x"])
            
            reward = get_shaped_reward(old_b, env.board, info.get('lines', 0), done, current_weights)
            
            buffer.push(cand_state, action["action_id"], reward, env.board.copy(), done, p_id, env.get_current_piece_id())
            
            if done: env.reset()

        # --- 2. VALIDATION LOOP ---
        episode = 0
        env_step = 0
        
        # Liste per i risultati di questo test specifico
        history_lines = []
        recent_rewards = []
        recent_losses = []
        
        start_time = time.time()
        completed_lines = 0

        # Reset per inizio training
        env.reset()

        while episode < TOTAL_EPISODES:
            done = False
            ep_lines = 0
            ep_reward_sum = 0
            
            # Calcolo epsilon
            epsilon = get_epsilon(episode, EPS_START, EPS_END, EPS_DECAY_EPISODES)

            while not done:
                current_piece = env.get_piece_by_id(env.get_current_piece_id())
                placements = env.get_valid_placements(env.board, current_piece)

                if not placements:
                    done = True
                    death_penalty = -current_weights["death"]
                    buffer.push(env.board, 0, death_penalty, env.board, True, env.get_current_piece_id(), 0)
                    ep_reward_sum += death_penalty
                
                else:
                    # Selezione azione
                    action = select_action(env, policy_net, placements, epsilon, device)
                    
                    p_id = env.get_current_piece_id()
                    old_b = env.board.copy()

                    cand_state = env.simulate_board_after_placement(old_b, action["piece"], (action["y"], action["x"]))

                    _, _, done, info = env.execute_placement(action["rot"], action["x"])

                    l_cl = info.get('lines', 0)
                    reward = get_shaped_reward(old_b, env.board, l_cl, done, current_weights)
                    
                    buffer.push(cand_state, action["action_id"], reward, env.board.copy(), done, p_id, env.get_current_piece_id())

                    ep_lines += l_cl
                    ep_reward_sum += reward

                env_step += 1

                # Aggiornamento Policy Network
                if env_step % TRAIN_FREQ == 0 and len(buffer) >= BATCH_SIZE:
                    s_t, a_t, r_t, n_s_np, d_t, n_p_np = buffer.sample(BATCH_SIZE, device)
                    
                    loss = compute_dqn_loss(
                        policy_net, target_net, s_t, r_t, n_s_np, n_p_np, d_t, GAMMA, device, env
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), MAX_GRAD_NORM)
                    optimizer.step()

                    recent_losses.append(loss.item())

                # Aggiornamento Target Network
                if env_step % TARGET_UPDATE_FREQ == 0:
                    update_target_network_hard(policy_net, target_net)

            # Fine episodio
            history_lines.append(ep_lines)
            recent_rewards.append(ep_reward_sum)
            completed_lines += ep_lines
            episode += 1

            # Stampa dettagliata ogni 500 episodi
            if episode % 500 == 0:
                speed = env_step / max(1e-9, time.time() - start_time)
                avg_rew = np.mean(recent_rewards[-500:]) if recent_rewards else 0
                avg_loss = np.mean(recent_losses[-500:]) if recent_losses else 0
                avg_lines = completed_lines / 500

                print(f"  Ep: {episode} | Rew: {avg_rew:.2f} | Lines: {avg_lines:.4f} | Loss: {avg_loss:.4f} | Eps: {epsilon:.3f} | {speed:.1f} st/s")

                # Reset delle linee completate per la prossima finestra
                completed_lines = 0
                # Pulizia loss vecchie
                recent_losses = []

        # 3. Fine Test Corrente
        # Salviamo la storia delle linee per il grafico
        all_results[test_label] = history_lines

        # Generiamo e salviamo il grafico comparativo dopo ogni test
        print(f"  --> Salvataggio grafico comparativo aggiornato...")
        plot_final_comparison(all_results, RESULTS_DIR)

    print("\nTutti i test completati!")

if __name__ == "__main__":
    run_validation()