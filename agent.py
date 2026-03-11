import random
import numpy as np
import torch
import torch.nn as nn

def get_epsilon(step, start, end, decay_steps):
    # Calcola il valore di epsilon per la strategia epsilon-greedy
    if step >= decay_steps:
        return end
    return start - (step / decay_steps) * (start - end)

def get_next_states(env, board, placements):
    # Genera tutti i possibili stati futuri date le mosse possibili
    states = []
    for p in placements:
        next_board = env.simulate_board_after_placement(board, p["piece"], (p["y"], p["x"]))
        states.append(next_board)
    return np.stack(states)

def select_action(env, policy_net, placements, epsilon, device):
    # Seleziona l'azione migliore (greedy) o casuale (exploration)
    if not placements:
        return None

    if random.random() < epsilon:
        return random.choice(placements)

    next_states_np = get_next_states(env, env.board, placements)
    
    # Conversione per il modello: (Batch, 1, 20, 10)
    next_states_tensor = torch.tensor(next_states_np, dtype=torch.float32, device=device).unsqueeze(1)

    with torch.no_grad():
        q_values = policy_net(next_states_tensor).squeeze(1)
        best_idx = torch.argmax(q_values).item()

    return placements[best_idx]

def compute_dqn_loss(policy_net, target_net, states_tensor, rewards_tensor, next_states_numpy, next_piece_ids, dones_tensor, gamma, device, env):
    # Calcola la loss DQN (Double DQN) (tramite max sui next states)
    
    policy_net.train()
    q_pred = policy_net(states_tensor).squeeze(1)

    target_net.eval()

    with torch.no_grad():
        max_next_vals = []

        for i in range(len(next_states_numpy)):
            # Se l'episodio è finito, il valore futuro è 0
            if dones_tensor[i] > 0.5:
                max_next_vals.append(0.0)
                continue

            next_board = next_states_numpy[i]
            next_piece = env.get_piece_by_id(next_piece_ids[i])

            placements = env.get_valid_placements(next_board, next_piece)

            if not placements:
                max_next_vals.append(0.0)
                continue

            # Valutiamo tutti i possibili stati successivi
            next_candidates_np = get_next_states(env, next_board, placements)
            next_candidates_tensor = torch.tensor(next_candidates_np, dtype=torch.float32, device=device).unsqueeze(1)

            candidate_vals = target_net(next_candidates_tensor).squeeze(1)
            max_next_vals.append(candidate_vals.max().item())

        max_next_vals_tensor = torch.tensor(max_next_vals, device=device, dtype=torch.float32)
        target_vals = rewards_tensor + gamma * max_next_vals_tensor

    loss_fn = nn.MSELoss()
    loss = loss_fn(q_pred, target_vals)

    return loss

def update_target_network_hard(policy_net, target_net):
    # Copia i pesi dalla rete policy alla rete target
    target_net.load_state_dict(policy_net.state_dict())