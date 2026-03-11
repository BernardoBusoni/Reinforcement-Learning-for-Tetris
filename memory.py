import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        # Pre-allocazione memoria per efficienza
        self.states = np.empty((capacity, 20, 10), dtype=np.uint8)
        self.next_states = np.empty((capacity, 20, 10), dtype=np.uint8)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.dones = np.empty((capacity,), dtype=np.uint8)
        self.piece_ids = np.empty((capacity,), dtype=np.uint8)
        self.next_piece_ids = np.empty((capacity,), dtype=np.uint8)

        self.pos = 0
        self.size = 0

    def __len__(self):
        return self.size

    def push(self, state, action, reward, next_state, done, piece_id, next_piece_id):
        idx = self.pos

        self.states[idx] = state
        self.next_states[idx] = next_state
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.dones[idx] = 1 if done else 0
        self.piece_ids[idx] = int(piece_id)
        self.next_piece_ids[idx] = int(next_piece_id)

        self.pos = (self.pos + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size, device):
        indices = np.random.randint(0, self.size, size=batch_size)

        states_np = self.states[indices]
        next_states_np = self.next_states[indices]
        actions_np = self.actions[indices]
        rewards_np = self.rewards[indices]
        dones_np = self.dones[indices]
        next_piece_ids_np = self.next_piece_ids[indices]

        # Conversione in Tensor: (Batch, 20, 10) -> (Batch, 1, 20, 10)
        states_tensor = torch.tensor(states_np, dtype=torch.float32, device=device).unsqueeze(1)
        actions_tensor = torch.tensor(actions_np, dtype=torch.long, device=device)
        rewards_tensor = torch.tensor(rewards_np, dtype=torch.float32, device=device)
        dones_tensor = torch.tensor(dones_np, dtype=torch.float32, device=device)

        # Ritorniamo next_states in numpy perché verranno processati per generare i candidati
        return states_tensor, actions_tensor, rewards_tensor, next_states_np, dones_tensor, next_piece_ids_np