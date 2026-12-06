# CAESAR INTEGRATION POINTS:
# reward_doglike_movement  → replace with CAESAR valence score
# reward_arousal_shape     → replace with CAESAR arousal score
# penalty_negative_valence → partially replace with CAESAR valence
# penalty_human_contact    → KEEP (permanent)
# penalty_jerk             → KEEP (permanent)

import torch

def reward_task_progress(env, obs):
    # Moving scenario: +delta_d_goal per step, +5.0 on goal arrival, -1.0 per step stalled
    # Idle scenario:   +0.1 per step within 0.5m of start, -0.5 for large movements
    
    # NOTE: This is a proxy. In a real environment, we'd use env.dt, env.goal_pos, etc.
    # For now, we follow the logic provided.
    
    # Placeholder logic based on common patterns:
    # obs[0:3] often contains velocity or relative goal position.
    # Since we don't have the exact env state here, we'll assume the environment 
    # provides these attributes or we derive them from obs.
    
    # For the sake of this implementation, we will assume 'env' has the necessary state.
    # If this was a real Isaac Lab reward, it would likely be a manager-based reward.
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    # Assume env.task_mode exists ('moving' or 'idle')
    if getattr(env, "task_mode", "moving") == "moving":
        # +delta_d_goal per step
        delta_d_goal = getattr(env, "delta_d_goal", torch.zeros_like(reward))
        reward += delta_d_goal
        
        # +5.0 on goal arrival
        arrived = getattr(env, "goal_arrived", torch.zeros_like(reward, dtype=torch.bool))
        reward[arrived] += 5.0
        
        # -1.0 per step stalled
        stalled = getattr(env, "is_stalled", torch.zeros_like(reward, dtype=torch.bool))
        reward[stalled] -= 1.0
    else:
        # Idle scenario: +0.1 per step within 0.5m of start, -0.5 for large movements
        dist_from_start = getattr(env, "dist_from_start", torch.zeros_like(reward))
        reward[dist_from_start < 0.5] += 0.1
        
        large_movement = getattr(env, "large_movement", torch.zeros_like(reward, dtype=torch.bool))
        reward[large_movement] -= 0.5
        
    return reward

def reward_doglike_movement(env, action, obs):
    # Active ONLY when |v_nav| < 0.1 m/s AND d_human < 2.5m
    # +reward if sign(delta_yaw_t) != sign(delta_yaw_{t-3}) — yaw oscillation over 4 steps
    # +reward if alternating pattern in delta_vx or delta_vy over 4 steps
    # +1.5 one-time bonus if d_human crosses 2.0m→1.5m threshold for first time this episode
    #   (hello gesture proxy — yaw sweep)
    # Returns 0.0 when robot is actively navigating
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    v_nav = torch.norm(obs[:, 0:2], dim=1) # Assume first 2 are vx, vy
    d_human = getattr(env, "d_human", torch.ones_like(v_nav) * 10.0)
    
    mask = (v_nav < 0.1) & (d_human < 2.5)
    
    if mask.any():
        # Sign oscillation check (simplified proxy)
        # In a real implementation, we'd need action history.
        # Assuming env.action_history exists.
        action_history = getattr(env, "action_history", None)
        if action_history is not None and action_history.shape[1] >= 4:
            # sign(delta_yaw_t) != sign(delta_yaw_{t-3})
            curr_yaw_sign = torch.sign(action[:, 2])
            past_yaw_sign = torch.sign(action_history[:, -3, 2])
            reward[mask & (curr_yaw_sign != past_yaw_sign)] += 0.2 # Example value
            
            # Alternating pattern in vx, vy
            curr_vx_sign = torch.sign(action[:, 0])
            past_vx_sign = torch.sign(action_history[:, -3, 0])
            reward[mask & (curr_vx_sign != past_vx_sign)] += 0.1
            
        # 1.5 one-time bonus
        d_human_prev = getattr(env, "d_human_prev", d_human)
        bonus_mask = mask & (d_human_prev > 2.0) & (d_human <= 1.5)
        # Need to track if already awarded this episode
        awarded = getattr(env, "hello_bonus_awarded", torch.zeros_like(reward, dtype=torch.bool))
        reward[bonus_mask & ~awarded] += 1.5
        if bonus_mask.any():
             env.hello_bonus_awarded[bonus_mask] = True
             
    return reward

def reward_arousal_shape(env, action, obs):
    # alpha_hat = mean(|delta_vx|, |delta_vy|, |delta_yaw|) / max_action  ∈ [0, 1]
    # +0.3 if alpha_hat ∈ [0.1, 0.4]          — calm, engaged (ideal band)
    # -0.5 if alpha_hat > 0.7                  — too frantic
    # -0.2 if alpha_hat < 0.05 AND d_h < 2.0m — unresponsive near human
    # +0.3 if alpha_hat ∈ [0.4, 0.7] AND valence_proxy > 0.6  — high arousal ok if valence high
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    # max_action: [0.3, 0.2, 0.5]
    max_action = torch.tensor([0.3, 0.2, 0.5], device=env.device)
    alpha_hat = torch.mean(torch.abs(action) / max_action, dim=1)
    
    reward[(alpha_hat >= 0.1) & (alpha_hat <= 0.4)] += 0.3
    reward[alpha_hat > 0.7] -= 0.5
    
    d_h = getattr(env, "d_human", torch.ones_like(alpha_hat) * 10.0)
    reward[(alpha_hat < 0.05) & (d_h < 2.0)] -= 0.2
    
    valence_proxy = getattr(env, "valence_proxy", torch.zeros_like(alpha_hat))
    reward[(alpha_hat > 0.4) & (alpha_hat <= 0.7) & (valence_proxy > 0.6)] += 0.3
    
    return reward

def penalty_negative_valence(env, action, obs):
    # -3.0 if v_approach > 0.2 m/s AND d_h < 1.5m  (charging at human)
    # -1.0 if |delta_a| ≈ 0 AND d_h < 1.0m          (total unresponsiveness when very close)
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    v_approach = getattr(env, "v_approach", torch.zeros(env.num_envs, device=env.device))
    d_h = getattr(env, "d_human", torch.ones(env.num_envs, device=env.device) * 10.0)
    
    reward[(v_approach > 0.2) & (d_h < 1.5)] -= 3.0
    
    delta_a = torch.norm(action, dim=1)
    reward[(delta_a < 0.01) & (d_h < 1.0)] -= 1.0
    
    return reward

def penalty_human_contact(env):
    # -10.0 on any robot ↔ human rigid body contact → episode terminates
    reward = torch.zeros(env.num_envs, device=env.device)
    
    contact = getattr(env, "human_contact", torch.zeros_like(reward, dtype=torch.bool))
    reward[contact] -= 10.0
    
    return reward

def penalty_jerk(action, prev_action):
    # -2.0 * ||a_t - a_{t-1}||²
    # Punishes abrupt changes in [delta_vx, delta_vy, delta_yaw] between steps
    jerk = torch.sum((action - prev_action)**2, dim=1)
    return -2.0 * jerk

def compute_total_reward(env, action, obs, prev_action):
    r = (
        reward_task_progress(env, obs) +
        0.3 * (
            0.3 * reward_doglike_movement(env, action, obs) +
            0.2 * reward_arousal_shape(env, action, obs) +
            penalty_negative_valence(env, action, obs)
        ) +
        penalty_human_contact(env) +
        penalty_jerk(action, prev_action)
    )
    return r
