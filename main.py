import HAL
import WebGUI
import math
import random
import numpy as np
import time

# ==========================================
# PARÂMETROS GERAIS
# ==========================================
NUM_PARTICLES = 150
MAP_URL = '/resources/exercises/montecarlo_laser_loc/images/mapgrannyannie.png'
LASER_BEAMS = 5
LINEAR_VEL = 0.2
ANGULAR_VEL = 0.2
SENSOR_NOISE = 0.1

# ==========================================
# INICIALIZAÇÃO
# ==========================================
# Carrega mapa (valores 0-1, RGBA, 1012x1012)
map_data = WebGUI.getMap(MAP_URL)
map_height, map_width = map_data.shape[:2]

def is_free(x, y):
    '''Check if a given (x, y) coordinate is obstacle-free in the map'''
    map_x = int((x + 10) / 20.0 * map_width)
    map_y = int((10 - y) / 20.0 * map_height)
    if 0 <= map_x < map_width and 0 <= map_y < map_height:
        return map_data[map_y, map_x, 0] > 0.5
    return False

def ray_cast(x, y, angle, max_dist=10.0, step_size=0.2):
    '''Simulate a laser beam using vectorized NumPy operations for maximum speed'''
    steps = np.arange(step_size, max_dist + 1e-5, step_size)
    
    ray_xs = x + steps * math.cos(angle)
    ray_ys = y + steps * math.sin(angle)
    
    map_xs = ((ray_xs + 10) / 20.0 * map_width).astype(np.int32)
    map_ys = ((10 - ray_ys) / 20.0 * map_height).astype(np.int32)
    
    in_bounds = (0 <= map_xs) & (map_xs < map_width) & (0 <= map_ys) & (map_ys < map_height)
    
    is_obstacle = np.ones_like(steps, dtype=bool)
    is_obstacle[in_bounds] = map_data[map_ys[in_bounds], map_xs[in_bounds], 0] <= 0.5
    
    hit_indices = np.where(is_obstacle)[0]
    
    if len(hit_indices) > 0:
        return steps[hit_indices[0]]
        
    return max_dist

def init_particles(total_particles):
    '''Initialize a NumPy matrix of particles with random obstacle-free locations'''
    particles = np.zeros((total_particles, 4))
    count = 0
    while count < total_particles:
        x = random.uniform(-9, 9)
        y = random.uniform(-9, 9)
        angle = random.uniform(-math.pi, math.pi)
        
        if is_free(x, y):
            particles[count] = [x, y, angle, 1.0 / total_particles]
            count += 1
    return particles

def motion_update(particles, lin_vel, ang_vel, time_step):
    '''Update the matrix of particles using vectorized NumPy operations'''
    num_particles = len(particles)
    
    # CORREÇÃO: Ruído agora é proporcional à velocidade (Física realista)
    std_v = 0.1 * abs(lin_vel) + 0.01
    std_w = 0.1 * abs(ang_vel) + 0.01
    
    noise_v = np.random.normal(0, std_v, size=num_particles)
    noise_w = np.random.normal(0, std_w, size=num_particles)
    
    v_noisy = lin_vel + noise_v
    w_noisy = ang_vel + noise_w
    
    particles[:, 0] += v_noisy * np.cos(particles[:, 2]) * time_step
    particles[:, 1] += v_noisy * np.sin(particles[:, 2]) * time_step
    particles[:, 2] += w_noisy * time_step
    
    particles[:, 2] = np.arctan2(np.sin(particles[:, 2]), np.cos(particles[:, 2]))
    
    return particles

def observation_update(particles, real_laser_values, current_sensor_noise):
    '''Update the weight column of the particle matrix based on sensor readings'''
    # CORREÇÃO: Lê o tamanho dinâmico do array de lasers para evitar distorções de ângulo
    max_idx = len(real_laser_values) - 1
    beam_indices = [int(i * max_idx / (LASER_BEAMS - 1)) for i in range(LASER_BEAMS)]
    
    for i in range(len(particles)):
        x, y, angle = particles[i, 0], particles[i, 1], particles[i, 2]
        if not is_free(x, y):
            particles[i, 3] = 1e-6
        else:
            score = 1.0
            for idx in beam_indices:
                real_dist = real_laser_values[idx]

                if math.isinf(real_dist) or math.isnan(real_dist):
                    real_dist = 10.0

                ray_angle = angle + math.radians(idx - 90) # Assume FOV de 180 graus (-90 a +90)
                sim_dist = ray_cast(x, y, ray_angle)
                
                score *= math.exp(-((real_dist - sim_dist) ** 2) / current_sensor_noise)
            particles[i, 3] = max(score, 1e-6)
            
    total_weight = np.sum(particles[:, 3])
    particles[:, 3] /= (total_weight + 1e-10)
    
    return particles

def resample(particles):
    '''Resample particle matrix rows and inject random particles (Kidnapped Robot)'''
    num_particles = len(particles)
    weights = particles[:, 3]
    chosen_indices = []
    
    rand_start = random.uniform(0, 1.0 / num_particles)
    cum_weight = weights[0]
    idx = 0
    
    for step in range(num_particles):
        target_pos = rand_start + step / num_particles
        while target_pos > cum_weight and idx < num_particles - 1:
            idx += 1
            cum_weight += weights[idx]
        chosen_indices.append(idx)
        
    new_particles = particles[chosen_indices].copy()
    new_particles[:, 3] = 1.0 / num_particles
    
    # CORREÇÃO: Injeção de Aleatoriedade para lidar com o problema do "Robô Sequestrado"
    injection_count = int(num_particles * 0.05) # 5% de partículas aleatórias
    for i in range(injection_count):
        new_particles[-(i+1), 0] = random.uniform(-9, 9)
        new_particles[-(i+1), 1] = random.uniform(-9, 9)
        new_particles[-(i+1), 2] = random.uniform(-math.pi, math.pi)
        
    return new_particles

def estimate_pose(particles):
    '''Calculate the estimated robot pose using robust trigonometric weighted averages'''
    weights = particles[:, 3]
    est_x = np.sum(particles[:, 0] * weights)
    est_y = np.sum(particles[:, 1] * weights)
    
    sin_sum = np.sum(np.sin(particles[:, 2]) * weights)
    cos_sum = np.sum(np.cos(particles[:, 2]) * weights)
    est_angle = np.arctan2(sin_sum, cos_sum)
    
    return est_x, est_y, est_angle

# ==========================================
# LOOP PRINCIPAL
# ==========================================
print("Iniciando Monte Carlo Localization (Loop Infinito)...")
particles = init_particles(NUM_PARTICLES)
iteration = 0
last_time = time.time()

while True:
    try:
        current_time = time.time()
        dt = min(current_time - last_time, 0.1) # CORREÇÃO: Previne saltos de dt
        last_time = current_time

        laser_data = HAL.getLaserData()
        laser_values = laser_data.values # CORREÇÃO: Usa o array todo dinamicamente

        particles = motion_update(particles, LINEAR_VEL, ANGULAR_VEL, dt)

        if iteration % 5 == 0:
            particles = observation_update(particles, laser_values, SENSOR_NOISE)
            particles = resample(particles)

        est_x, est_y, est_angle = estimate_pose(particles)
        
        WebGUI.showParticles(particles[:, :3].tolist())

        HAL.setV(LINEAR_VEL)
        HAL.setW(ANGULAR_VEL)
        iteration += 1

    except Exception as e:
        print("Erro no Loop Principal:", e)
        time.sleep(1)