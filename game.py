
import pygame
import random
import sys
import threading
import sounddevice as sd
import numpy as np
from mfcc import *
import queue
import torch
from model import CNN
import time
import os
import sys

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.dirname(os.path.abspath(__file__))

    return os.path.join(base_path, relative_path)
torch.set_num_threads(1)      # stop torch from starving the audio/pygame threads

BLOCK = 1600                  # 100 ms per callback
HOP = 4800                    # predict every 0.3 s
COOLDOWN = 0.7  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN(1).to(device)
model_path = resource_path("model.pth")

model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)
# model.load_state_dict(torch.load("model.pth", map_location=device, weights_only=True))
model.eval()
print("CNN model loaded successfully!")


audio_queue=queue.Queue()
command_queue=queue.Queue()
stop_event=threading.Event()
SAMPLE_RATE = 16000
DURATION = 1


def inference_worker():
    buf = np.zeros(SAMPLE_RATE, dtype=np.float32)
    since_pred = 0
    last_fire = 0.0

    while not stop_event.is_set():
        try:
            blocks = [audio_queue.get(timeout=0.1)]
        except queue.Empty:
            continue

        # drain everything waiting, and keep all of it in the buffer
        while True:
            try:
                blocks.append(audio_queue.get_nowait())
            except queue.Empty:
                break

        for b in blocks:
            buf = np.concatenate((buf[len(b):], b))
            since_pred += len(b)

        if since_pred < HOP:
            continue
        since_pred = 0

        if time.time() - last_fire < COOLDOWN:
            continue

        try:
            print('hello')
            command, confidence = predict_command(buf.copy(), model, device)
            print("command:",command)
        except Exception as e:
            print("Inference error:", e)
            continue

        if command < 3:
            command_queue.put(command)
            last_fire = time.time()
            buf[:] = 0            # don't re-detect the same word in the next window
worker = threading.Thread(target=inference_worker, daemon=True)
worker.start()

LABEL_MAP = {
    0: "LEFT",
    1: "RIGHT",
    2: "GO",
    3: "UNKNOWN"
}

CONFIDENCE_THRESHOLD = 0.70

pygame.init()
pygame.mixer.init()
explosion_sound = pygame.mixer.Sound(
    resource_path(os.path.join("sounds", "explosion.wav"))
)
damage_sound = pygame.mixer.Sound(
    resource_path(os.path.join("sounds", "damage.wav"))
)
game_over_sound = pygame.mixer.Sound(
    resource_path(os.path.join("sounds", "game_over.wav"))
)
# explosion_sound = pygame.mixer.Sound("sounds/explosion.wav")
# damage_sound = pygame.mixer.Sound("sounds/damage.wav")
# game_over_sound = pygame.mixer.Sound("sounds/game_over.wav")

width = 800
height = 600

screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("Voice Space Shooter")
clock = pygame.time.Clock()

# Spaceship
ship_x = width // 2
ship_y = height - 80

ship_width = 50
ship_height = 50
ship_speed = 4

# Bullets
bullets = []
bullet_speed = 10

# asteroids
asteroids=[]
asteroid_speed=0.5
asteroid_radius=25

SPAWN_EVENT = pygame.USEREVENT + 1
pygame.time.set_timer(SPAWN_EVENT, 3000)

running = True

font = pygame.font.Font(None, 36)
score=0
lives=20
game_over=False

def restart_game():
    global ship_x, bullets, asteroids, score, lives, game_over

    ship_x = width // 2
    bullets = []
    asteroids = []
    score = 0
    lives = 20
    game_over = False

def draw_game_over():

    screen.fill((20, 20, 20))  # Dark background

    # Render text surfaces
    title_surf = font.render("GAME OVER", True, (255, 50, 50))
    restart_surf = font.render(
        "Press R to Restart or Q to Quit", True, (255, 255, 255)
    )
    score_surf=font.render(f"Score:{score}",True,(255,255,255))

    # Center the text using get_rect()
    title_rect = title_surf.get_rect(center=(width // 2, height // 2 - 40))
    restart_rect = restart_surf.get_rect(center=(width // 2, height // 2 + 30))
    score_rect=score_surf.get_rect(center=(width // 2, height // 2 + 60))


    # Draw to screen
    screen.blit(title_surf, title_rect)
    screen.blit(restart_surf, restart_rect)
    screen.blit(score_surf,score_rect)

SILENCE_RMS = 0.01   

def predict_command(audio, model, device):
    audio = np.asarray(audio, dtype=np.float32).squeeze()

    # Same fixed length as training
    if len(audio) > SAMPLE_RATE:
        audio = audio[:SAMPLE_RATE]
    elif len(audio) < SAMPLE_RATE:
        audio = np.pad(audio, (0, SAMPLE_RATE - len(audio)))

    # Ignore silence / background noise
    if np.sqrt(np.mean(audio ** 2)) < SILENCE_RMS:
        return 3, 0.0

    mfcc = extract_mfcc(audio)
    if mfcc is None:
        print("MFCC extraction failed")
        return 3, 0.0

    mfcc = np.asarray(mfcc, dtype=np.float32)
    if mfcc.shape == (13, 98):
        mfcc = mfcc.T
    if mfcc.shape != (98, 13):
        print("Unexpected MFCC shape:", mfcc.shape)
        return 3, 0.0

    # (98, 13) -> (1, 1, 98, 13)
    x = torch.from_numpy(mfcc).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
        confidence, pred = torch.max(probs, dim=1)

    confidence, pred = confidence.item(), pred.item()

    if confidence < CONFIDENCE_THRESHOLD:
        return 3, confidence      # treat as UNKNOWN
    return pred, confidence
def callback(indata, frames, time_info, status):
    try:
        audio_queue.put_nowait(indata[:, 0].copy())
    except queue.Full:
        pass
stream = sd.InputStream(
    samplerate=SAMPLE_RATE, channels=1, dtype="float32",
    blocksize=BLOCK, latency="high",   # bigger internal buffer = survives GIL stalls
    callback=callback,
)

stream.start()


while running:


    if lives<=0 and not game_over:
        game_over_sound.play()
        game_over=True

    if game_over:

        for q in (audio_queue, command_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        draw_game_over()
        pygame.display.update()

        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                running=False

            if event.type==pygame.KEYDOWN:
                if event.key==pygame.K_q:
                    running=False

                if event.key == pygame.K_r:
                    restart_game()

        clock.tick(60)
        continue

        # ---- voice control ----
    while True:
        try:
            command = command_queue.get_nowait()
            print("fetched command",command)
        except queue.Empty:
            break

        if command == 0:
            ship_x -= (ship_speed*20)
            print('left')
        elif command == 1:
            ship_x += (ship_speed*20)
            print('right')
        elif command == 2:
            print('fire')
            bullets.append([ship_x, ship_y - ship_height // 2])

    # 1. Handle events
    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        # if event.type == pygame.KEYDOWN:
        #     if event.key == pygame.K_SPACE:
        #         bullets.append([
        #             ship_x,
        #             ship_y - ship_height // 2
        #         ])

        if event.type==SPAWN_EVENT:
            asteroid_x=random.randint(50,width-50)
            asteroids.append([asteroid_x,50])


        
            


    # 2. Handle spaceship movement
    # keys = pygame.key.get_pressed()

    # if keys[pygame.K_LEFT]:
    #     ship_x -= ship_speed

    # if keys[pygame.K_RIGHT]:
    #     ship_x += ship_speed

    # Keep spaceship inside screen
    ship_x = max(ship_width // 2, ship_x)
    ship_x = min(width - ship_width // 2, ship_x)

    # 3. Move bullets
    for bullet in bullets:
        bullet[1] -= bullet_speed

    for asteroid in asteroids:
        asteroid[1]+=asteroid_speed

    # Remove bullets outside screen
    bullets = [bullet for bullet in bullets if bullet[1] > 0]

    for asteroid in asteroids[:]:
        if asteroid[1] >= height - asteroid_radius:
            lives -= 1
            asteroids.remove(asteroid)
            damage_sound.play()

    #collision
    collision=False
    for asteroid in asteroids[:]:
        for bullet in bullets[:]:
            d=((asteroid[0]-bullet[0])**2)+((asteroid[1]-bullet[1])**2)
            if(d<=(asteroid_radius**2)):
                collision=True
                asteroids.remove(asteroid)
                bullets.remove(bullet)
                explosion_sound.play()
                score+=10
                break
    

    
    # 4. Draw everything
    screen.fill((10, 10, 30))

    ship_points = [
        (ship_x, ship_y - ship_height // 2),
        (ship_x - ship_width // 2, ship_y + ship_height // 2),
        (ship_x + ship_width // 2, ship_y + ship_height // 2)
    ]

    pygame.draw.polygon(screen, (0, 200, 255), ship_points)

    for bullet in bullets:
        pygame.draw.rect(
            screen,
            (255, 50, 50),
            (bullet[0] - 3, bullet[1], 6, 15)
        )

    for asteroid in asteroids:
        pygame.draw.circle(screen,(137,132,125),asteroid,asteroid_radius)

    score_surface = font.render(f"Score: {score}", True, (255, 255, 255))
    screen.blit(score_surface, (10, 10))

    lives_surface = font.render(f"Lives: {lives}", True, (255, 255, 255))
    screen.blit(lives_surface, (width - 120, 10))

    pygame.display.update()
    clock.tick(60)


stream.stop()
stream.close()
pygame.quit()
sys.exit()
