import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, Circle

from simulation.intersection import Intersection
from agent.q_agent import QLearningAgent
from agent.baseline_agent import FixedTimeAgent

class TrafficDemo:
    def __init__(self, scenario, speed_arg):
        self.scenario = scenario
        self.speed = speed_arg
        self.max_steps = 300
        
        if scenario == 'balanced':
            self.lambdas = {'N': 0.5, 'S': 0.5, 'E': 0.5, 'W': 0.5}
        else:
            self.lambdas = {'N': 1.2, 'S': 1.2, 'E': 0.3, 'W': 0.3}

        # Initialize agents
        self.q_agent = QLearningAgent(epsilon=0.0)
        q_table_path = f'agent/q_table_{scenario}.npy'
        if not os.path.exists(q_table_path):
            print(f"Error: {q_table_path} not found. Run train.py first.")
            sys.exit(1)
        self.q_agent.load(q_table_path)
        
        self.bl_agent = FixedTimeAgent(green_duration=10)
        
        self.fig = plt.figure(figsize=(14, 10))
        gs = GridSpec(3, 2, height_ratios=[5, 3, 1])
        
        self.ax_ql = self.fig.add_subplot(gs[0, 0])
        self.ax_bl = self.fig.add_subplot(gs[0, 1])
        self.ax_rwd = self.fig.add_subplot(gs[1, :])
        self.ax_ctrl = self.fig.add_subplot(gs[2, :])
        self.ax_ctrl.axis('off')
        
        self.paused = False
        
        # Setup UI
        self.setup_controls()
        self.reset_sim()
        
        # Setup animation
        self.anim = FuncAnimation(self.fig, self.update, interval=self.speed*1000, 
                                  save_count=self.max_steps, blit=False)

    def setup_controls(self):
        axcolor = 'lightgoldenrodyellow'
        
        # Slider
        ax_speed = self.fig.add_axes([0.15, 0.05, 0.4, 0.03], facecolor=axcolor)
        self.slider = Slider(ax_speed, 'Speed', 0.05, 2.0, valinit=self.speed)
        self.slider.on_changed(self.update_speed)
        
        # Pause Button
        ax_pause = self.fig.add_axes([0.6, 0.05, 0.1, 0.04])
        self.btn_pause = Button(ax_pause, 'PAUSE', color=axcolor, hovercolor='0.975')
        self.btn_pause.on_clicked(self.toggle_pause)
        
        # Reset Button
        ax_reset = self.fig.add_axes([0.75, 0.05, 0.1, 0.04])
        self.btn_reset = Button(ax_reset, 'RESET', color=axcolor, hovercolor='0.975')
        self.btn_reset.on_clicked(self.reset_callback)

    def update_speed(self, val):
        self.anim.event_source.interval = val * 1000

    def toggle_pause(self, event):
        if self.paused:
            self.anim.event_source.start()
            self.btn_pause.label.set_text('PAUSE')
        else:
            self.anim.event_source.stop()
            self.btn_pause.label.set_text('RESUME')
        self.paused = not self.paused
        self.fig.canvas.draw_idle()

    def reset_callback(self, event):
        self.reset_sim()
        if self.paused:
            # Force a single update to redraw
            self.update(0)

    def reset_sim(self):
        state_seed = np.random.get_state()
        
        np.random.set_state(state_seed)
        self.env_ql = Intersection(lambdas=self.lambdas, max_steps=self.max_steps)
        self.state_ql = self.env_ql.reset()
        
        np.random.set_state(state_seed)
        self.env_bl = Intersection(lambdas=self.lambdas, max_steps=self.max_steps)
        self.state_bl = self.env_bl.reset()
        self.bl_agent.reset()
        
        self.t = 0
        self.ql_cum = 0
        self.bl_cum = 0
        
        self.ql_history = []
        self.bl_history = []
        
        # Reward lines
        self.ax_rwd.clear()
        self.line_ql, = self.ax_rwd.plot([], [], 'b-', linewidth=2, label='Q-Learning')
        self.line_bl, = self.ax_rwd.plot([], [], 'orange', linestyle='--', linewidth=2, label='Baseline')
        self.ax_rwd.set_xlim(0, self.max_steps)
        self.ax_rwd.set_ylim(-10, 0) # Will auto-adjust
        self.ax_rwd.set_xlabel('Timestep')
        self.ax_rwd.set_ylabel('Cumulative Reward')
        self.ax_rwd.set_title('Cumulative Reward — Live')
        self.ax_rwd.legend(loc='upper right')
        self.ax_rwd.grid(True)

    def draw_intersection(self, ax, env, title, cum_reward, last_reward):
        ax.clear()
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(-100, 100)
        ax.set_ylim(-100, 100)
        ax.axis('off')
        
        # Draw roads
        road_width = 40
        road_len = 100
        # N, S, E, W
        ax.add_patch(Rectangle((-road_width/2, road_width/2), road_width, road_len, color='gray'))
        ax.add_patch(Rectangle((-road_width/2, -road_width/2 - road_len), road_width, road_len, color='gray'))
        ax.add_patch(Rectangle((road_width/2, -road_width/2), road_len, road_width, color='gray'))
        ax.add_patch(Rectangle((-road_width/2 - road_len, -road_width/2), road_len, road_width, color='gray'))
        
        # Center square
        ax.add_patch(Rectangle((-road_width/2, -road_width/2), road_width, road_width, color='darkgray'))
        
        queues = [env.qN, env.qS, env.qE, env.qW]
        phase = env.phase
        
        # Draw traffic light in center
        colors = ['limegreen', 'limegreen', 'gold']
        light_color = colors[phase]
        ax.add_patch(Circle((0, 0), 10, color=light_color, zorder=5))
        
        texts = ['NS↕', 'EO↔', '🟡']
        ax.text(0, 0, texts[phase], ha='center', va='center', fontsize=10, fontweight='bold', zorder=6)
        
        # Draw queues
        max_q = 4.0
        max_bar = 50.0
        
        def get_color(active):
            return 'limegreen' if active else 'tomato'
            
        # North
        n_active = phase == 0
        wN = (queues[0]/max_q) * max_bar
        ax.add_patch(Rectangle((-road_width/2, road_width/2 + 10), road_width, wN, color=get_color(n_active)))
        if queues[0] > 0:
            ax.text(0, road_width/2 + 15 + wN/2, str(queues[0]), ha='center', va='center', color='white', fontweight='bold')
            
        # South
        s_active = phase == 0
        wS = (queues[1]/max_q) * max_bar
        ax.add_patch(Rectangle((-road_width/2, -road_width/2 - 10 - wS), road_width, wS, color=get_color(s_active)))
        if queues[1] > 0:
            ax.text(0, -road_width/2 - 15 - wS/2, str(queues[1]), ha='center', va='center', color='white', fontweight='bold')
            
        # East
        e_active = phase == 1
        wE = (queues[2]/max_q) * max_bar
        ax.add_patch(Rectangle((road_width/2 + 10, -road_width/2), wE, road_width, color=get_color(e_active)))
        if queues[2] > 0:
            ax.text(road_width/2 + 15 + wE/2, 0, str(queues[2]), ha='center', va='center', color='white', fontweight='bold')
            
        # West
        w_active = phase == 1
        wW = (queues[3]/max_q) * max_bar
        ax.add_patch(Rectangle((-road_width/2 - 10 - wW, -road_width/2), wW, road_width, color=get_color(w_active)))
        if queues[3] > 0:
            ax.text(-road_width/2 - 15 - wW/2, 0, str(queues[3]), ha='center', va='center', color='white', fontweight='bold')
            
        # Info text
        info_txt = f"Step: {self.t}  |  Reward: {last_reward:.1f}\n"
        info_txt += f"Cumulative: {cum_reward:.1f}\n"
        phases = ['NS_GREEN', 'EO_GREEN', 'ORANGE']
        info_txt += f"Phase: {phases[phase]}\n"
        info_txt += f"Queues: N={queues[0]} S={queues[1]} E={queues[2]} W={queues[3]}"
        
        ax.text(0, -90, info_txt, ha='center', va='top', fontsize=11, 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    def update(self, frame):
        if self.t >= self.max_steps:
            self.reset_sim()
            
        # Step QL
        a_ql = self.q_agent.select_action(self.state_ql)
        next_state_ql, r_ql, done_ql, info_ql = self.env_ql.step(a_ql)
        self.state_ql = next_state_ql
        self.ql_cum += r_ql
        self.ql_history.append(self.ql_cum)
        
        # Step BL
        a_bl = self.bl_agent.select_action(self.state_bl)
        next_state_bl, r_bl, done_bl, info_bl = self.env_bl.step(a_bl)
        self.state_bl = next_state_bl
        self.bl_cum += r_bl
        self.bl_history.append(self.bl_cum)
        
        self.t += 1
        
        # Print to console
        print(f"Step {self.t:3d} | QL: reward={r_ql:6.1f} cum={self.ql_cum:7.1f} | BL: reward={r_bl:6.1f} cum={self.bl_cum:7.1f}")
        
        # Redraw
        self.draw_intersection(self.ax_ql, self.env_ql, '🟦 Q-LEARNING AGENT', self.ql_cum, r_ql)
        self.draw_intersection(self.ax_bl, self.env_bl, '🟧 BASELINE AGENT', self.bl_cum, r_bl)
        
        # Update reward chart
        x_data = range(1, self.t + 1)
        self.line_ql.set_data(x_data, self.ql_history)
        self.line_bl.set_data(x_data, self.bl_history)
        
        min_y = min(min(self.ql_history), min(self.bl_history)) if self.t > 0 else -10
        self.ax_rwd.set_ylim(min_y - 10, 0)
        
        self.fig.suptitle(f"Live Simulation — Step {self.t}/{self.max_steps}", fontsize=16)
        
        return self.line_ql, self.line_bl

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, choices=['balanced', 'asymmetric'], default='balanced')
    parser.add_argument('--speed', type=float, default=0.3)
    args = parser.parse_args()
    
    demo = TrafficDemo(args.scenario, args.speed)
    plt.show()
