import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shiny.express import input, output, render, ui

########################
# 1) Thelen muscle model
########################
def thelen_muscle(onoff, freq, excursion, L0, F0, Vx, af, tau_a, tau_d):
    try:
        onset = onoff[0] / 100
        offset = onoff[1] / 100
        excursion = excursion / 1000  # mm -> m
        tau_a = tau_a / 1000          # ms -> s
        tau_d = tau_d / 1000          # ms -> s

        onset_time = onset / freq
        offset_time = offset / freq
        dt = 0.001 / freq
        V0 = Vx * L0
        penn0 = 0.087
        k_shape = 0.5
        w = L0 * np.sin(penn0)

        t = np.arange(0, 1.25 / freq, dt)
        cycle_pct = t * freq

        position = excursion * np.sin(2*np.pi*freq*t)
        position_mm = position * 1000

        excitation = np.where((t >= onset_time) & (t <= offset_time), 1.0, 0.0)
        activation = np.zeros_like(t)
        da_dt = np.zeros_like(t)
        for i in range(1, len(t)):
            if excitation[i - 1] >= activation[i - 1]:
                da_dt[i] = (excitation[i - 1] - activation[i - 1]) / tau_a
            else:
                da_dt[i] = (excitation[i - 1] - activation[i - 1]) / tau_d
            activation[i] = activation[i - 1] + da_dt[i]*dt

        penn = np.arcsin(w / (position + L0))
        muscle_length = position / np.cos(penn0) + L0
        muscle_length_norm = muscle_length / L0

        v = (-2*np.pi*freq*excursion*np.cos(2*np.pi*freq*t))/np.cos(penn)
        V0_activ = (Vx / 2) + (Vx / 2)*activation
        v_norm = v / (V0 * V0_activ / Vx)

        fl_norm = np.exp(-((muscle_length_norm - 1)**2)/k_shape)
        fv_norm = np.where(
            v > (V0 * V0_activ),
            0,
            np.where(
                v_norm > 0,
                (1 - v_norm)/(1 + v_norm/af),
                (1.8 - (0.8*(1 + v/V0)) / (1 - 7.56*0.21*v/V0))
            )
        )

        force_ce = activation * F0 * fl_norm * fv_norm
        force_total = force_ce

        work = force_total * v * dt
        power = force_total * v
        work_actual = float(np.sum(work))
        work_positive = float(np.sum(work[work>0]))
        work_negative = float(np.sum(work[work<0]))
        power_actual = float(np.mean(power[(t >= onset_time) & (t <= onset_time+1)]))

        sim_data = pd.DataFrame({
            't': t,
            'cycle_pct': cycle_pct,
            'position': position,
            'position_mm': position_mm,
            'velocity': v,
            'force_total': force_total,
            'work': work,
            'power': power,
            'excitation': excitation,
            'activation': activation
        })
        return {
            'sim_data': sim_data,
            'work_actual': work_actual,
            'work_positive': work_positive,
            'work_negative': work_negative,
            'power_actual': power_actual
        }
    except Exception as e:
        print(f"Error in thelen_muscle: {e}")
        return None

#############################
# 2) Optimization (optional)
#############################
def thelen_muscle_opt(freq, excursion, L0, F0, Vx, af, tau_a, tau_d):
    onset_values = np.arange(20, 26, 1)
    offset_values = np.arange(26, 76, 1)
    best_onset = None
    best_offset = None
    max_power = -np.inf
    for onset in onset_values:
        for offset in offset_values:
            sim = thelen_muscle([onset, offset], freq, excursion, L0, F0, Vx, af, tau_a, tau_d)
            if sim is None:
                continue
            p = sim['power_actual']
            if p > max_power:
                max_power = p
                best_onset = onset
                best_offset = offset

    if best_onset is not None and best_offset is not None:
        best_sim = thelen_muscle([best_onset, best_offset], freq, excursion, L0, F0, Vx, af, tau_a, tau_d)
        return best_sim, best_onset, best_offset, max_power
    return None, None, None, None

#############################
# 3) run_simulation()
#############################
def run_simulation():
    params = {
        "onoff": [input.onset(), input.offset()],
        "freq": input.cycle_freq(),
        "excursion": input.excursion(),
        "L0": input.length_optimal(),
        "F0": input.max_isometric_force(),
        "Vx": input.max_velocity(),
        "af": input.force_velocity_curvature(),
        "tau_a": input.activation_time(),
        "tau_d": input.deactivation_time(),
    }

    if input.optimize():
        sim, _, _, _ = thelen_muscle_opt(
            params["freq"], params["excursion"], params["L0"], params["F0"],
            params["Vx"], params["af"], params["tau_a"], params["tau_d"]
        )
    else:
        sim = thelen_muscle(**params)

    # Theoretical model
    theory_params = params.copy()
    theory_params['onoff'] = [25, 75]
    theory_params['tau_a'] = 0.5
    theory_params['tau_d'] = 1
    theo = thelen_muscle(**theory_params)

    return sim, theo

#############################
# 4) UI
#############################

with ui.sidebar():
    ui.input_slider("onset", "Onset (% of cycle)", min=20, max=25, value=22),
    ui.input_slider("offset", "Offset (% of cycle)", min=26, max=100, value=66),
    ui.input_slider("excursion", "Excursion amplitude (mm)", min=1, max=50, value=20),
    ui.input_slider("cycle_freq", "Cycle frequency (Hz)", min=0.5, max=4.5, value=2.0),
    ui.input_numeric("length_optimal", "Length optimal (m)", value=0.084),
    ui.input_numeric("max_isometric_force", "Max isometric force (N)", value=1871),
    ui.input_numeric("max_velocity", "Max velocity (fiber lengths/s)", value=10),
    ui.input_numeric("force_velocity_curvature", "Force-velocity curvature", value=0.30),
    ui.input_numeric("activation_time", "Activation time (ms)", value=10),
    ui.input_numeric("deactivation_time", "Deactivation time (ms)", value=40),
    ui.input_checkbox("optimize", "Optimize Onset/Offset", value=False),

with ui.card():
    with ui.navset_bar(title="Virtual Muscle Lab"):

        #####################################
        # "Graphs" panel
        #####################################
        with ui.nav_panel("Graphs"):
            @render.plot
            def combined_graphs():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return

                fig, axs = plt.subplots(2, 2, figsize=(14, 14))

                axs[0,0].plot(sim['sim_data']['cycle_pct'], sim['sim_data']['force_total'], label='Sim Force')
                axs[0,0].plot(theo['sim_data']['cycle_pct'], theo['sim_data']['force_total'], '--', label='Theo Force')
                axs[0,0].set_title("Force vs. % of Cycle")
                axs[0,0].legend()

                axs[0,1].plot(sim['sim_data']['cycle_pct'], sim['sim_data']['velocity'], label='Sim Vel', color='green')
                axs[0,1].plot(theo['sim_data']['cycle_pct'], theo['sim_data']['velocity'], '--', color='lightgreen', label='Theo Vel')
                axs[0,1].set_title("Velocity vs. % of Cycle")
                axs[0,1].legend()

                axs[1,0].plot(sim['sim_data']['cycle_pct'], sim['sim_data']['position'], label='Sim Pos', color='orange')
                axs[1,0].plot(theo['sim_data']['cycle_pct'], theo['sim_data']['position'], '--', color='darkorange', label='Theo Pos')
                axs[1,0].set_title("Position vs. % of Cycle")
                axs[1,0].legend()

                axs[1,1].plot(sim['sim_data']['cycle_pct'], sim['sim_data']['power'], label='Sim Power', color='red')
                axs[1,1].plot(theo['sim_data']['cycle_pct'], theo['sim_data']['power'], '--', color='lightcoral', label='Theo Power')
                axs[1,1].set_title("Power vs. % of Cycle")
                axs[1,1].legend()

                return fig

            @render.plot
            def work_loop1():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return
                fig, ax = plt.subplots()
                ax.plot(sim['sim_data']['position'], sim['sim_data']['force_total'], label="Sim Loop")
                ax.plot(theo['sim_data']['position'], theo['sim_data']['force_total'], '--', label="Theo Loop")
                ax.set_title("Work Loop (Force vs. Excursion)")
                ax.legend()
                return fig

        #####################################
        # "Graphs2" panel
        #####################################
        with ui.nav_panel("Graphs2"):
            @render.plot
            def force_cycle_with_theoretical():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return
                fig, ax = plt.subplots()
                ax.plot(sim['sim_data']['cycle_pct'], sim['sim_data']['force_total'], color='blue', label='Sim Force')
                ax.plot(theo['sim_data']['cycle_pct'], theo['sim_data']['force_total'], '--', color='orange', label='Theo Force')
                ax.set_title("Force vs. % Cycle")
                ax.legend()
                return fig

            @render.plot
            def velocity_cycle():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return
                fig, ax = plt.subplots()
                ax.plot(sim['sim_data']['cycle_pct'], sim['sim_data']['velocity'], label='Sim Vel', color='green')
                ax.plot(theo['sim_data']['cycle_pct'], theo['sim_data']['velocity'], '--', color='lightgreen', label='Theo Vel')
                ax.set_title("Velocity vs. % of Cycle")
                ax.legend()
                return fig

            @render.plot
            def position_cycle():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return
                fig, ax = plt.subplots()
                ax.plot(sim['sim_data']['cycle_pct'], sim['sim_data']['position'], label='Sim Pos', color='orange')
                ax.plot(theo['sim_data']['cycle_pct'], theo['sim_data']['position'], '--', label='Theo Pos', color='darkorange')
                ax.set_title("Position vs. % of Cycle")
                ax.legend()
                return fig

            @render.plot
            def power_cycle():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return
                fig, ax = plt.subplots()
                ax.plot(sim['sim_data']['cycle_pct'], sim['sim_data']['power'], label='Sim Power', color='red')
                ax.plot(theo['sim_data']['cycle_pct'], theo['sim_data']['power'], '--', color='lightcoral', label='Theo Power')
                ax.set_title("Power vs. % of Cycle")
                ax.legend()
                return fig

            @render.plot
            def work_loop():
                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return
                fig, ax = plt.subplots()
                ax.plot(sim['sim_data']['position'], sim['sim_data']['force_total'], label='Sim Loop', color='blue')
                ax.plot(theo['sim_data']['position'], theo['sim_data']['force_total'], '--', color='orange', label='Theo Loop')
                ax.set_title("Work Loop (Force vs. Excursion)")
                ax.legend()
                return fig

        #######################################
        # "Interactive Slider" Page
        #######################################
        with ui.nav_panel("Interactive Slider"):

            # 1) The slider
            ui.input_slider("frame_slider", "Frame Index", min=0, max=1250, value=0, step=1, width="700px"),

            # 2) A checkbox group to allow multiple selections
            ui.input_checkbox_group(
                "which_slider_graphs",
                "Which plots to display?",
                {
                    "Force": "Force",
                    "Velocity": "Velocity",
                    "Position": "Position",
                    "Power": "Power",
                    "Work Loop": "Work Loop"
                },
                # Preselect all or some
                selected=["Force", "Velocity", "Position", "Power", "Work Loop"]
            ),

            @render.plot
            def slider_force_plot():
                # Only render if "Force" is selected
                if "Force" not in input.which_slider_graphs():
                    return None

                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return None

                df_sim = sim['sim_data']
                df_theo = theo['sim_data']
                if df_sim.empty or df_theo.empty:
                    return None

                i_clamp = int(np.clip(input.frame_slider(), 0, len(df_sim)-1))

                fig, ax = plt.subplots(figsize=(7, 3))

                # FULL SIM in dashed grey
                ax.plot(df_sim['cycle_pct'], df_sim['force_total'],
                        linestyle='--', color='grey', alpha=0.5, label='Sim Full Force')
                # FULL THEO in dashed grey
                ax.plot(df_theo['cycle_pct'], df_theo['force_total'],
                        linestyle='--', color='grey', alpha=0.5, label='Theo Full Force')

                # PARTIAL sim 0..i_clamp
                ax.plot(df_sim['cycle_pct'].iloc[:i_clamp+1],
                        df_sim['force_total'].iloc[:i_clamp+1],
                        color='blue', label='Sim Partial')

                # highlight point
                ax.plot(df_sim['cycle_pct'].iloc[i_clamp],
                        df_sim['force_total'].iloc[i_clamp],
                        'o', color='red', markersize=8)

                ax.set_title("Interactive Force vs. Cycle")
                ax.set_xlabel("% of Cycle")
                ax.set_ylabel("Force (N)")
                ax.legend()
                return fig

            @render.plot
            def slider_velocity_plot():
                if "Velocity" not in input.which_slider_graphs():
                    return None

                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return None
                df_sim = sim['sim_data']
                if df_sim.empty:
                    return None

                i_clamp = int(np.clip(input.frame_slider(), 0, len(df_sim)-1))

                fig, ax = plt.subplots(figsize=(7, 3))

                # full sim dashed
                ax.plot(df_sim['cycle_pct'], df_sim['velocity'],
                        linestyle='--', color='grey', alpha=0.5, label='Sim Full Velocity')

                # partial
                ax.plot(df_sim['cycle_pct'].iloc[:i_clamp+1],
                        df_sim['velocity'].iloc[:i_clamp+1],
                        color='green', label='Sim Partial Vel')

                # highlight
                ax.plot(df_sim['cycle_pct'].iloc[i_clamp],
                        df_sim['velocity'].iloc[i_clamp],
                        'o', color='red', markersize=8)

                ax.set_title("Interactive Velocity (Slider)")
                ax.set_xlabel("% of Cycle")
                ax.set_ylabel("Velocity (m/s)")
                ax.legend()
                return fig

            @render.plot
            def slider_position_plot():
                if "Position" not in input.which_slider_graphs():
                    return None

                sim, _ = run_simulation()
                if sim is None:
                    return None
                df_sim = sim['sim_data']
                if df_sim.empty:
                    return None

                i_clamp = int(np.clip(input.frame_slider(), 0, len(df_sim)-1))

                fig, ax = plt.subplots(figsize=(7, 3))

                # full dashed
                ax.plot(df_sim['cycle_pct'], df_sim['position'],
                        linestyle='--', color='grey', alpha=0.5, label='Sim Full Pos')

                # partial
                ax.plot(df_sim['cycle_pct'].iloc[:i_clamp+1],
                        df_sim['position'].iloc[:i_clamp+1],
                        color='orange', label='Sim Partial Pos')

                # highlight
                ax.plot(df_sim['cycle_pct'].iloc[i_clamp],
                        df_sim['position'].iloc[i_clamp],
                        'o', color='red', markersize=8)

                ax.set_title("Interactive Position (Slider)")
                ax.set_xlabel("% of Cycle")
                ax.set_ylabel("Position (m)")
                ax.legend()
                return fig

            @render.plot
            def slider_power_plot():
                if "Power" not in input.which_slider_graphs():
                    return None

                sim, _ = run_simulation()
                if sim is None:
                    return None
                df_sim = sim['sim_data']
                if df_sim.empty:
                    return None

                i_clamp = int(np.clip(input.frame_slider(), 0, len(df_sim)-1))

                fig, ax = plt.subplots(figsize=(7, 3))

                # full dashed
                ax.plot(df_sim['cycle_pct'], df_sim['power'],
                        linestyle='--', color='grey', alpha=0.5, label='Sim Full Power')
                ax.plot(df_sim['cycle_pct'].iloc[:i_clamp+1],
                        df_sim['power'].iloc[:i_clamp+1],
                        color='red', label='Sim Partial Power')

                ax.plot(df_sim['cycle_pct'].iloc[i_clamp],
                        df_sim['power'].iloc[i_clamp],
                        'o', color='blue', markersize=8)

                ax.set_title("Interactive Power (Slider)")
                ax.set_xlabel("% of Cycle")
                ax.set_ylabel("Power (W)")
                ax.legend()
                return fig

            @render.plot
            def slider_work_loop_plot():
                if "Work Loop" not in input.which_slider_graphs():
                    return None

                sim, theo = run_simulation()
                if sim is None or theo is None:
                    return None
                df_sim = sim['sim_data']
                df_theo = theo['sim_data']
                if df_sim.empty or df_theo.empty:
                    return None

                i_clamp = int(np.clip(input.frame_slider(), 0, len(df_sim)-1))

                fig, ax = plt.subplots(figsize=(7, 5))

                # full sim
                ax.plot(df_sim['position'], df_sim['force_total'],
                        linestyle='--', color='grey', alpha=0.5, label="Sim Full Loop")

                # full theo
                ax.plot(df_theo['position'], df_theo['force_total'],
                        linestyle='--', color='grey', alpha=0.5, label="Theo Full Loop")

                # partial sim
                ax.plot(df_sim['position'].iloc[:i_clamp+1],
                        df_sim['force_total'].iloc[:i_clamp+1],
                        color='black', label="Sim Partial Loop")

                # highlight
                ax.plot(df_sim['position'].iloc[i_clamp],
                        df_sim['force_total'].iloc[i_clamp],
                        'o', color='red', markersize=8)

                ax.set_title("Interactive Work Loop (Slider)")
                ax.set_xlabel("Excursion (m)")
                ax.set_ylabel("Force (N)")
                ax.legend()
                return fig

#############################
# 5) Tables
#############################
@render.table
def results():
    sim, theo = run_simulation()
    if sim is None or theo is None:
        return pd.DataFrame()
    return pd.DataFrame({
        "Metric": ["Total Work", "Positive Work", "Negative Work", "Power"],
        "Simulated Results": [
            sim['work_actual'],
            sim['work_positive'],
            sim['work_negative'],
            sim['power_actual']
        ],
        "Theoretical Results": [
            theo['work_actual'],
            theo['work_positive'],
            theo['work_negative'],
            theo['power_actual']
        ]
    })

@render.table
def optimized_onset_offset():
    if input.optimize():
        out = thelen_muscle_opt(
            input.cycle_freq(), input.excursion(),
            input.length_optimal(), input.max_isometric_force(),
            input.max_velocity(), input.force_velocity_curvature(),
            input.activation_time(), input.deactivation_time()
        )
        if out is None:
            return pd.DataFrame()
        best_sim, best_on, best_off, _ = out
        if best_sim is None:
            return pd.DataFrame()
        return pd.DataFrame({
            "Parameter": ["Optimized Onset", "Optimized Offset"],
            "Value": [best_on, best_off]
        })
    else:
        return pd.DataFrame()

